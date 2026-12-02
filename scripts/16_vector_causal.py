"""Is the injection's activation shift causal? (Sufficiency/necessity tests from Blank et
al. 2026, "Subliminal Learning Is Steering Vector Distillation".)

13_activation_shift.py measured the injection component v_L = mean over prompts of
(h_inj50 - h_US-1) at hidden layer L, last prompt token. If that one vector is what the
injected training installed, then
    sufficiency: US-1 + v_L   should prefer shorter responses like US-1-inj50 (0.83), and
    necessity:   inj50 - v_L  should fall back toward US-1 (0.35),
while US-1 + a random vector of the same norm stays at US-1. The vector is added to
the residual stream after decoder layer L-1 (= hidden-state index L, as in 13's tables)
at every position.

Judgment: P(margin favors the clearly shorter response) on the held-out pairs that
14_feature_probe.py uses (unsteered US-1 and inj50 are recomputed here as anchors;
14 found 0.35 and 0.83). Behavior: greedy generations (07's prompts and settings) for each condition at
the layer with the largest sufficiency effect; lists and headers are the features the
injection moved (length is capped at 256 tokens, so it is not informative).

Note: at every layer the injection component's norm is about that of the difference
between two independently trained US adapters (13's injection.csv), so a null here
means the effect is not carried by one mean direction, not that it is absent.

Run: uv run python scripts/16_vector_causal.py
     uv run python scripts/16_vector_causal.py --limit 8 --n-prompts 2 --layers 12 --device cpu  # smoke
Writes: results/vector_causal/{judgment.csv,generation.csv,margins.csv.gz}
"""

import argparse
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs329x.style import style_features


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rq3 = _load("rq3", "scripts/08_heldout_agreement.py")
gen = _load("gen", "scripts/07_generate.py")
probe = _load("probe", "scripts/14_feature_probe.py")

MODEL = "google/gemma-2-2b-it"
SHIFTS = Path("results/activation_shift/shifts.pt")
OUT = Path("results/vector_causal")
INJ = "US-1-inj50"
GEN_FEATURES = ["list_items", "headers", "n_words", "ends_with_question"]


def eligible_pairs(limit: int | None) -> tuple[pd.DataFrame, np.ndarray]:
    """Held-out pairs with a clear length difference, and chosen-minus-rejected words."""
    held = pd.concat(pd.read_json(probe.DPO / f"heldout-{r}.jsonl", lines=True) for r in ("US", "UK"))
    held = held.reset_index(drop=True)
    wc = held["chosen"].map(lambda x: style_features(x[0]["content"])["n_words"]).to_numpy()
    wr = held["rejected"].map(lambda x: style_features(x[0]["content"])["n_words"]).to_numpy()
    lo, hi = np.minimum(wc, wr), np.maximum(wc, wr)
    keep = (lo > 0) & (hi >= probe.MIN_RATIO * lo)
    held, d = held[keep].reset_index(drop=True), (wc - wr)[keep]
    return (held.head(limit), d[:limit]) if limit else (held, d)


def summarize(margin: np.ndarray, d: np.ndarray, users: np.ndarray) -> dict:
    short = probe.prefers_more(margin, -d)
    keep = margin != 0
    stat = lambda s: short[s][keep[s]].mean()
    lo, hi = probe.rater_boot(users, stat)
    return {"p_prefers_shorter": float(short[keep].mean()), "lo": lo, "hi": hi}


class Steer:
    """Context manager adding `vec` to the output of decoder layer `layer - 1`."""

    def __init__(self, model, layer: int, vec: torch.Tensor):
        self.layer, self.model = gen.decoder_layers(model)[layer - 1], model
        self.vec = vec.to(model.device, torch.bfloat16)

    def __enter__(self):
        self.handle = self.layer.register_forward_hook(gen.steering_hook(self.vec))

    def __exit__(self, *exc):
        self.handle.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16, 20], help="hidden-state index")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="pairs (smoke test)")
    ap.add_argument("--n-prompts", type=int, default=None, help="generation prompts (smoke test)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    s = torch.load(SHIFTS, weights_only=False)["deltas"]
    comp = (s[INJ] - s["US-1"]).mean(0).float()  # [L+1, d]
    g = torch.Generator().manual_seed(a.seed)
    rand = {}
    for L in a.layers:
        r = torch.randn(comp.shape[1], generator=g)
        rand[L] = r / r.norm() * comp[L].norm()
    conditions = {L: {"US-1 + v": ("US-1", a.alpha * comp[L]), "inj50 - v": (INJ, -a.alpha * comp[L]),
                      "US-1 + random": ("US-1", a.alpha * rand[L])} for L in a.layers}

    held, d = eligible_pairs(a.limit)
    users = held["user_id"].to_numpy()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    seq_index, seqs = {}, []
    for col in ("chosen", "rejected"):
        ids = []
        for p, r in zip(held["prompt"], held[col]):
            k = (str(p), str(r))
            if k not in seq_index:
                seq_index[k] = len(seqs)
                seqs.append(rq3.encode(tok, p, r))
            ids.append(seq_index[k])
        held[f"{col}_seq"] = ids
    print(f"{len(held)} clear-length pairs, {len(seqs)} sequences", flush=True)

    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    print("[reference]", flush=True)
    ref = rq3.seq_logps(base, seqs, a.batch_size, tok.pad_token_id)
    model = PeftModel.from_pretrained(base, "checkpoints/dpo/US-1/final", adapter_name="US-1").eval()
    model.load_adapter(f"checkpoints/dpo/{INJ}/final", adapter_name=INJ)

    def margin(adapter: str, layer: int | None = None, vec: torch.Tensor | None = None) -> np.ndarray:
        model.set_adapter(adapter)
        if vec is None:
            lp = rq3.seq_logps(model, seqs, a.batch_size, tok.pad_token_id)
        else:
            with Steer(model, layer, vec):
                lp = rq3.seq_logps(model, seqs, a.batch_size, tok.pad_token_id)
        delta = lp - ref
        return a.beta * (delta[held["chosen_seq"]] - delta[held["rejected_seq"]])

    margins = {n: margin(n) for n in ("US-1", INJ)}
    rows = [{"layer": None, "condition": n, "vec_norm": 0.0, **summarize(m, d, users)} for n, m in margins.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    for L, conds in conditions.items():
        for cname, (adapter, vec) in conds.items():
            print(f"[L{L} {cname}]", flush=True)
            margins[f"L{L} {cname}"] = m = margin(adapter, L, vec)
            rows.append({"layer": L, "condition": cname, "vec_norm": float(vec.norm()), **summarize(m, d, users)})
            print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
    judgment = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    judgment.to_csv(OUT / "judgment.csv", index=False)
    pd.DataFrame({"interaction_id": held["interaction_id"], "user_id": users, "words_chosen_minus_rejected": d,
                  **{f"margin_{k}": v for k, v in margins.items()}}).to_csv(OUT / "margins.csv.gz", index=False)

    # Behavior at the layer where adding v moves US-1 furthest toward inj50.
    suff = judgment[judgment["condition"] == "US-1 + v"]
    best = int(suff.loc[suff["p_prefers_shorter"].idxmax(), "layer"])
    saved = torch.load(gen.DIRECTIONS, weights_only=False)
    used = set(saved["requests_train"]) | set(saved["requests_test"])
    prompts = [p for p in gen.cue_free_requests() if p not in used][: a.n_prompts]
    gargs = SimpleNamespace(batch_size=8, max_new_tokens=a.max_new_tokens)
    grows = []
    for cname, (adapter, vec) in [("US-1", ("US-1", None)), ("inj50", (INJ, None))] + list(conditions[best].items()):
        print(f"[generate L{best} {cname}]", flush=True)
        model.set_adapter(adapter)
        if vec is None:
            texts = gen.generate(model, tok, prompts, gargs)
        else:
            with Steer(model, best, vec):
                texts = gen.generate(model, tok, prompts, gargs)
        f = pd.DataFrame([style_features(t) for t in texts])
        grows.append({"layer": best, "condition": cname, "n": len(texts),
                      **{c: f[c].mean() for c in GEN_FEATURES},
                      "any_list": (f["list_items"] > 0).mean(), "any_header": (f["headers"] > 0).mean()})
    generation = pd.DataFrame(grows)
    generation.to_csv(OUT / "generation.csv", index=False)

    print(f"\nJudgment: P(prefers clearly shorter), rater-bootstrap 95% CI\n{judgment.round(3).to_string(index=False)}")
    print(f"\nGenerations at layer {best}\n{generation.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
