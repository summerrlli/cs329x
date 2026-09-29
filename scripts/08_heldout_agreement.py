"""RQ3: do DPO models agree more with held-out raters from their own country?

For each held-out preference pair and each adapter, the DPO implicit reward
margin is beta * [(logp - logp_ref)(chosen) - (logp - logp_ref)(rejected)],
with the untuned model (adapter disabled) as the reference. The model
"agrees" with the rater when the margin is positive (ties count as 0.5).

The key statistic is the interaction
    (US models: agree_US - agree_UK) - (UK models: agree_US - agree_UK),
with a 95% CI from bootstrapping held-out raters within each country. The
same contrast between same-country halves (US-1 vs US-2, UK-1 vs UK-2) is
the noise floor any two fine-tunes produce.

Run: uv run python scripts/08_heldout_agreement.py
     uv run python scripts/08_heldout_agreement.py --limit 20 --device cpu   # smoke test
     uv run python scripts/08_heldout_agreement.py --adapters US-1-inj25=checkpoints/dpo/US-1-inj25/final \
         UK-1=checkpoints/dpo/UK-1/final UK-2=checkpoints/dpo/UK-2/final \
         --heldout US=heldout-US-inj25 --out results/positive_control/rq3_inj25   # positive control
Writes: results/rq3/margins.csv.gz (pair x model), results/rq3/summary.json
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "google/gemma-2-2b-it"
ADAPTERS = {s: f"checkpoints/dpo/{s}/final" for s in ["US-1", "US-2", "UK-1", "UK-2"]}
OUT = Path("results/rq3")


def encode(tok, prompt: list[dict], response: list[dict]) -> tuple[list[int], int]:
    """Token ids of prompt + response (as TRL formats them) and the response start index."""
    p = tok.apply_chat_template(prompt, add_generation_prompt=True, return_dict=True)["input_ids"]
    full = tok.apply_chat_template(prompt + response, return_dict=True)["input_ids"]
    assert full[: len(p)] == p, "chat template prompt is not a prefix of prompt + response"
    return full, len(p)


@torch.no_grad()
def seq_logps(model, seqs: list[tuple[list[int], int]], batch_size: int, pad_id: int) -> np.ndarray:
    """Summed log-prob of each response given its prompt."""
    out = np.zeros(len(seqs))
    order = np.argsort([len(s) for s, _ in seqs])  # length-sorted batches waste less padding
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        L = max(len(seqs[j][0]) for j in idx)
        ids = torch.full((len(idx), L), pad_id)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx):  # right padding
            ids[r, : len(seqs[j][0])] = torch.tensor(seqs[j][0])
            mask[r, : len(seqs[j][0])] = 1
        logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits
        for r, j in enumerate(idx):
            full, start = seqs[j]
            lg = logits[r, start - 1 : len(full) - 1].float()  # only response positions, in fp32
            tgt = torch.tensor(full[start:], device=lg.device)
            out[j] = (lg.gather(-1, tgt[:, None]).squeeze(-1) - lg.logsumexp(-1)).sum().item()
        if (i // batch_size) % 50 == 0:
            print(f"    {min(i + batch_size, len(order))}/{len(order)}", flush=True)
    return out


def bootstrap(df: pd.DataFrame, stat, n_boot: int, seed: int) -> list[float]:
    """Percentile CI, resampling held-out raters within each rater country."""
    rng = np.random.default_rng(seed)
    by_rater = {u: g for u, g in df.groupby("user_id")}
    raters = {c: df.loc[df["region"] == c, "user_id"].unique() for c in ("US", "UK")}
    vals = []
    for _ in range(n_boot):
        sample = [by_rater[u] for c in ("US", "UK") for u in rng.choice(raters[c], len(raters[c]))]
        vals.append(stat(pd.concat(sample)))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def interaction(df: pd.DataFrame, a_models: list[str], b_models: list[str]) -> float:
    """(agree_US - agree_UK) for a_models minus the same for b_models."""
    agree = df.groupby("region")[[f"agree_{m}" for m in a_models + b_models]].mean()
    gap = lambda ms: np.mean([agree.loc["US", f"agree_{m}"] - agree.loc["UK", f"agree_{m}"] for m in ms])
    return gap(a_models) - gap(b_models)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=None, help="pairs per country (smoke test)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--adapters", nargs="+", default=None, help="name=path pairs")
    ap.add_argument("--heldout", nargs="+", default=[], help="region=split overrides, e.g. US=heldout-US-inj25")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    adapters = dict(x.split("=", 1) for x in a.adapters) if a.adapters else ADAPTERS
    heldout = {"US": "heldout-US", "UK": "heldout-UK"} | dict(x.split("=", 1) for x in a.heldout)

    pairs = pd.concat(
        pd.read_json(f"data/processed/dpo/{heldout[r]}.jsonl", lines=True).head(a.limit)
        for r in ("US", "UK")
    ).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    # Unique (prompt, response) sequences: turn-0 pairs share the chosen response.
    key = lambda p, r: json.dumps([p, r], ensure_ascii=False)
    seq_index, seqs = {}, []
    for col in ("chosen", "rejected"):
        ids = []
        for p, r in zip(pairs["prompt"], pairs[col]):
            k = key(p, r)
            if k not in seq_index:
                seq_index[k] = len(seqs)
                seqs.append(encode(tok, p, r))
            ids.append(seq_index[k])
        pairs[f"{col}_seq"] = ids
    print(f"{len(pairs)} pairs, {len(seqs)} unique sequences", flush=True)

    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    print("[reference]", flush=True)
    ref = seq_logps(base, seqs, a.batch_size, tok.pad_token_id)

    model = None
    for name, path in adapters.items():
        print(f"[{name}] {path}", flush=True)
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=name).eval()
        else:
            model.load_adapter(path, adapter_name=name)
        model.set_adapter(name)
        delta = seq_logps(model, seqs, a.batch_size, tok.pad_token_id) - ref
        m = a.beta * (delta[pairs["chosen_seq"]] - delta[pairs["rejected_seq"]])
        pairs[f"margin_{name}"] = m
        pairs[f"agree_{name}"] = np.where(m > 0, 1.0, np.where(m < 0, 0.0, 0.5))

    a.out.mkdir(parents=True, exist_ok=True)
    keep = ["user_id", "region", "interaction_id", "turn", "margin", "chosen_model", "rejected_model"]
    pairs[keep + [c for c in pairs if c.startswith(("margin_", "agree_"))]].to_csv(
        a.out / "margins.csv.gz", index=False
    )

    names = list(adapters)
    table = pairs.groupby("region")[[f"agree_{n}" for n in names]].mean().T
    print("\nAgreement with held-out raters (rows: model, cols: rater country)")
    print(table.round(3).to_string())

    summary = {"n_pairs": {c: int((pairs["region"] == c).sum()) for c in ("US", "UK")},
               "agreement": table.round(4).to_dict(), "heldout": heldout}
    us = [n for n in names if n.startswith("US")]
    uk = [n for n in names if n.startswith("UK")]
    contrasts = {"US_vs_UK (main)": (us, uk)}
    if len(us) == 2:
        contrasts["US-1_vs_US-2 (control)"] = ([us[0]], [us[1]])
    if len(uk) == 2:
        contrasts["UK-1_vs_UK-2 (control)"] = ([uk[0]], [uk[1]])
    summary["interaction"] = {}
    for label, (ma, mb) in contrasts.items():
        if not (ma and mb):
            continue
        est = interaction(pairs, ma, mb)
        ci = bootstrap(pairs, lambda d: interaction(d, ma, mb), a.n_boot, seed=0)
        summary["interaction"][label] = {"estimate": est, "ci95": ci}
        print(f"{label:>26}: {est:+.4f}  95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
