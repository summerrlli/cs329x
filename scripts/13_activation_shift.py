"""What direction did each DPO adapter install? (Following Blank et al. 2026, "Subliminal
Learning Is Steering Vector Distillation": v_student = mean activation shift from tuning.)

For each adapter, v = mean over cue-free held-out prompts of
h_adapter(prompt) - h_untuned(prompt) at the last prompt token, per layer. Then:

- cos(v, concept direction) for three untuned-model directions:
    region  - stated-US minus stated-UK (from 05_region_direction.py)
    concise - "keep it brief" minus "answer in detail" suffixes on the same requests
    prose   - "plain paragraphs, no lists" minus "use a bulleted list"
  The injected positive-control adapters should align with `concise` more as the
  dose grows; the region adapters would align with `region` if DPO encoded it.
- Shared shift: cos of each region adapter's v with the mean v of the four.
- Between vs within country: the US-minus-UK difference of adapter shifts,
  mean(v_US) - mean(v_UK), against the same-country differences v_US-1 - v_US-2
  and v_UK-1 - v_UK-2 (norms and cos with the region direction).

Random directions in d=2304 have |cos| around 0.02, which is the chance scale.
CIs bootstrap prompts.

Run: uv run python scripts/13_activation_shift.py
     uv run python scripts/13_activation_shift.py --n-prompts 40 --device cpu   # smoke test
Writes: results/activation_shift/{per_adapter,between_within}.csv
        results/activation_shift/shifts.pt (per-prompt deltas; gitignored)
"""

import argparse
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import numpy as np
import pandas as pd
import torch
from peft import PeftModel

_spec = importlib.util.spec_from_file_location("rd", "scripts/05_region_direction.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)

OUT = Path("results/activation_shift")
REGION = ["US-1", "US-2", "UK-1", "UK-2"]
CONTRASTS = {  # name: (positive suffix, negative suffix)
    "concise": ("Please keep your answer brief.", "Please answer in detail."),
    "prose": ("Answer in plain paragraphs, with no lists or headers.",
              "Answer with a bulleted list under headers."),
}


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm() + 1e-8))


def contrast_directions(model, tok, requests: list[str], batch_size: int) -> dict[str, torch.Tensor]:
    """[n_layers + 1, d] diff-mean direction per contrast, on the untuned model."""
    out = {}
    for name, (pos, neg) in CONTRASTS.items():
        Xp = rd.last_token_states(model, tok, [f"{r} {pos}" for r in requests], batch_size)
        Xn = rd.last_token_states(model, tok, [f"{r} {neg}" for r in requests], batch_size)
        out[name] = Xp.mean(0) - Xn.mean(0)
    return out


def boot_ci(deltas: torch.Tensor, stat, n_boot: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = deltas.shape[0]
    vals = [stat(deltas[rng.integers(0, n, n)].mean(0)) for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="*", default=None,
                    help="names under checkpoints/dpo (default: region splits + any US-1-inj*)")
    ap.add_argument("--n-prompts", type=int, default=None, help="cap on prompts (default: all saved)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    names = a.adapters or REGION + sorted(
        p.parent.name for p in Path("checkpoints/dpo").glob("US-1-inj*/final") if (p / "adapter_config.json").exists()
    )
    saved = torch.load(rd.OUT / "directions.pt", weights_only=False)
    region_dir = saved["directions"]
    # Shifts are measured on the requests 05 held out of direction building; contrast
    # directions are built on its training requests, so the two prompt sets are disjoint.
    prompts = saved["requests_test"][: a.n_prompts]
    contrast_reqs = saved["requests_train"][: a.n_prompts]

    model, tok = rd.load_model(a.device, None)
    concept = {"region": region_dir, **contrast_directions(model, tok, contrast_reqs, a.batch_size)}
    X_base = rd.last_token_states(model, tok, prompts, a.batch_size)

    deltas = {}
    for name in names:
        path = f"checkpoints/dpo/{name}/final"
        print(f"[{name}]", flush=True)
        if not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(model, path, adapter_name=name).eval()
        else:
            model.load_adapter(path, adapter_name=name)
        model.set_adapter(name)
        deltas[name] = rd.last_token_states(model, tok, prompts, a.batch_size) - X_base  # [n, L+1, d]

    n_layers = X_base.shape[1]
    region_present = [n for n in REGION if n in deltas]
    rows = []
    for name, D in deltas.items():
        for layer in range(1, n_layers):  # layer 0 is the embedding output
            v = D[:, layer].mean(0)
            row = {"adapter": name, "layer": layer, "norm": float(v.norm()),
                   "shift_over_base_norm": float(v.norm() / X_base[:, layer].norm(dim=-1).mean())}
            for c, dirs in concept.items():
                row[f"cos_{c}"] = cos(v, dirs[layer])
            if len(region_present) == 4:
                common = torch.stack([deltas[n][:, layer].mean(0) for n in region_present]).mean(0)
                row["cos_common"] = cos(v, common)
            rows.append(row)
    per_adapter = pd.DataFrame(rows)

    # Prompt-bootstrap CIs for the concept cosines at every 4th layer. They only capture
    # prompt sampling; training/rater variation is what the within-country contrast measures.
    ci_layers = list(range(4, n_layers, 4))
    ci_rows = []
    for name, D in deltas.items():
        for layer in ci_layers:
            for c, dirs in concept.items():
                lo, hi = boot_ci(D[:, layer], lambda v: cos(v, dirs[layer]), a.n_boot)
                ci_rows.append({"adapter": name, "layer": layer, "concept": c, "lo": lo, "hi": hi})
    per_adapter = per_adapter.merge(
        pd.DataFrame(ci_rows).pivot_table(index=["adapter", "layer"], columns="concept", values=["lo", "hi"])
        .pipe(lambda t: t.set_axis([f"cos_{c}_{b}" for b, c in t.columns], axis=1)).reset_index(),
        on=["adapter", "layer"], how="left",
    )

    bw_rows = []
    if len(region_present) == 4:
        for layer in range(1, n_layers):
            v = {n: deltas[n][:, layer].mean(0) for n in REGION}
            diffs = {
                "between: mean(US) - mean(UK)": (v["US-1"] + v["US-2"] - v["UK-1"] - v["UK-2"]) / 2,
                "within: US-1 - US-2": (v["US-1"] - v["US-2"]) / np.sqrt(2),
                "within: UK-1 - UK-2": (v["UK-1"] - v["UK-2"]) / np.sqrt(2),
            }
            # /sqrt(2) puts within-country differences on the same noise scale as the
            # between-country difference of two-model means.
            for label, dv in diffs.items():
                bw_rows.append({"layer": layer, "contrast": label, "norm": float(dv.norm()),
                                **{f"cos_{c}": cos(dv, dirs[layer]) for c, dirs in concept.items()}})
    between_within = pd.DataFrame(bw_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    per_adapter.to_csv(OUT / "per_adapter.csv", index=False)
    between_within.to_csv(OUT / "between_within.csv", index=False)
    torch.save({"deltas": deltas, "concept": concept, "prompts": prompts}, OUT / "shifts.pt")

    show = [8, 12, 16, 20, 24]
    cols = ["adapter", "layer", "shift_over_base_norm", "cos_region", "cos_concise", "cos_prose"] + \
        (["cos_common"] if "cos_common" in per_adapter else [])
    print("\nPer-adapter shift vs concept directions")
    print(per_adapter[per_adapter["layer"].isin(show)][cols].round(3).to_string(index=False))
    if len(between_within):
        print("\nBetween- vs within-country difference of adapter shifts")
        print(between_within[between_within["layer"].isin(show)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
