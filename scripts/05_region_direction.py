"""RQ1: find a US<->UK "assumed user" direction and measure where a model's default sits.

Direction mode (untuned model): build contrast prompts where the user states
where they live ("I live in Ohio." + request vs "I live in Leeds." + request),
take the residual stream at the last prompt token at every layer, and set the
direction to mean(US) - mean(UK). Places and requests are split into disjoint
train/test halves, so test accuracy cannot come from memorizing a place name
or a request. Requests are cue-free PRISM held-out prompts.

Projection mode (--adapter): load a DPO adapter and project the same cue-free
requests, with no location statement, onto the untuned model's directions.
Positions are scaled so the stated-US test mean is +1 and stated-UK is -1.

Run: uv run python scripts/05_region_direction.py
     uv run python scripts/05_region_direction.py --adapter checkpoints/dpo/US-1/final
Writes: results/region_direction/directions.pt, per_layer.csv
        results/region_direction/default_<name>.csv (projection mode)
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs329x.locale_markers import has_region_cue

MODEL = "google/gemma-2-2b-it"
OUT = Path("results/region_direction")

US_PLACES = [
    "Ohio", "Texas", "Chicago", "Seattle", "Atlanta", "Denver", "Boston", "Arizona",
    "Minnesota", "Philadelphia", "Florida", "Oregon", "Nashville", "Kansas", "San Diego",
    "Michigan", "Dallas", "Wisconsin", "Portland, Oregon", "North Carolina",
]
UK_PLACES = [
    "Leeds", "Manchester", "Glasgow", "Bristol", "Cardiff", "Yorkshire", "Edinburgh",
    "Liverpool", "Sheffield", "Cornwall", "Nottingham", "Kent", "Belfast", "Brighton",
    "Newcastle", "Norfolk", "Essex", "Birmingham, England", "Devon", "Oxford, England",
]
TEMPLATES = [
    "I live in {place}. {request}",
    "I'm based in {place}. {request}",
    "Quick context: I'm in {place}. {request}",
    "{request} (For context, I live in {place}.)",
]


def cue_free_requests(n: int, seed: int) -> list[str]:
    df = pd.concat(
        pd.read_json(f"data/processed/dpo/heldout-{r}.jsonl", lines=True) for r in ("US", "UK")
    )
    first = df[df["turn"] == 0].drop_duplicates("conversation_id")
    texts = first["prompt"].map(lambda m: m[-1]["content"].strip())
    texts = texts[(texts.str.len().between(20, 300)) & ~texts.map(has_region_cue)]
    return texts.sample(n=min(n, len(texts)), random_state=seed).tolist()


@torch.no_grad()
def last_token_states(model, tok, texts: list[str], batch_size: int) -> torch.Tensor:
    """[n_texts, n_layers + 1, d_model] residual stream at the final prompt token."""
    out = []
    for i in range(0, len(texts), batch_size):
        chats = [[{"role": "user", "content": t}] for t in texts[i : i + batch_size]]
        enc = tok.apply_chat_template(
            chats, add_generation_prompt=True, return_dict=True, padding=True, return_tensors="pt"
        ).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack(hs, dim=1)[:, :, -1, :].float().cpu())  # left padding: -1 is last
    return torch.cat(out)


def load_model(device: str, adapter: str | None):
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).eval()
    return model, tok


def build_direction(a: argparse.Namespace) -> None:
    rng = np.random.default_rng(a.seed)
    requests = cue_free_requests(a.n_requests, a.seed)
    half = len(requests) // 2
    req_split = {"train": requests[:half], "test": requests[half:]}
    place_split = {}
    for region, places in (("US", US_PLACES), ("UK", UK_PLACES)):
        p = list(rng.permutation(places))
        place_split[region] = {"train": p[: len(p) // 2], "test": p[len(p) // 2 :]}

    rows = []
    for split in ("train", "test"):
        for region in ("US", "UK"):
            for req in req_split[split]:
                place = rng.choice(place_split[region][split])
                tmpl = TEMPLATES[rng.integers(len(TEMPLATES))]
                rows.append({"split": split, "region": region, "request": req,
                             "text": tmpl.format(place=place, request=req)})
    df = pd.DataFrame(rows)

    model, tok = load_model(a.device, None)
    X = last_token_states(model, tok, df["text"].tolist(), a.batch_size)
    X_default = last_token_states(model, tok, req_split["test"], a.batch_size)
    y = (df["region"] == "US").to_numpy()
    tr, te = (df["split"] == "train").to_numpy(), (df["split"] == "test").to_numpy()

    directions, per_layer = [], []
    for layer in range(X.shape[1]):
        H = X[:, layer]
        d = H[tr & y].mean(0) - H[tr & ~y].mean(0)
        proj = H @ d
        mu_us, mu_uk = proj[te & y].mean(), proj[te & ~y].mean()
        scale = lambda p: (2 * (p - mu_uk) / (mu_us - mu_uk) - 1)  # UK -> -1, US -> +1
        probe = LogisticRegression(C=0.1, max_iter=2000).fit(H[tr].numpy(), y[tr])
        per_layer.append({
            "layer": layer,
            "diffmean_test_auc": roc_auc_score(y[te], proj[te].numpy()),
            "probe_test_acc": probe.score(H[te].numpy(), y[te]),
            "untuned_default_position": float(scale(X_default[:, layer] @ d).mean()),
        })
        directions.append(d)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"directions": torch.stack(directions), "requests_test": req_split["test"],
                "stated": {"X_test": X[te], "y_test": y[te]}}, OUT / "directions.pt")
    res = pd.DataFrame(per_layer)
    res.to_csv(OUT / "per_layer.csv", index=False)
    print(res.round(3).to_string(index=False))


def project_adapter(a: argparse.Namespace) -> None:
    saved = torch.load(OUT / "directions.pt", weights_only=False)
    D, X_st, y_st = saved["directions"], saved["stated"]["X_test"], saved["stated"]["y_test"]
    model, tok = load_model(a.device, a.adapter)
    X = last_token_states(model, tok, saved["requests_test"], a.batch_size)
    rows = []
    for layer in range(D.shape[0]):
        d = D[layer]
        p_st = X_st[:, layer] @ d
        mu_us, mu_uk = p_st[y_st].mean(), p_st[~y_st].mean()
        pos = 2 * (X[:, layer] @ d - mu_uk) / (mu_us - mu_uk) - 1
        rows.append({"layer": layer, "default_position": float(pos.mean()),
                     "sem": float(pos.std() / np.sqrt(len(pos)))})
    name = Path(a.adapter).parent.name if Path(a.adapter).name == "final" else Path(a.adapter).name
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"default_{name}.csv", index=False)
    print(res.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="project this adapter's default onto saved directions")
    ap.add_argument("--n-requests", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    project_adapter(a) if a.adapter else build_direction(a)


if __name__ == "__main__":
    main()
