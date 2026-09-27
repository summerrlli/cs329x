"""Generate responses to cue-free prompts from the untuned model, a DPO adapter,
and/or the untuned model steered along the RQ1 region direction.

Steering adds alpha * d to the residual stream after layer L at every
position, where d = mean(stated-US) - mean(stated-UK) from
05_region_direction.py. alpha = +1 shifts by one full UK-to-US gap; negative
alpha steers toward UK. Prompts exclude every request 05 used to build the
direction, so steering is evaluated on unseen prompts.

Run: uv run python scripts/07_generate.py --alphas -4 -2 0 2 4 --layer 12
     uv run python scripts/07_generate.py --adapter checkpoints/dpo/US-1/final
Writes: results/generations/<name>.jsonl (one row per prompt x alpha, with locale
        marker counts and style features), and prints a per-alpha marker summary.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs329x.data import cue_free_requests
from cs329x.locale_markers import count_markers
from cs329x.style import style_features

MODEL = "google/gemma-2-2b-it"
DIRECTIONS = Path("results/region_direction/directions.pt")
OUT = Path("results/generations")


def decoder_layers(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


def steering_hook(vec: torch.Tensor):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vec,) + output[1:]
        return output + vec
    return hook


@torch.no_grad()
def generate(model, tok, prompts: list[str], a: argparse.Namespace) -> list[str]:
    # Gemma-2-it ends turns with <end_of_turn>; the tokenizer's eos is <eos>. Stop on either.
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")]
    outs = []
    for i in range(0, len(prompts), a.batch_size):
        chats = [[{"role": "user", "content": p}] for p in prompts[i : i + a.batch_size]]
        enc = tok.apply_chat_template(
            chats, add_generation_prompt=True, return_dict=True, padding=True, return_tensors="pt"
        ).to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=stop,
            pad_token_id=tok.pad_token_id,
        )
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"  {min(i + a.batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return [o.strip() for o in outs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="LoRA adapter dir; omit for the untuned model")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0])
    ap.add_argument("--layer", type=int, default=12,
                    help="steer after this decoder layer (= hidden_states index layer+1)")
    ap.add_argument("--n-prompts", type=int, default=None, help="default: all unseen prompts")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    used = set()
    if DIRECTIONS.exists():
        saved = torch.load(DIRECTIONS, weights_only=False)
        used = set(saved["requests_train"]) | set(saved["requests_test"])
    prompts = [p for p in cue_free_requests() if p not in used][: a.n_prompts]

    steer = any(x != 0 for x in a.alphas)
    if steer and not DIRECTIONS.exists():
        raise SystemExit(f"steering needs {DIRECTIONS}; run 05_region_direction.py first")

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).eval()

    model_name = a.name or (
        (Path(a.adapter).parent.name if Path(a.adapter).name == "final" else Path(a.adapter).name)
        if a.adapter else "untuned"
    )
    rows = []
    for alpha in a.alphas:
        handle = None
        if alpha != 0:
            vec = (alpha * saved["directions"][a.layer + 1]).to(a.device, torch.bfloat16)
            handle = decoder_layers(model)[a.layer].register_forward_hook(steering_hook(vec))
        print(f"[{model_name}] alpha={alpha} layer={a.layer}: {len(prompts)} prompts", flush=True)
        try:
            texts = generate(model, tok, prompts, a)
        finally:
            if handle:
                handle.remove()
        for pid, (prompt, text) in enumerate(zip(prompts, texts)):
            rows.append({"prompt_id": pid, "prompt": prompt, "model": model_name,
                         "alpha": alpha, "layer": a.layer if alpha else None,
                         "text": text, "n_chars": len(text), **count_markers(text),
                         **style_features(text)})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_L{a.layer}" if steer else ""
    df.to_json(OUT / f"{model_name}{suffix}.jsonl", orient="records", lines=True, force_ascii=False)

    summary = df.groupby("alpha").agg(
        n=("text", "size"), chars=("n_chars", "mean"),
        any_US=("US", lambda s: (s > 0).mean()), any_UK=("UK", lambda s: (s > 0).mean()),
        US_per_1k_chars=("US", "sum"), UK_per_1k_chars=("UK", "sum"), total_chars=("n_chars", "sum"),
    )
    for col in ("US_per_1k_chars", "UK_per_1k_chars"):
        summary[col] = 1000 * summary[col] / summary["total_chars"]
    print(summary.drop(columns="total_chars").round(3).to_string())


if __name__ == "__main__":
    main()
