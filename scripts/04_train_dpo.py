"""Train one LoRA-DPO adapter per rater split, in sequence.

Skips splits whose final adapter already exists, so an interrupted run can be
relaunched with the same command. A failure on one split is logged and the
next split still runs.

Run: uv run python scripts/04_train_dpo.py
     uv run python scripts/04_train_dpo.py --splits US-1 UK-1 --epochs 1
Writes: checkpoints/dpo/<split>/final/   (LoRA adapter + tokenizer)
        checkpoints/dpo/<split>/checkpoint-*/  (end of each epoch)
        results/dpo_train/<split>.json   (config + log history)
"""

import argparse
import gc
import json
import os
import time
import traceback
from pathlib import Path

# Cap MPS memory so an overrun raises instead of swapping the machine to a halt.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

MODEL = "google/gemma-2-2b-it"
SPLITS = ["US-1", "UK-1", "US-2", "UK-2"]  # interleaved so a partial run has both countries
CKPT = Path("checkpoints/dpo")
RESULTS = Path("results/dpo_train")


def train_split(split: str, a: argparse.Namespace) -> None:
    out = CKPT / split
    data = load_dataset("json", data_files=f"data/processed/dpo/{split}.jsonl", split="train")
    data = data.select_columns(["prompt", "chosen", "rejected"])

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("mps")

    cfg = DPOConfig(
        output_dir=str(out),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # fraction of total steps
        beta=a.beta,
        max_length=a.max_length,  # data is pre-fit to 512 by 02; this should never truncate
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        seed=a.seed,
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    trainer = DPOTrainer(
        model=model, args=cfg, train_dataset=data, processing_class=tok, peft_config=lora
    )

    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out / "final"))
    tok.save_pretrained(str(out / "final"))

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{split}.json").write_text(json.dumps({
        "split": split, "n_pairs": len(data), "hours": (time.time() - t0) / 3600,
        "args": vars(a), "log_history": trainer.state.log_history,
    }, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    for split in a.splits:
        if (CKPT / split / "final" / "adapter_config.json").exists():
            print(f"[{split}] final adapter exists, skipping", flush=True)
            continue
        print(f"[{split}] training", flush=True)
        try:
            train_split(split, a)
            print(f"[{split}] done", flush=True)
        except Exception:
            print(f"[{split}] FAILED\n{traceback.format_exc()}", flush=True)
        gc.collect()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
