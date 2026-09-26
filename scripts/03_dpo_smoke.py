"""Short LoRA-DPO run on one training split to measure speed and memory on MPS.

Extrapolates the time for one epoch so we can budget the four real runs.

Run: uv run python scripts/03_dpo_smoke.py --split US-1 --max-steps 50
Requires: `hf auth login` and accepting the Gemma license on Hugging Face.
"""

import argparse
import os
import time

# Cap MPS memory so an overrun raises instead of swapping the machine to a halt.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.35")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

MODEL = "google/gemma-2-2b-it"


class Timer(TrainerCallback):
    def __init__(self, warmup: int = 5):
        self.warmup, self.times, self.t0 = warmup, [], None

    def on_step_begin(self, args, state, control, **kw):
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        if state.global_step > self.warmup:
            self.times.append(time.perf_counter() - self.t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="US-1")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    a = ap.parse_args()

    data = load_dataset("json", data_files=f"data/processed/dpo/{a.split}.jsonl", split="train")
    data = data.select_columns(["prompt", "chosen", "rejected"])

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("mps")

    cfg = DPOConfig(
        output_dir="checkpoints/smoke",
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=5e-6,
        beta=0.1,
        max_length=a.max_length,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    timer = Timer()
    trainer = DPOTrainer(
        model=model, args=cfg, train_dataset=data, processing_class=tok,
        peft_config=lora, callbacks=[timer],
    )
    dtypes = {}
    for p in trainer.model.parameters():
        dtypes[p.dtype] = dtypes.get(p.dtype, 0) + p.numel()
    print(f"param dtypes: { {str(k): f'{v / 1e9:.2f}B' for k, v in dtypes.items()} }")
    print(f"MPS allocated before training: {torch.mps.current_allocated_memory() / 2**30:.1f} GiB")
    trainer.train()

    s_per_step = sum(timer.times) / len(timer.times)
    steps_per_epoch = len(data) / (a.batch_size * a.grad_accum)
    print(f"\n{s_per_step:.1f} s/optimizer step "
          f"(batch {a.batch_size} x accum {a.grad_accum}, max_length {a.max_length})")
    print(f"peak MPS memory: {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB")
    print(f"one epoch on {a.split} ({len(data)} pairs, {steps_per_epoch:.0f} steps): "
          f"~{s_per_step * steps_per_epoch / 3600:.1f} h")


if __name__ == "__main__":
    main()
