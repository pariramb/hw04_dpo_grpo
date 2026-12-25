"""Обучение LoRA через DPOTrainer на парах из collect_pairs.py."""
import argparse
import json
import time
from pathlib import Path

from datasets import Dataset
from trl import DPOConfig, DPOTrainer

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="dpo_pairs.jsonl")
    ap.add_argument("--output", default="adapters/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-checkpointing", action="store_true", help="быстрее, но нужно больше памяти")
    a = ap.parse_args()

    tok, model = common.load_tokenizer(), common.load_model()
    pairs = [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in common.read_jsonl(a.pairs)]
    args = DPOConfig(
        output_dir=f"work/{Path(a.output).name}", beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size, lr_scheduler_type="linear", warmup_steps=5, max_length=768,
        fp16=common.get_device() == "cuda", bf16=False, gradient_checkpointing=not a.no_checkpointing,
        logging_steps=5, save_strategy="no", report_to="none", seed=a.seed)
    trainer = DPOTrainer(model=model, args=args, train_dataset=Dataset.from_list(pairs), processing_class=tok,
                         peft_config=common.lora_config())
    start = time.time()
    trainer.train()
    trainer.save_model(a.output)
    stats = {"train_minutes": round((time.time() - start) / 60, 1), "steps": trainer.state.global_step,
             "pairs": len(pairs), "args": vars(a), "log": trainer.state.log_history}
    Path(a.output, "train_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
