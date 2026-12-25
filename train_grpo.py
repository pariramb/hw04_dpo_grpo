"""Обучение LoRA через GRPOTrainer. Награда за точность плюс небольшая награда за формат."""
import argparse
import json
import random
import time
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

import common
from score import extract_answer, is_correct


def accuracy_reward(completions, answer, **kwargs):
    return [float(is_correct(c, x)) for c, x in zip(completions, answer)]


def format_reward(completions, **kwargs):
    return [float(extract_answer(c) is not None) for c in completions]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=200)
    ap.add_argument("--k", type=int, default=4, help="решений на задачу")
    ap.add_argument("--tasks-per-step", type=int, default=8)
    ap.add_argument("--accumulation", type=int, default=1, help="на T4: --tasks-per-step 2 --accumulation 4")
    ap.add_argument("--format-weight", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.0, help="вес KL-штрафа")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="adapters/grpo")
    ap.add_argument("--no-checkpointing", action="store_true", help="быстрее, но нужно больше памяти")
    a = ap.parse_args()

    tok, model = common.load_tokenizer(), common.load_model()
    rows = common.read_jsonl("data/train.jsonl")
    random.Random(a.seed).shuffle(rows)      # те же задачи, что в collect_pairs.py
    data = Dataset.from_list([{"prompt": common.make_prompt(tok, r["question"]), "answer": r["answer"]}
                              for r in rows[:a.tasks]])
    args = GRPOConfig(
        output_dir=f"work/{Path(a.output).name}", num_generations=a.k,
        per_device_train_batch_size=a.tasks_per_step * a.k, gradient_accumulation_steps=a.accumulation,
        num_train_epochs=1, max_completion_length=common.MAX_NEW_TOKENS, temperature=a.temperature,
        reward_weights=[1.0, a.format_weight], beta=a.beta, learning_rate=a.lr, lr_scheduler_type="linear",
        warmup_steps=3, fp16=common.get_device() == "cuda", bf16=False, gradient_checkpointing=not a.no_checkpointing,
        logging_steps=1, save_strategy="no", report_to="none", seed=a.seed)
    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy_reward, format_reward], args=args, train_dataset=data,
                          processing_class=tok, peft_config=common.lora_config())
    start = time.time()
    trainer.train()
    trainer.save_model(a.output)
    stats = {"train_minutes": round((time.time() - start) / 60, 1), "steps": trainer.state.global_step,
             "generations": a.tasks * a.k, "args": vars(a), "log": trainer.state.log_history}
    Path(a.output, "train_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
