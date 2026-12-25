"""Сбор пар для DPO: по k решений базовой модели на задачу, проверка ответа, пары «верное, неверное»."""
import argparse
import json
import random
import time

import torch

import common
from score import extract_answer, is_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=200)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-pairs", type=int, default=2, help="не больше стольких пар на задачу")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="dpo_pairs.jsonl")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    tok, model = common.load_tokenizer(), common.load_model()
    rows = common.read_jsonl("data/train.jsonl")
    random.Random(a.seed).shuffle(rows)      # train_grpo.py берёт те же задачи тем же способом
    rows = rows[:a.tasks]
    prompts = [common.make_prompt(tok, r["question"]) for r in rows]
    start = time.time()
    texts, _ = common.generate(model, tok, [p for p in prompts for _ in range(a.k)], a.batch_size,
                               temperature=a.temperature, top_p=1.0, top_k=0)
    pairs, mixed, all_right, no_answer = [], 0, 0, 0
    for i, (r, p) in enumerate(zip(rows, prompts)):
        group = list(dict.fromkeys(texts[i * a.k:(i + 1) * a.k]))
        good = [t for t in group if is_correct(t, r["answer"])]
        bad = [t for t in group if not is_correct(t, r["answer"])]
        mixed += bool(good and bad)
        all_right += not bad
        for g, b in list(zip(good, bad))[:a.max_pairs]:
            no_answer += extract_answer(b) is None
            pairs.append({"id": r["id"], "prompt": p, "chosen": g, "rejected": b})
    common.write_jsonl(a.output, pairs)
    stats = {"tasks": len(rows), "generations": len(texts), "mixed_tasks": mixed, "all_correct_tasks": all_right,
             "all_wrong_tasks": len(rows) - mixed - all_right, "pairs": len(pairs),
             "rejected_without_answer": no_answer, "minutes": round((time.time() - start) / 60, 1)}
    with open("dpo_pairs_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(stats)


if __name__ == "__main__":
    main()
