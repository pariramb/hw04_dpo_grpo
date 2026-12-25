"""Абляция лимита длины: точность на dev, если остановить генерацию раньше 256 токенов.

Генерация жадная, поэтому ответ с лимитом N совпадает с первыми N токенами полного ответа.
"""
import csv

import common
from score import extract_answer, is_correct

LIMITS = [64, 96, 128, 160, 192, 256]


def main():
    tok = common.load_tokenizer()
    ref = {r["id"]: r["answer"] for r in common.read_jsonl("data/dev.jsonl")}
    with open("ablation_length.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["model", "max_new_tokens", "dev_accuracy", "answer_share"])
        for name in ["base", "dpo", "grpo"]:
            rows = common.read_jsonl(f"dev_answers_{name}.jsonl")
            ids = [tok(r["text"])["input_ids"] for r in rows]
            for n in LIMITS:
                texts = [tok.decode(x[:n]) for x in ids]
                acc = sum(is_correct(t, ref[r["id"]]) for t, r in zip(texts, rows)) / len(rows)
                share = sum(extract_answer(t) is not None for t in texts) / len(rows)
                out.writerow([name, n, round(acc, 4), round(share, 4)])
                print(name, n, round(acc, 4), round(share, 4))


if __name__ == "__main__":
    main()
