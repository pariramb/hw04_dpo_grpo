"""Ответы модели на файл с задачами, жадная генерация.

    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
    python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
"""
import argparse
import time

from peft import PeftModel

import common
from score import extract_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="путь к адаптеру, его id на Hugging Face или none")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="взять только первые N задач")
    a = ap.parse_args()

    tok = common.load_tokenizer()
    model = common.load_model()
    if a.adapter != "none":
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()

    rows = common.read_jsonl(a.input)[:a.limit]
    start = time.time()
    texts, lengths = common.generate(model, tok, [common.make_prompt(tok, r["question"]) for r in rows], a.batch_size)
    answers = [extract_answer(t) for t in texts]
    common.write_jsonl(a.output, [{"id": r["id"], "text": t, "answer": x} for r, t, x in zip(rows, texts, answers)])
    print(f"{a.output}: {len(rows)} задач за {time.time() - start:.0f} с, "
          f"с «####» {sum(x is not None for x in answers) / len(rows):.1%}, "
          f"средняя длина {sum(lengths) / len(rows):.1f} токенов")


if __name__ == "__main__":
    main()
