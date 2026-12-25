"""Ищет в неверных ответах равенства вида «a op b = c», которые посчитаны неправильно.

Поиск регулярным выражением находит не всё, поэтому числа приблизительные.
"""
import re

from score import is_correct, read_jsonl

NUM = r"\d[\d,]*(?:\.\d+)?"
EQUATION = re.compile(rf"(?<![\d.+\-*/] )(?<![\d.,+\-*/(])({NUM}(?: ?[-+*/] ?{NUM})+) ?= ?(-?{NUM})(?![\d%]| ?[-+*/])")


def wrong_equations(text):
    for old, new in [("\\times", "*"), ("×", "*"), ("\\div", "/"), ("÷", "/"), ("\\", ""), ("$", "")]:
        text = text.replace(old, new)
    out = []
    for m in EQUATION.finditer(text):
        try:
            value = eval(m[1].replace(",", ""))      # в строке только числа и знаки + - * /
            claimed = float(m[2].replace(",", ""))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        if abs(value - claimed) > 0.011 * max(1, abs(value)):
            out.append(m[0])
    return out


if __name__ == "__main__":
    ref = {r["id"]: r["answer"] for r in read_jsonl("data/dev.jsonl")[0]}
    for name in ["base", "dpo", "grpo"]:
        bad = [r for r in read_jsonl(f"dev_answers_{name}.jsonl")[0] if not is_correct(r["text"], ref[r["id"]])]
        found = {r["id"]: w for r in bad if (w := wrong_equations(r["text"]))}
        print(f"{name}: неверных {len(bad)}, без ответа {sum(r['answer'] is None for r in bad)}, "
              f"с ошибкой счёта {len(found)}: {found}")
