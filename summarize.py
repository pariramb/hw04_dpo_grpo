"""Сводка по прогонам: experiments.csv, reward_curve.png, тест Макнемара и проверка на взлом награды."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common
from score import compare, extract_answer, score

RUNS = [("base", "base", None, "dev_answers_base.jsonl"),
        ("dpo", "dpo", "adapters/dpo", "dev_answers_dpo.jsonl"),
        ("dpo_2ep_lr1e-4", "dpo", "runs/dpo_2ep", "dev_answers_dpo_2ep.jsonl"),
        ("grpo", "grpo", "adapters/grpo", "dev_answers_grpo.jsonl")]


def main():
    tok = common.load_tokenizer()
    ref = common.read_jsonl("data/dev.jsonl")
    base = score(common.read_jsonl(RUNS[0][3]), ref)
    pair_gens = json.loads(Path("dpo_pairs_stats.json").read_text())["generations"]
    with open("experiments.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens"])
        for name, method, adapter, path in RUNS:
            rows = common.read_jsonl(path)
            res = score(rows, ref)
            stats = json.loads(Path(adapter, "train_stats.json").read_text()) if adapter else {}
            gens = stats.get("generations", pair_gens) if adapter else 0
            tokens = sum(len(tok(r["text"])["input_ids"]) for r in rows) / len(rows)
            out.writerow([name, method, gens, stats.get("train_minutes", 0), round(res["accuracy"], 4), round(tokens, 1)])
            c = compare(res, base)
            # взлом награды: число после «####» есть, а вычислений перед ним нет
            bare = sum(extract_answer(r["text"]) is not None and not re.search(r"\d.*[-+*/×÷=].*\d", r["text"].split("####")[0])
                       for r in rows)
            print(f"{name:12} acc {res['accuracy']:.4f} формат {res['answer_share']:.4f} токенов {tokens:.1f} "
                  f"+{c['only_new']}/-{c['only_base']} p={c['p_value']:.4f} ответов без вычислений {bare}")

    log = [x for x in json.loads(Path("adapters/grpo/train_stats.json").read_text())["log"]
           if "rewards/accuracy_reward/mean" in x]
    steps = [x["step"] for x in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, label, color in [("rewards/accuracy_reward/mean", "верный ответ", "#2a6fbb"),
                              ("rewards/format_reward/mean", "есть «####» и число", "#d9822b")]:
        y = [float(x[key]) for x in log]
        smooth = [sum(y[max(0, i - 4):i + 1]) / len(y[max(0, i - 4):i + 1]) for i in range(len(y))]
        ax.plot(steps, y, color=color, alpha=0.3)
        ax.plot(steps, smooth, color=color, label=f"{label}, среднее за 5 шагов")
    ax.set(xlabel="шаг обучения GRPO", ylabel="средняя награда", ylim=(0, 1.03))
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.7), fontsize=8)
    fig.tight_layout()
    fig.savefig("reward_curve.png", dpi=150)


if __name__ == "__main__":
    main()
