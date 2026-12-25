# ДЗ 4. DPO и GRPO для Qwen3.5-0.8B

**Пигунова Яна Витальевна, группа М05-602Б**

- Отчёт: [report.md](report.md)
- Прогоны: [experiments.csv](experiments.csv), абляция: [ablation_length.csv](ablation_length.csv), кривая награды: [reward_curve.png](reward_curve.png)
- Адаптер DPO: [adapters/dpo](adapters/dpo)
- Адаптер GRPO: [adapters/grpo](adapters/grpo)

## Установка

Python 3.11 или новее. Файлы `train.jsonl`, `dev.jsonl` и `test_inputs.jsonl` из материалов задания положите в папку `data/`.

```bash
pip install -r requirements.txt
```

## Ответы трёх моделей на тест

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Промпт и параметры генерации у всех трёх моделей общие, они заданы в `common.py`. По умолчанию пачка 16 задач. Файлы в репозитории получены с `--batch-size 128`.

## Все шаги с начала

```bash
# 1. базовая модель на dev
python predict.py --adapter none --input data/dev.jsonl --output dev_answers_base.jsonl

# 2. DPO: 200 задач по 4 решения, пары, обучение
python collect_pairs.py --batch-size 32
python train_dpo.py
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output dev_answers_dpo.jsonl

# прогон с переобучением из отчёта
python train_dpo.py --lr 1e-4 --epochs 2 --output runs/dpo_2ep
python predict.py --adapter runs/dpo_2ep --input data/dev.jsonl --output dev_answers_dpo_2ep.jsonl

# 3. GRPO: те же 200 задач по 4 решения. На T4 шаг делится на 4 части, чтобы хватило памяти
python train_grpo.py --tasks-per-step 2 --accumulation 4
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output dev_answers_grpo.jsonl

# 4. таблица прогонов, тест Макнемара, кривая награды, абляция лимита длины
python summarize.py
python ablation_length.py
python check_arithmetic.py
```

Наш GRPO обучен на Mac командой `python train_grpo.py`, то есть одной пачкой из 8 задач на шаг.

## Файлы

| Файл | Что делает |
| --- | --- |
| `common.py` | промпт, загрузка модели, генерация, настройки LoRA |
| `collect_pairs.py` | решения базовой модели и пары для DPO (`dpo_pairs.jsonl`) |
| `train_dpo.py`, `train_grpo.py` | обучение адаптеров |
| `predict.py` | ответы модели на файл с задачами |
| `summarize.py`, `ablation_length.py`, `check_arithmetic.py` | таблицы, график и поиск ошибок счёта для отчёта |
| `score.py` | метрика из материалов задания |
