# ZO-Riemannian Fine-Tuning

Проект реализует forward-only дообучение моделей с фиксированным малым рангом обновлений.

Метод основан на статье [Zeroth-Order Riemannian Optimization on Fixed-Rank Manifolds for LLM Fine-Tuning](https://arxiv.org/abs/2611.10792). Веса модели замораживаются, а дообучение выполняется в касательном пространстве fixed-rank матричного многообразия. Gradient не вычисляется обратным проходом: направление определяется по разности двух forward-pass.

Реализованы алгоритмы ZO-RGD и ZO-RGD-S.

## Принцип работы

Для выбранных матричных параметров дополнение задаётся как матрица фиксированного ранга.

На каждом шаге:

1. Выбирается случайное направление в евклидовом пространстве.
2. Направление проектируется в касательное пространство fixed-rank многообразия.
3. Выполняются два forward-pass: с положительным и отрицательным возмущением.
4. По разности losses строится скалярная оценка нулевого порядка.
5. Выполняется шаг ZO-RGD или ZO-RGD-S.
6. Результат возвращается на многообразие через усечённое SVD.

## Структура проекта

- `src/riemannian_finetuning/manifolds` — fixed-rank manifold и retraction;
- `src/riemannian_finetuning/estimators` — оценка нулевого порядка;
- `src/riemannian_finetuning/optimizers` — ZO-RGD и ZO-RGD-S;
- `src/riemannian_finetuning/models` — адаптер параметров модели;
- `src/riemannian_finetuning/data` — загрузка и подготовка данных;
- `scripts/train.py` — обучение;
- `scripts/evaluate.py` — оценка;
- `tests` — тесты геометрии и rank-инвариантов;
- `configs/base.yaml` — базовые параметры;
- `references/paper_notes.md` — краткие заметки по статье.

## Установка

Python-зависимости описаны в `pyproject.toml`.

```bash
python -m pip install -e .
python -m pip install torch transformers datasets accelerate pyyaml pytest
```

## Быстрый запуск

Для проверки используется `google/bert_uncased_L-2_H-128_A-2` и задача SST-2.

```bash
python scripts/train.py \
  --method zo-rgd-s \
  --rank 2 \
  --steps 100 \
  --batch-size 8 \
  --output experiments/run

python scripts/evaluate.py --checkpoint experiments/run
```

ZO-RGD можно запустить так:

```bash
python scripts/train.py \
  --method zo-rgd \
  --rank 4 \
  --steps 100 \
  --batch-size 8 \
  --output experiments/zo-rgd
```

Основные параметры:

- `--rank` — ранг обновления;
- `--learning-rate` — learning rate;
- `--epsilon` — радиус finite-difference возмущения;
- `--beta` — коэффициент сглаживания для ZO-RGD-S;
- `--steps` — число шагов;
- `--batch-size` — размер batch;
- `--seed` — random seed;
- `--model` — Hugging Face model ID;
- `--task` — название задачи датасета GLUE.

## Тесты

```bash
python -m pytest -q
```

Тесты проверяют касательное проектирование, сохранение ранга после retraction и норму tangent-направления.

## Подходящие задачи

Метод удобен для задач с замороженным pretrained backbone и ограниченным объёмом GPU-памяти:

- SST-2 и другие задачи классификации;
- RTE и BoolQ;
- extractive QA, например SQuAD;
- текстовые задачи encoder-моделей;
- генеративные задачи decoder-моделей.

Для первого запуска достаточно SST-2 или RTE. Для проверки качества и стабильности можно затем перейти к SQuAD или другой QA-задаче.

Предлагаемый порядок тестирования:

1. `google/bert_uncased_L-2_H-128_A-2` + SST-2;
2. `distilbert-base-uncased` + RTE или SST-2;
3. `Qwen2.5-0.5B` + BoolQ/SQuAD;
4. Более крупные модели только после проверки первых конфигураций.
