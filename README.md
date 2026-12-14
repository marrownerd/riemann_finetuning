# ZO-Riemannian Fine-Tuning

forward-only дообучение моделей с фиксированным малым рангом изменений весов.

ссылка на статью: [Zeroth-Order Riemannian Optimization on Fixed-Rank Manifolds for LLM Fine-Tuning](https://arxiv.org/abs/2611.10792).

## принцип работы

для выбранных матричных параметров дополнение задаётся как матрица фиксированного ранга.

на каждой итерации:
- выбирается случайное направление в евклидовом пространстве
- направление проектируется в касательное пространство fixed-rank многообразия
- выполняются два forward-pass: с положительным и отрицательным возмущениями
- по разности losses строится скалярная оценка нулевого порядка
- выполняется шаг ZO-RGD или ZO-RGD-S
- результат возвращается на многообразие через SVD

## навигация

- `src/riemannian_finetuning/manifolds` - fixed-rank manifold и retraction;
- `src/riemannian_finetuning/estimators` - оценка нулевого порядка;
- `src/riemannian_finetuning/optimizers` - ZO-RGD и ZO-RGD-S;
- `src/riemannian_finetuning/models` - адаптер параметров модели;
- `src/riemannian_finetuning/data` - загрузка и подготовка данных;
- `scripts/train.py` - обучение;
- `scripts/evaluate.py` - оценка;
- `tests` - тесты геометрии и rank-инвариантов;
- `configs/base.yaml` - базовые параметры;
- `references/paper_notes.md` - краткие заметки по статье.

## Установка

python-зависимости описаны в `pyproject.toml`.

```bash
python -m pip install -e .
python -m pip install torch transformers datasets accelerate pyyaml pytest
```

## быстрый запуск

для проверки используется `google/bert_uncased_L-2_H-128_A-2` и задача SST-2.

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

основные параметры:

- `--rank` - ранг обновления;
- `--learning-rate` - learning rate;
- `--epsilon` - радиус finite-difference возмущения;
- `--beta` - коэффициент сглаживания для ZO-RGD-S;
- `--steps` - число шагов;
- `--batch-size` - размер batch;
- `--seed` - random seed;
- `--model` - Hugging Face model ID;
- `--task` - название задачи датасета GLUE.

## тесты

```bash
python -m pytest -q
```

тесты проверяют касательное проектирование, сохранение ранга после retraction и норму tangent-направления.

## подходящие задачи

метод удобен для задач с замороженными весами и ограниченным gpu:

- SST-2 и другие задачи классификации;
- RTE и BoolQ;
- extractive QA, например SQuAD;
- текстовые задачи encoder-моделей;
- генеративные задачи decoder-моделей.


предлагаемый порядок тестирования:

1. `google/bert_uncased_L-2_H-128_A-2` + SST-2;
2. `distilbert-base-uncased` + RTE или SST-2;
3. `Qwen2.5-0.5B` + BoolQ/SQuAD;
4. более крупные модели только после проверки первых конфигураций.
