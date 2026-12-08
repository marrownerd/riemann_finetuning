# ZO-Riemannian Fine-Tuning

Исследовательский проект для самостоятельной реализации forward-only дообучения больших языковых моделей на фиксированных матричных многообразиях малого ранга.

Основа метода: статья **“Zeroth-Order Riemannian Optimization on Fixed-Rank Manifolds for LLM Fine-Tuning”** — https://arxiv.org/abs/2611.10792

## Ключевые идеи статьи

- веса предобученной модели заморожены;
- обновления представляются как матрицы фиксированного ранга;
- градиент оценивается методами нулевого порядка по двум forward-pass на шаг;
- касательная дельта нормируется в римановой геометрии;
- новая точка возвращается на многообразие через усечённое SVD-retraction;
- реализуются ZO-RGD и упрощённый ZO-RGD-S.

## Структура

- `src/riemannian_finetuning/manifolds/` — многообразия и retraction;
- `src/riemannian_finetuning/estimators/` — касательные оценки нулевого порядка;
- `src/riemannian_finetuning/optimizers/` — ZO-RGD и ZO-RGD-S;
- `src/riemannian_finetuning/models/` — адаптация и загрузка моделей;
- `src/riemannian_finetuning/data/` — датасеты и collators;
- `src/riemannian_finetuning/utils/` — seed, logging и общая рутинa;
- `configs/` — экспериментальные конфигурации;
- `scripts/` — точки входа для обучения и оценки;
- `tests/` — тесты геометрии и численной корректности;
- `notebooks/` — прототипирование;
- `experiments/` — артефакты запусков;
- `references/` — статьи и заметки.

## План реализации

1. Зафиксировать параметризацию фиксированного ранга.
2. Реализовать касательное пространство и евклидову метрику на множестве матриц фиксированного ранга.
3. Реализовать усечённое SVD как retraction.
4. Добавить Riemannian ZO-направление для двух forward-pass.
5. Реализовать ZO-RGD и ZO-RGD-S.
6. Подключить тестовые модели и датасеты.
7. Сравнить память и качество с baseline LoRA/MeZO-подходами.

Проект пока содержит каркас и намеренно не содержит готовой реализации.

## Быстрый запуск

Тестовая модель: `google/bert_uncased_L-2_H-128_A-2` на SST-2. Это маленькая Encoder-модель, удобная для CPU smoke-test и проверки forward-only loop.

```bash
.conda/bin/python scripts/train.py --method zo-rgd-s --rank 2 --steps 100 --batch-size 8
.conda/bin/python scripts/evaluate.py --checkpoint experiments/run
```

Сравнение с ZO-RGD:

```bash
.conda/bin/python scripts/train.py --method zo-rgd --rank 4 --steps 100 --batch-size 8 --output experiments/zo-rgd
```

## Проверка реализации

```bash
.conda/bin/python -m pytest -q
```

Реализация содержит:

- касательное проектирование fixed-rank матрицы;
- нормированную tangent ZO-направляющую;
- rank-r truncated-SVD retraction;
- ZO-RGD и ZO-RGD-S;
- forward-only адаптер для 2D Linear/Embedding параметров и 1D biases/norm parameters;
- SST-2 train/evaluate скрипты.
