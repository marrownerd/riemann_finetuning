# zo-riemannian fine-tuning

forward-only дообучение моделей с фиксированным малым рангом изменений весов.

в этом проекте используется метод zeroth-order riemannian optimization для дообучения компактной seq2seq-модели перевода с английского на немецкий. основная цель демонстрации состоит в том, чтобы показать работу fixed-rank обновлений весов и forward-only оптимизации на небольшой и понятной модели.

ссылка на статью: [zeroth-order riemannian optimization on fixed-rank manifolds for llm fine-tuning](https://arxiv.org/abs/2611.10792).

## выбранная модель

для демонстрации используется модель `Helsinki-NLP/opus-mt-en-de` из семейства marianmt. на которой в рамках курса можно продемонстрировать эффективность дообучения.

это модель-переводчик с архитектурой encoder-decoder. она предназначена для перевода с английского языка на немецкий и существенно меньше современных моделей типа llama или qwen. это удобно демонстрации с рамках курса, т.к.модель требует меньше памяти и вычислительных ресурсов.

модель загружается автоматически через библиотеки `transformers` и `datasets` при первом запуске. веса находятся в кеше hugging face и повторно скачиваются не будут!!!

## принцип работы

для выбранных матричных параметров дополнение задается как матрица фиксированного ранга.

на каждой итерации:
- выбирается случайное направление в евклидовом пространстве;
- направление проектируется в касательное пространство fixed-rank многообразия;
- выполняются два forward-pass с положительным и отрицательным возмущениями;
- по разности losses строится скалярная оценка нулевого порядка;
- выполняется шаг zo-rgd или zo-rgd-s;
- обновление возвращается на многообразие через svd.

градиенты основных весов модели не вычисляются. адаптер хранит и меняет только параметры, выбранные как fixed-rank дополнения, а обычные biases обновляются отдельно.

## демонстрационные данные

в `scripts/train.py` использован небольшой встроенный набор фраз с переводами с английского на немецкий. он позволяет запустить обучение без загрузки большого внешнего датасета.

на каждой итерации из этого набора случайным образом выбирается batch. это сделано специально для быстрой проверки на cpu или ограниченном gpu.

## навигация

- `src/riemannian_finetuning/manifolds` - fixed-rank manifold и retraction;
- `src/riemannian_finetuning/estimators` - оценка нулевого порядка;
- `src/riemannian_finetuning/optimizers` - zo-rgd и zo-rgd-s;
- `src/riemannian_finetuning/models` - адаптер параметров модели;
- `src/riemannian_finetuning/data` - вспомогательные функции обработки данных;
- `scripts/train.py` - обучение на примерах перевода;
- `scripts/evaluate.py` - генерация переводов после checkpoint;
- `tests` - тесты геометрии и rank-инвариантов;
- `configs/base.yaml` - базовые параметры;
- `references/paper_notes.md` - краткие заметки по статье.

## установка

для проекта требуется python 3.10 или новее.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install torch transformers accelerate pytest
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

пакеты `datasets` и `pyyaml` также перечислены в `pyproject.toml`, поэтому установка проекта через `python -m pip install -e .` установит основные зависимости.

проверить подготовку окружения можно командой:

```bash
python -m pytest -q
```

тесты проверяют tangent-проектирование, сохранение ранга после retraction и норму tangent-направления.

## запуск обучения

быстрый запуск с моделью перевода:

```bash
python scripts/train.py \
  --model Helsinki-NLP/opus-mt-en-de \
  --method zo-rgd-s \
  --rank 2 \
  --learning-rate 1e-6 \
  --epsilon 1e-3 \
  --beta 0.9 \
  --steps 100 \
  --batch-size 4 \
  --max-length 64 \
  --output experiments/run
```

для демонстрации достаточно 20 или 50 шагов:

```bash
python scripts/train.py \
  --method zo-rgd-s \
  --rank 2 \
  --steps 50 \
  --batch-size 4 \
  --output experiments/demo
```

zo-rgd без сглаживания запускается так:

```bash
python scripts/train.py \
  --method zo-rgd \
  --rank 2 \
  --steps 50 \
  --batch-size 4 \
  --output experiments/zo-rgd
```

во время обучения скрипт выводит номер шага и directional_scalar. каждые 10 шагов обновляется строка прогресса. по завершении в папке checkpoint сохраняются:

- `adapter.pt` с fixed-rank обновлениями;
- `model` с сохраненной моделью и tokenizer;

## запуск перевода

после обучения можно запустить встроенные примеры:

```bash
python scripts/evaluate.py --checkpoint experiments/run
```

для перевода своих фраз укажите параметр `--text`. параметр можно повторять несколько раз:

```bash
python scripts/evaluate.py \
  --checkpoint experiments/run \
  --text "Hello, how are you?" \
  --text "Thank you for your attention." \
  --text "This project demonstrates Riemannian optimization."
```

пример вывода формата:

```text
EN: Hello, how are you?
DE: Hallo, wie geht es dir?
```

## основные параметры

- `--model` - hugging face model id seq2seq-модели;
- `--rank` - ранг обновлений fixed-rank матриц;
- `--learning-rate` - learning rate шага;
- `--epsilon` - радиус finite-difference возмущения;
- `--beta` - коэффициент сглаживания для zo-rgd-s;
- `--steps` - число итераций обучения;
- `--batch-size` - размер batch;
- `--max-length` - максимальная длина токенов;
- `--seed` - random seed;
- `--output` - папка для сохранения checkpoint;
- `--checkpoint` - папка для загрузки сохраненного checkpoint;
- `--text` - английская фраза для перевода.

## полученные результаты

тесты геометрии fixed-rank manifold и rank-инварианты прошли успешно:

```text
python -m pytest -q
4 passed in 4.60s
```

тесты проверяют tangent-проектирование, сохранение ранга после retraction и норму tangent-направления.

кроме того, проект переведен из задачи классификации на задачу seq2seq-перевода:

- заменен classification head на `AutoModelForSeq2SeqLM`;
- заменен классификационный dataset на встроенные пары английских и немецких фраз;
- loss теперь вычисляется для модели перевода;
- оценка заменена на генерацию текста;
- конфигурация обновлена для модели `Helsinki-NLP/opus-mt-en-de`;
- добавлен режим вывода нескольких переводов по списку `--text`.

полный цикл обучения и оценку качества на нескольких фразах еще нужно выполнить локально, чтобы получить численные или качественные примеры после применения fixed-rank адаптера. без запуска обучение не изменяет исходные веса и не создает checkpoint.

## воспроизводимость

для воспроизводимого запуска используются fixed seed и одинаковые параметры метода. учебная подборка составлена из небольшого числа встроенных фраз, поэтому демонстрация не требует подготовки внешнего датасета.

устройство выбирается автоматически:

- если доступен cuda, используется gpu;
- если cuda недоступен, обучение выполняется на cpu.
