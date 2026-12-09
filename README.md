# Chinese Character Recognition Studio

Учебный проект по распознаванию рукописных китайских иероглифов. В проекте реализованы чтение CASIA GNT, preprocessing изображений, обучение CNN и ResNet18, оценка результатов и локальный Gradio-интерфейс для распознавания одного или нескольких символов.

Проект подготовлен как материал курсовой работы. Качество моделей и численные результаты следует рассматривать как результаты текущего экспериментального запуска, а не как промышленную OCR-систему.

## Возможности

- обучение CNN и ResNet18 на 64×64 изображениях;
- чтение и индексация CASIA GNT с декодированием меток GBK;
- preprocessing, classification report и визуализация ошибок;
- распознавание одного символа и последовательности символов через Gradio;
- сравнение preprocessing и результатов моделей;
- автоматические тесты сегментации и архитектур моделей.

## Структура проекта

```text
app.py                 # Gradio-приложение
src/data/              # GNT, датасеты и preprocessing
src/models/            # CNN и ResNet18
src/training/          # конфигурация и обучение
src/evaluation/        # оценка и метрики
studio/                # inference и сегментация для GUI
demo/                  # CLI-демо и примеры изображений
datasets/processed/    # индексы и таблицы метаданных
results/               # сохранённые графики, метрики и predictions
logs/                  # истории обучения
tests/                 # тесты сегментации
```

## Требования

- Python 3.11 или новее;
- PyTorch и torchvision;
- для CUDA установите сборку PyTorch, подходящую для вашей версии CUDA;
- для CPU можно использовать CPU-сборку PyTorch.

Создание окружения и установка зависимостей:

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
```

Для тестов:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Внешние данные и модели

Большой исходный CASIA GNT-датасет и checkpoint-файлы не хранятся в Git. Это позволяет не раздувать учебный репозиторий бинарными файлами и не нарушать условия распространения датасета.

Для обучения и полного запуска нужны:

```text
datasets/raw/                       # исходные .gnt-файлы CASIA
datasets/processed/train_index.npz
datasets/processed/test_index.npz
checkpoints/cnn_best.pth            # для CNN
checkpoints/resnet_best.pth         # для ResNet18
```

Индексы в `datasets/processed` и результаты экспериментов уже включены в репозиторий. Если checkpoint отсутствует, соответствующая модель не показывается в интерфейсе.

## Обучение и оценка

После подготовки GNT-данных и индексов запуск обучения выполняется скриптами:

```bash
python src/training/train.py
python src/evaluation/evaluate.py --help
```

Готовые метрики, графики, predictions и сравнение preprocessing находятся в `results/` и `comparison.txt`. Конкретные значения относятся к сохранённым экспериментальным запускам и могут измениться при повторном обучении.

## Запуск интерфейса

При наличии хотя бы одного checkpoint:

```bash
python app.py
```

Откройте `http://127.0.0.1:7860`. Интерфейс поддерживает загрузку PNG/JPG, вставку изображения из буфера, распознавание одного символа, сегментацию текста, Top-5 вероятностей и сравнение CNN/ResNet при наличии обеих моделей.

## Проверка

Основной быстрый набор тестов запускается без исходного GNT-датасета и checkpoint-файлов:

```bash
python -m pytest
```

Проверка запускается автоматически в GitHub Actions для push в `main` и pull request. Скрипты с именами `src/**/test_*.py`, которым нужны реальные GNT-файлы или выполняется smoke-training, являются дополнительными ручными проверками и не запускаются в CI.

## Ограничения

- приложение работает локально и не является размещённым веб-сервисом;
- без внешних checkpoint-файлов GUI не выполняет inference;
- качество распознавания зависит от preprocessing, состава данных и конкретного checkpoint;
- исходный датасет и курсовый отчёт не являются частью публичного Git-репозитория.
