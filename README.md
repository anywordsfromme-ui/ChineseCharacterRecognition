# Chinese Character Recognition Studio

Локальный Gradio-интерфейс для демонстрации распознавания рукописных китайских иероглифов моделями CNN и ResNet проекта. Используются обученные checkpoint-файлы из `checkpoints/`, порядок классов из `datasets/processed/train_index.npz` и исходная функция `_preprocess` датасета.

## Установка и запуск

Требуется Python 3.11 или новее. Установите PyTorch, подходящий вашей системе (CPU или CUDA), затем зависимости проекта:

```bash
pip install torch torchvision
pip install -r requirements.txt
python app.py
```

Локальный интерфейс откроется по адресу `http://127.0.0.1:7860`. Нужны `datasets/processed/train_index.npz` и соответствующие `checkpoints/cnn_best.pth` и/или `checkpoints/resnet_best.pth`. Недоступные модели не предлагаются для выбора; сравнение показывается только при наличии обеих.

## Возможности

- PNG/JPG загрузка и вставка изображения из буфера обмена; поддерживаются прозрачный фон и EXIF-ориентация.
- Реальные Top-5 вероятности, лучший символ, Unicode, индекс класса и время inference.
- Визуализация grayscale и фактического 64×64 входа модели после preprocessing.
- CNN/ResNet, кэширование загруженных моделей, CUDA при наличии и CPU в остальных случаях.
- Примеры из `demo/samples` и сравнение моделей на одном изображении.

## Модели

Архитектуры CNN и ResNet18 определены в `src/models`. Архитектурные определения и обучение не изменены. GUI загружает state dict из стандартных `*_best.pth` checkpoint-файлов.
