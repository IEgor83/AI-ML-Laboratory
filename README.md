# AI-ML-Laboratory

## Описание проекта

Учебный проект по изучению возможностей готовых библиотек машинного обучения (ML), глубокого обучения (DL) и искусственного интеллекта (AI).

В проекте реализованы четыре прикладные задачи обработки различных типов данных с использованием предварительно обученных моделей, а также выполнено локальное развертывание большой языковой модели (LLM).

Обучение моделей с нуля и дополнительное дообучение (fine-tuning) не выполнялись.

## Реализованные задачи

| Направление | Задача | Модель | Библиотека / технология |
|---|---|---|---|
| Text Processing | Анализ тональности текста | DistilBERT | Hugging Face Transformers, PyTorch |
| Audio Processing | Распознавание речи | Whisper Tiny | Hugging Face Transformers, PyTorch |
| Image Processing | Классификация изображений | MobileNetV2 | TensorFlow, Keras |
| Video Processing | Обнаружение объектов в видео | YOLO11n | Ultralytics, PyTorch |
| LLM | Локальная генерация текста | Qwen 2.5 3B | Ollama |

## API

Для модели DistilBERT разработан REST API на FastAPI.

Основные endpoints:

- `GET /` — информация о сервисе.
- `GET /health` — проверка состояния сервиса.
- `POST /predict` — анализ тональности переданного текста.

После запуска API документация Swagger UI доступна по адресу:

`http://127.0.0.1:8000/docs`

## Используемые технологии

- Python 3.12
- PyTorch
- TensorFlow
- Keras
- Hugging Face Transformers
- Ultralytics YOLO
- FastAPI
- Ollama
- OpenCV
- librosa
- SoundFile
- scikit-learn

## Структура проекта

```text
AI-ML-Laboratory/
├── api/                    # REST API для анализа тональности
├── audio_processing/       # Обработка аудио
│   ├── samples/            # Тестовые аудиоданные
│   └── output/             # Результаты распознавания
├── docs/                   # Документация по всем задачам
├── image_processing/       # Классификация изображений
│   ├── samples/            # Тестовые изображения
│   └── output/             # Результаты классификации
├── text_processing/        # Анализ тональности текста
├── video_processing/       # Обнаружение объектов в видео
│   ├── samples/            # Исходное видео
│   └── output/             # Обработанное видео
├── .gitignore
├── README.md
└── requirements.txt
```

## Установка

Рекомендуется использовать Python 3.12.

Создание виртуального окружения:

```powershell
python -m venv .venv
```

Активация в Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Установка зависимостей:

```powershell
pip install -r requirements.txt
```

## Запуск компонентов

### Анализ тональности текста

```powershell
python -m text_processing.sentiment_analysis
```

### Распознавание речи

```powershell
python -m audio_processing.speech_to_text
```

### Классификация изображений

```powershell
python -m image_processing.image_classification
```

### Обнаружение объектов в видео

```powershell
python -m video_processing.object_detection
```

### API

```powershell
uvicorn api.main:app --reload
```

### Локальная LLM

Для локального запуска необходимо установить Ollama, затем загрузить модель:

```powershell
ollama pull qwen2.5:3b
```

Запуск:

```powershell
ollama run qwen2.5:3b
```

## Документация

Подробное описание каждой задачи, используемых моделей, принципов работы и результатов тестирования находится в каталоге `docs/`:

- [Анализ тональности текста](docs/text_processing.md)
- [Распознавание речи](docs/audio_processing.md)
- [Классификация изображений](docs/image_processing.md)
- [Обнаружение объектов в видео](docs/video_processing.md)
- [Локальная языковая модель](docs/llm.md)

## Особенности проекта

- Используются готовые предварительно обученные модели.
- Применяются два основных DL framework: PyTorch и TensorFlow/Keras.
- Основные ML-задачи выполняются локально на CPU.
- Для одной из моделей разработан REST API.
- LLM развернута локально и не использует сторонний облачный AI-сервис для генерации.

## Назначение

Проект разработан в образовательных целях для изучения практического применения современных библиотек машинного обучения и готовых моделей AI.