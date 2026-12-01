# Non's Studio — Python GPU Trainer

Отдельное Windows-приложение для BrainLabsAi Brain v1. Ветка `python` отделена от `main`; HTML-версия не изменяется.

## Файлы проекта

| Файл | Назначение |
|---|---|
| `main.py` | Единственная точка запуска |
| `interface.py` | Полный тёмный графический интерфейс PySide6, вкладки и график Loss |
| `trainers.py` | Цикл обучения PyTorch, импорт/экспорт Brain JSON и checkpoint |
| `gpu.py` | Обнаружение CUDA, выбор устройства и GPU self-test |
| `worker.py` | Обучение в фоновом Qt-потоке |
| `model.py` | Архитектура Brain v1 MLP |
| `dataset.py` | Потоковое чтение и подготовка датасетов |
| `engine.py` | Совместимость со старыми импортами |
| `check_gpu.py` | Проверка реального CUDA-вычисления |

## Возможности

- Нативный тёмный интерфейс PySide6: обучение, датасеты, импорт/экспорт модели, журнал.
- PyTorch CUDA; CUDA требуется по умолчанию, скрытого перехода на CPU нет.
- Импорт и экспорт `ScratchAiLearnAddition.Brain` v1 JSON.
- Потоковое чтение JSONL, NDJSON, CSV, TSV, TXT и gzip JSONL.
- Поддержка question/answer, user/assistant, prompt/response, русских алиасов, текстовых записей и messages.
- `relevance <= 0` пропускается.
- Checkpoint сохраняет веса, Adam, словарь и позицию обучения.
- Пауза, продолжение, остановка и автосохранение.

## VS Code и установка Windows / Python 3.14

1. Распакуй репозиторий и открой в VS Code папку `Trainer` через **File → Open Folder**.
2. Выбери **Terminal → New Terminal**.
3. Запусти установку:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Можно также дважды нажать `install.bat`. Установщик создаёт локальное `.venv`, устанавливает CUDA 12.8 wheel PyTorch и PySide6, затем выполняет CUDA-тест. Другие версии Python не удаляются. Если `py -3.14` недоступна, укажи полный путь к Python 3.14.

В VS Code выбери интерпретатор `Trainer/.venv/Scripts/python.exe`.

## Запуск

Из папки Trainer:

```powershell
.\.venv\Scripts\python.exe .\main.py
```

Либо дважды нажми `start.bat`. Запускается только `main.py`; остальные модули подключаются автоматически.

## Первый тест

1. Добавь небольшой JSONL на вкладке «Датасеты» и проверь формат.
2. Оставь CUDA обязательной, batch size 64–256, эпохи 1, лимит шагов 100.
3. Запусти и убедись, что backend показывает CUDA / NVIDIA.
4. Проверь `checkpoints/latest.pt` и `checkpoints/nons-brain-trained.json`.
5. Импортируй Brain JSON обратно в BrainLabsAi и проверь ответы.

Бесконечное обучение: эпохи = 0 и лимит шагов = 0. Остановка вручную сохраняет checkpoint и Brain JSON.

## Ограничения первой версии

- Приложение ещё нужно запустить на целевом ПК с RTX 5060; я не могу подтвердить локальный тест из GitHub.
- Нет отдельной validation-оценки качества диалогов; train Loss сам по себе не доказывает качество.
- Resume требует те же пути, размеры и время изменения файлов датасета.
- GUI показывает CUDA и VRAM, но не процент загрузки GPU.
- Mini-batch обновления не воспроизводят точную траекторию Smart-обучения в HTML.
