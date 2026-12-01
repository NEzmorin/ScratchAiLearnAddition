# Non's Studio — Python Edition

Это отдельная Python-ветка проекта ScratchAiLearnAddition. Ветка `main` предназначена для HTML-версии BrainLabsAi; здесь находится только Python-приложение и данные, которые оно использует.

## Что лежит в этой ветке

- `Trainer/` — приложение Non's Studio на Python/PySide6 и PyTorch.
- `DataBase/` — небольшие датасеты и примеры корпуса для обучения Python-тренера.
- `README.md` — эта инструкция.
- `LICENSE` — лицензия проекта.

HTML-файлы и JavaScript-расширения остаются в `main` и в Python-ветку не входят.

## Запуск через Visual Studio Code

1. Скачай ветку `python` ZIP и распакуй архив.
2. В VS Code выбери **File → Open Folder** и открой папку `Trainer`.
3. Выбери **Terminal → New Terminal**.
4. Запусти:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Установщик создаёт `.venv` на Python 3.14, устанавливает CUDA-сборку PyTorch и PySide6, затем проверяет реальное CUDA-вычисление. Если `py -3.14` недоступна, он попросит путь к `python.exe` версии 3.14.

После установки выбери в VS Code интерпретатор `.venv/Scripts/python.exe` и запускай:

```powershell
.\.venv\Scripts\python.exe .\main.py
```

Или используй `start.bat`.

## Ключевые модули Trainer

- `main.py` — точка входа.
- `interface.py` — графический интерфейс.
- `trainers.py` — цикл обучения, импорт/экспорт Brain JSON, checkpoint.
- `gpu.py` — CUDA и выбор GPU без незаметного CPU fallback.
- `worker.py` — фоновый Qt-поток.
- `model.py` — архитектура Brain v1.
- `dataset.py` — чтение и подготовка данных.

Подробности, параметры обучения и ограничения описаны в [Trainer/README.md](Trainer/README.md).

## Разделение веток

- `main` — HTML / JavaScript BrainLabsAi.
- `python` — только Python Non's Studio и данные для неё.

Эти ветки развиваются независимо. Python-изменения не нужно вливать в `main`.
