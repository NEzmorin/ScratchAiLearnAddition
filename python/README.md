# NON'S Brain Labs — Python Studio

Это актуальная инструкция для нативного Python-приложения **NON'S MiniGPT v1.0**. Оно запускается через `main.py` и использует PySide6 + PyTorch. HTML и локальный веб-сервер не нужны.

## Какие файлы нужны

Не скачивай отдельные .py-файлы по одному. Скачай весь архив ветки GitHub, чтобы сохранить структуру проекта. Внутри папки `python/` должны лежать рядом:

- `main.py` — правильная точка запуска;
- `studio_app.py` — интерфейс Brain Labs;
- `mini_gpt_engine.py` — подготовка данных и обучение;
- `non_mini_gpt.py` — архитектура NON'S MiniGPT;
- `brain_engine.py` — общие функции работы с датасетами;
- `requirements.txt` — зависимости интерфейса;
- `check_cuda.py` — проверка CUDA/FP16;
- `run_windows.bat` — запуск приложения.

Тестовые файлы нужны для разработчика, но для обычного запуска необязательны. Старый `console_app.py` и `train_transformer_v4.py` оставлены для совместимости; это не новая MiniGPT Studio.

## Запуск в VS Code на Windows

1. Распакуй архив проекта в отдельную папку, например `D:\\Новая папка2.0\\BrainLabs-MiniGPT\\`. Не распаковывай поверх старой рабочей копии.
2. В VS Code выбери **File → Open Folder...** и открой распакованную папку `BrainLabs-MiniGPT`.
3. Открой терминал VS Code (**Terminal → New Terminal**) и перейди в папку Python:

   ```powershell
   cd python
   ```

4. Если Python 3.11, PyTorch с CUDA и зависимости уже установлены, ничего повторно устанавливать не нужно.
5. Проверь окружение:

   ```powershell
   py -3.11 -c "import torch, PySide6; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```

6. Запусти проверку видеокарты:

   ```powershell
   py -3.11 check_cuda.py
   ```

   Успешный результат должен показать название GPU и `CUDA + FP16 + backward: OK`. Если CUDA недоступна, не начинай большое обучение — сначала разберём установку PyTorch.

7. Запусти Brain Labs:

   ```powershell
   py -3.11 main.py
   ```

   Либо запусти `run_windows.bat` из этой папки. Он также запускает `main.py`.

## Если не хватает зависимостей

Только если появляется ошибка `No module named PySide6`, выполни из папки `python/`:

```powershell
py -3.11 -m pip install -r requirements.txt
```

PyTorch намеренно не записан в `requirements.txt`, чтобы случайно не заменить CUDA-сборку CPU-сборкой. Если отсутствует `torch`, установи подходящую CUDA-сборку отдельно с официального селектора: https://pytorch.org/get-started/locally/

## Где хранятся результаты

Чекпоинты MiniGPT хранятся отдельно от исходников:

```text
%LOCALAPPDATA%\\NONsBrainLabs\\models\\
```

Там находятся `LAST.pt` и `BEST.pt`. Датасеты остаются в выбранной тобой папке и не копируются в проект автоматически.

**Важно:** эта версия MiniGPT пока не экспортируется в Scratch/TurboWarp. Существующее Scratch-расширение не исполняет архитектуру GPT.
