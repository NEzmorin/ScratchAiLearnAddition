# Python-движок Transformer v4

HTML Brain Lab остаётся интерфейсом: создание мозга, словарь, чат, просмотр качества, импорт/экспорт.
Этот модуль переносит **тяжёлые вычисления обучения** в PyTorch, отдельно от браузера.

## Запуск на Windows

1. Установи Python 3.11 или новее.
2. Для NVIDIA GPU сначала установи PyTorch с CUDA через официальный селектор: https://pytorch.org/get-started/locally/ . Выбери Windows → Pip → Python → подходящую CUDA. Для обучения на CPU выбери CPU.
3. Запусти `install_windows.bat` один раз.
4. В Brain Lab экспортируй текущий мозг **Transformer v4 / Brain v5** в JSON.
5. Запусти `run_windows.bat`. Откроются два стандартных диалога: выбери JSON мозга и папку датасета.
6. Движок обучит эту же модель 40 минут по умолчанию и сохранит рядом файл `имя-мозга-python-trained.json`. После обучения импортируй этот JSON обратно в Brain Lab.

Можно передать пути напрямую:

```powershell
py -3.11 train_transformer_v4.py --brain "D:\AI\brain.json" --data "D:\AI\dataset" --minutes 40 --batch-size 256 --device auto
```

## Устройства и настройки

- `--device auto` выбирает CUDA NVIDIA, затем Apple MPS, затем CPU.
- `--batch-size 256` — стартовый batch. Можно попробовать 128, 256 или 512 в зависимости от видеопамяти.
- `--loader-workers 2` читает датасет в фоне; `0` отключает фоновые процессы.
- `--no-amp` отключает mixed precision на CUDA.
- `--max-updates 1000` ограничивает число обновлений Adam вместо лимита по времени.
- По умолчанию обучение длится 40 минут и делает checkpoint каждую минуту. `Ctrl+C` сохраняет текущее состояние.

Движок читает CSV, TSV, TXT, JSONL, NDJSON и JSON. Для больших JSON-массивов используется потоковый пакет `ijson`; JSONL обрабатывается построчно. Поля Den4ikAI `question`, `answer`, `relevance` поддерживаются, записи с `relevance=0` отбрасываются. Разделение train/validation использует тот же детерминированный content-hash 10%, что и HTML-импортёр.

## Совместимость

Скрипт загружает и сохраняет исходную структуру Brain v5, включая словарь, веса, параметры Adam (`m`, `vAdam`, `t`), настройки и статистику обучения. Архитектура не заменяется на стандартный GPT: PyTorch повторяет текущую query-state multi-head архитектуру Transformer v4, а градиенты вычисляет autograd.

Файл `*-python-trained.json` можно импортировать штатной кнопкой загрузки мозга в HTML. Исходный файл не перезаписывается. Дополнительно сохраняется лучший по validation checkpoint как `*-python-trained-best.json`.
