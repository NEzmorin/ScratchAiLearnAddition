#!/usr/bin/env python3
"""Native PySide6 desktop studio for NON'S MiniGPT / Brain Labs."""
from __future__ import annotations

import math
import os
import sys
import time
import threading
import shutil
from pathlib import Path

import torch
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QRectF, QSettings
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
    QProgressBar, QGroupBox,
)

from mini_gpt_engine import train_minigpt, load_checkpoint, generate_reply, tokenize, needs_clarification
from brain_engine import collect_dataset_paths
from dataset_preprocessor import inspect_dataset
from quality_memory import QualityMemory

APP_DIR = Path(os.getenv("LOCALAPPDATA", Path.home())) / "NONsBrainLabs"
MODEL_DIR = APP_DIR / "models"
APP_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

STYLE = """
QWidget { background:#0b0d13; color:#e7e9f1; font-family:'Segoe UI'; font-size:10pt; }
QMainWindow { background:#0b0d13; }
QTabWidget::pane { border:1px solid #303443; border-radius:10px; background:#10141e; }
QTabBar::tab { background:#111620; color:#969cad; padding:11px 20px; margin-right:4px; border-radius:8px; }
QTabBar::tab:selected { background:#292d3b; color:#ffffff; }
QFrame#card, QGroupBox { background:#151923; border:1px solid #343a49; border-radius:12px; }
QGroupBox { margin-top:12px; padding:14px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 5px; }
QLabel#muted { color:#9aa1b2; }
QLabel#heading { font-size:22pt; font-weight:700; color:#ffffff; }
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
 background:#202534; color:#f1f2f7; border:1px solid #3a4050; border-radius:7px; padding:8px;
}
QComboBox QAbstractItemView { background:#202534; color:#ffffff; selection-background-color:#5149b5; }
QPushButton { background:#252b3a; color:#f2f3f8; border:1px solid #3b4252; border-radius:8px; padding:9px 14px; }
QPushButton:hover { background:#30384a; }
QPushButton:disabled { color:#687083; background:#191e29; }
QPushButton#primary { background:#6559e8; border:1px solid #766cf0; font-weight:700; }
QPushButton#primary:hover { background:#756af2; }
QPushButton#danger { background:#572c36; border:1px solid #80404d; }
QProgressBar { background:#242a38; border:0; border-radius:5px; height:8px; text-align:center; }
QProgressBar::chunk { background:#756af2; border-radius:5px; }
QCheckBox { spacing:8px; }
QCheckBox::indicator { width:17px; height:17px; }
QCheckBox::indicator:checked { background:#6559e8; border:1px solid #8a82ff; border-radius:5px; }
QCheckBox::indicator:unchecked { background:#202534; border:1px solid #555d70; border-radius:5px; }
"""


def muted(text: str) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName("muted")
    widget.setWordWrap(True)
    return widget


def card(title: str = "") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 15, 16, 16)
    layout.setSpacing(12)
    if title:
        heading = QLabel(title)
        heading.setStyleSheet("font-size:12pt;font-weight:700;color:#ffffff;")
        layout.addWidget(heading)
    return frame, layout


class TimeRing(QWidget):
    def __init__(self):
        super().__init__()
        self.percent = 0.0
        self.setFixedSize(104, 104)

    def set_percent(self, value: float):
        self.percent = max(0.0, min(100.0, value))
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(9, 9, 86, 86)
        painter.setPen(QPen(QColor("#424958"), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(rect, 90 * 16, -360 * 16)
        if self.percent > 0:
            painter.setPen(QPen(QColor("#756af2"), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 90 * 16, int(-360 * 16 * self.percent / 100))
        painter.end()


class LossChart(QWidget):
    def __init__(self):
        super().__init__()
        self.train_values = []
        self.validation_values = []
        self.setMinimumHeight(155)

    def set_series(self, train_values, validation_values):
        self.train_values = [float(v) for v in train_values if isinstance(v, (int, float)) and math.isfinite(v)][-300:]
        self.validation_values = [float(v) for v in validation_values if isinstance(v, (int, float)) and math.isfinite(v)][-300:]
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#10141e"))
        plot = self.rect().adjusted(48, 12, -14, -28)
        painter.setPen(QPen(QColor("#303849"), 1))
        for index in range(5):
            y = plot.top() + index * plot.height() / 4
            painter.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
        values = [v for v in self.train_values + self.validation_values
                  if isinstance(v, (int, float)) and math.isfinite(v)]
        if not values:
            painter.setPen(QColor("#9aa1b2"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Loss появится после первой эпохи")
            painter.end()
            return
        low, high = min(values), max(values)
        if high - low < 1e-8:
            high = low + 1.0

        def draw(series, color):
            if len(series) < 2:
                return
            painter.setPen(QPen(QColor(color), 2))
            points = []
            for index, value in enumerate(series):
                x = plot.left() + index * plot.width() / max(1, len(series) - 1)
                y = plot.bottom() - (value - low) * plot.height() / (high - low)
                points.append((int(x), int(y)))
            for first, second in zip(points, points[1:]):
                painter.drawLine(first[0], first[1], second[0], second[1])

        draw(self.train_values, "#8c83ff")
        draw(self.validation_values, "#e4b969")
        painter.setPen(QColor("#9aa1b2"))
        painter.drawText(3, plot.top() + 8, f"{high:.3f}")
        painter.drawText(3, plot.bottom(), f"{low:.3f}")
        painter.drawText(plot.left(), self.height() - 6, "TRAIN  — фиолетовый     VALIDATION  — янтарный")
        painter.end()


class TrainWorker(QThread):
    progress = Signal(dict)
    failed = Signal(str)
    finished_result = Signal(dict)

    def __init__(self, dataset: str, settings: dict, resume: bool = False):
        super().__init__()
        self.dataset = dataset
        self.settings = settings
        self.resume = resume
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            result = train_minigpt(
                self.dataset, MODEL_DIR, self.settings, self.stop_event,
                lambda item: self.progress.emit(item), resume=self.resume,
            )
            self.finished_result.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class DatasetScanWorker(QThread):
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, dataset: str, context_size: int = 128, length_mode: str = "keep"):
        super().__init__()
        self.dataset = dataset
        self.context_size = context_size
        self.length_mode = length_mode

    def run(self):
        try:
            paths = collect_dataset_paths(Path(self.dataset))
            report = inspect_dataset(paths, context_size=self.context_size, length_mode=self.length_mode)
            report["source_path"] = str(Path(self.dataset).resolve())
            report["file_count"] = len(paths)
            report["total_bytes"] = sum(path.stat().st_size for path in paths)
            self.done.emit(report)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class GenerateWorker(QThread):
    done = Signal(str, float, bool, str)
    failed = Signal(str)

    def __init__(self, checkpoint: str, prompt: str, system_prompt: str = "",
                 generation_settings: dict | None = None,
                 uncertainty_threshold: float = 0.0,
                 candidate_count: int = 1):
        super().__init__()
        self.checkpoint = checkpoint
        self.prompt = prompt
        self.system_prompt = system_prompt
        self.generation_settings = generation_settings or {}
        self.uncertainty_threshold = max(0.0, min(100.0, float(uncertainty_threshold)))
        self.candidate_count = max(1, min(7, int(candidate_count)))

    def run(self):
        try:
            if needs_clarification(self.prompt):
                self.done.emit(
                    "Уточни, пожалуйста, что именно ты имеешь в виду. "
                    "В текущем сообщении не хватает контекста.",
                    0.0, True, "",
                )
                return
            answer, _model, payload = generate_reply(
                self.checkpoint, self.prompt, system_prompt=self.system_prompt,
                candidate_count=self.candidate_count, **self.generation_settings
            )
            confidence = max(0.0, min(1.0, float(payload.get("_generation_confidence", 0.0))))
            abstained = bool(
                self.uncertainty_threshold > 0.0
                and confidence * 100.0 < self.uncertainty_threshold
            )
            if abstained:
                answer = (
                    "Я не уверен, что могу дать надёжный ответ на этот вопрос. "
                    "Попробуй уточнить формулировку или добавить контекст."
                )
            smart = payload.get("_smart_generation", {})
            candidate_note = ""
            if smart.get("enabled"):
                candidate_note = (
                    f"Попытка {smart.get('attempts', 1)}/3 · вариант "
                    f"{smart.get('selected_candidate')}/{smart.get('candidate_count')} "
                    f"· оценка {float(smart.get('score', 0.0)):.1f}/100"
                )
            self.done.emit(
                answer.strip() or "Модель не сгенерировала текст.",
                confidence, abstained, candidate_note,
            )
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NON'S Brain Labs — MiniGPT Studio")
        self.resize(1240, 850)
        self.dataset_path = ""
        self.worker = None
        self.scan_worker = None
        self.dataset_report = None
        self.generator = None
        self.started_at = None
        self.elapsed = 0.0
        self.budget = 40 * 60
        self.train_history = []
        self.val_history = []
        self.last_progress = {}
        self.loaded_model = None
        self.loaded_checkpoint_path = None
        self.brain_verified = False
        self.settings_store = QSettings("Non's", "MiniGPT-Brain-Labs")
        self.quality_memory = QualityMemory(APP_DIR / "quality_memory.sqlite3")
        self.last_prompt = ""
        self.last_answer = ""
        self.last_generation_settings = {}
        self.last_generation_checkpoint = ""
        self._build()

    def _build(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        name = QLabel("NON'S AI")
        name.setStyleSheet("font-size:16pt;font-weight:800;color:#ffffff;")
        brand.addWidget(name)
        brand.addWidget(muted("MiniGPT Studio  •  локальная ML-студия"))
        header.addLayout(brand)
        header.addSpacing(22)
        self.device_badge = QLabel("Проверка CUDA…")
        self.device_badge.setStyleSheet("background:#202534;border-radius:8px;padding:7px 12px;color:#c5c9d5;")
        header.addWidget(self.device_badge)
        header.addStretch(1)
        self.model_status = muted("Мозг: не загружен")
        header.addWidget(self.model_status)
        outer.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._brain_page(), "Мозг")
        self.tabs.addTab(self._data_page(), "Данные")
        self.tabs.addTab(self._training_page(), "Обучение")
        self.tabs.addTab(self._test_page(), "Тест")
        outer.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(105)
        self.log_box.setPlaceholderText("Системные сообщения Brain Labs…")
        outer.addWidget(self.log_box)
        self._detect_device()
        self._refresh_checkpoint_state()
        self._log("Brain Labs готов. Python + PySide6 + PyTorch.")

    def _log(self, message: str):
        self.log_box.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {message}")

    def _detect_device(self):
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            self.device_badge.setText(f"CUDA • {name}")
            self.device_badge.setStyleSheet("background:#20392e;border-radius:8px;padding:7px 12px;color:#91e0ad;")
        else:
            self.device_badge.setText("CUDA недоступна • CPU")
            self.device_badge.setStyleSheet("background:#3b3021;border-radius:8px;padding:7px 12px;color:#e5c27c;")

    def _brain_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 14, 8, 8)
        title = QLabel("Мозг модели")
        title.setObjectName("heading")
        layout.addWidget(title)
        layout.addWidget(muted("Управление контрольными точками Non's MiniGPT v1.0. Старые Brain JSON остаются нетронутыми."))
        info, info_layout = card("Загрузка мозга")
        info_layout.addWidget(muted(
            "Здесь выбирается конкретный файл мозга (.pt). Загрузка проверяет, "
            "что файл читается и содержит совместимую архитектуру. Затем отдельно запусти проверку."
        ))
        self.brain_file_label = QLabel("Файл не выбран")
        self.brain_file_label.setWordWrap(True)
        self.brain_file_label.setStyleSheet("font-weight:700;color:#ffffff;padding:8px;")
        info_layout.addWidget(self.brain_file_label)
        actions = QHBoxLayout()
        self.load_brain_btn = QPushButton("Загрузить мозг…")
        self.load_brain_btn.setObjectName("primary")
        self.load_brain_btn.clicked.connect(self._open_checkpoint)
        self.check_brain_btn = QPushButton("Проверить мозг")
        self.check_brain_btn.setEnabled(False)
        self.check_brain_btn.clicked.connect(self._check_loaded_brain)
        actions.addWidget(self.load_brain_btn)
        actions.addWidget(self.check_brain_btn)
        info_layout.addLayout(actions)
        self.brain_check_result = muted("Сначала выбери и загрузи файл.")
        info_layout.addWidget(self.brain_check_result)
        layout.addWidget(info)
        details, details_layout = card("Информация о мозге")
        self.checkpoint_info = muted("Нет загруженного мозга.")
        details_layout.addWidget(self.checkpoint_info)
        layout.addWidget(details)

        export_box, export_layout = card("Экспорт BEST / LAST")
        export_layout.addWidget(muted(
            "Сохрани отдельную копию контрольной точки в «Загрузки» или выбранную папку. "
            "Экспорт не меняет активный мозг и не перезаписывает исходный BEST/LAST."
        ))
        export_form = QFormLayout()
        self.export_source_combo = QComboBox()
        self.export_source_combo.addItem("BEST — лучший checkpoint", "BEST")
        self.export_source_combo.addItem("LAST — последний checkpoint", "LAST")
        self.export_source_combo.currentIndexChanged.connect(self._update_export_filename)
        self.export_source_combo.currentIndexChanged.connect(self._update_export_availability)
        export_form.addRow("Что экспортировать", self.export_source_combo)
        self.export_filename_edit = QLineEdit("MiniGPT-BEST.pt")
        self.export_filename_edit.setPlaceholderText("Имя файла, например MiniGPT-BEST.pt")
        export_form.addRow("Имя файла", self.export_filename_edit)
        folder_row = QHBoxLayout()
        default_downloads = Path.home() / "Downloads"
        saved_export_folder = self.settings_store.value("export/folder", str(default_downloads))
        self.export_folder_edit = QLineEdit(str(saved_export_folder))
        self.export_folder_edit.setPlaceholderText("Папка экспорта…")
        self.export_folder_edit.setReadOnly(True)
        browse_export_folder = QPushButton("Выбрать папку…")
        browse_export_folder.clicked.connect(self._browse_export_folder)
        folder_row.addWidget(self.export_folder_edit, 1)
        folder_row.addWidget(browse_export_folder)
        export_form.addRow("Папка сохранения", folder_row)
        export_layout.addLayout(export_form)
        self.export_button = QPushButton("Экспортировать копию")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self._export_checkpoint)
        export_layout.addWidget(self.export_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(export_box)
        layout.addStretch(1)
        return page

    def _data_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 14, 8, 8)
        title = QLabel("Данные обучения")
        title.setObjectName("heading")
        layout.addWidget(title)
        layout.addWidget(muted("Поддерживаются JSONL, NDJSON, JSON, CSV, TSV и TXT. После выбора запускается потоковая проверка токенов, длины контекста, неизвестных слов, повторов и повреждённых строк."))
        box, box_layout = card("Набор данных")
        row = QHBoxLayout()
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText("Выбери файл или папку с датасетом…")
        browse_file = QPushButton("Файл…")
        browse_file.clicked.connect(self._browse_dataset_file)
        browse_dir = QPushButton("Папка…")
        browse_dir.clicked.connect(self._browse_dataset_dir)
        row.addWidget(self.dataset_edit, 1)
        row.addWidget(browse_file)
        row.addWidget(browse_dir)
        box_layout.addLayout(row)
        self.length_mode_combo = QComboBox()
        self.length_mode_combo.addItem("Не трогать датасет", "keep")
        self.length_mode_combo.addItem("Школа · разрезать длинные записи", "split")
        self.length_mode_combo.addItem("Колледж · удалять длинные записи", "drop")
        saved_mode = self.settings_store.value("training/length_mode", "keep")
        mode_index = self.length_mode_combo.findData(saved_mode)
        self.length_mode_combo.setCurrentIndex(max(0, mode_index))
        self.length_mode_combo.currentIndexChanged.connect(self._length_mode_changed)
        box_layout.addWidget(QLabel("Способ обработки длинных записей"))
        box_layout.addWidget(self.length_mode_combo)
        box_layout.addWidget(muted(
            "Не трогать — исходные записи остаются целыми, длинные тексты обучаются скользящими окнами. "
            "Школа — длинный текст делится на фрагменты, в Q&A вопрос сохраняется. "
            "Колледж — записи длиннее контекста исключаются целиком."
        ))
        self.dataset_summary = muted("Датасет не выбран.")
        box_layout.addWidget(self.dataset_summary)
        self.scan_button = QPushButton("Проверить датасет")
        self.scan_button.clicked.connect(self._scan_dataset)
        box_layout.addWidget(self.scan_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(box)
        layout.addStretch(1)
        return page

    def _training_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 14, 8, 8)
        heading = QLabel("Обучение модели")
        heading.setObjectName("heading")
        layout.addWidget(heading)
        layout.addWidget(muted("Настройка и запуск Non's MiniGPT v1.0"))
        columns = QGridLayout()
        columns.setHorizontalSpacing(14)
        columns.setVerticalSpacing(10)

        params, p = card("Параметры обучения")
        form = QFormLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItem("Non's MiniGPT v1.0 · Causal Transformer", "non-mini-gpt-v1")
        self.model_combo.setEnabled(False)
        form.addRow("Модель", self.model_combo)
        self.dataset_label = QLabel("Датасет не выбран  •  Загрузить или выбрать…")
        self.dataset_label.setObjectName("muted")
        form.addRow("Набор данных", self.dataset_label)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 0.1)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.002)
        form.addRow("Скорость обучения", self.lr_spin)
        self.minutes_spin = QSpinBox()
        self.minutes_spin.setRange(1, 1440)
        self.minutes_spin.setValue(40)
        form.addRow("Лимит времени (мин)", self.minutes_spin)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100000)
        self.epochs_spin.setValue(40)
        form.addRow("Лимит эпох", self.epochs_spin)
        self.examples_spin = QSpinBox()
        self.examples_spin.setRange(0, 100000000)
        self.examples_spin.setValue(3000000)
        self.examples_spin.setSpecialValueText("Без лимита")
        form.addRow("Лимит примеров", self.examples_spin)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 1024)
        self.batch_spin.setValue(256)
        form.addRow("Размер пакета (batch)", self.batch_spin)
        self.context_spin = QSpinBox()
        self.context_spin.setRange(64, 512)
        self.context_spin.setSingleStep(64)
        self.context_spin.setValue(128)
        form.addRow("Контекстное окно (токены)", self.context_spin)
        self.embedding_spin = QSpinBox()
        self.embedding_spin.setRange(16, 128)
        self.embedding_spin.setSingleStep(16)
        self.embedding_spin.setValue(64)
        form.addRow("Размер скрытого слоя", self.embedding_spin)
        self.ff_spin = QSpinBox()
        self.ff_spin.setRange(64, 512)
        self.ff_spin.setSingleStep(32)
        self.ff_spin.setValue(128)
        form.addRow("Размер FFN", self.ff_spin)
        form.addRow("", muted("Новая архитектура: 4 головы, 2 слоя. При продолжении LAST архитектура берётся из контрольной точки."))
        self.device_combo = QComboBox()
        self.device_combo.addItem("Автоматически", "auto")
        self.device_combo.addItem("CUDA (видеокарта)", "cuda")
        self.device_combo.addItem("CPU", "cpu")
        form.addRow("Устройство", self.device_combo)
        self.amp_check = QCheckBox("Смешанная точность (CUDA AMP)")
        self.amp_check.setChecked(True)
        form.addRow("", self.amp_check)
        self.fishing_check = QCheckBox("Режим «Ловля» — останавливать обучение при ухудшении ответов")
        self.fishing_check.setChecked(bool(self.settings_store.value("training/fishing_enabled", False, type=bool)))
        form.addRow("", self.fishing_check)
        self.fishing_patience_spin = QSpinBox()
        self.fishing_patience_spin.setRange(1, 20)
        self.fishing_patience_spin.setValue(int(self.settings_store.value("training/fishing_patience", 3)))
        form.addRow("Проверок без улучшения до остановки", self.fishing_patience_spin)
        self.fishing_delta_spin = QDoubleSpinBox()
        self.fishing_delta_spin.setDecimals(2)
        self.fishing_delta_spin.setRange(0.0, 10.0)
        self.fishing_delta_spin.setSingleStep(0.05)
        self.fishing_delta_spin.setValue(float(self.settings_store.value("training/fishing_min_delta", 0.25)))
        form.addRow("Минимальное улучшение качества (из 100)", self.fishing_delta_spin)
        self.fishing_samples_spin = QSpinBox()
        self.fishing_samples_spin.setRange(4, 128)
        self.fishing_samples_spin.setValue(int(self.settings_store.value("training/fishing_samples", 24)))
        form.addRow("Контрольных вопросов для генерации", self.fishing_samples_spin)
        form.addRow("", muted("«Ловля» резервирует 10% исходных записей, исключает их из обучения и после каждой эпохи проверяет фиксированный набор Q&A. BEST выбирается по качеству ответов; Validation Loss остаётся отдельной диагностикой."))
        p.addLayout(form)
        columns.addWidget(params, 0, 0)

        status, s = card("Статус и запуск")
        self.alert_label = muted("Для старта требуется выбрать или загрузить датасет.")
        self.alert_label.setStyleSheet("background:#202534;border:1px solid #3a4050;border-radius:7px;padding:10px;color:#d4b66d;")
        s.addWidget(self.alert_label)
        progress_row = QHBoxLayout()
        self.ring = TimeRing()
        progress_row.addWidget(self.ring)
        progress_text = QVBoxLayout()
        self.time_percent = QLabel("0% времени")
        self.time_percent.setStyleSheet("font-size:17pt;font-weight:700;color:#ffffff;")
        self.time_status = muted("Готов к запуску  •  0:00 / 40:00")
        progress_text.addWidget(self.time_percent)
        progress_text.addWidget(self.time_status)
        progress_row.addLayout(progress_text, 1)
        s.addLayout(progress_row)
        self.start_button = QPushButton("Начать обучение")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(lambda: self._start_training(False))
        s.addWidget(self.start_button)
        action_row = QHBoxLayout()
        self.resume_button = QPushButton("Продолжить с LAST")
        self.resume_button.setToolTip("Продолжить с последней сохранённой контрольной точки; новый датасет допускается.")
        self.resume_button.clicked.connect(lambda: self._start_training(True, MODEL_DIR / "LAST.pt"))
        self.resume_best_button = QPushButton("Дообучить с BEST")
        self.resume_best_button.setToolTip("Продолжить обучение с весов и состояния оптимизатора из лучшей контрольной точки.")
        self.resume_best_button.clicked.connect(lambda: self._start_training(True, MODEL_DIR / "BEST.pt"))
        self.stop_button = QPushButton("Остановить")
        self.stop_button.setObjectName("danger")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop_training)
        action_row.addWidget(self.resume_button)
        action_row.addWidget(self.resume_best_button)
        action_row.addWidget(self.stop_button)
        s.addLayout(action_row)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        s.addWidget(self.progress_bar)
        stats = QGridLayout()
        self.stat_examples = self._stat(stats, 0, 0, "Обработано примеров", "0")
        self.stat_epoch = self._stat(stats, 0, 1, "Текущая эпоха", "1")
        self.stat_speed = self._stat(stats, 1, 0, "Скорость", "0.0 прим/с")
        self.stat_lr = self._stat(stats, 1, 1, "Learning rate", "0.00200")
        s.addLayout(stats)
        columns.addWidget(status, 0, 1)
        layout.addLayout(columns)
        self.loss_label = muted("Train Loss: —     Validation Loss: —")
        layout.addWidget(self.loss_label)
        self.loss_chart = LossChart()
        layout.addWidget(self.loss_chart)
        self.loss_history = QPlainTextEdit()
        self.loss_history.setReadOnly(True)
        self.loss_history.setMaximumHeight(78)
        self.loss_history.setPlaceholderText("История обучения появится после первых эпох.")
        layout.addWidget(self.loss_history)
        layout.addStretch(1)
        return page

    def _stat(self, grid, row, col, name, value):
        frame, content = card()
        content.setSpacing(4)
        content.addWidget(muted(name))
        number = QLabel(value)
        number.setStyleSheet("font-size:17pt;font-weight:700;color:#ffffff;")
        content.addWidget(number)
        grid.addWidget(frame, row, col)
        return number

    def _test_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 14, 8, 8)
        title = QLabel("Тест модели")
        title.setObjectName("heading")
        layout.addWidget(title)
        layout.addWidget(muted("Проверяй генерацию на сохранённой контрольной точке. Результат зависит от обучающего корпуса и качества данных."))
        box, b = card("Пробный запрос")
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("Напиши сообщение для NON'S MiniGPT…")
        self.prompt_edit.setMaximumHeight(120)
        b.addWidget(self.prompt_edit)

        b.addWidget(QLabel("Базовый промпт (инструкция модели)"))
        self.system_prompt_edit = QPlainTextEdit()
        self.system_prompt_edit.setPlaceholderText(
            "Например: Ты — Non's MiniGPT, дружелюбный русскоговорящий ИИ. "
            "Отвечай по существу. Если не знаешь ответа или не уверен, честно скажи об этом."
        )
        self.system_prompt_edit.setMaximumHeight(135)
        self.system_prompt_edit.setPlainText(self.settings_store.value(
            "generation/system_prompt",
            "Ты — Non's MiniGPT, дружелюбный русскоговорящий ИИ. "
            "Отвечай понятно и по существу. Не выдумывай факты. "
            "Если не знаешь ответа или не уверен, честно скажи об этом."
        ))
        b.addWidget(self.system_prompt_edit)
        self.system_prompt_edit.textChanged.connect(self._save_system_prompt)
        self.context_usage_label = muted("")
        b.addWidget(self.context_usage_label)
        self.prompt_edit.textChanged.connect(self._update_prompt_context_usage)
        self.system_prompt_edit.textChanged.connect(self._update_prompt_context_usage)
        prompt_note = muted(
            "Инструкция автоматически сохраняется между запусками. Она добавляется перед вопросом; "
            "если контекста не хватает, сначала сокращается инструкция; слишком длинный вопрос тоже может быть обрезан."
        )
        b.addWidget(prompt_note)
        self._update_prompt_context_usage()

        generation_form = QFormLayout()
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setRange(0.05, 2.00)
        self.temperature_spin.setSingleStep(0.05)
        self.temperature_spin.setValue(float(
            self.settings_store.value("generation/temperature", 0.8)
        ))
        generation_form.addRow("Температура", self.temperature_spin)

        self.repeat_penalty_spin = QDoubleSpinBox()
        self.repeat_penalty_spin.setDecimals(2)
        self.repeat_penalty_spin.setRange(1.00, 2.00)
        self.repeat_penalty_spin.setSingleStep(0.02)
        self.repeat_penalty_spin.setValue(1.12)
        generation_form.addRow("Штраф повторов", self.repeat_penalty_spin)

        self.repeat_window_spin = QSpinBox()
        self.repeat_window_spin.setRange(8, 128)
        self.repeat_window_spin.setValue(32)
        generation_form.addRow("Окно повторов (токены)", self.repeat_window_spin)

        self.ngram_spin = QSpinBox()
        self.ngram_spin.setRange(0, 5)
        self.ngram_spin.setValue(3)
        generation_form.addRow("Блокировка n-грамм (0 = выкл.)", self.ngram_spin)

        self.top_p_spin = QDoubleSpinBox()
        self.top_p_spin.setDecimals(2)
        self.top_p_spin.setRange(0.50, 1.00)
        self.top_p_spin.setSingleStep(0.02)
        self.top_p_spin.setValue(0.92)
        generation_form.addRow("Top-p", self.top_p_spin)
        self.smart_generation_check = QCheckBox("Умный ответ — сравнить несколько вариантов")
        self.smart_generation_check.setChecked(bool(
            self.settings_store.value("generation/smart_enabled", False, type=bool)
        ))
        generation_form.addRow("", self.smart_generation_check)
        self.smart_candidates_spin = QSpinBox()
        self.smart_candidates_spin.setRange(7, 7)
        self.smart_candidates_spin.setValue(7)
        self.smart_candidates_spin.setEnabled(self.smart_generation_check.isChecked())
        self.smart_generation_check.toggled.connect(self.smart_candidates_spin.setEnabled)
        generation_form.addRow("Количество вариантов", self.smart_candidates_spin)
        b.addWidget(muted(
            "Умный ответ создаёт 7 вариантов за попытку. Если все варианты не проходят "
            "проверку качества, он повторяет генерацию (до 3 попыток). Отбор эвристический "
            "и не гарантирует смысловую правильность ответа."
        ))
        self.confidence_threshold_spin = QDoubleSpinBox()
        self.confidence_threshold_spin.setDecimals(1)
        self.confidence_threshold_spin.setRange(0.0, 100.0)
        self.confidence_threshold_spin.setSingleStep(1.0)
        self.confidence_threshold_spin.setValue(float(
            self.settings_store.value("generation/uncertainty_threshold", 8.0)
        ))
        generation_form.addRow("Порог отказа при низкой уверенности (%)", self.confidence_threshold_spin)
        b.addWidget(muted(
            "Эвристическая оценка вероятности токенов, а не проверка фактической истинности. "
            "Если значение 0%, отказ отключён."
        ))
        b.addLayout(generation_form)

        self.generate_button = QPushButton("Сгенерировать ответ")
        self.generate_button.setObjectName("primary")
        self.generate_button.clicked.connect(self._generate)
        b.addWidget(self.generate_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.answer_box = QPlainTextEdit()
        self.answer_box.setReadOnly(True)
        self.answer_box.setPlaceholderText("Ответ модели появится здесь.")
        b.addWidget(self.answer_box)
        self.confidence_status = muted("Оценка уверенности появится после генерации.")
        b.addWidget(self.confidence_status)
        rating_row = QHBoxLayout()
        self.like_button = QPushButton("👍 Хороший ответ")
        self.like_button.setEnabled(False)
        self.like_button.clicked.connect(lambda: self._rate_answer(1))
        self.dislike_button = QPushButton("👎 Плохой ответ")
        self.dislike_button.setEnabled(False)
        self.dislike_button.clicked.connect(lambda: self._rate_answer(-1))
        rating_row.addWidget(self.like_button)
        rating_row.addWidget(self.dislike_button)
        b.addLayout(rating_row)
        self.quality_memory_status = muted(
            f"Quality Memory: {self.quality_memory.count():,} сохранённых оценок. "
            "Оценки хранятся локально отдельно от файлов модели."
        )
        b.addWidget(self.quality_memory_status)
        layout.addWidget(box)
        layout.addStretch(1)
        return page

    def _browse_dataset_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать датасет", "", "Датасеты (*.jsonl *.ndjson *.json *.csv *.tsv *.txt)")
        if path:
            self._set_dataset(path)

    def _browse_dataset_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Выбрать папку с датасетами")
        if path:
            self._set_dataset(path)

    def _set_dataset(self, path: str):
        self.dataset_path = path
        self.dataset_report = None
        self.dataset_edit.setText(path)
        self.dataset_label.setText(Path(path).name)
        self.dataset_summary.setText(f"Выбран источник: {path}\nЗапускаю автоматическую проверку…")
        self.alert_label.setText("Идёт проверка датасета. Запуск обучения станет доступен после проверки.")
        self.alert_label.setStyleSheet("background:#202534;border:1px solid #3a4050;border-radius:7px;padding:10px;color:#d4b66d;")
        self._log(f"Выбран датасет: {path}")
        self._scan_dataset()

    def _length_mode_changed(self):
        self.settings_store.setValue("training/length_mode", self.length_mode_combo.currentData())
        if self.dataset_edit.text().strip():
            self.dataset_report = None
            self._scan_dataset()

    def _scan_dataset(self):
        path = self.dataset_edit.text().strip()
        if not path:
            QMessageBox.information(self, "Датасет не выбран", "Сначала укажи файл или папку с данными.")
            return
        if self.scan_worker and self.scan_worker.isRunning():
            return
        self.scan_button.setEnabled(False)
        self.dataset_summary.setText("Проверка датасета: токенизация, статистика, повторы и длинные записи…")
        self.scan_worker = DatasetScanWorker(path, self.context_spin.value(), self.length_mode_combo.currentData())
        self.scan_worker.done.connect(self._dataset_scan_done)
        self.scan_worker.failed.connect(self._dataset_scan_failed)
        self.scan_worker.start()

    def _dataset_scan_done(self, report: dict):
        self.scan_button.setEnabled(True)
        self.dataset_report = report
        total_mb = report.get("total_bytes", 0) / (1024 ** 2)
        types = ", ".join(f"{key}: {value:,}" for key, value in report.get("types", {}).items()) or "—"
        lines = [
            f"Файлов: {report.get('file_count', 0)}  •  Размер: {total_mb:.1f} MiB",
            f"Записей: {report['records']:,}  •  уникальных: {report['unique_records']:,}  •  train: {report['train_records']:,}  •  validation: {report['validation_records']:,}",
            f"Словарь: {report['vocab_size']:,}  •  токенов: {report['tokens']:,}  •  неизвестные: {report['unknown_tokens']:,} ({report['unknown_ratio']:.1%})",
            f"Длина в токенах: min {report['min_tokens']}  •  median {report['median_tokens']}  •  p90 {report['p90_tokens']}  •  p95 {report['p95_tokens']}  •  max {report['max_tokens']}",
            f"Длиннее контекста {report['context_size']}: {report['over_context']:,}  •  обычный текст: {report['long_text_records']:,}  •  Q&A: {report['long_qa_records']:,}",
            f"Точные повторы: {report['duplicates']:,}  •  пустые строки: {report['empty_lines']:,}  •  битый JSONL: {report['malformed_lines']:,}  •  некорректные записи: {report['invalid_lines']:,}",
            f"Типы: {types}",
        ]
        lines.extend("Примечание: " + note for note in report.get("notes", []))
        self.dataset_summary.setText("\n".join(lines))
        self.dataset_label.setText(f"{report['records']:,} записей • {report['vocab_size']:,} токенов словаря")
        self.alert_label.setText("Проверка завершена. Датасет готов к обучению; подробная статистика показана во вкладке «Данные».")
        self.alert_label.setStyleSheet("background:#202534;border:1px solid #3a4050;border-radius:7px;padding:10px;color:#91d9a8;")
        self._log(f"Проверка завершена: {report['records']:,} записей; {report['over_context']:,} длиннее контекста; {report['duplicates']:,} повторов; unknown {report['unknown_ratio']:.1%}.")

    def _dataset_scan_failed(self, message: str):
        self.scan_button.setEnabled(True)
        self.dataset_report = None
        self.dataset_summary.setText("Проверка не завершена: " + message)
        self.alert_label.setText("Ошибка проверки датасета. Исправь источник или формат данных.")
        self.alert_label.setStyleSheet("background:#3b3021;border:1px solid #80653b;border-radius:7px;padding:10px;color:#e5c27c;")
        self._log("Ошибка проверки датасета: " + message)
        QMessageBox.warning(self, "Ошибка проверки датасета", message)

    def _settings(self):
        return {
            "learning_rate": self.lr_spin.value(),
            "minutes": self.minutes_spin.value(),
            "epochs": self.epochs_spin.value(),
            "max_examples": self.examples_spin.value(),
            "batch_size": self.batch_spin.value(),
            "device": self.device_combo.currentData(),
            "mixed_precision": self.amp_check.isChecked(),
            "context_size": self.context_spin.value(),
            "length_mode": self.length_mode_combo.currentData(),
            "vocab_size": 12000,
            "embedding_size": self.embedding_spin.value(),
            "heads": 4,
            "layers": 2,
            "ff_size": self.ff_spin.value(),
            "fishing_enabled": self.fishing_check.isChecked(),
            "fishing_patience": self.fishing_patience_spin.value(),
            "fishing_min_delta": self.fishing_delta_spin.value(),
            "fishing_samples": self.fishing_samples_spin.value(),
        }

    def _start_training(self, resume: bool, checkpoint_path: Path | None = None):
        if self.worker and self.worker.isRunning():
            return
        path = self.dataset_edit.text().strip()
        if not path:
            QMessageBox.information(self, "Нужен датасет", "Сначала выбери файл или папку с датасетом на вкладке «Данные».")
            self.tabs.setCurrentIndex(1)
            return
        if self.scan_worker and self.scan_worker.isRunning():
            QMessageBox.information(self, "Проверка выполняется", "Дождись завершения проверки датасета.")
            self.tabs.setCurrentIndex(1)
            return
        if self.dataset_report is None:
            QMessageBox.information(self, "Нужна проверка", "Сначала дождись проверки датасета на вкладке «Данные».")
            self.tabs.setCurrentIndex(1)
            return
        if self.dataset_report.get("source_path") != str(Path(path).resolve()):
            self.dataset_report = None
            self._scan_dataset()
            QMessageBox.information(self, "Нужна проверка", "Путь к датасету изменился. Проверка нового источника запущена.")
            self.tabs.setCurrentIndex(1)
            return
        if self.dataset_report.get("context_size") != self.context_spin.value():
            self.dataset_report = None
            self._scan_dataset()
            QMessageBox.information(self, "Нужна повторная проверка", "Размер контекста изменился. Проверка датасета запущена заново.")
            self.tabs.setCurrentIndex(1)
            return
        if self.dataset_report.get("length_mode", "keep") != self.length_mode_combo.currentData():
            self.dataset_report = None
            self._scan_dataset()
            QMessageBox.information(self, "Нужна повторная проверка", "Режим обработки длинных записей изменился. Проверка датасета запущена заново.")
            self.tabs.setCurrentIndex(1)
            return
        try:
            collect_dataset_paths(Path(path))
        except Exception as exc:
            QMessageBox.warning(self, "Датасет недоступен", str(exc))
            return
        self.dataset_path = path
        self.settings_store.setValue("training/fishing_enabled", self.fishing_check.isChecked())
        self.settings_store.setValue("training/fishing_patience", self.fishing_patience_spin.value())
        self.settings_store.setValue("training/fishing_min_delta", self.fishing_delta_spin.value())
        self.settings_store.setValue("training/fishing_samples", self.fishing_samples_spin.value())
        self.loaded_model = None
        self.loaded_checkpoint_path = None
        self.budget = self.minutes_spin.value() * 60
        self.elapsed = 0.0
        self.started_at = time.monotonic()
        self.ring.set_percent(0)
        self.progress_bar.setValue(0)
        self.time_percent.setText("0% времени")
        self.time_status.setText(f"Подготовка датасета  •  0:00 / {self._clock(self.budget)}")
        self.start_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.resume_best_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        training_settings = self._settings()
        if resume:
            training_settings["checkpoint_path"] = str(checkpoint_path or (MODEL_DIR / "LAST.pt"))
        self.worker = TrainWorker(path, training_settings, resume)
        self.worker.progress.connect(self._on_progress)
        self.worker.failed.connect(self._on_training_failed)
        self.worker.finished_result.connect(self._on_training_finished)
        self.worker.start()
        self._update_export_availability()
        self._log(
            f"Запущено дообучение с {Path(training_settings['checkpoint_path']).name}."
            if resume else "Запущено новое обучение NON'S MiniGPT."
        )
        self.tabs.setCurrentIndex(2)

    def _stop_training(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.stop_button.setEnabled(False)
            self.time_status.setText("Остановка после текущего пакета…")
            self._log("Запрошена безопасная остановка. LAST будет сохранён.")

    @staticmethod
    def _clock(seconds: float) -> str:
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _on_progress(self, data: dict):
        self.last_progress = data
        if data.get("context_migrated_from"):
            self._log(
                f"Контекст контрольной точки расширен: {data['context_migrated_from']} → {self.context_spin.value()} токенов. "
                "Позиционные эмбеддинги интерполированы; состояние оптимизатора сброшено."
            )
        if data.get("phase") == "Подготовка датасета":
            self.time_status.setText(f"Подготовка: {data.get('records_scanned', 0):,} записей")
            return
        if data.get("phase") == "Ловля недоступна":
            self._log(data.get("message", "Режим «Ловля» недоступен для этого датасета."))
            return
        if data.get("phase") == "Ловля завершена":
            self._log(data.get("message", "Режим «Ловля» остановил обучение."))
            self.time_status.setText("Ловля: обнаружено ухудшение качества ответов")
            return
        elapsed = float(data.get("elapsed", self.elapsed))
        budget = float(data.get("budget", self.budget))
        self.elapsed = elapsed
        percent = min(100.0, elapsed / max(budget, 1) * 100)
        self.ring.set_percent(percent)
        self.progress_bar.setValue(int(percent))
        self.time_percent.setText(f"{int(percent)}% времени")
        self.time_status.setText(f"Обучение  •  {self._clock(elapsed)} / {self._clock(budget)}")
        self.stat_examples.setText(f"{int(data.get('examples_seen', 0)):,}")
        self.stat_epoch.setText(str(data.get("epoch", 1)))
        self.stat_speed.setText(f"{float(data.get('speed', 0)):.1f} прим/с")
        self.stat_lr.setText(f"{float(data.get('learning_rate', self.lr_spin.value())):.5f}")
        if "train_loss" in data:
            val_value = data.get("val_loss")
            if val_value is not None and math.isfinite(float(val_value)):
                self.loss_label.setText(f"Train Loss: {float(data['train_loss']):.5f}     Validation Loss: {float(val_value):.5f}")
            else:
                self.loss_label.setText(f"Train Loss: {float(data['train_loss']):.5f}     Validation Loss: нет отдельной выборки")
        if data.get("phase") == "Эпоха завершена":
            quality = data.get("fishing_quality")
            if quality:
                self.loss_label.setText(
                    f"Train Loss: {float(data.get('train_loss', 0)):.5f}     "
                    f"Validation Loss: {float(data.get('val_loss', float('nan'))):.5f}     "
                    f"Качество ответов: {float(quality.get('score', 0)):.1f}/100"
                )
                self._log(
                    f"Ловля: качество {quality['score']:.1f}/100; "
                    f"совпадение с ответом {quality['reference_f1']:.1f}%; "
                    f"повторы {quality['repeat_rate']:.1f}%; "
                    f"пустые ответы {quality['empty_rate']:.1f}% "
                    f"({quality['samples']} вопросов)."
                )
            self.train_history = data.get("train_losses", self.train_history)
            self.val_history = data.get("val_losses", self.val_history)
            self.loss_chart.set_series(self.train_history, self.val_history)
            train_tail = self.train_history[-100:]
            val_tail = self.val_history[-100:]
            offset = max(0, len(self.train_history) - len(train_tail))
            self.loss_history.setPlainText("\n".join(
                f"Эпоха {offset + i + 1:>4}: train {tr:.5f}  |  validation {val_tail[i]:.5f}"
                for i, tr in enumerate(train_tail) if i < len(val_tail) and math.isfinite(float(val_tail[i]))
            ))
            self._refresh_checkpoint_state()

    def _finish_controls(self):
        self.start_button.setEnabled(True)
        self.resume_button.setEnabled((MODEL_DIR / "LAST.pt").is_file())
        self.resume_best_button.setEnabled((MODEL_DIR / "BEST.pt").is_file())
        self.stop_button.setEnabled(False)

    def _on_training_failed(self, message: str):
        self._finish_controls()
        self.time_status.setText("Ошибка обучения")
        self._log("ОШИБКА: " + message)
        QMessageBox.critical(self, "Ошибка обучения", message)
        self._refresh_checkpoint_state()

    def _on_training_finished(self, result: dict):
        self._finish_controls()
        self._refresh_checkpoint_state()

        # A successful training run creates a usable brain even when it started
        # from scratch. Load the best checkpoint automatically (fall back to
        # LAST when BEST is unavailable) so the Brain and Test tabs do not
        # remain disconnected from the model that was just trained.
        checkpoint_candidates = (
            result.get("best_checkpoint"),
            result.get("last_checkpoint"),
            str(MODEL_DIR / "BEST.pt"),
            str(MODEL_DIR / "LAST.pt"),
        )
        trained_checkpoint = next(
            (Path(candidate) for candidate in checkpoint_candidates
             if candidate and Path(candidate).is_file()),
            None,
        )
        if trained_checkpoint is not None:
            self._inspect_checkpoint(trained_checkpoint)
            self._log(
                f"Мозг после обучения автоматически загружен: "
                f"{trained_checkpoint.name}. Нажми «Проверить мозг», чтобы разрешить генерацию."
            )
        else:
            self._log(
                "Обучение завершилось, но готовый checkpoint не найден. "
                "Мозг не загружен; проверь журнал обучения."
            )

        status = result.get("status", "completed")
        status_labels = {
            "completed": "лимит эпох завершён",
            "example_limit": "достигнут лимит примеров",
            "time_limit": "достигнут лимит времени",
            "stopped": "остановлено пользователем",
            "fishing_stagnation": "«Ловля» обнаружила застой",
            "fishing_quality_degradation": "«Ловля» обнаружила ухудшение качества ответов",
        }
        self.time_status.setText(f"Завершено: {status_labels.get(status, status)}  •  {self._clock(result.get('elapsed', 0))}")
        self.stat_examples.setText(f"{result.get('examples_seen', 0):,}")
        self._log(f"Обучение завершено: {status}; примеров: {result.get('examples_seen', 0):,}; параметров: {result.get('parameters', 0):,}")
        best_value = result.get("best_val_loss", float("nan"))
        best_text = f"{best_value:.5f}" if math.isfinite(float(best_value)) else "нет отдельной validation-выборки"
        fishing_quality = result.get("fishing_best_quality")
        metric_text = (
            f"BEST quality score: {float(fishing_quality):.2f}/100"
            if fishing_quality is not None else f"BEST validation loss: {best_text}"
        )
        QMessageBox.information(self, "Обучение завершено",
                                f"Статус: {status_labels.get(status, status)}\nОбработано примеров: {result.get('examples_seen', 0):,}\n"
                                f"Параметров: {result.get('parameters', 0):,}\n{metric_text}")

    def _refresh_checkpoint_state(self):
        last_path = MODEL_DIR / "LAST.pt"
        best_path = MODEL_DIR / "BEST.pt"
        last = last_path.exists()
        best = best_path.exists()
        idle = not (self.worker and self.worker.isRunning())
        self.resume_button.setEnabled(last and idle)
        self.resume_best_button.setEnabled(best and idle)
        self.checkpoint_info.setText(
            f"BEST: {'есть' if best else 'нет'}  •  LAST: {'есть' if last else 'нет'}\n"
            f"Папка моделей: {MODEL_DIR}\n"
            "Контрольные точки записываются атомарно. BEST выбирается по метрике активного режима обучения."
        )
        if not self.loaded_checkpoint_path:
            self.model_status.setText("Мозг: не загружен")
            self.checkpoint_info.setText(
                f"Доступные файлы обучения: BEST {'есть' if best else 'нет'} · "
                f"LAST {'есть' if last else 'нет'}\nПапка: {MODEL_DIR}\n"
                "Наличие checkpoint не означает, что мозг уже загружен."
            )
        if hasattr(self, "export_button"):
            self._update_export_availability()

    def _update_export_availability(self):
        if not hasattr(self, "export_button"):
            return
        source = MODEL_DIR / f"{self.export_source_combo.currentData()}.pt"
        idle = not (self.worker and self.worker.isRunning())
        self.export_button.setEnabled(idle and source.is_file())

    def _update_export_filename(self):
        current = self.export_filename_edit.text().strip()
        known_defaults = {"MiniGPT-BEST.pt", "MiniGPT-LAST.pt"}
        if not current or current in known_defaults:
            self.export_filename_edit.setText(f"MiniGPT-{self.export_source_combo.currentData()}.pt")

    def _browse_export_folder(self):
        current = self.export_folder_edit.text().strip() or str(Path.home() / "Downloads")
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта", current)
        if folder:
            resolved = str(Path(folder).resolve())
            self.export_folder_edit.setText(resolved)
            self.settings_store.setValue("export/folder", resolved)

    def _export_checkpoint(self):
        source_name = self.export_source_combo.currentData()
        source = MODEL_DIR / f"{source_name}.pt"
        if not source.is_file():
            QMessageBox.information(
                self, "Checkpoint не найден",
                f"Файл {source_name}.pt ещё не создан. Сначала обучи модель."
            )
            return

        filename = self.export_filename_edit.text().strip()
        if not filename:
            QMessageBox.information(self, "Нужно имя файла", "Введи имя экспортируемого файла.")
            return
        if Path(filename).name != filename or filename in {".", ".."}:
            QMessageBox.warning(self, "Некорректное имя", "Укажи только имя файла без пути к папке.")
            return
        if Path(filename).suffix.lower() != ".pt":
            filename += ".pt"

        folder = Path(self.export_folder_edit.text().strip() or (Path.home() / "Downloads")).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            destination = (folder / filename).resolve()
            if destination == source.resolve():
                QMessageBox.information(
                    self, "Это исходный файл",
                    "Выбери другое имя или папку: экспорт должен создавать отдельную копию."
                )
                return
            if destination.exists():
                answer = QMessageBox.question(
                    self, "Файл уже существует",
                    f"{destination.name} уже существует. Перезаписать экспортированную копию?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            shutil.copy2(source, destination)
            self.settings_store.setValue("export/folder", str(folder.resolve()))
            self.export_folder_edit.setText(str(folder.resolve()))
            self._log(f"Экспортирована копия {source_name}: {destination}")
            QMessageBox.information(
                self, "Экспорт завершён",
                f"Копия {source_name}.pt сохранена:\n{destination}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка экспорта", f"Не удалось сохранить checkpoint:\n{exc}")

    def _inspect_checkpoint(self, path: Path):
        self.brain_verified = False
        self.generate_button.setEnabled(False)
        self.check_brain_btn.setEnabled(False)
        self.loaded_model = None
        self.loaded_checkpoint_path = None
        if not path.is_file():
            QMessageBox.information(self, "Нет файла", f"Не найден файл: {path}")
            return
        try:
            _model, payload = load_checkpoint(path, torch.device("cpu"))
            self.loaded_model = _model
            self._loaded_vocab = payload.get("vocab", [])
            self.loaded_checkpoint_path = path.resolve()
            self.brain_verified = False
            self.check_brain_btn.setEnabled(True)
            cfg = payload["config"]
            state = payload.get("state", {})
            parameters = sum(p.numel() for p in _model.parameters())
            self.brain_file_label.setText(str(path.resolve()))
            self.brain_check_result.setText("Файл загружен. Проверка ещё не выполнена.")
            self.checkpoint_info.setText(
                f"Архитектура: Causal Transformer\n"
                f"Словарь: {len(payload['vocab']):,} токенов\n"
                f"Контекст: {cfg['context_size']}\nПараметров: {parameters:,}\n"
                f"Эпоха: {state.get('epoch', 0)}\n"
                f"Примеров обучения: {state.get('examples_seen', 0):,}"
            )
            self.model_status.setText(f"Мозг: загружен · {path.name}")
            self._update_prompt_context_usage()
            self._log(f"Загружен мозг: {path.name}. Ожидает проверки.")
        except Exception as exc:
            self.loaded_model = None
            self.loaded_checkpoint_path = None
            self.brain_verified = False
            self.check_brain_btn.setEnabled(False)
            self.brain_file_label.setText("Файл не загружен")
            self.brain_check_result.setText(f"Ошибка загрузки: {exc}")
            self.model_status.setText("Мозг: ошибка загрузки")
            QMessageBox.warning(self, "Ошибка загрузки мозга", str(exc))

    def _check_loaded_brain(self):
        if self.loaded_model is None or self.loaded_checkpoint_path is None:
            QMessageBox.information(self, "Нет мозга", "Сначала загрузи файл мозга.")
            return
        try:
            model = self.loaded_model
            path = self.loaded_checkpoint_path
            if not path.is_file():
                raise FileNotFoundError(f"Файл больше не существует: {path}")
            if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
                raise ValueError("В весах обнаружены NaN или Inf.")
            vocab_size = len(getattr(self, "_loaded_vocab", []))
            if vocab_size and vocab_size != model.config.vocab_size:
                raise ValueError("Размер словаря не совпадает с конфигурацией модели.")
            if model.parameter_count() <= 0:
                raise ValueError("В модели нет обучаемых параметров.")
            self.brain_verified = True
            self.brain_check_result.setText(
                "Проверка пройдена: файл читается, веса конечны, архитектура загружена. "
                "Мозг готов к тестированию."
            )
            self.model_status.setText(f"Мозг: проверен · {path.name}")
            self._log(f"Проверка мозга пройдена: {path.name}.")
            self.generate_button.setEnabled(True)
        except Exception as exc:
            self.brain_verified = False
            self.brain_check_result.setText(f"Проверка не пройдена: {exc}")
            self.model_status.setText("Мозг: проверка не пройдена")
            self.generate_button.setEnabled(False)
            QMessageBox.warning(self, "Проверка мозга", str(exc))

    def _open_checkpoint(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать мозг Non's MiniGPT", str(MODEL_DIR),
            "Мозг Non's MiniGPT (*.pt)"
        )
        if path:
            self._inspect_checkpoint(Path(path))

    def _save_system_prompt(self):
        self.settings_store.setValue(
            "generation/system_prompt", self.system_prompt_edit.toPlainText()
        )

    def _update_prompt_context_usage(self):
        if not hasattr(self, "context_usage_label"):
            return
        context_size = (
            self.loaded_model.config.context_size
            if self.loaded_model is not None
            else self.context_spin.value()
        )
        question_tokens = len(tokenize(self.prompt_edit.toPlainText().strip()))
        instruction_tokens = len(tokenize(self.system_prompt_edit.toPlainText().strip()))
        question_capacity = max(0, context_size - 2)
        used_question = min(question_tokens, question_capacity)
        dropped_question = max(0, question_tokens - used_question)
        available_for_instruction = max(0, context_size - used_question - 2)
        used_instruction = min(instruction_tokens, available_for_instruction)
        dropped_instruction = max(0, instruction_tokens - used_instruction)
        remaining = max(0, context_size - used_question - used_instruction - 2)
        self.context_usage_label.setText(
            f"Контекст: {context_size} токенов · вопрос: {used_question}/{question_tokens} · "
            f"инструкция: {used_instruction}/{instruction_tokens} · свободно: {remaining}"
            + (f" · обрезка вопроса: {dropped_question}" if dropped_question else "")
            + (f" · обрезка инструкции: {dropped_instruction}" if dropped_instruction else "")
        )

    def _generate(self):
        checkpoint = self.loaded_checkpoint_path
        if not self.brain_verified or self.loaded_model is None or checkpoint is None:
            QMessageBox.information(
                self, "Мозг не готов",
                "Перейди во вкладку «Мозг», загрузи файл и нажми «Проверить мозг»."
            )
            self.tabs.setCurrentIndex(0)
            return
        if not checkpoint.is_file():
            QMessageBox.warning(self, "Файл мозга не найден", "Загрузи мозг заново.")
            self.brain_verified = False
            return
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            return
        self.generate_button.setEnabled(False)
        self.like_button.setEnabled(False)
        self.dislike_button.setEnabled(False)
        self.answer_box.setPlainText("Генерация…")
        self.last_prompt = prompt
        self.last_generation_checkpoint = str(checkpoint)
        system_prompt = self.system_prompt_edit.toPlainText().strip()
        self.settings_store.setValue("generation/system_prompt", system_prompt)
        generation_settings = {
            "temperature": self.temperature_spin.value(),
            "repetition_penalty": self.repeat_penalty_spin.value(),
            "repetition_window": self.repeat_window_spin.value(),
            "no_repeat_ngram_size": self.ngram_spin.value(),
            "top_p": self.top_p_spin.value(),
        }
        self.settings_store.setValue("generation/temperature", self.temperature_spin.value())
        confidence_threshold = self.confidence_threshold_spin.value()
        self.settings_store.setValue("generation/uncertainty_threshold", confidence_threshold)
        self.last_generation_settings = dict(generation_settings)
        self.last_generation_settings["uncertainty_threshold"] = confidence_threshold
        smart_enabled = self.smart_generation_check.isChecked()
        candidate_count = 7 if smart_enabled else 1
        self.settings_store.setValue("generation/smart_enabled", smart_enabled)
        self.settings_store.setValue("generation/smart_candidates", self.smart_candidates_spin.value())
        self.last_generation_settings["smart_generation"] = smart_enabled
        self.last_generation_settings["candidate_count"] = candidate_count
        self.generator = GenerateWorker(
            str(checkpoint), prompt, system_prompt, generation_settings,
            uncertainty_threshold=confidence_threshold,
            candidate_count=candidate_count,
        )
        self.generator.done.connect(self._generation_done)
        self.generator.failed.connect(self._generation_failed)
        self.generator.start()

    def _generation_done(self, text: str, confidence: float, abstained: bool,
                         candidate_note: str = ""):
        self.generate_button.setEnabled(True)
        self.last_answer = text.strip()
        self.answer_box.setPlainText(text)
        self.last_generation_settings["generation_confidence"] = round(float(confidence), 4)
        self.last_generation_settings["abstained"] = bool(abstained)
        state = " · ответ остановлен из-за неопределённости или нехватки контекста" if abstained else ""
        self.confidence_status.setText(
            f"Эвристическая уверенность генерации: {confidence * 100:.1f}%{state}. "
            "Это не вероятность фактической правильности."
            + (f"\n{candidate_note}" if candidate_note else "")
        )
        can_rate = bool(self.last_prompt and self.last_answer)
        self.like_button.setEnabled(can_rate)
        self.dislike_button.setEnabled(can_rate)

    def _generation_failed(self, message: str):
        self.generate_button.setEnabled(True)
        self.like_button.setEnabled(False)
        self.dislike_button.setEnabled(False)
        self.answer_box.setPlainText(message)
        self.confidence_status.setText("Не удалось оценить уверенность из-за ошибки генерации.")

    def _rate_answer(self, rating: int):
        if not self.last_prompt or not self.last_answer:
            return
        try:
            self.quality_memory.add_feedback(
                self.last_prompt, self.last_answer, rating,
                checkpoint=Path(self.last_generation_checkpoint).name,
                generation_settings=self.last_generation_settings,
            )
            self.like_button.setEnabled(False)
            self.dislike_button.setEnabled(False)
            total = self.quality_memory.count()
            label = "хороший" if rating > 0 else "плохой"
            self.quality_memory_status.setText(
                f"Quality Memory: {total:,} оценок. Последний ответ отмечен как {label}."
            )
            self._log(f"Оценка ответа сохранена в Quality Memory: {label}. Всего оценок: {total:,}.")
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить оценку", str(exc))

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            answer = QMessageBox.question(self, "Обучение выполняется",
                "Обучение ещё работает. Запросить безопасную остановку и закрыть приложение?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.stop()
            self.worker.wait(30000)
            if self.worker.isRunning():
                QMessageBox.warning(self, "Подождите", "Текущий пакет ещё выполняется. Дождись сохранения LAST.")
                event.ignore()
                return
        if self.generator and self.generator.isRunning():
            self.generator.wait(5000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
