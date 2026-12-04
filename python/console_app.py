#!/usr/bin/env python3
"""PySide6 terminal-style desktop application for ScratchAiLearnAddition Brain Lab."""
from __future__ import annotations

import copy
import gc
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QSlider, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QTextBrowser,
    QTextEdit, QVBoxLayout, QWidget, QAbstractItemView,
)

from brain_engine import (
    DEFAULT_CASES, MAX_PARAMS, MAX_VOCAB, BrainRuntime, collect_dataset_paths,
    create_brain, extend_vocab, iter_records, load_brain, normalize_record,
    parameter_count, preference_update, apply_preferences, strip_emoji,
    record_text, tokenize, validation_record, train_model, train_correction,
    run_cases, save_brain, analyze_text, preference_self_test,
)

APP_DIR = Path(os.getenv("APPDATA", Path.home())) / "ScratchAiLearnAddition"
APP_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = APP_DIR / "desktop-settings.json"
MEMORY_RECORDS_FILE = APP_DIR / "memory-records.json"
AUTOSAVE_FILE = APP_DIR / "autosave-brain.json"
DEFAULT_BRAIN_FILE = APP_DIR / "brainlab-current.json"

STYLE = """
QWidget { background: #070b09; color: #b9cbbb; font-family: Consolas, "Cascadia Mono", monospace; font-size: 10pt; }
QMainWindow, QTabWidget::pane { background: #070b09; border: 1px solid #1d3227; }
QTabBar::tab { background: #0c1510; color: #72917e; padding: 9px 15px; border: 1px solid #1d3227; margin-right: 3px; }
QTabBar::tab:selected { color: #d8f6df; background: #13231a; border-bottom: 2px solid #54d487; }
QPushButton { background: #102019; color: #c9ead2; border: 1px solid #315642; padding: 7px 11px; border-radius: 3px; }
QPushButton:hover { background: #183526; border-color: #58a875; }
QPushButton:disabled { color: #506357; background: #0b110d; border-color: #1d2a21; }
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
  background: #050806; color: #d7e9dc; border: 1px solid #294333; padding: 6px; selection-background-color: #285d3d;
}
QComboBox QAbstractItemView { background: #0b140e; selection-background-color: #1d5032; }
QGroupBox { border: 1px solid #254331; margin-top: 12px; padding: 10px; color: #7fbd91; }
QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 5px; }
QLabel#muted { color: #698574; }
QLabel#green { color: #62d58d; }
QLabel#amber { color: #e5bb60; }
QLabel#red { color: #f07b75; }
QProgressBar { border: 1px solid #315642; background: #060a07; color: #c6f2d2; text-align: center; min-height: 18px; }
QProgressBar::chunk { background: #23613c; }
QSlider::groove:horizontal { height: 5px; background: #20382a; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #3d9a61; border-radius: 2px; }
QSlider::add-page:horizontal { background: #132219; border-radius: 2px; }
QSlider::handle:horizontal { background: #8be0a5; border: 1px solid #4b9b66; width: 14px; margin: -5px 0; border-radius: 7px; }
QTableWidget { background: #080e0a; alternate-background-color: #0b130d; gridline-color: #1a2e21; selection-background-color: #1b4930; }
QHeaderView::section { background: #101c14; color: #8db79a; padding: 6px; border: 1px solid #1d3227; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 14px; height: 14px; }
QCheckBox::indicator:unchecked { border: 1px solid #42624d; background: #080e0a; }
QCheckBox::indicator:checked { border: 1px solid #61c984; background: #24653c; }
QScrollBar:vertical { width: 10px; background: #080e0a; }
QScrollBar::handle:vertical { background: #315642; min-height: 25px; }
QSplitter::handle { background: #1d3227; }
"""

def label(text: str, object_name: str = "") -> QLabel:
    w = QLabel(text)
    if object_name:
        w.setObjectName(object_name)
    w.setWordWrap(True)
    return w


def button(text: str, callback: Callable, primary: bool = False) -> QPushButton:
    w = QPushButton(text)
    if primary:
        w.setStyleSheet("QPushButton { color:#e4ffea; border:1px solid #48a66b; background:#123c25; font-weight:bold; } QPushButton:hover { background:#1b5734; }")
    w.clicked.connect(callback)
    return w


def spin(value: int, minimum: int, maximum: int, step: int = 1) -> QSpinBox:
    w = QSpinBox()
    w.setRange(minimum, maximum)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def double_spin(value: float, minimum: float, maximum: float, decimals: int = 5, step: float = 0.0005) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(minimum, maximum)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def slider_spin_control(control: QSpinBox, minimum: int, maximum: int, step: int = 1) -> QWidget:
    """Native Qt slider linked to its numeric spin box, with visible min/max bounds."""
    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(2)

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(9)

    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, max(1, (maximum - minimum) // step))
    slider.setSingleStep(1)
    slider.setPageStep(max(1, slider.maximum() // 10))
    slider.setValue(round((control.value() - minimum) / step))
    slider.setMinimumWidth(120)
    slider.setToolTip(f"Диапазон: {minimum} – {maximum}")

    control.setMinimumWidth(78)
    control.setToolTip(f"Можно ввести значение вручную. Допустимый диапазон: {minimum} – {maximum}.")
    control.valueChanged.connect(lambda value: slider.setValue(round((value - minimum) / step)))
    slider.valueChanged.connect(lambda tick: control.setValue(minimum + tick * step))

    row.addWidget(control)
    row.addWidget(slider, 1)
    outer.addLayout(row)

    bounds = QHBoxLayout()
    bounds.setContentsMargins(2, 0, 2, 0)
    low_label = QLabel(f"МИН. {minimum}")
    high_label = QLabel(f"МАКС. {maximum}")
    low_label.setObjectName("muted")
    high_label.setObjectName("muted")
    low_label.setStyleSheet("font-size:8pt;")
    high_label.setStyleSheet("font-size:8pt;")
    bounds.addWidget(low_label)
    bounds.addStretch(1)
    bounds.addWidget(high_label)
    outer.addLayout(bounds)
    return container


class FunctionThread(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    message = Signal(str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            result = self.fn(lambda text: self.message.emit(str(text)))
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class TrainingThread(QThread):
    event = Signal(object)
    failed = Signal(str)
    completed = Signal(object)

    def __init__(self, brain: dict, paths: list[Path], records: list[dict], config: dict, cases: list[dict], parent=None):
        super().__init__(parent)
        # Share the Brain object: deep-copying millions of Python floats and Adam moments doubles RAM.
        self.brain = brain
        self.paths = list(paths)
        self.records = list(records)
        self.config = dict(config)
        self.cases = copy.deepcopy(cases)
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            result = train_model(self.brain, self.paths, self.records, self.config,
                                 self.stop_event, lambda item: self.event.emit(item), self.cases)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class TerminalChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.values: list[float] = []
        self.validation: list[float] = []

    def set_values(self, values: list[float], validation: Optional[list[float]] = None):
        self.values = values[-300:]
        self.validation = (validation or [])[-300:]
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#050906"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(38, 12, -12, -26)
        painter.setPen(QPen(QColor("#1b3324"), 1))
        for i in range(5):
            y = rect.top() + i * rect.height() / 4
            painter.drawLine(rect.left(), int(y), rect.right(), int(y))
        all_values = [v for v in self.values + self.validation if v is not None and v >= 0]
        if not all_values:
            painter.setPen(QColor("#607969"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "loss появится после первого пакета")
            painter.end()
            return
        low = min(all_values)
        high = max(all_values)
        if high - low < 1e-6:
            high = low + 1.0

        def plot(series: list[float], color: str, width: float):
            if len(series) < 2:
                return
            pen = QPen(QColor(color), width)
            painter.setPen(pen)
            points = []
            for i, value in enumerate(series):
                x = rect.left() + i * rect.width() / max(1, len(series) - 1)
                y = rect.bottom() - (value - low) / (high - low) * rect.height()
                points.append((int(x), int(y)))
            for first, second in zip(points, points[1:]):
                painter.drawLine(first[0], first[1], second[0], second[1])

        plot(self.values, "#67d58d", 2)
        plot(self.validation, "#e6b85c", 2)
        painter.setPen(QColor("#789582"))
        painter.drawText(2, rect.top() + 8, f"{high:.3f}")
        painter.drawText(2, rect.bottom(), f"{low:.3f}")
        painter.drawText(rect.left(), self.height() - 5, "TRAIN  — зелёный      VALIDATION  — янтарный")
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BRAIN LAB // PYTORCH CONSOLE")
        self.resize(1420, 920)
        self.brain: Optional[dict] = None
        self.runtime: Optional[BrainRuntime] = None
        self.dataset_paths: list[Path] = []
        self.records: list[dict] = []
        self.prepared: Optional[dict] = None
        self.cases = copy.deepcopy(DEFAULT_CASES)
        self.case_history: list[dict] = []
        self.chat_history: list[tuple[str, str]] = []
        self.profile = {"preferences": {}, "pending": {}}
        self.saved_controls = {}
        self.worker: Optional[TrainingThread] = None
        self.job: Optional[FunctionThread] = None
        self.chat_job: Optional[FunctionThread] = None
        self.brain_path: Optional[Path] = None
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.last_result: Optional[dict] = None
        self._load_settings()
        self._build_ui()
        self._apply_ui_settings()
        self._restore_autosave_prompt()
        self._refresh_all()
        self.log("BRAIN LAB DESKTOP готов. Ядро: PyTorch · интерфейс: PySide6.")
        self.log(f"Рабочая папка: {APP_DIR}")

    def _load_settings(self):
        if SETTINGS_FILE.is_file():
            try:
                data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                self.profile = data.get("profile", self.profile)
                self.case_history = data.get("case_history", [])
                self.cases = data.get("cases", self.cases)
                self.saved_controls = data.get("controls", {})
                self.dataset_paths = [Path(p) for p in data.get("dataset_paths", []) if Path(p).exists()]
            except Exception:
                pass
        if MEMORY_RECORDS_FILE.is_file():
            try:
                raw_records = json.loads(MEMORY_RECORDS_FILE.read_text(encoding="utf-8"))
                self.records = [record for item in raw_records if (record := normalize_record(item))]
            except Exception:
                self.records = []

    def _apply_ui_settings(self):
        saved = self.saved_controls
        if not saved:
            self._refresh_records()
            self._refresh_data()
            return
        combos = {
            "architecture": self.arch_combo, "train_mode": self.train_mode,
            "device": self.device_combo, "chat_mode": self.chat_mode,
        }
        for key, widget in combos.items():
            if key in saved:
                index = widget.findData(saved[key])
                if index >= 0:
                    widget.setCurrentIndex(index)
        values = {
            "embedding": self.emb_spin, "hidden": self.hidden_spin, "context": self.context_spin,
            "heads": self.heads_spin, "blocks": self.blocks_spin, "layers": self.layers_spin,
            "lr": self.lr_spin, "minutes": self.minutes_spin, "batch": self.batch_spin,
            "max_examples": self.max_examples_spin, "eval_every": self.eval_every_spin,
            "patience": self.patience_spin, "min_delta": self.min_delta_spin,
            "target_score": self.target_score_spin, "pass_threshold": self.pass_threshold_spin,
            "loader_workers": self.loader_workers_spin, "drill_probability": self.drill_probability_spin,
            "temperature": self.chat_temperature_spin, "top_k": self.chat_topk_spin,
            "repetition_penalty": self.chat_repetition_spin, "think_candidates": self.chat_think_candidates_spin,
        }
        for key, widget in values.items():
            if key in saved:
                widget.setValue(saved[key])
        checks = {
            "mixed_precision": self.mixed_precision_check, "extend_vocab": self.extend_vocab_check,
            "early_stop": self.early_stop_check, "adaptive_lr": self.adaptive_lr_check,
            "drill": self.drill_check, "chat_emoji": self.chat_emoji_check,
            "adaptive_chat": self.adaptive_check,
        }
        for key, widget in checks.items():
            if key in saved:
                widget.setChecked(bool(saved[key]))
        self._refresh_records()
        self._refresh_data()

    def _save_memory_records(self):
        try:
            MEMORY_RECORDS_FILE.write_text(json.dumps(self.records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except Exception as exc:
            self.log(f"Не удалось сохранить записи в памяти: {exc}")

    def _save_settings(self):
        controls = {}
        if hasattr(self, "arch_combo"):
            combos = {"architecture": self.arch_combo, "train_mode": self.train_mode, "device": self.device_combo, "chat_mode": self.chat_mode}
            controls.update({key: widget.currentData() for key, widget in combos.items()})
            values = {
                "embedding": self.emb_spin, "hidden": self.hidden_spin, "context": self.context_spin,
                "heads": self.heads_spin, "blocks": self.blocks_spin, "layers": self.layers_spin,
                "lr": self.lr_spin, "minutes": self.minutes_spin, "batch": self.batch_spin,
                "max_examples": self.max_examples_spin, "eval_every": self.eval_every_spin,
                "patience": self.patience_spin, "min_delta": self.min_delta_spin,
                "target_score": self.target_score_spin, "pass_threshold": self.pass_threshold_spin,
                "loader_workers": self.loader_workers_spin, "drill_probability": self.drill_probability_spin,
                "temperature": self.chat_temperature_spin, "top_k": self.chat_topk_spin,
                "repetition_penalty": self.chat_repetition_spin, "think_candidates": self.chat_think_candidates_spin,
            }
            controls.update({key: widget.value() for key, widget in values.items()})
            checks = {
                "mixed_precision": self.mixed_precision_check, "extend_vocab": self.extend_vocab_check,
                "early_stop": self.early_stop_check, "adaptive_lr": self.adaptive_lr_check,
                "drill": self.drill_check, "chat_emoji": self.chat_emoji_check,
                "adaptive_chat": self.adaptive_check,
            }
            controls.update({key: widget.isChecked() for key, widget in checks.items()})
        data = {"profile": self.profile, "case_history": self.case_history[-50:], "cases": self.cases,
                "controls": controls, "dataset_paths": [str(p) for p in self.dataset_paths if p.exists()]}
        SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _restore_autosave_prompt(self):
        if not AUTOSAVE_FILE.is_file():
            return
        answer = QMessageBox.question(self, "Локальное автосохранение",
            "Найден последний autosave-brain.json. Восстановить его?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self.brain = load_brain(AUTOSAVE_FILE)
                self.brain_path = AUTOSAVE_FILE
                self._rebuild_runtime()
                self.log("Восстановлено локальное автосохранение.")
            except Exception as exc:
                QMessageBox.warning(self, "Не удалось восстановить", str(exc))

    def _build_ui(self):
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(8)

        header = QHBoxLayout()
        title = label("BRAIN LAB  /  PYTORCH CONSOLE", "green")
        title.setStyleSheet("font-size:16pt; font-weight:bold; letter-spacing:2px;")
        self.status_label = label("● OFFLINE / мозг не загружен", "amber")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(title, 1)
        header.addWidget(self.status_label)
        outer.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._page_console(), "КОНСОЛЬ")
        self.tabs.addTab(self._page_brain(), "МОЗГ")
        self.tabs.addTab(self._page_data(), "ДАТАСЕТ")
        self.tabs.addTab(self._page_train(), "ОБУЧЕНИЕ")
        self.tabs.addTab(self._page_chat(), "ЧАТ")
        self.tabs.addTab(self._page_analyzer(), "АНАЛИЗ")
        self.tabs.addTab(self._page_eval(), "EVAL")
        outer.addWidget(self.tabs, 1)

        bottom = QGroupBox("SYSTEM LOG  /  СИСТЕМНЫЙ ВЫВОД")
        bottom_layout = QVBoxLayout(bottom)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(3000)
        self.console.setMinimumHeight(130)
        self.console.setFont(QFont("Consolas", 9))
        bottom_layout.addWidget(self.console)
        outer.addWidget(bottom)
        self.setCentralWidget(central)
        self.setStyleSheet(STYLE)

    def _page_console(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = label(
            "LOCAL LANGUAGE MODEL WORKSPACE\n"
            "Brain formats v1–v5  |  PyTorch training  |  streaming corpus reader\n"
            "Модель выполняется локально. Датасеты не отправляются в облако.",
            "green")
        intro.setStyleSheet("padding:15px; border:1px solid #28523a; background:#0a140d; font-size:11pt;")
        layout.addWidget(intro)
        grid = QGridLayout()
        self.overview_brain = label("BRAIN: не загружен", "amber")
        self.overview_arch = label("ARCH: —", "muted")
        self.overview_vocab = label("VOCAB: —", "muted")
        self.overview_params = label("PARAMETERS: —", "muted")
        self.overview_steps = label("OPTIMIZER STEPS: —", "muted")
        self.overview_data = label("DATASET: не выбран", "muted")
        for i, widget in enumerate((self.overview_brain, self.overview_arch, self.overview_vocab,
                                    self.overview_params, self.overview_steps, self.overview_data)):
            widget.setStyleSheet("padding:12px; border:1px solid #1b3826; background:#09110c;")
            grid.addWidget(widget, i // 2, i % 2)
        layout.addLayout(grid)
        row = QHBoxLayout()
        row.addWidget(button("ОТКРЫТЬ МОЗГ", lambda: self.tabs.setCurrentIndex(1)))
        row.addWidget(button("ВЫБРАТЬ ДАТАСЕТ", lambda: self.tabs.setCurrentIndex(2)))
        row.addWidget(button("ПЕРЕЙТИ К ОБУЧЕНИЮ", lambda: self.tabs.setCurrentIndex(3), True))
        row.addWidget(button("БЫСТРЫЙ ДЕМО-СТАРТ", self.quick_start, True))
        layout.addLayout(row)
        note = label(
            "Рабочий порядок:\n"
            "1) Создай новую модель или открой Brain JSON.\n"
            "2) Выбери папку/файлы датасета или импортируй небольшие записи.\n"
            "3) Подготовь словарь, затем запускай Manual / Auto / Smart.\n"
            "4) Проверяй модель в чате и на вкладке Eval.\n"
            "5) Brain JSON хранит веса и Adam state; локальный autosave лежит отдельно от репозитория.",
            "muted")
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _page_brain(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        file_group = QGroupBox("BRAIN FILE  /  ИМПОРТ И ЭКСПОРТ")
        file_layout = QHBoxLayout(file_group)
        file_layout.addWidget(button("ОТКРЫТЬ JSON", self.open_brain))
        file_layout.addWidget(button("СОХРАНИТЬ JSON", self.save_brain_dialog))
        file_layout.addWidget(button("СОХРАНИТЬ КАК…", self.save_brain_as))
        file_layout.addWidget(button("ВОССТАНОВИТЬ AUTOSAVE", self.restore_autosave))
        layout.addWidget(file_group)

        create_group = QGroupBox("CREATE NEW BRAIN  /  СОЗДАНИЕ С НУЛЯ")
        form = QGridLayout(create_group)
        self.arch_combo = QComboBox()
        self.arch_combo.addItem("MLP v3 · deep (Brain v4)", "mlp")
        self.arch_combo.addItem("Transformer v3 · 1 head (Brain v3)", "transformer-v3")
        self.arch_combo.addItem("Transformer v4 · multi-head (Brain v5)", "transformer-v4")
        self.emb_spin = spin(32, 4, 256, 4)
        self.hidden_spin = spin(128, 8, 512, 8)
        self.context_spin = spin(24, 1, 64, 1)
        self.heads_spin = spin(4, 1, 8, 1)
        self.blocks_spin = spin(2, 1, 4, 1)
        self.layers_spin = spin(3, 2, 6, 1)
        form.addWidget(label("АРХИТЕКТУРА"), 0, 0); form.addWidget(self.arch_combo, 0, 1)
        form.addWidget(label("EMBEDDING"), 0, 2)
        form.addWidget(slider_spin_control(self.emb_spin, 4, 256, 4), 0, 3)
        form.addWidget(label("HIDDEN / FFN"), 1, 0)
        form.addWidget(slider_spin_control(self.hidden_spin, 8, 512, 8), 1, 1)
        form.addWidget(label("CONTEXT"), 1, 2)
        form.addWidget(slider_spin_control(self.context_spin, 1, 64, 1), 1, 3)
        form.addWidget(label("ATTENTION HEADS"), 2, 0)
        form.addWidget(slider_spin_control(self.heads_spin, 1, 8, 1), 2, 1)
        form.addWidget(label("TRANSFORMER BLOCKS"), 2, 2)
        form.addWidget(slider_spin_control(self.blocks_spin, 1, 4, 1), 2, 3)
        form.addWidget(label("MLP LAYERS"), 3, 0)
        form.addWidget(slider_spin_control(self.layers_spin, 2, 6, 1), 3, 1)
        form.addWidget(button("СОЗДАТЬ МОЗГ ИЗ ВЫБРАННЫХ ДАННЫХ", self.create_new_brain, True), 4, 0, 1, 4)
        self.create_hint = label("Словарь будет собран потоковым сканированием файлов. Веса и токенизатор создаются заново.", "muted")
        form.addWidget(self.create_hint, 5, 0, 1, 4)
        layout.addWidget(create_group)

        info_group = QGroupBox("CURRENT MODEL  /  ТЕКУЩАЯ МОДЕЛЬ")
        info = QGridLayout(info_group)
        self.model_info = label("Нет загруженной модели.", "amber")
        self.system_prompt = QTextEdit()
        self.system_prompt.setPlaceholderText("System prompt модели (необязательно)")
        self.system_prompt.setMaximumHeight(80)
        info.addWidget(self.model_info, 0, 0, 1, 4)
        info.addWidget(label("SYSTEM PROMPT"), 1, 0)
        info.addWidget(self.system_prompt, 1, 1, 1, 3)
        info.addWidget(button("ПРИМЕНИТЬ SYSTEM PROMPT", self.apply_system_prompt), 2, 0, 1, 2)
        info.addWidget(button("СКАЧАТЬ ТЕКУЩИЙ BRAIN", self.save_brain_dialog), 2, 2, 1, 2)
        layout.addWidget(info_group)
        layout.addStretch(1)
        return page

    def _page_data(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        source_group = QGroupBox("CORPUS SOURCE  /  ПОТОКОВЫЙ ИМПОРТ С ДИСКА")
        source = QHBoxLayout(source_group)
        source.addWidget(button("ВЫБРАТЬ ПАПКУ", self.select_folder))
        source.addWidget(button("ДОБАВИТЬ ФАЙЛЫ", self.select_files))
        source.addWidget(button("УБРАТЬ ВСЕ ПУТИ", self.clear_paths))
        source.addWidget(button("ИМПОРТ В ПАМЯТЬ", self.import_dataset_file))
        source.addWidget(button("ЭТАЛОНЫ ИЗ Q&A", self.pick_cases_from_data))
        source.addWidget(button("ЭКСПОРТ ЗАПИСЕЙ", self.export_records))
        source.addWidget(button("ОЧИСТИТЬ ЗАПИСИ", self.clear_records))
        layout.addWidget(source_group)
        self.dataset_summary = label("Файлы не выбраны. Для крупных корпусов используй папку — записи будут читаться потоком.", "muted")
        layout.addWidget(self.dataset_summary)
        self.paths_view = QPlainTextEdit()
        self.paths_view.setReadOnly(True)
        self.paths_view.setMaximumHeight(74)
        self.paths_view.setPlaceholderText("Сюда будут выведены выбранные файлы")
        layout.addWidget(self.paths_view)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        manual = QGroupBox("MANUAL RECORD  /  ДОБАВИТЬ ЗАПИСЬ")
        mf = QVBoxLayout(manual)
        self.record_type = QComboBox()
        self.record_type.addItem("Q&A · вопрос → ответ", "qa")
        self.record_type.addItem("TEXT · продолжение текста", "text")
        self.record_type.addItem("EDGE · сложная ситуация", "edge")
        self.record_user = QLineEdit()
        self.record_user.setPlaceholderText("Текст пользователя / вопрос")
        self.record_answer = QTextEdit()
        self.record_answer.setPlaceholderText("Текст ответа ассистента или самостоятельный текст")
        self.record_answer.setMaximumHeight(110)
        self.record_weight = double_spin(1.0, 0.25, 5.0, 2, 0.25)
        mf.addWidget(self.record_type)
        mf.addWidget(self.record_user)
        mf.addWidget(self.record_answer)
        weight_row = QHBoxLayout()
        weight_row.addWidget(label("WEIGHT ×"))
        weight_row.addWidget(self.record_weight)
        mf.addLayout(weight_row)
        mf.addWidget(button("ДОБАВИТЬ В ДАТАСЕТ", self.add_manual_record, True))
        mf.addStretch(1)

        self.records_table = QTableWidget(0, 4)
        self.records_table.setHorizontalHeaderLabels(["ТИП", "USER / TEXT", "ASSISTANT", "WEIGHT"])
        self.records_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.records_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.records_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.records_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.records_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.records_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.records_table.setAlternatingRowColors(True)
        self.records_table.setMaximumHeight(280)
        records_panel = QGroupBox(f"IN-MEMORY RECORDS")
        rp = QVBoxLayout(records_panel)
        rp.addWidget(self.records_table)
        rp.addWidget(button("УДАЛИТЬ ВЫБРАННЫЕ ЗАПИСИ", self.remove_selected_records))
        splitter.addWidget(manual)
        splitter.addWidget(records_panel)
        splitter.setSizes([360, 900])
        layout.addWidget(splitter, 1)

        prep_row = QHBoxLayout()
        prep_row.addWidget(button("СКАНИРОВАТЬ / ПОДГОТОВИТЬ СЛОВАРЬ", self.prepare_dataset, True))
        self.prep_summary = label("Подготовка ещё не выполнялась.", "amber")
        prep_row.addWidget(self.prep_summary, 1)
        layout.addLayout(prep_row)
        return page

    def _page_train(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QGroupBox("TRAIN CONFIG  /  ПАРАМЕТРЫ ОБУЧЕНИЯ")
        form = QGridLayout(controls)
        self.train_mode = QComboBox()
        self.train_mode.addItem("MANUAL · ручной запуск", "manual")
        self.train_mode.addItem("AUTO · ранняя остановка", "auto")
        self.train_mode.addItem("SMART · проверка эталонов", "smart")
        self.lr_spin = double_spin(0.001, 0.000001, 0.1, 6, 0.0001)
        self.minutes_spin = spin(20, 1, 600)
        self.batch_spin = spin(512, 1, 2048, 16)
        self.max_examples_spin = spin(1_000_000, 1, 100_000_000, 1000)
        self.eval_every_spin = spin(10000, 50, 100000, 50)
        self.patience_spin = spin(8, 1, 50)
        self.min_delta_spin = double_spin(0.0005, 0, 0.2, 6, 0.0005)
        self.target_score_spin = double_spin(0.90, 0.1, 1.0, 2, 0.05)
        self.pass_threshold_spin = double_spin(0.55, 0.1, 1.0, 2, 0.05)
        self.device_combo = QComboBox()
        self.device_combo.addItem("AUTO · CUDA → MPS → CPU", "auto")
        self.device_combo.addItem("CUDA / NVIDIA GPU", "cuda")
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("MPS / Apple", "mps")
        self.loader_workers_spin = spin(min(2, max(0, (os.cpu_count() or 2) - 1)), 0, max(0, (os.cpu_count() or 2) - 1))
        self.mixed_precision_check = QCheckBox("AMP / mixed precision на CUDA")
        self.mixed_precision_check.setChecked(True)
        self.extend_vocab_check = QCheckBox("Расширять словарь неизвестными токенами (до 12 000)")
        self.extend_vocab_check.setChecked(True)
        self.early_stop_check = QCheckBox("Ранняя остановка по patience")
        self.early_stop_check.setChecked(True)
        self.adaptive_lr_check = QCheckBox("Адаптивный learning rate на плато")
        self.adaptive_lr_check.setChecked(True)
        self.drill_check = QCheckBox("Дотренировка провальных эталонов (SMART)")
        self.drill_probability_spin = double_spin(0.20, 0.05, 0.60, 2, 0.05)
        fields = [
            ("MODE", self.train_mode), ("LEARNING RATE", self.lr_spin),
            ("TIME BUDGET · MIN", self.minutes_spin), ("BATCH SIZE", self.batch_spin),
            ("MAX EXAMPLES", self.max_examples_spin), ("EVAL EVERY EXAMPLES", self.eval_every_spin),
            ("PATIENCE", self.patience_spin), ("MIN DELTA", self.min_delta_spin),
            ("DEVICE", self.device_combo), ("DATALOADER WORKERS", self.loader_workers_spin),
            ("SMART TARGET SCORE", self.target_score_spin), ("PASS THRESHOLD", self.pass_threshold_spin),
        ]
        for i, (name, widget) in enumerate(fields):
            col, row = i // 6 * 2, i % 6
            form.addWidget(label(name), row, col)
            form.addWidget(widget, row, col + 1)
        form.addWidget(self.mixed_precision_check, 6, 0, 1, 2)
        form.addWidget(self.extend_vocab_check, 6, 2, 1, 2)
        form.addWidget(self.early_stop_check, 7, 0, 1, 2)
        form.addWidget(self.adaptive_lr_check, 7, 2, 1, 2)
        form.addWidget(self.drill_check, 8, 0, 1, 2)
        form.addWidget(label("DRILL PROBABILITY"), 8, 2)
        form.addWidget(self.drill_probability_spin, 8, 3)
        layout.addWidget(controls)

        run = QGroupBox("TRAIN CONTROL  /  ХОД ОБУЧЕНИЯ")
        rv = QVBoxLayout(run)
        actions = QHBoxLayout()
        self.start_button = button("▶  ЗАПУСТИТЬ ОБУЧЕНИЕ", self.start_training, True)
        self.stop_button = button("■  ОСТАНОВИТЬ", self.stop_training)
        self.stop_button.setEnabled(False)
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        self.phase_label = label("Ожидание запуска.", "muted")
        actions.addWidget(self.phase_label, 1)
        rv.addLayout(actions)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        rv.addWidget(self.progress_bar)
        self.train_stats = label("examples 0 | updates 0 | epoch 0 | 0.0 ex/s | loss — | val —", "green")
        rv.addWidget(self.train_stats)
        self.loss_chart = TerminalChart()
        rv.addWidget(self.loss_chart)
        result_row = QHBoxLayout()
        self.best_info = label("BEST CHECKPOINT: —", "amber")
        result_row.addWidget(self.best_info, 1)
        self.restore_best_button = button("ВОССТАНОВИТЬ ЛУЧШИЕ ВЕСА", self.restore_best)
        self.save_train_button = button("СОХРАНИТЬ ТЕКУЩИЙ BRAIN", self.save_brain_dialog)
        result_row.addWidget(self.restore_best_button)
        result_row.addWidget(button("СОХРАНИТЬ BEST…", self.save_best_checkpoint))
        result_row.addWidget(self.save_train_button)
        rv.addLayout(result_row)
        layout.addWidget(run, 1)
        return page

    def _page_chat(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        control = QHBoxLayout()
        self.chat_mode = QComboBox()
        self.chat_mode.addItem("БЫСТРЫЙ", "fast")
        self.chat_mode.addItem("РАЗМЫШЛЕНИЕ · концепты → оценка → ответ", "think")
        self.chat_emoji_check = QCheckBox("Учитывать предпочтение без эмодзи")
        self.chat_emoji_check.setChecked(True)
        self.adaptive_check = QCheckBox("Адаптивное обучение на исправлениях")
        control.addWidget(label("DECODING"))
        control.addWidget(self.chat_mode, 1)
        control.addWidget(self.chat_emoji_check)
        control.addWidget(self.adaptive_check)
        control.addWidget(button("ПРОВЕРИТЬ ПАМЯТЬ", self.test_preferences))
        control.addWidget(button("СБРОСИТЬ ПАМЯТЬ", self.reset_preferences))
        layout.addLayout(control)
        generation = QGroupBox("GENERATION SETTINGS  /  ПАРАМЕТРЫ ГЕНЕРАЦИИ")
        generation_form = QGridLayout(generation)
        self.chat_temperature_spin = double_spin(0.70, 0.05, 3.0, 2, 0.05)
        self.chat_topk_spin = spin(20, 1, 1000, 1)
        self.chat_repetition_spin = double_spin(1.15, 1.0, 2.5, 2, 0.05)
        self.chat_think_candidates_spin = spin(3, 2, 5, 1)
        generation_form.addWidget(label("TEMPERATURE"), 0, 0); generation_form.addWidget(self.chat_temperature_spin, 0, 1)
        generation_form.addWidget(label("TOP-K"), 0, 2); generation_form.addWidget(self.chat_topk_spin, 0, 3)
        generation_form.addWidget(label("REPETITION PENALTY"), 1, 0); generation_form.addWidget(self.chat_repetition_spin, 1, 1)
        generation_form.addWidget(label("THINK CANDIDATES"), 1, 2); generation_form.addWidget(self.chat_think_candidates_spin, 1, 3)
        layout.addWidget(generation)
        self.chat_view = QTextBrowser()
        self.chat_view.setOpenExternalLinks(False)
        self.chat_view.setStyleSheet("QTextBrowser { background:#050906; border:1px solid #294333; padding:10px; }")
        layout.addWidget(self.chat_view, 1)
        send_row = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Сообщение модели…")
        self.chat_input.returnPressed.connect(self.send_chat)
        send_row.addWidget(self.chat_input, 1)
        send_row.addWidget(button("ОТПРАВИТЬ", self.send_chat, True))
        send_row.addWidget(button("ДРУГОЙ ОТВЕТ", self.regenerate_last))
        send_row.addWidget(button("ОЧИСТИТЬ", self.clear_chat))
        layout.addLayout(send_row)
        fix_group = QGroupBox("REVIEW / CORRECTION  ·  ИСПРАВЛЕНИЕ ОТВЕТА")
        fix = QHBoxLayout(fix_group)
        self.fix_prompt = QLineEdit()
        self.fix_prompt.setPlaceholderText("Последний вопрос пользователя")
        self.fix_answer = QLineEdit()
        self.fix_answer.setPlaceholderText("Как модель должна была ответить")
        fix.addWidget(self.fix_prompt, 1)
        fix.addWidget(self.fix_answer, 2)
        fix.addWidget(button("В ДАТАСЕТ", self.apply_correction))
        layout.addWidget(fix_group)
        return page

    def _page_analyzer(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = label("RULE-BASED TEXT INSPECTOR  /  ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ ТЕКСТА\n"
                      "Отрицания, намерение, тональность, разговорные маркеры, возможный сарказм и ключевые слова. "
                      "Это диагностические эвристики, не обученный классификатор.", "muted")
        layout.addWidget(intro)
        self.analyzer_input = QPlainTextEdit()
        self.analyzer_input.setPlaceholderText("Вставь фразу или диалог для анализа…")
        self.analyzer_input.setMaximumHeight(150)
        layout.addWidget(self.analyzer_input)
        layout.addWidget(button("АНАЛИЗИРОВАТЬ ТЕКСТ", self.run_text_analysis, True))
        self.analyzer_output = QPlainTextEdit()
        self.analyzer_output.setReadOnly(True)
        layout.addWidget(self.analyzer_output, 1)
        return page

    def _page_eval(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        add_group = QGroupBox("CUSTOM TEST  /  ДОБАВИТЬ ЭТАЛОН")
        form = QGridLayout(add_group)
        self.case_category = QComboBox()
        self.case_category.addItems(["custom", "dialogue", "question", "trick", "negation", "context", "continuation", "instruction"])
        self.case_prompt = QLineEdit()
        self.case_prompt.setPlaceholderText("Входной запрос")
        self.case_expected = QLineEdit()
        self.case_expected.setPlaceholderText("Ожидаемый ответ")
        self.case_keywords = QLineEdit()
        self.case_keywords.setPlaceholderText("Ключевые слова через запятую")
        form.addWidget(self.case_category, 0, 0)
        form.addWidget(self.case_prompt, 0, 1, 1, 2)
        form.addWidget(self.case_expected, 1, 0, 1, 2)
        form.addWidget(self.case_keywords, 1, 2)
        form.addWidget(button("ДОБАВИТЬ ЭТАЛОН", self.add_case), 2, 0)
        form.addWidget(button("ВОССТАНОВИТЬ CORE-V1", self.reset_cases), 2, 1)
        form.addWidget(button("ЗАПУСТИТЬ EVAL", self.run_evaluation, True), 2, 2)
        layout.addWidget(add_group)
        self.case_table = QTableWidget(0, 5)
        self.case_table.setHorizontalHeaderLabels(["CATEGORY", "PROMPT", "EXPECTED", "MODEL OUTPUT", "SCORE"])
        self.case_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.case_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.case_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.case_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.case_table.setAlternatingRowColors(True)
        layout.addWidget(self.case_table, 1)
        row = QHBoxLayout()
        self.eval_summary = label("Тесты ещё не запускались.", "amber")
        row.addWidget(self.eval_summary, 1)
        row.addWidget(button("УДАЛИТЬ ВЫБРАННЫЙ ТЕСТ", self.remove_case))
        row.addWidget(button("ОЧИСТИТЬ ИСТОРИЮ EVAL", self.clear_eval_history))
        layout.addLayout(row)
        self.refresh_cases()
        return page

    def log(self, text: str):
        stamp = time.strftime("%H:%M:%S")
        if hasattr(self, "console"):
            self.console.appendPlainText(f"[{stamp}] {text}")

    def _refresh_all(self):
        self._refresh_brain()
        self._refresh_data()
        if hasattr(self, "records_table"):
            self._refresh_records()
        if hasattr(self, "case_table"):
            self.refresh_cases()
        self._refresh_overview()

    def _refresh_brain(self):
        if not self.brain:
            if hasattr(self, "model_info"):
                self.model_info.setText("BRAIN: отсутствует")
            return
        m = self.brain["model"]
        arch = m.get("architecture", "legacy MLP")
        params = parameter_count(m)
        self.model_info.setText(
            f"FORMAT v{self.brain['formatVersion']}  |  {arch}  |  vocab {len(self.brain['vocab']):,}  |  "
            f"parameters {params:,}  |  embedding {m['embeddingSize']}  |  hidden {m['hiddenSize']}  |  "
            f"context {m['contextSize']}  |  steps {self.brain.get('training', {}).get('steps', 0):,}")
        self.system_prompt.setPlainText(self.brain.get("settings", {}).get("systemPrompt", ""))

    def _refresh_overview(self):
        if not hasattr(self, "overview_brain"):
            return
        if self.brain:
            m = self.brain["model"]
            self.overview_brain.setText(f"● BRAIN v{self.brain['formatVersion']} LOADED")
            self.overview_arch.setText(f"ARCH: {m.get('architecture', 'legacy MLP')}")
            self.overview_vocab.setText(f"VOCAB: {len(self.brain['vocab']):,} / {MAX_VOCAB:,}")
            self.overview_params.setText(f"PARAMETERS: {parameter_count(m):,}")
            self.overview_steps.setText(f"OPTIMIZER STEPS: {self.brain.get('training', {}).get('steps', 0):,}")
            self.status_label.setText(f"● READY / Brain v{self.brain['formatVersion']}")
            self.status_label.setObjectName("green")
        else:
            self.overview_brain.setText("● BRAIN: не загружен")
            self.status_label.setText("● WAITING / мозг не загружен")
        if self.dataset_paths or self.records:
            size = sum(p.stat().st_size for p in self.dataset_paths if p.exists())
            self.overview_data.setText(f"DATASET: {len(self.dataset_paths)} file(s) · {size / (1024**3):.2f} GiB · {len(self.records):,} memory rows")
        else:
            self.overview_data.setText("DATASET: не выбран")
    def _refresh_data(self):
        if not hasattr(self, "dataset_summary"):
            return
        size = sum(p.stat().st_size for p in self.dataset_paths if p.exists())
        self.dataset_summary.setText(
            f"FILES: {len(self.dataset_paths)}  |  SIZE: {size / (1024**3):.3f} GiB  |  MEMORY RECORDS: {len(self.records):,}  |  "
            + (", ".join(sorted({p.suffix.lower() for p in self.dataset_paths})) if self.dataset_paths else "нет файлов"))
        self.paths_view.setPlainText("\n".join(str(p) for p in self.dataset_paths[:80]))
        self._refresh_overview()

    def _refresh_records(self):
        rows = self.records[-100:]
        self.records_table.setRowCount(len(rows))
        for i, rec in enumerate(rows):
            first = rec.get("text", "") if rec["type"] == "text" else rec.get("user", "")
            second = "" if rec["type"] == "text" else rec.get("assistant", "")
            values = [rec["type"], first, second, str(rec.get("weight", 1))]
            for j, value in enumerate(values):
                self.records_table.setItem(i, j, QTableWidgetItem(str(value)[:800]))
        self.records_table.setToolTip("Показаны последние 100 записей из оперативной памяти. Потоковые файлы остаются на диске.")

    def _rebuild_runtime(self):
        if self.brain:
            self.runtime = BrainRuntime(self.brain, "auto")
        else:
            self.runtime = None

    def open_brain(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть Brain JSON", str(APP_DIR), "Brain JSON (*.json)")
        if not path:
            return
        try:
            self.brain = load_brain(Path(path))
            self.brain_path = Path(path)
            self._rebuild_runtime()
            self.log(f"Загружен {path}")
            self._refresh_all()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка загрузки Brain", str(exc))

    def save_brain_dialog(self):
        if not self.brain:
            QMessageBox.information(self, "Нет мозга", "Сначала создай или загрузи Brain.")
            return
        default = str(self.brain_path or DEFAULT_BRAIN_FILE)
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить Brain JSON", default, "Brain JSON (*.json)")
        if not path:
            return
        try:
            save_brain(Path(path), self.brain)
            self.brain_path = Path(path)
            self.log(f"Brain сохранён: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def save_brain_as(self):
        self.save_brain_dialog()

    def restore_autosave(self):
        if not AUTOSAVE_FILE.is_file():
            QMessageBox.information(self, "Autosave", "Локальное автосохранение пока отсутствует.")
            return
        try:
            self.brain = load_brain(AUTOSAVE_FILE)
            self.brain_path = AUTOSAVE_FILE
            self._rebuild_runtime()
            self._refresh_all()
            self.log("Локальное автосохранение восстановлено.")
        except Exception as exc:
            QMessageBox.critical(self, "Autosave error", str(exc))

    def restore_best(self):
        if self.worker and self.worker.isRunning():
            return
        source = self._training_output_path()
        candidate = source.with_name(source.stem + "-best" + source.suffix)
        if not candidate.exists():
            candidate = DEFAULT_BRAIN_FILE.with_name(DEFAULT_BRAIN_FILE.stem + "-best" + DEFAULT_BRAIN_FILE.suffix)
        if not candidate.exists():
            QMessageBox.information(self, "Best checkpoint", "Файл лучшего checkpoint не найден. Он создаётся рядом с текущим brain во время обучения.")
            return
        try:
            self.brain = load_brain(candidate)
            self.brain_path = candidate
            self._rebuild_runtime()
            self._refresh_all()
            self.log(f"Восстановлены лучшие веса: {candidate}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка checkpoint", str(exc))

    def apply_system_prompt(self):
        if not self.brain:
            return
        self.brain.setdefault("settings", {})["systemPrompt"] = self.system_prompt.toPlainText().strip()
        save_brain(AUTOSAVE_FILE, self.brain)
        self.log("System prompt сохранён в Brain и autosave.")

    def _collect_vocab_counts(self, emit: Callable[[str], None]) -> Counter:
        counts = Counter()
        for record in self.records:
            if not validation_record(record):
                counts.update(tokenize(record_text(record)))
        total = 0
        for path in self.dataset_paths:
            emit(f"Сканирую словарь: {path.name}")
            for record in iter_records(path):
                if not validation_record(record):
                    counts.update(tokenize(record_text(record)))
                total += 1
                if total % 100000 == 0:
                    emit(f"Сканировано записей: {total:,}")
        return counts

    def create_new_brain(self):
        if self.worker and self.worker.isRunning():
            return
        architecture = self.arch_combo.currentData()
        config = {
            "architecture": architecture, "embedding": self.emb_spin.value(),
            "hidden": self.hidden_spin.value(), "context": self.context_spin.value(),
            "heads": self.heads_spin.value(), "blocks": self.blocks_spin.value(),
            "layers": self.layers_spin.value(),
        }
        def build(emit):
            emit("Создаю каркас и потоково собираю словарь...")
            brain = create_brain(config["architecture"], [], config["embedding"], config["hidden"],
                                 config["context"], config["heads"], config["blocks"], config["layers"])
            counts = self._collect_vocab_counts(emit)
            per_token = (2 * config["embedding"] + 1) if architecture.startswith("transformer") else (config["embedding"] + config["hidden"] + 1)
            room_by_params = max(0, (MAX_PARAMS - parameter_count(brain["model"])) // per_token)
            allowed = Counter(dict(counts.most_common(min(MAX_VOCAB - len(brain["vocab"]), room_by_params))))
            added = extend_vocab(brain, allowed)
            emit(f"Готово: {added:,} токенов в словаре; параметров {parameter_count(brain['model']):,}.")
            return brain
        self._run_job(build, self._on_brain_created)

    def _on_brain_created(self, brain):
        self.brain = brain
        self.brain_path = DEFAULT_BRAIN_FILE
        self._rebuild_runtime()
        self.prepared = None
        save_brain(AUTOSAVE_FILE, brain)
        self._refresh_all()
        self.log(f"Создан новый Brain v{brain['formatVersion']} · {parameter_count(brain['model']):,} параметров.")

    def quick_start(self):
        if self.worker and self.worker.isRunning():
            return
        demo = [
            normalize_record({"type": "qa", "user": "Привет", "assistant": "Привет! Рад знакомству."}),
            normalize_record({"type": "qa", "user": "Как тебя зовут?", "assistant": "Я Brain Lab — локальная языковая модель."}),
            normalize_record({"type": "qa", "user": "Сколько будет 2 + 2?", "assistant": "4"}),
            normalize_record({"type": "qa", "user": "Почему небо голубое?", "assistant": "Из-за рассеяния солнечного света в атмосфере."}),
            normalize_record({"type": "qa", "user": "Что такое нейросеть?", "assistant": "Нейросеть — модель, которая учится находить закономерности в данных."}),
            normalize_record({"type": "text", "text": "Солнце — звезда. Земля вращается вокруг Солнца."}),
            normalize_record({"type": "edge", "user": "Ты ошибся.", "assistant": "Возможно. Покажи, где именно, и я перепроверю."}),
        ]
        self.records = [item for item in demo if item]
        self.dataset_paths.clear()
        self.cases = [
            {"category": "dialogue", "prompt": "Привет", "expected": "Привет! Рад знакомству.", "keywords": "привет"},
            {"category": "question", "prompt": "Сколько будет 2 + 2?", "expected": "4", "keywords": "4"},
            {"category": "question", "prompt": "Что такое нейросеть?", "expected": "Нейросеть — модель, которая учится находить закономерности в данных.", "keywords": "нейросеть, модель"},
        ]
        architecture = self.arch_combo.currentData()
        brain = create_brain(
            architecture, self.records, self.emb_spin.value(), self.hidden_spin.value(),
            self.context_spin.value(), self.heads_spin.value(), self.blocks_spin.value(), self.layers_spin.value()
        )
        self.brain = brain
        self.brain_path = DEFAULT_BRAIN_FILE
        self.prepared = None
        self._rebuild_runtime()
        save_brain(AUTOSAVE_FILE, brain)
        self._save_memory_records()
        self._save_settings()
        self._refresh_all()
        self.refresh_cases()
        self.tabs.setCurrentIndex(3)
        self.log(f"DEMO QUICK START: {len(self.records)} records, {len(self.cases)} Eval cases, Brain v{brain['formatVersion']}.")
        self.prepare_dataset()

    def clear_records(self):
        if not self.records:
            return
        answer = QMessageBox.question(self, "Очистить записи",
            f"Удалить {len(self.records):,} записей из памяти? Потоковые файлы на диске не затрагиваются.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.records.clear()
        self.prepared = None
        self._save_memory_records()
        self._refresh_records()
        self._refresh_data()
        self.log("Все записи из оперативной памяти удалены. Дисковые датасеты не затронуты.")

    def pick_cases_from_data(self):
        pool = []
        for record in self.records:
            if record.get("type") in {"qa", "edge"} and record.get("user") and record.get("assistant"):
                pool.append(record)
        if not pool and self.dataset_paths:
            for path in self.dataset_paths:
                for record in iter_records(path):
                    if record.get("type") in {"qa", "edge"} and record.get("user") and record.get("assistant"):
                        pool.append(record)
                        if len(pool) >= 200:
                            break
                if len(pool) >= 200:
                    break
        if not pool:
            QMessageBox.information(self, "Нет Q&A", "В выбранных записях не найдено ни одной пары вопрос/ответ.")
            return
        count = min(20, len(pool))
        selected = random.Random().sample(pool, count)
        self.cases.extend({
            "category": record.get("category", "custom"),
            "prompt": record["user"], "expected": record["assistant"], "keywords": "",
        } for record in selected)
        self._save_settings()
        self.refresh_cases()
        self.log(f"Добавлено Eval-эталонов из Q&A-датасета: {count}.")

    def clear_eval_history(self):
        self.case_history.clear()
        self._save_settings()
        self.eval_summary.setText("История Eval очищена.")
        self.log("История Eval сравнений очищена.")

    def save_best_checkpoint(self):
        source = self._training_output_path()
        best_path = source.with_name(source.stem + "-best" + source.suffix)
        if not best_path.is_file():
            QMessageBox.information(self, "Best checkpoint", "Пока нет сохранённого лучшего checkpoint.")
            return
        target, _ = QFileDialog.getSaveFileName(self, "Сохранить лучший checkpoint", str(best_path), "Brain JSON (*.json)")
        if not target:
            return
        try:
            import shutil
            shutil.copy2(best_path, target)
            self.log(f"Лучший checkpoint сохранён как {target}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выбрать папку с датасетами", str(Path.home()))
        if not folder:
            return
        try:
            found = collect_dataset_paths(Path(folder))
            existing = set(self.dataset_paths)
            self.dataset_paths.extend(path for path in found if path not in existing)
            self.prepared = None
            self._refresh_data()
            self.log(f"Подключена папка {folder}: файлов {len(found)}.")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка датасета", str(exc))

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Добавить файлы датасета", str(Path.home()),
                                               "Dataset files (*.json *.jsonl *.ndjson *.csv *.tsv *.txt)")
        if not files:
            return
        existing = set(self.dataset_paths)
        for name in files:
            path = Path(name)
            if path.suffix.lower() in {".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt"} and path not in existing:
                self.dataset_paths.append(path)
        self.prepared = None
        self._save_settings()
        self._refresh_data()
        self.log(f"Добавлено файлов: {len(files)}.")

    def clear_paths(self):
        self.dataset_paths.clear()
        self.prepared = None
        self._save_settings()
        self._refresh_data()
        self.log("Список потоковых файлов очищен; записи из памяти не затронуты.")

    def import_dataset_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Импортировать записи в память", str(Path.home()),
                                               "Dataset files (*.json *.jsonl *.ndjson *.csv *.tsv *.txt)")
        if not path:
            return
        source = Path(path)
        def read(emit):
            emit(f"Читаю {source.name}...")
            result = []
            for record in iter_records(source):
                result.append(record)
                if len(result) >= 100000:
                    break
            return result
        def done(rows):
            self.records.extend(rows)
            self.prepared = None
            self._refresh_records()
            self._refresh_data()
            self.log(f"Импортировано в память записей: {len(rows):,}. Для больших файлов используй потоковое подключение.")
        self._run_job(read, done)

    def add_manual_record(self):
        kind = self.record_type.currentData()
        first, answer = self.record_user.text().strip(), self.record_answer.toPlainText().strip()
        if kind == "text":
            record = normalize_record({"type": "text", "text": answer, "weight": self.record_weight.value()})
        else:
            record = normalize_record({"type": kind, "user": first, "assistant": answer,
                                       "category": "edge" if kind == "edge" else "qa", "weight": self.record_weight.value()})
        if not record:
            QMessageBox.information(self, "Запись не добавлена", "Для TEXT нужен текст; для Q&A/EDGE нужны вопрос и ответ.")
            return
        self.records.append(record)
        self._save_memory_records()
        self.record_user.clear()
        self.record_answer.clear()
        self.prepared = None
        self._refresh_records()
        self._refresh_data()
        self.log(f"Добавлена запись type={record['type']} weight={record['weight']}.")

    def remove_selected_records(self):
        selected = sorted({item.row() for item in self.records_table.selectedItems()}, reverse=True)
        if not selected:
            return
        start = max(0, len(self.records) - 100)
        for row in selected:
            idx = start + row
            if 0 <= idx < len(self.records):
                self.records.pop(idx)
        self._save_memory_records()
        self._refresh_records()
        self._refresh_data()
        self.prepared = None
        self.log(f"Удалено записей: {len(selected)}.")

    def export_records(self):
        if not self.records:
            QMessageBox.information(self, "Пусто", "В оперативной памяти нет записей. Потоковые файлы остаются на диске.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт записей", str(APP_DIR / "dataset.json"), "JSON (*.json)")
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf-8")
            self.log(f"Экспортировано {len(self.records):,} записей: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def prepare_dataset(self):
        if not self.brain:
            QMessageBox.information(self, "Нет мозга", "Сначала создай или загрузи модель.")
            return
        if not self.records and not self.dataset_paths:
            QMessageBox.information(self, "Нет данных", "Выбери папку, файлы или добавь записи вручную.")
            return
        brain_ref = self.brain
        brain_view = {"vocab": brain_ref["vocab"], "model": {"contextSize": brain_ref["model"]["contextSize"]}}
        paths, records = list(self.dataset_paths), list(self.records)
        extend_enabled = self.extend_vocab_check.isChecked()
        model_meta = brain_ref["model"]
        current_params = parameter_count(model_meta)
        per_token = (2 * int(model_meta["embeddingSize"]) + 1) if str(model_meta.get("architecture", "")).startswith("transformer") else (int(model_meta["embeddingSize"]) + int(model_meta["hiddenSize"]) + 1)
        room_by_params = max(0, (MAX_PARAMS - current_params) // max(1, per_token))
        vocab_room = max(0, min(MAX_VOCAB - len(brain_ref["vocab"]), room_by_params))
        def prepare(emit):
            from brain_engine import scan_dataset
            emit("Сканирование записей, train/validation и OOV...")
            stats, sample = scan_dataset(paths, records, brain_view)
            before = stats["unknown"] / max(1, stats["tokens"])
            allowed = Counter(dict(stats["token_counts"].most_common(vocab_room))) if extend_enabled else Counter()
            return {"stats": stats, "sample": len(sample), "oov": before, "allowed": allowed}
        def done(result):
            if self.brain is not brain_ref:
                self.log("Подготовка отменена: активная модель изменилась.")
                return
            added = extend_vocab(brain_ref, result["allowed"]) if extend_enabled else 0
            self._rebuild_runtime()
            result["added"] = added
            self.prepared = result
            stats = result["stats"]
            self.prep_summary.setText(
                f"train {stats['train_records']:,} · val {stats['validation_records']:,} · "
                f"examples {stats['train_examples']:,} · OOV до расширения {result['oov']:.1%} · "
                f"vocab +{result['added']:,}")
            save_brain(AUTOSAVE_FILE, self.brain)
            self._refresh_all()
            self.log(f"Подготовка завершена. Train={stats['train_records']:,}, val={stats['validation_records']:,}, vocab +{result['added']}.")
        self._run_job(prepare, done)

    def _run_job(self, fn, on_success):
        if self.job and self.job.isRunning():
            QMessageBox.information(self, "Задача выполняется", "Дождись завершения текущего сканирования/импорта.")
            return
        job = FunctionThread(fn, self)
        self.job = job
        job.message.connect(self.log)
        job.failed.connect(lambda error: (self.log("ОШИБКА: " + error), QMessageBox.critical(self, "Ошибка", error)))
        job.succeeded.connect(on_success)
        job.finished.connect(lambda: (setattr(self, "job", None), self.tabs.setEnabled(True)))
        self.tabs.setEnabled(False)
        job.start()

    def _training_output_path(self) -> Path:
        source = self.brain_path
        if source and source != AUTOSAVE_FILE:
            stem = source.stem
            if stem.endswith("-trained"):
                stem = stem[:-8]
            return source.with_name(stem + "-trained.json")
        return DEFAULT_BRAIN_FILE

    def start_training(self):
        if self.train_mode.currentData() == "smart" and not self.cases:
            QMessageBox.information(self, "Нет эталонов", "Для SMART добавь Eval-эталоны.")
            return
        if self.train_mode.currentData() == "auto" and self.prepared and self.prepared.get("stats", {}).get("validation_examples", 0) == 0:
            QMessageBox.information(self, "Нет validation", "Для AUTO нужна validation-выборка. Добавь не менее пяти записей одного типа, чтобы выделить контрольные примеры.")
            return
        if not self.brain:
            QMessageBox.information(self, "Нет мозга", "Сначала создай или загрузи Brain.")
            return
        if not self.records and not self.dataset_paths:
            QMessageBox.information(self, "Нет данных", "Сначала выбери датасет.")
            return
        if self.worker and self.worker.isRunning():
            return
        if self.job and self.job.isRunning():
            QMessageBox.information(self, "Задача выполняется", "Дождись завершения текущего сканирования/импорта.")
            return
        if self.chat_job and self.chat_job.isRunning():
            QMessageBox.information(self, "Чат занят", "Дождись завершения текущей генерации.")
            return
        config = {
            "mode": self.train_mode.currentData(),
            "learning_rate": self.lr_spin.value(), "minutes": self.minutes_spin.value(),
            "batch_size": self.batch_spin.value(), "max_examples": self.max_examples_spin.value(),
            "eval_every": self.eval_every_spin.value(), "patience": self.patience_spin.value(),
            "min_delta": self.min_delta_spin.value(), "target_score": self.target_score_spin.value(),
            "pass_threshold": self.pass_threshold_spin.value(), "device": self.device_combo.currentData(),
            "loader_workers": self.loader_workers_spin.value(), "mixed_precision": self.mixed_precision_check.isChecked(),
            "extend_vocab": self.extend_vocab_check.isChecked(), "early_stop": self.early_stop_check.isChecked(),
            "adaptive_lr": self.adaptive_lr_check.isChecked(),
            "drill": self.drill_check.isChecked(),
            "drill_probability": self.drill_probability_spin.value(),
            "output": str(self._training_output_path()),
            "autosave": str(AUTOSAVE_FILE),
        }
        self.train_losses.clear()
        self.val_losses.clear()
        self.loss_chart.set_values([], [])
        self.progress_bar.setValue(0)
        self.phase_label.setText("Подготовка...")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.restore_best_button.setEnabled(False)
        self.save_train_button.setEnabled(False)
        for tab_index in range(self.tabs.count()):
            self.tabs.setTabEnabled(tab_index, tab_index == 3)
        self.runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.worker = TrainingThread(self.brain, self.dataset_paths, self.records, config, self.cases, self)
        self.worker.event.connect(self.on_training_event)
        self.worker.failed.connect(self.on_training_failed)
        self.worker.completed.connect(self.on_training_completed)
        self.worker.finished.connect(lambda: setattr(self, "worker", None))
        self.worker.start()
        self.log("Запущен PyTorch Trainer.")

    def stop_training(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.phase_label.setText("Запрошена остановка; сохраняется текущий checkpoint.")
            self.stop_button.setEnabled(False)
            self.log("Получен запрос остановки.")

    def on_training_event(self, event: dict):
        kind = event.get("type")
        if kind == "log":
            self.log(event.get("text", ""))
        elif kind == "prepared":
            stats = event.get("stats", {})
            self.prep_summary.setText(f"train {stats.get('train_records', 0):,} · val {stats.get('validation_records', 0):,} · vocab +{event.get('vocab_added', 0)}")
            self.log(f"Подготовлено: OOV {event.get('oov_before', 0):.1%}; validation examples {event.get('validation_sample', 0):,}.")
        elif kind == "progress":
            self.train_losses.append(float(event.get("train_loss", 0)))
            val = event.get("val_loss")
            if val is not None:
                self.val_losses.append(float(val))
            self.loss_chart.set_values(self.train_losses, self.val_losses)
            self.train_stats.setText(
                f"examples {event.get('examples',0):,} | updates {event.get('updates',0):,} | epoch {event.get('epoch',0)} | "
                f"{event.get('speed',0):.1f} ex/s | loss {event.get('train_loss',0):.4f} | "
                f"val {val if val is not None else '—'} | lr {event.get('lr',0):.6g}")
            elapsed = event.get("elapsed", 0)
            budget = self.minutes_spin.value() * 60
            self.progress_bar.setValue(min(1000, int(1000 * elapsed / max(1, budget))))
            self.phase_label.setText(f"RUNNING · {event.get('device','')}")
            if event.get("best_val", float("inf")) < float("inf"):
                self.best_info.setText(f"BEST VALIDATION LOSS: {event['best_val']:.5f} · без улучшения: {event.get('no_improve',0)}")
            elif event.get("best_score", -1) >= 0:
                self.best_info.setText(f"BEST SMART SCORE: {event['best_score']:.1%} · без улучшения: {event.get('no_improve',0)}")
        elif kind == "finished":
            self.last_result = event
            self.log(f"TRAIN FINISHED: {event.get('reason')} · {event.get('examples',0):,} examples · {event.get('speed',0):.1f} ex/s")

    def on_training_failed(self, error: str):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.restore_best_button.setEnabled(True)
        self.save_train_button.setEnabled(True)
        for tab_index in range(self.tabs.count()):
            self.tabs.setTabEnabled(tab_index, True)
        try:
            self._rebuild_runtime()
            self._refresh_all()
        except Exception as restore_error:
            self.log("Не удалось пересоздать chat runtime: " + str(restore_error))
        self.phase_label.setText("ERROR")
        self.log("TRAIN ERROR: " + error)
        QMessageBox.critical(self, "Ошибка обучения", error)

    def on_training_completed(self, brain: dict):
        self.brain = brain
        self.brain_path = Path(self.last_result.get("output", DEFAULT_BRAIN_FILE)) if self.last_result else DEFAULT_BRAIN_FILE
        self._rebuild_runtime()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.restore_best_button.setEnabled(True)
        self.save_train_button.setEnabled(True)
        for tab_index in range(self.tabs.count()):
            self.tabs.setTabEnabled(tab_index, True)
        self.progress_bar.setValue(1000)
        self.phase_label.setText("ГОТОВО · Brain сохранён")
        self._refresh_all()
        # train_model already wrote the final checkpoint and autosave before
        # emitting its completed event; avoid serializing the same large Brain again.
        self.log("Обученная модель загружена в приложение. Brain, Adam state и autosave сохранены.")

    def _chat_prompt(self, current: str) -> str:
        turns = self.chat_history[-9:]
        lines = []
        for role, text in turns:
            lines.append(("Пользователь: " if role == "user" else "Ассистент: ") + text)
        return "\n".join(lines)

    def send_chat(self, regenerate: bool = False):
        prompt = self.chat_input.text().strip()
        if not prompt or not self.brain or not self.runtime:
            if not self.brain:
                QMessageBox.information(self, "Нет мозга", "Сначала создай или загрузи Brain.")
            return
        if self.chat_job and self.chat_job.isRunning():
            return
        if self.job and self.job.isRunning():
            return
        self.chat_input.clear()
        if not regenerate:
            self.chat_history.append(("user", prompt))
            self._append_chat("USER", prompt)
            preference_update(self.profile, prompt)
            self._save_settings()
        context = self._chat_prompt(prompt)
        system = self.brain.get("settings", {}).get("systemPrompt", "")
        mode = self.chat_mode.currentData()
        runtime = self.runtime
        prefs = copy.deepcopy(self.profile.get("preferences", {}))
        adapted = apply_preferences(context, {"preferences": prefs})
        verbosity = prefs.get("verbosity", "normal")
        max_tokens = 32 if verbosity == "short" else 100 if verbosity == "detailed" else 80
        temperature = self.chat_temperature_spin.value()
        top_k = self.chat_topk_spin.value()
        repetition_penalty = self.chat_repetition_spin.value()
        think_candidates = self.chat_think_candidates_spin.value()
        ignore_emoji = self.chat_emoji_check.isChecked()
        def generate(emit):
            emit("Генерация ответа...")
            if mode == "think":
                text, thoughts = __import__("brain_engine").generate_thinking(
                    runtime, adapted, system, max_tokens, think_candidates,
                    temperature, top_k, repetition_penalty
                )
            else:
                text = runtime.generate(adapted, system, max_tokens=max_tokens, temperature=temperature,
                                        top_k=top_k, repetition_penalty=repetition_penalty)
                thoughts = None
            if prefs.get("emoji") == "none" and ignore_emoji:
                text = strip_emoji(text)
            return text, thoughts, prompt
        job = FunctionThread(generate, self)
        self.chat_job = job
        job.message.connect(self.log)
        job.failed.connect(lambda error: (self._append_chat("SYSTEM ERROR", error), self.log(error)))
        job.succeeded.connect(self._chat_done)
        job.finished.connect(lambda: setattr(self, "chat_job", None))
        job.start()

    def _append_chat(self, role: str, text: str):
        self.chat_view.append(f'<span style="color:#67d58d"><b>[{role}]</b></span> {text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")}')

    def _chat_done(self, result):
        text, thoughts, prompt = result
        self.chat_history.append(("assistant", text))
        self._append_chat("BRAIN", text)
        if thoughts:
            self._append_chat("THINK", f"selected concept: {thoughts.get('selectedConcept','')}")
            for index, concept in enumerate(thoughts.get("concepts", []), 1):
                self._append_chat("CANDIDATE", f"#{index} score={concept['score']:.3f} quality={concept['qualityScore']:.2f} topic={concept['relevance']:.2f}: {concept['text']}")
            self._append_chat("EVAL", thoughts.get("note", ""))
        self.fix_prompt.setText(prompt)
        self.fix_answer.clear()
        self.log("Ответ сгенерирован.")

    def regenerate_last(self):
        if self.chat_job and self.chat_job.isRunning():
            return
        while self.chat_history and self.chat_history[-1][0] == "assistant":
            self.chat_history.pop()
        if not self.chat_history or self.chat_history[-1][0] != "user":
            QMessageBox.information(self, "Нет запроса", "Сначала отправь сообщение модели.")
            return
        prompt = self.chat_history[-1][1]
        self.chat_view.clear()
        for role, text in self.chat_history:
            self._append_chat("USER" if role == "user" else "BRAIN", text)
        self.chat_input.setText(prompt)
        self.send_chat(regenerate=True)

    def clear_chat(self):
        self.chat_history.clear()
        self.chat_view.clear()
        self.log("История диалога очищена.")

    def apply_correction(self):
        prompt, answer = self.fix_prompt.text().strip(), self.fix_answer.text().strip()
        record = normalize_record({"type": "qa", "user": prompt, "assistant": answer, "weight": 1.5})
        if not record:
            QMessageBox.information(self, "Нет коррекции", "Нужны вопрос и исправленный ответ.")
            return
        self.records.append({**record, "weight": 3.0, "category": "user-correction"})
        self.cases.append({"category": "user-correction", "prompt": prompt, "expected": answer, "keywords": ""})
        self.prepared = None
        self._save_memory_records()
        self._save_settings()
        self._refresh_records()
        self._refresh_data()
        self.refresh_cases()
        self.log("Исправленный ответ добавлен в датасет и Eval-эталоны.")
        if not self.adaptive_check.isChecked() or not self.brain:
            self.fix_answer.clear()
            return
        brain_ref = self.brain
        learning_rate = max(1e-5, float(brain_ref.get("training", {}).get("learningRate", 0.001)) * 0.25)
        self.runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        def finetune(emit):
            emit("Адаптивное обучение: 8 малых обновлений на исправлении.")
            ok, message = train_correction(brain_ref, prompt, answer, 8, learning_rate, "auto")
            return ok, message, brain_ref
        def done(result):
            ok, message, new_brain = result
            self.brain = new_brain
            self._rebuild_runtime()
            if ok:
                save_brain(AUTOSAVE_FILE, new_brain)
            self.log(message)
            self.fix_answer.clear()
        self._run_job(finetune, done)

    def test_preferences(self):
        result = preference_self_test()
        self.log(f"PREFERENCE SELF-TEST: {result['passed']}/{result['total']} passed")
        for name, passed in result["checks"]:
            self.log(("PASS" if passed else "FAIL") + " · " + name)
        QMessageBox.information(self, "Preference memory self-test",
                                f"Проверено: {result['passed']} из {result['total']}\n\n" +
                                "\n".join(("✓ " if passed else "✗ ") + name for name, passed in result["checks"]))

    def reset_preferences(self):
        self.profile = {"preferences": {}, "pending": {}}
        self._save_settings()
        self.log("Профиль предпочтений и счётчики подтверждений сброшены.")

    def run_text_analysis(self):
        source = self.analyzer_input.toPlainText().strip()
        if not source:
            return
        result = analyze_text(source)
        intents = ", ".join(result["intents"]) or "не определено"
        negations = ", ".join(result["negations"]) or "нет"
        colloquial = ", ".join(result["colloquial"]) or "нет"
        salient = ", ".join(f"{word}×{count}" for word, count in result["salient_words"]) or "нет"
        report = [
            "TEXT ANALYSIS REPORT",
            f"tokens: {result['tokens']} | words: {result['words']}",
            f"intent: {intents}",
            f"negation markers: {negations}",
            f"sentiment: {result['sentiment']} ({result['sentiment_score']:+d})",
            f"colloquial markers: {colloquial}",
            f"possible sarcasm: {'yes / возможен' if result['possible_sarcasm'] else 'no / не найден'}",
            f"salient words: {salient}",
            "",
            "NOTE: rule-based hints only; this is not semantic understanding or fact checking."
        ]
        self.analyzer_output.setPlainText("\n".join(report))
        self.log("Rule-based анализ текста выполнен.")

    def add_case(self):
        prompt, expected = self.case_prompt.text().strip(), self.case_expected.text().strip()
        if not prompt or not expected:
            QMessageBox.information(self, "Тест не добавлен", "Заполни prompt и expected.")
            return
        self.cases.append({"category": self.case_category.currentText(), "prompt": prompt,
                           "expected": expected, "keywords": self.case_keywords.text().strip()})
        self.case_prompt.clear()
        self.case_expected.clear()
        self.case_keywords.clear()
        self._save_settings()
        self.refresh_cases()
        self.log("Добавлен пользовательский Eval-тест.")

    def reset_cases(self):
        self.cases = copy.deepcopy(DEFAULT_CASES)
        self._save_settings()
        self.refresh_cases()
        self.log("Набор тестов восстановлен до core-v1.")

    def remove_case(self):
        row = self.case_table.currentRow()
        if row < 0:
            return
        if 0 <= row < len(self.cases):
            self.cases.pop(row)
            self._save_settings()
            self.refresh_cases()

    def refresh_cases(self):
        if not hasattr(self, "case_table"):
            return
        self.case_table.setRowCount(len(self.cases))
        for row, case in enumerate(self.cases):
            values = [case.get("category", "custom"), case.get("prompt", ""), case.get("expected", ""), "", ""]
            for col, value in enumerate(values):
                self.case_table.setItem(row, col, QTableWidgetItem(str(value)[:500]))
        if self.case_history:
            latest = self.case_history[-1]
            self.eval_summary.setText(f"Последний прогон: score {latest.get('avg',0):.1%} · pass {latest.get('passRate',0):.1%} · {latest.get('count',0)} tests")

    def run_evaluation(self):
        if not self.brain:
            QMessageBox.information(self, "Нет мозга", "Сначала создай или загрузи модель.")
            return
        if not self.cases:
            QMessageBox.information(self, "Нет тестов", "Добавь хотя бы один тест.")
            return
        brain_ref = self.brain
        cases = copy.deepcopy(self.cases)
        threshold = self.pass_threshold_spin.value()
        def evaluate(emit):
            emit(f"Eval: {len(cases)} тестов, greedy decoding.")
            runtime = BrainRuntime(brain_ref, "auto")
            return run_cases(runtime, cases, threshold)
        def done(result):
            for row, test in enumerate(result["results"]):
                self.case_table.setItem(row, 3, QTableWidgetItem(test["output"]))
                score_item = QTableWidgetItem(f"{test['score']:.1%}" + ("  PASS" if test["pass"] else "  FAIL"))
                score_item.setForeground(QColor("#67d58d" if test["pass"] else "#e6b85c"))
                self.case_table.setItem(row, 4, score_item)
            snapshot = {"avg": result["avg"], "passRate": result["passRate"], "count": len(result["results"]),
                        "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            self.case_history.append(snapshot)
            self.case_history = self.case_history[-50:]
            self.eval_summary.setText(f"SCORE {result['avg']:.1%}  |  PASS {result['passRate']:.1%}  |  {len(result['results'])} tests")
            self._save_settings()
            self.log(f"EVAL завершён: score {result['avg']:.1%}; pass rate {result['passRate']:.1%}.")
        self._run_job(evaluate, done)

    def closeEvent(self, event):
        threads = [self.worker, self.job, self.chat_job]
        for thread in threads:
            if thread and thread.isRunning():
                if isinstance(thread, TrainingThread):
                    thread.stop()
                if not thread.wait(5000):
                    QMessageBox.information(
                        self, "Задача ещё выполняется",
                        "Остановка запрошена. Дождись завершения текущей операции и закрой окно ещё раз."
                    )
                    event.ignore()
                    return
        self._save_memory_records()
        if self.brain:
            try:
                save_brain(AUTOSAVE_FILE, self.brain)
            except Exception:
                pass
        self._save_settings()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ScratchAiLearnAddition Brain Lab")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
