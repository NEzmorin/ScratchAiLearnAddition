"""Non's Studio — desktop GUI for the BrainLabsAi-compatible GPU trainer."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import torch
from PySide6.QtCore import Qt, QThread, QTimer, QSettings
from PySide6.QtGui import QAction, QFont, QColor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget, QAbstractItemView, QListWidget,
    QListWidgetItem,
)

from gpu import cuda_report
from trainers import load_brain
from worker import TrainingWorker


APP_STYLE = """
* { font-family: 'Segoe UI'; }
QMainWindow, QWidget#root { background:#0b1020; color:#e8edf7; }
QWidget { color:#e8edf7; font-size:13px; }
QFrame#sidebar, QFrame#panel { background:#111a2e; border:1px solid #202d48; border-radius:14px; }
QLabel#muted { color:#8fa0bd; }
QLabel#metric { font-size:25px; font-weight:700; color:#f6f8ff; }
QLabel#section { font-size:16px; font-weight:700; }
QPushButton { background:#1d2a45; border:1px solid #304363; border-radius:9px; padding:9px 13px; color:#edf3ff; }
QPushButton:hover { background:#293b5e; }
QPushButton:disabled { color:#65738c; background:#172137; }
QPushButton#primary { background:#6658e8; border:1px solid #7a70ff; font-weight:700; }
QPushButton#primary:hover { background:#786cf2; }
QPushButton#danger { background:#6b2638; border:1px solid #8b344b; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#0c1426; border:1px solid #2a3958; border-radius:8px; padding:7px; min-height:20px; }
QComboBox QAbstractItemView { background:#111a2e; selection-background-color:#6658e8; }
QTextEdit { background:#080e1b; border:1px solid #26334e; border-radius:9px; padding:8px; color:#cbd6eb; }
QProgressBar { background:#0a1222; border:1px solid #263550; border-radius:6px; height:12px; text-align:center; }
QProgressBar::chunk { background:#7568ed; border-radius:5px; }
QTabWidget::pane { border:1px solid #202d48; border-radius:12px; background:#111a2e; }
QTabBar::tab { background:#111a2e; color:#8fa0bd; padding:11px 18px; border-top-left-radius:8px; border-top-right-radius:8px; }
QTabBar::tab:selected { background:#253454; color:white; }
QCheckBox { spacing:8px; }
QCheckBox::indicator { width:17px; height:17px; }
QCheckBox::indicator:checked { background:#7568ed; border:1px solid #968cff; border-radius:4px; }
QScrollArea { border:0; }
"""


def panel(title: str, subtitle: str = "") -> tuple[QFrame, QVBoxLayout]:
    frame=QFrame(); frame.setObjectName("panel")
    layout=QVBoxLayout(frame); layout.setContentsMargins(16,14,16,16); layout.setSpacing(10)
    heading=QLabel(title); heading.setObjectName("section"); layout.addWidget(heading)
    if subtitle:
        sub=QLabel(subtitle); sub.setObjectName("muted"); sub.setWordWrap(True); layout.addWidget(sub)
    return frame,layout


def metric(title: str, value: str = "—") -> tuple[QFrame,QLabel]:
    frame=QFrame(); frame.setObjectName("panel")
    lay=QVBoxLayout(frame); lay.setContentsMargins(14,12,14,12); lay.setSpacing(4)
    name=QLabel(title); name.setObjectName("muted")
    val=QLabel(value); val.setObjectName("metric")
    lay.addWidget(name); lay.addWidget(val)
    return frame,val


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Non's Studio — GPU Trainer")
        self.resize(1450,940)
        self.setMinimumSize(1100,720)
        self.data_paths: list[str]=[]
        self.settings=QSettings("NonsStudio", "Non's Studio")
        self.worker_thread: QThread | None=None
        self.worker: TrainingWorker | None=None
        self.stop_event=threading.Event()
        self.pause_event=threading.Event()
        self.running=False
        self.current_device="—"
        self.total_steps=0
        self.last_loss=0.0
        self.loss_history:list[float]=[]
        self._build_ui()
        self._load_saved_datasets()
        self._refresh_gpu()
        self.gpu_timer=QTimer(self); self.gpu_timer.timeout.connect(self._refresh_gpu); self.gpu_timer.start(2500)

    def _build_ui(self):
        root=QWidget(); root.setObjectName("root")
        outer=QHBoxLayout(root); outer.setContentsMargins(16,16,16,16); outer.setSpacing(14)
        sidebar=QFrame(); sidebar.setObjectName("sidebar"); sidebar.setFixedWidth(245)
        side=QVBoxLayout(sidebar); side.setContentsMargins(16,18,16,16); side.setSpacing(12)
        logo=QLabel("NON'S"); logo.setStyleSheet("font-size:25px;font-weight:900;letter-spacing:3px;color:#a69cff;")
        sub=QLabel("STUDIO  /  GPU TRAINER"); sub.setObjectName("muted")
        side.addWidget(logo); side.addWidget(sub); side.addSpacing(14)
        self.nav_status=QLabel("●  Ожидание"); self.nav_status.setStyleSheet("color:#8fa0bd;font-weight:600;")
        side.addWidget(self.nav_status)
        side.addSpacing(8)
        info=QLabel("РАБОЧЕЕ ПРОСТРАНСТВО"); info.setObjectName("muted"); side.addWidget(info)
        self.data_summary=QLabel("Датасеты не выбраны"); self.data_summary.setWordWrap(True); self.data_summary.setObjectName("muted")
        side.addWidget(self.data_summary)
        side.addStretch(1)
        gpu_box,gpu_lay=panel("Видеокарта","CUDA / PyTorch")
        self.gpu_name=QLabel("Проверка…"); self.gpu_name.setWordWrap(True)
        self.gpu_memory=QLabel("VRAM: —"); self.gpu_memory.setObjectName("muted")
        self.gpu_status=QLabel("● Проверка"); self.gpu_status.setStyleSheet("color:#f0c36d;")
        gpu_lay.addWidget(self.gpu_name); gpu_lay.addWidget(self.gpu_memory); gpu_lay.addWidget(self.gpu_status)
        side.addWidget(gpu_box)
        side.addWidget(QLabel("Non's Brain v1  •  PyTorch"))
        outer.addWidget(sidebar)

        main=QVBoxLayout(); main.setSpacing(12); outer.addLayout(main,1)
        top=QHBoxLayout()
        title_col=QVBoxLayout()
        title=QLabel("Панель обучения"); title.setStyleSheet("font-size:26px;font-weight:800;")
        caption=QLabel("Управляй обучением Non's, следи за качеством и сохраняй мозг."); caption.setObjectName("muted")
        title_col.addWidget(title); title_col.addWidget(caption); top.addLayout(title_col); top.addStretch(1)
        self.backend_badge=QLabel("BACKEND: ОЖИДАНИЕ"); self.backend_badge.setStyleSheet("background:#202d48;color:#b7c4dd;border-radius:9px;padding:9px 12px;font-weight:700;")
        top.addWidget(self.backend_badge); main.addLayout(top)

        self.tabs=QTabWidget(); main.addWidget(self.tabs,1)
        self.tabs.addTab(self._training_tab(),"Обучение")
        self.tabs.addTab(self._data_tab(),"Датасеты")
        self.tabs.addTab(self._model_tab(),"Модель и экспорт")
        self.tabs.addTab(self._logs_tab(),"Журнал")
        self.setCentralWidget(root)
        self.statusBar().showMessage("Готов к работе")
        self._set_running_controls(False)

    def _training_tab(self):
        page=QWidget(); root=QVBoxLayout(page); root.setContentsMargins(12,14,12,12); root.setSpacing(12)
        cards=QGridLayout(); cards.setSpacing(10)
        self.m_steps=self._add_metric(cards,0,"Шаги","0")
        self.m_speed=self._add_metric(cards,1,"Скорость","0 шаг/с")
        self.m_loss=self._add_metric(cards,2,"Последний Loss","—")
        self.m_epoch=self._add_metric(cards,3,"Эпоха","—")
        root.addLayout(cards)
        split=QSplitter(Qt.Horizontal)
        left=QWidget(); ll=QVBoxLayout(left); ll.setContentsMargins(0,0,6,0); ll.setSpacing(12)
        data_card,dl=panel("Источник данных","Файлы обрабатываются потоково — весь корпус не загружается в RAM.")
        self.data_label=QLabel("Добавь JSONL, NDJSON, CSV, TSV или TXT на вкладке «Датасеты»."); self.data_label.setWordWrap(True); self.data_label.setObjectName("muted")
        dl.addWidget(self.data_label)
        ll.addWidget(data_card)

        settings,sl=panel("Параметры обучения","Для RTX 5060 8 GB начни с batch size 256. Если хватает памяти — попробуй 512.")
        grid=QGridLayout(); grid.setHorizontalSpacing(12); grid.setVerticalSpacing(8)
        self.batch=self._spin(1,4096,256); self.epochs=self._spin(0,100000,1)
        self.epochs.setSpecialValueText("∞")
        self.lr=QDoubleSpinBox(); self.lr.setRange(0.000001,1); self.lr.setDecimals(6); self.lr.setSingleStep(0.0001); self.lr.setValue(0.001)
        self.vocab=self._spin(5,1200,1200); self.context=self._spin(1,12,12)
        self.embedding=self._spin(1,48,48); self.hidden=self._spin(1,128,128)
        self.max_steps=self._spin(0,100000000,0); self.max_steps.setSpecialValueText("Без лимита")
        self.log_every=self._spin(1,10000,50); self.shuffle=self._spin(1,100000,4096)
        self.save_every=self._spin(10,1000000,1000)
        self.max_records=self._spin(0,100000000,0); self.max_records.setSpecialValueText("Все записи")
        fields=[("Batch size",self.batch),("Эпохи (0 = бесконечно)",self.epochs),("Learning rate",self.lr),
                ("Размер словаря",self.vocab),("Context",self.context),("Embedding",self.embedding),
                ("Hidden",self.hidden),("Лимит шагов (0 = без лимита)",self.max_steps),
                ("Лог каждые N шагов",self.log_every),("Shuffle buffer",self.shuffle),
                ("Автосохранение, шагов",self.save_every),("Лимит записей (0 = все)",self.max_records)]
        for i,(label,widget) in enumerate(fields):
            grid.addWidget(QLabel(label),i//2*2,i%2)
            grid.addWidget(widget,i//2*2+1,i%2)
        sl.addLayout(grid)
        self.require_cuda=QCheckBox("Требовать CUDA — не запускать обучение на CPU"); self.require_cuda.setChecked(True)
        self.require_cuda.setToolTip("Если CUDA недоступна, запуск завершится ошибкой вместо незаметного перехода на CPU.")
        sl.addWidget(self.require_cuda)
        ll.addWidget(settings,1)
        split.addWidget(left)

        right=QWidget(); rl=QVBoxLayout(right); rl.setContentsMargins(6,0,0,0); rl.setSpacing(12)
        control,cl=panel("Управление","Бесконечное обучение: поставь эпохи в 0 и лимит шагов в 0.")
        buttons=QGridLayout()
        self.start_btn=QPushButton("▶  Начать обучение"); self.start_btn.setObjectName("primary")
        self.pause_btn=QPushButton("Ⅱ  Пауза"); self.stop_btn=QPushButton("■  Остановить"); self.stop_btn.setObjectName("danger")
        self.start_btn.clicked.connect(self.start_training); self.pause_btn.clicked.connect(self.toggle_pause); self.stop_btn.clicked.connect(self.stop_training)
        buttons.addWidget(self.start_btn,0,0,1,2); buttons.addWidget(self.pause_btn,1,0); buttons.addWidget(self.stop_btn,1,1)
        cl.addLayout(buttons)
        self.progress=QProgressBar(); self.progress.setRange(0,0); self.progress.setValue(0)
        self.progress_text=QLabel("Ожидание запуска"); self.progress_text.setObjectName("muted")
        cl.addWidget(self.progress); cl.addWidget(self.progress_text)
        rl.addWidget(control)
        graph,gl=panel("Динамика Loss","Последние значения обучения. Снижение Loss — полезный сигнал, но не гарантия диалогового качества.")
        self.loss_plot=LossPlot(); gl.addWidget(self.loss_plot)
        rl.addWidget(graph,1)
        self.recent_log=QTextEdit(); self.recent_log.setReadOnly(True); self.recent_log.setMaximumHeight(125); self.recent_log.setPlaceholderText("Здесь появятся события обучения…")
        rl.addWidget(self.recent_log)
        split.addWidget(right); split.setSizes([570,620])
        root.addWidget(split,1)
        return page

    def _add_metric(self,grid,col,title,value):
        card,val=metric(title,value); grid.addWidget(card,0,col); return val

    def _data_tab(self):
        page=QWidget(); lay=QVBoxLayout(page); lay.setContentsMargins(14,14,14,14); lay.setSpacing(12)
        card,cl=panel("Базы данных","Выбирай один или несколько JSON / JSONL / CSV / TSV / TXT-файлов. Обычные JSON-базы с массивом records поддерживаются напрямую.")
        row=QHBoxLayout()
        add=QPushButton("＋ Добавить файлы"); add.clicked.connect(self.add_data)
        folder=QPushButton("Добавить папку"); folder.clicked.connect(self.add_data_folder)
        remove=QPushButton("Удалить выбранные"); remove.clicked.connect(self.remove_data)
        clear=QPushButton("Очистить список"); clear.clicked.connect(self.clear_data)
        row.addWidget(add); row.addWidget(folder); row.addWidget(remove); row.addWidget(clear); row.addStretch(1); cl.addLayout(row)
        self.file_list=QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMinimumHeight(210)
        cl.addWidget(self.file_list)
        self.preview_btn=QPushButton("Проверить формат и примеры"); self.preview_btn.clicked.connect(self.preview_data)
        cl.addWidget(self.preview_btn)
        self.preview=QTextEdit(); self.preview.setReadOnly(True); self.preview.setMaximumHeight(190); cl.addWidget(self.preview)
        lay.addWidget(card); lay.addStretch(1)
        return page

    def _model_tab(self):
        page=QWidget(); lay=QVBoxLayout(page); lay.setContentsMargins(14,14,14,14); lay.setSpacing(12)
        card,cl=panel("Импорт мозга BrainLabsAi","Открой JSON, экспортированный из старой HTML-обучалки. Размеры архитектуры будут взяты из файла.")
        self.brain_path=QLineEdit(); self.brain_path.setPlaceholderText("Путь к BrainLabsAi JSON…")
        browse=QPushButton("Выбрать JSON"); browse.clicked.connect(self.choose_brain)
        row=QHBoxLayout(); row.addWidget(self.brain_path,1); row.addWidget(browse); cl.addLayout(row)
        self.brain_info=QLabel("Мозг не выбран."); self.brain_info.setObjectName("muted"); cl.addWidget(self.brain_info)
        lay.addWidget(card)
        out,ol=panel("Сохранение и восстановление","Checkpoint .pt сохраняет Adam и состояние обучения. Brain JSON можно импортировать обратно в HTML.")
        self.output=QLineEdit(str(Path(__file__).resolve().parent/"checkpoints"))
        choose=QPushButton("Папка сохранения"); choose.clicked.connect(self.choose_output)
        row2=QHBoxLayout(); row2.addWidget(self.output,1); row2.addWidget(choose); ol.addLayout(row2)
        self.resume_path=QLineEdit(); self.resume_path.setPlaceholderText("Необязательно: latest.pt для продолжения Python-тренировки")
        resume=QPushButton("Выбрать checkpoint"); resume.clicked.connect(self.choose_resume)
        row3=QHBoxLayout(); row3.addWidget(self.resume_path,1); row3.addWidget(resume); ol.addLayout(row3)
        lay.addWidget(out)
        lay.addStretch(1)
        return page

    def _logs_tab(self):
        page=QWidget(); lay=QVBoxLayout(page); lay.setContentsMargins(14,14,14,14)
        self.full_log=QTextEdit(); self.full_log.setReadOnly(True); self.full_log.setLineWrapMode(QTextEdit.NoWrap)
        lay.addWidget(self.full_log)
        return page

    def _spin(self,minimum,maximum,value):
        w=QSpinBox(); w.setRange(minimum,maximum); w.setValue(value); return w

    def _refresh_gpu(self):
        try:
            info=cuda_report()
            if info["available"]:
                self.gpu_name.setText(info["name"])
                self.gpu_memory.setText(f"VRAM свободно: {info['memory_free']/1024**3:.1f} / {info['memory_total']/1024**3:.1f} GB")
                self.gpu_status.setText(f"● CUDA доступна · PyTorch {info['torch']}")
                self.gpu_status.setStyleSheet("color:#5ad6a0;")
            else:
                self.gpu_name.setText("CUDA не найдена")
                self.gpu_memory.setText(f"PyTorch CUDA runtime: {info['cuda'] or 'нет'}")
                self.gpu_status.setText("● GPU-обучение заблокировано")
                self.gpu_status.setStyleSheet("color:#ff7d8d;")
        except Exception as exc:
            self.gpu_name.setText("Ошибка проверки")
            self.gpu_status.setText(str(exc)[:90])

    DATASET_SUFFIXES = (".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt",
                        ".json.gz", ".jsonl.gz", ".ndjson.gz", ".csv.gz", ".tsv.gz")

    def _last_data_directory(self) -> str:
        if self.data_paths:
            return str(Path(self.data_paths[-1]).parent)
        default = Path(__file__).resolve().parent.parent / "DataBase"
        return str(default if default.is_dir() else Path.home())

    def _load_saved_datasets(self):
        saved = self.settings.value("datasets/paths", [])
        if isinstance(saved, str):
            saved = [saved]
        self.data_paths = [str(Path(p)) for p in (saved or []) if Path(p).is_file()]
        if not self.data_paths:
            default = Path(__file__).resolve().parent.parent / "DataBase"
            if default.is_dir():
                self.data_paths = sorted(
                    str(p.resolve()) for p in default.rglob("*")
                    if p.is_file() and p.name.lower().endswith(self.DATASET_SUFFIXES)
                )
        self._update_files()

    def add_data(self):
        paths,_=QFileDialog.getOpenFileNames(
            self, "Выбрать базы данных", self._last_data_directory(),
            "Базы данных (*.json *.jsonl *.ndjson *.csv *.tsv *.txt *.json.gz *.jsonl.gz *.ndjson.gz *.csv.gz *.tsv.gz);;Все файлы (*)"
        )
        for path in paths:
            resolved = str(Path(path).resolve())
            if resolved not in self.data_paths:
                self.data_paths.append(resolved)
        self._update_files()

    def add_data_folder(self):
        folder=QFileDialog.getExistingDirectory(self,"Выбрать папку с базами",self._last_data_directory())
        if not folder:
            return
        found=sorted(
            str(path.resolve()) for path in Path(folder).rglob("*")
            if path.is_file() and path.name.lower().endswith(self.DATASET_SUFFIXES)
        )
        added=0
        for path in found:
            if path not in self.data_paths:
                self.data_paths.append(path)
                added+=1
        self._update_files()
        if not found:
            QMessageBox.information(self,"Базы не найдены","В выбранной папке нет поддерживаемых JSON / CSV / TXT-файлов.")
        else:
            self.statusBar().showMessage(f"Добавлено баз: {added}; всего выбрано: {len(self.data_paths)}",5000)

    def remove_data(self):
        selected=self.file_list.selectedItems()
        if not selected:
            QMessageBox.information(self,"Выбор базы","Выдели одну или несколько строк, которые нужно удалить.")
            return
        removed={item.data(Qt.UserRole) for item in selected}
        self.data_paths=[path for path in self.data_paths if path not in removed]
        self._update_files()

    def clear_data(self):
        if self.running:
            return
        self.data_paths=[]
        self._update_files()

    def _update_files(self):
        self.file_list.clear()
        total=0
        for path in self.data_paths:
            source=Path(path)
            try:
                size=source.stat().st_size if source.is_file() else 0
            except OSError:
                size=0
            total+=size
            item=QListWidgetItem(f"{source.name}  ·  {size/1024**2:.2f} MB")
            item.setData(Qt.UserRole,path)
            item.setToolTip(path)
            if not source.is_file():
                item.setText(f"{source.name}  ·  файл не найден")
            self.file_list.addItem(item)
        self.settings.setValue("datasets/paths",self.data_paths)
        self.data_summary.setText(
            f"{len(self.data_paths)} баз/файлов · {total/1024**2:.1f} MB"
            if self.data_paths else "Базы не выбраны"
        )
        self.data_label.setText(
            "\n".join(Path(p).name for p in self.data_paths)
            if self.data_paths else "Добавь базы на вкладке «Датасеты»."
        )

    def preview_data(self):
        if not self.data_paths:
            QMessageBox.information(self,"Нет баз","Сначала добавь хотя бы одну базу."); return
        from dataset import preview_records
        lines=[]
        errors=[]
        for path in self.data_paths:
            try:
                records=preview_records(path,5)
                lines.append(f"{Path(path).name}: показано примеров — {len(records)}")
                for record in records:
                    if record["type"]=="qa":
                        lines.append(f"  В: {record['user'][:160]}\n  О: {record['assistant'][:160]}")
                    else:
                        lines.append(f"  Текст: {record['text'][:250]}")
                if not records:
                    lines.append("  Подходящих обучающих записей не найдено.")
            except Exception as exc:
                errors.append(f"{Path(path).name}: {exc}")
                lines.append(f"{Path(path).name}: ОШИБКА — {exc}")
        self.preview.setPlainText("\n".join(lines))
        if errors:
            QMessageBox.warning(self,"Некоторые базы не прочитаны","\n".join(errors))

    def choose_brain(self):
        path,_=QFileDialog.getOpenFileName(self,"Импорт мозга BrainLabsAi","","Brain JSON (*.json)")
        if not path:return
        try:
            brain=load_brain(path); model=brain["model"]
            self.brain_path.setText(path)
            self.brain_info.setText(
                f"Brain v1 · {len(brain['vocab']):,} токенов · context {model['contextSize']} · "
                f"embedding {model['embeddingSize']} · hidden {model['hiddenSize']} · "
                f"шагов {brain.get('training',{}).get('steps',0):,}")
            self.context.setValue(int(model["contextSize"])); self.embedding.setValue(int(model["embeddingSize"]))
            self.hidden.setValue(int(model["hiddenSize"])); self.vocab.setValue(len(brain["vocab"]))
        except Exception as exc:
            QMessageBox.critical(self,"Не удалось открыть Brain JSON",str(exc))

    def choose_output(self):
        path=QFileDialog.getExistingDirectory(self,"Папка сохранения",self.output.text())
        if path:self.output.setText(path)

    def choose_resume(self):
        path,_=QFileDialog.getOpenFileName(self,"Продолжить обучение","", "PyTorch checkpoint (*.pt)")
        if path:self.resume_path.setText(path)

    def start_training(self):
        if self.running:return
        if not self.data_paths:
            QMessageBox.warning(self,"Нет датасетов","Добавь хотя бы один файл на вкладке «Датасеты»."); return
        if self.require_cuda.isChecked() and not torch.cuda.is_available():
            QMessageBox.critical(self,"CUDA недоступна","Обучение не запущено. Установи CUDA-сборку PyTorch и проверь вкладку GPU."); return
        if self.brain_path.text() and self.resume_path.text():
            QMessageBox.warning(self,"Конфликт импорта","Выбери импорт Brain JSON или checkpoint, но не оба сразу."); return
        config={
            "data_paths":list(self.data_paths),"output_dir":self.output.text().strip() or "checkpoints",
            "epochs":self.epochs.value(),"batch_size":self.batch.value(),"learning_rate":self.lr.value(),
            "vocab_limit":self.vocab.value(),"context":self.context.value(),"embedding":self.embedding.value(),
            "hidden":self.hidden.value(),"max_steps":self.max_steps.value(),"max_records":self.max_records.value(),
            "shuffle_buffer":self.shuffle.value(),"log_every":self.log_every.value(),
            "save_every_steps":self.save_every.value(),"seed":42,
            "require_cuda":self.require_cuda.isChecked(),"import_brain":self.brain_path.text().strip(),
            "resume_path":self.resume_path.text().strip(),
        }
        self.stop_event=threading.Event(); self.pause_event=threading.Event()
        self.worker_thread=QThread(self)
        self.worker=TrainingWorker(config,self.stop_event,self.pause_event)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.event.connect(self.on_worker_event)
        self.worker.failed.connect(self.on_worker_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.on_worker_finished)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.running=True; self._set_running_controls(True)
        self.backend_badge.setText("BACKEND: ЗАПУСК…")
        self.nav_status.setText("●  Обучение"); self.nav_status.setStyleSheet("color:#5ad6a0;font-weight:700;")
        self.loss_history=[]; self.loss_plot.set_data([])
        self.worker_thread.start()

    def toggle_pause(self):
        if not self.running:return
        if self.pause_event.is_set():
            self.pause_event.clear(); self.pause_btn.setText("Ⅱ  Пауза"); self._log("Обучение продолжено.")
            self.nav_status.setText("●  Обучение")
        else:
            self.pause_event.set(); self.pause_btn.setText("▶  Продолжить"); self._log("Обучение на паузе.")
            self.nav_status.setText("Ⅱ  Пауза")

    def stop_training(self):
        if self.running:
            self.stop_event.set(); self.pause_event.clear()
            self.stop_btn.setEnabled(False); self.progress_text.setText("Останавливаю и сохраняю…")

    def _set_running_controls(self,running):
        self.start_btn.setEnabled(not running); self.pause_btn.setEnabled(running); self.stop_btn.setEnabled(running)
        self.pause_btn.setText("Ⅱ  Пауза")
        self.batch.setEnabled(not running); self.epochs.setEnabled(not running)
        self.require_cuda.setEnabled(not running)

    def on_worker_event(self,event):
        kind=event.get("type")
        if kind=="status":
            self._log(event.get("message") or f"Устройство: {event.get('device')} · {event.get('gpu','')}")
        elif kind=="scan":
            self.progress.setRange(0,0)
            self.progress_text.setText(f"Сканирование словаря · {event.get('records',0):,} записей")
        elif kind=="ready":
            self.total_steps=event["steps"]
            self.current_device=event["device"]
            self.backend_badge.setText("BACKEND: "+("CUDA · "+torch.cuda.get_device_name(0) if event["device"]=="cuda" else "CPU"))
            self.m_steps.setText(f"{self.total_steps:,}")
            self.progress.setRange(0,0); self.progress_text.setText("Обучение запущено")
            self._log(f"Модель готова · словарь {event['vocab']:,} · устройство {event['device']}")
        elif kind=="progress":
            self.total_steps=event["steps"]; self.last_loss=event["loss"]
            self.m_steps.setText(f"{self.total_steps:,}")
            self.m_speed.setText(f"{event['speed']:.1f} шаг/с")
            self.m_loss.setText(f"{event['loss']:.5f}")
            self.m_epoch.setText(str(event["epoch"]))
            self.loss_history.append(event["loss"]); self.loss_history=self.loss_history[-500:]
            self.loss_plot.set_data(self.loss_history)
            self.progress_text.setText(f"Эпоха {event['epoch']} · {event['run_steps']:,} шагов в этом запуске · {event['elapsed']:.0f} сек")
        elif kind=="saved":
            self._log(f"Checkpoint сохранён: {event['path']}")
        elif kind=="epoch":
            self._log(f"Эпоха {event['epoch']} · средний Loss {event['loss']:.5f}")
            self._log(f"Brain JSON экспортирован: {event['export']}")
        elif kind=="finished":
            self._log(f"Готово. Всего шагов: {event['steps']:,}; за запуск: {event['run_steps']:,}.")
            if event.get("export"): self._log("Итоговый Brain: "+event["export"])
            self.progress_text.setText("Остановлено пользователем" if event.get("stopped") else "Обучение завершено")
            self.progress.setRange(0,100); self.progress.setValue(100)
        self.statusBar().showMessage(self.progress_text.text())

    def on_worker_failed(self,message):
        self._log("ОШИБКА: "+message)
        QMessageBox.critical(self,"Ошибка обучения",message)

    def on_worker_finished(self):
        self.running=False; self._set_running_controls(False)
        self.nav_status.setText("●  Ожидание"); self.nav_status.setStyleSheet("color:#8fa0bd;font-weight:600;")
        if self.current_device=="cuda":
            self.backend_badge.setText("BACKEND: CUDA · последнее обучение")
        else:
            self.backend_badge.setText("BACKEND: "+self.current_device.upper())
        self.statusBar().showMessage("Готово")
        self.worker=None; self.worker_thread=None

    def _log(self,message):
        self.full_log.append(message); self.recent_log.append(message)

    def closeEvent(self,event):
        if self.running:
            answer=QMessageBox.question(self,"Обучение идёт","Остановить обучение и сохранить состояние перед выходом?")
            if answer!=QMessageBox.Yes:
                event.ignore(); return
            self.stop_event.set(); self.pause_event.clear()
            if self.worker_thread:self.worker_thread.quit(); self.worker_thread.wait(15000)
        event.accept()


class LossPlot(QWidget):
    """Small dependency-free loss chart."""
    def __init__(self):
        super().__init__(); self.values=[]; self.setMinimumHeight(180); self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)

    def set_data(self,values):
        self.values=list(values); self.update()

    def paintEvent(self,event):
        from PySide6.QtGui import QPainter, QPen
        from PySide6.QtCore import QPointF, QRectF
        p=QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        rect=self.rect().adjusted(12,10,-12,-18)
        p.setPen(QPen(QColor("#263550"),1))
        for n in range(4):
            y=rect.top()+rect.height()*n/3
            p.drawLine(int(rect.left()),int(y),int(rect.right()),int(y))
        if len(self.values)>=2:
            low=min(self.values); high=max(self.values)
            span=max(1e-8,high-low)
            points=[]
            count=len(self.values)
            for i,value in enumerate(self.values):
                x=rect.left()+rect.width()*i/(count-1)
                y=rect.bottom()-rect.height()*(value-low)/span
                points.append(QPointF(x,y))
            p.setPen(QPen(QColor("#9b91ff"),2))
            for a,b in zip(points,points[1:]): p.drawLine(a,b)
        else:
            p.setPen(QPen(QColor("#8fa0bd"),1))
            p.drawText(rect,Qt.AlignmentFlag.AlignCenter,"График появится после первых шагов")
        p.end()

