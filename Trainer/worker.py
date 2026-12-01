"""Qt worker wrapper for the training engine."""
from __future__ import annotations
import threading
from PySide6.QtCore import QObject, Signal, Slot
from trainers import train


class TrainingWorker(QObject):
    event = Signal(dict)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, config: dict, stop_event: threading.Event, pause_event: threading.Event):
        super().__init__()
        self.config=config
        self.stop_event=stop_event
        self.pause_event=pause_event

    @Slot()
    def run(self):
        try:
            train(self.config,self.event.emit,self.stop_event,self.pause_event)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()
