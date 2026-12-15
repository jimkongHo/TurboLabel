# -*- coding: utf-8 -*-
"""通用 QThread 工作器（独立实现）。

用法：
    thread = QThread()
    worker = GenericWorker(fn, *args, **kwargs)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    thread.finished.connect(thread.deleteLater)
    thread.start()
注意：调用方必须持有 thread/worker 引用直到 finished，防止被 GC 回收。
"""

from PySide6.QtCore import QObject, Signal, Slot


class GenericWorker(QObject):
    finished = Signal()
    error = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    @Slot()
    def run(self):
        try:
            self._fn(*self._args, **self._kwargs)
        except Exception as e:
            try:
                self.error.emit(str(e))
            except RuntimeError:
                pass
        finally:
            try:
                self.finished.emit()
            except RuntimeError:
                pass