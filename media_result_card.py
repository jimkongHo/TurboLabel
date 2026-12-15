"""
Label Agent「创作」模式的结果卡片（纯界面层）。

- MediaResultCard：一轮生成（图片 / 视频）的结果卡。状态行（正在生成 / 已完成 / 已停止 / 失败）
  + 缩略图网格 + 底部操作（另存为… / 打开所在文件夹 / 用作参考图）。
- MediaPreviewDialog：点击图片缩略图后的大图预览。
- _VideoThumb：视频封面（首帧 + 播放角标）；点击后在卡片内直接播放，再点一次停止。
  播放需要 PySide6.QtMultimedia；不可用时点击封面调用系统播放器。

只负责外观与基础交互；生成、保存目录等业务在 LabelAgentPanel / media_agent_client。
样式配色取自 label_agent_window.agent_palette()，随主题重绘（retheme）。
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QImageReader, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

try:   # 视频内嵌播放为可选能力：没有 QtMultimedia 时退化为系统播放器
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget
    _HAS_PLAYER = True
except Exception:  # pragma: no cover - 取决于运行环境的 PySide6 组件
    _HAS_PLAYER = False

try:
    from label_agent_window import agent_palette
except Exception:  # pragma: no cover - 仅在不依赖悬浮窗的离屏测试里可能缺失
    agent_palette = None  # type: ignore


def _palette() -> dict:
    return agent_palette() if callable(agent_palette) else {
        "card": "#26282e", "line": "#2f3238", "txt": "#e7e9ee", "sub": "#9aa0aa",
        "dim": "#6f7580", "hover": "#2c2f35", "ok": "#39c07a", "err": "#ff6b6b",
        "warn": "#e8a23c", "accent_txt": "#8fb7ff", "accent_soft": "rgba(61,123,255,0.16)",
    }


def _load_thumb(path: str, side: int) -> QPixmap:
    """按缩略图边长解码（QImageReader 直接输出缩放后的尺寸，避免整张 4K 图进内存）。"""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if not size.isValid():
        pm = QPixmap(path)
        return pm
    short = max(1, min(size.width(), size.height()))
    scale = side * 2.0 / short          # 2x：高分屏下仍然清晰
    reader.setScaledSize(QSize(max(1, int(size.width() * scale)), max(1, int(size.height() * scale))))
    img = reader.read()
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap(path)


class _ImageThumb(QFrame):
    """结果缩略图：圆角、居中裁切成正方形；点击发出预览请求。"""

    clicked = Signal(str)

    SIDE = 150

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self._path = path
        self.setObjectName("MediaThumb")
        self.setFixedSize(self.SIDE, self.SIDE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(os.path.basename(path) + "\n点击查看大图")
        self._pixmap = _load_thumb(path, self.SIDE)

    def path(self) -> str:
        return self._path

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, self.SIDE, self.SIDE), 8, 8)
        p.setClipPath(clip)
        pm = self._pixmap
        if pm.isNull():
            p.fillRect(self.rect(), QColor(0, 0, 0, 50))
        else:
            # 等比放大到铺满后居中裁切
            scaled = pm.scaled(self.SIDE, self.SIDE, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                               Qt.TransformationMode.SmoothTransformation)
            x = (self.SIDE - scaled.width()) / 2
            y = (self.SIDE - scaled.height()) / 2
            p.drawPixmap(QPoint(int(x), int(y)), scaled)
        p.end()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._path)
        super().mouseReleaseEvent(event)


class _ClickVideo(QVideoWidget if _HAS_PLAYER else QWidget):  # type: ignore[misc]
    """内嵌播放画面：点击停止播放、回到封面。"""
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _load_video_poster(path: str) -> QPixmap:
    """视频首帧作为封面（解码库为可选依赖，取不到时返回空图，只显示播放角标）。"""
    try:
        from media_agent_client import extract_frame
        data = extract_frame(path)
        if not data:
            return QPixmap()
        pm = QPixmap()
        pm.loadFromData(data)
        return pm
    except Exception:
        return QPixmap()


class _VideoThumb(QFrame):
    """视频封面：16:9 圆角画面 + 居中播放角标；点击在卡片内播放，再点一次停止。

    宽度随卡片可用宽度变化（160–320），高度按 16:9 跟随。
    """

    clicked = Signal(str)

    MIN_W, MAX_W = 160, 520

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self._path = path
        self.setObjectName("MediaVideo")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(os.path.basename(path) + "\n点击播放，播放时点击画面停止")
        self._pixmap = _load_video_poster(path)
        self._player = None
        self._video: Optional[_ClickVideo] = None
        self.set_width(272)

    def path(self) -> str:
        return self._path

    def set_width(self, w: int) -> None:
        w = max(self.MIN_W, min(self.MAX_W, int(w)))
        self.setFixedSize(w, w * 9 // 16)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._video is not None:
            self._video.setGeometry(self.rect())

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(0, 0, self.width(), self.height())
        clip = QPainterPath()
        clip.addRoundedRect(r, 8, 8)
        p.setClipPath(clip)
        pm = self._pixmap
        if pm.isNull():
            p.fillRect(self.rect(), QColor(0, 0, 0, 50))
        else:
            scaled = pm.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                               Qt.TransformationMode.SmoothTransformation)
            x = (self.width() - scaled.width()) / 2
            y = (self.height() - scaled.height()) / 2
            p.drawPixmap(QPoint(int(x), int(y)), scaled)
        # 半透明遮罩 + 播放角标
        p.fillRect(self.rect(), QColor(0, 0, 0, 56))
        cx, cy = self.width() / 2, self.height() / 2
        rad = max(14, min(22, self.height() * 0.16))
        p.setBrush(QColor(255, 255, 255, 52))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPoint(int(cx), int(cy)), int(rad), int(rad))
        tri = QPainterPath()
        s = rad * 0.9
        tri.moveTo(cx - s * 0.38, cy - s * 0.6)
        tri.lineTo(cx + s * 0.62, cy)
        tri.lineTo(cx - s * 0.38, cy + s * 0.6)
        tri.closeSubpath()
        p.setBrush(QColor(255, 255, 255, 235))
        p.drawPath(tri)
        p.end()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._path)
        super().mouseReleaseEvent(event)

    def play(self) -> None:
        """开始播放：有 QtMultimedia 时在封面位置内嵌播放，否则调用系统播放器。"""
        if not _HAS_PLAYER:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._path))
            return
        if self._video is None:
            self._video = _ClickVideo(self)
            self._player = QMediaPlayer(self)
            self._player.setVideoOutput(self._video)
            self._video.clicked.connect(self.stop)
            # 播放器自己的信号里不能同步调用 stop()（在信号发射过程中重入播放器会中止进程），延后一拍；
            # 槽函数自身也不能抛异常（Qt 绑定层会中止进程）
            self._player.errorOccurred.connect(lambda *_: QTimer.singleShot(0, self._safe_stop))
            self._player.mediaStatusChanged.connect(self._on_media_status)
        self._video.setGeometry(self.rect())
        self._video.show()
        self._video.raise_()
        self._player.setSource(QUrl.fromLocalFile(self._path))
        self._player.play()

    def _on_media_status(self, status) -> None:
        """播放到结尾：回到封面。"""
        try:
            if status == QMediaPlayer.MediaStatus.EndOfMedia:
                QTimer.singleShot(0, self._safe_stop)
        except Exception:
            pass

    def _safe_stop(self) -> None:
        try:
            self.stop()
        except RuntimeError:
            pass   # 封面控件已随会话删除

    def stop(self) -> None:
        if self._player is not None:
            try:
                self._player.stop()
            except RuntimeError:
                pass
        if self._video is not None:
            try:
                self._video.hide()
            except RuntimeError:
                pass


class _PreviewScroll(QScrollArea):
    """预览滚动区：点击图片区域关闭预览。"""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class MediaPreviewDialog(QDialog):
    """大图预览：图片按屏幕可用区域等比缩放；Esc 或点击「关闭」退出。

    底部操作与结果卡一致：另存为… / 打开所在文件夹 / 用作参考图（转发给结果卡处理）。
    """

    save_requested = Signal(object)
    reveal_requested = Signal(object)
    use_ref_requested = Signal(object)

    def __init__(self, paths: Sequence[str], current: str, parent=None):
        super().__init__(parent)
        self._paths = list(paths)
        self._current = current
        self._pixmaps = {}
        self.setObjectName("MediaPreview")
        self.setWindowTitle(os.path.basename(current))
        self.setModal(True)
        self.setMinimumSize(360, 300)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 10)
        lay.setSpacing(8)
        self._scroll = _PreviewScroll()
        self._scroll.setWidgetResizable(True)
        self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._scroll.clicked.connect(self.reject)
        self._label = QLabel()
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet("background: transparent;")
        self._scroll.setWidget(self._label)
        lay.addWidget(self._scroll, 1)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._caption = QLabel("")
        self._caption.setStyleSheet("background: transparent;")
        row.addWidget(self._caption)
        row.addStretch(1)
        self.btn_save = QPushButton("另存为…")
        self.btn_reveal = QPushButton("打开所在文件夹")
        self.btn_use_ref = QPushButton("用作参考图")
        self.btn_close = QPushButton("关闭")
        self.btn_save.setObjectName("MediaDialogBtn")
        self.btn_reveal.setObjectName("MediaDialogBtn")
        self.btn_use_ref.setObjectName("MediaDialogBtn")
        self.btn_close.setObjectName("MediaDialogBtn")
        for b in (self.btn_save, self.btn_reveal, self.btn_use_ref, self.btn_close):
            row.addWidget(b)
        lay.addLayout(row)

        self.btn_save.clicked.connect(lambda: self.save_requested.emit([self._current]))
        self.btn_reveal.clicked.connect(lambda: self.reveal_requested.emit([self._current]))
        self.btn_use_ref.clicked.connect(lambda: self.use_ref_requested.emit([self._current]))
        self.btn_close.clicked.connect(self.reject)
        self.show_path(current)
        self._fit_to_screen()

    # ---- 显示 ----
    def show_path(self, path: str) -> None:
        if path not in self._paths:
            return
        self._current = path
        self.setWindowTitle(os.path.basename(path))
        pm = self._pixmaps.get(path)
        if pm is None:
            pm = QPixmap(path)
            self._pixmaps[path] = pm
        self._full = pm
        self._caption.setText(f"{os.path.basename(path)}　{pm.width()} × {pm.height()}"
                              if not pm.isNull() else os.path.basename(path))
        self._apply_fit()
        self._scroll.verticalScrollBar().setValue(0)
        self._scroll.horizontalScrollBar().setValue(0)

    def _apply_fit(self) -> None:
        pm = getattr(self, "_full", None)
        if pm is None or pm.isNull():
            self._label.setText("无法读取图片")
            self._label.setPixmap(QPixmap())
            return
        avail = self._scroll.viewport().size()
        w = max(80, avail.width() - 2)
        h = max(80, avail.height() - 2)
        scaled = pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
        self._label.setPixmap(scaled)
        self._label.resize(scaled.size())

    def _fit_to_screen(self) -> None:
        screen = self.screen() or self._scroll.screen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        pm = getattr(self, "_full", None)
        pw = pm.width() if pm is not None and not pm.isNull() else 900
        ph = pm.height() if pm is not None and not pm.isNull() else 640
        self.resize(max(420, min(int(avail.width() * 0.9), pw + 40)),
                    max(320, min(int(avail.height() * 0.9), ph + 92)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_fit()

    def keyPressEvent(self, event) -> None:
        # 左右方向键在同一轮的多张结果之间切换
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and len(self._paths) > 1:
            i = self._paths.index(self._current)
            step = -1 if event.key() == Qt.Key.Key_Left else 1
            self.show_path(self._paths[(i + step) % len(self._paths)])
            return
        super().keyPressEvent(event)

    # ---- 操作（与结果卡共用） ----
    def save_as(self, paths: Sequence[str]) -> List[str]:
        return save_images_dialog(self, paths)

    def reveal(self, paths: Sequence[str]) -> None:
        reveal_paths(paths)


def _is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".mp4", ".webm", ".mov", ".m4v")


def save_images_dialog(parent: QWidget, paths: Sequence[str]) -> List[str]:
    """「另存为…」：多张时选目标文件夹（保持原文件名），单个文件时选保存路径。返回保存后的路径。"""
    paths = [p for p in paths if p and os.path.isfile(p)]
    if not paths:
        return []
    first = paths[0]
    if len(paths) == 1:
        video = _is_video(first)
        dest, _ = QFileDialog.getSaveFileName(
            parent, "保存视频" if video else "保存图片", first,
            "视频 (*.mp4 *.webm *.mov)" if video else "图片 (*.png *.jpg *.jpeg *.webp)")
        if not dest:
            return []
        dest = _unique_path(dest)
        try:
            _copy_file(first, dest)
        except OSError:
            return []
        return [dest]
    folder = QFileDialog.getExistingDirectory(parent, "选择保存文件夹", os.path.dirname(first))
    if not folder:
        return []
    out: List[str] = []
    for src in paths:
        dest = _unique_path(os.path.join(folder, os.path.basename(src)))
        try:
            _copy_file(src, dest)
            out.append(dest)
        except OSError:
            pass
    return out


def reveal_paths(paths: Sequence[str]) -> None:
    """用系统文件管理器打开第一个文件所在的文件夹。"""
    for p in paths:
        if p and os.path.isdir(os.path.dirname(p)):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(p)))
            return


def _unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


def _copy_file(src: str, dest: str) -> None:
    with open(src, "rb") as f:
        data = f.read()
    with open(dest, "wb") as f:
        f.write(data)


class MediaResultCard(QFrame):
    """一轮生成（图片或视频）的结果卡。

    状态：running（正在生成，可带进度文字）→ done（缩略图 + 操作）/ stopped / error。
    图片缩略图点击打开大图预览；视频封面点击在卡片内播放。
    对外信号把操作交给控制器处理（保存与打开文件夹由本模块的对话框完成）。
    """

    save_requested = Signal(object)        # List[str]
    reveal_requested = Signal(object)      # List[str]
    use_ref_requested = Signal(object)     # List[str]

    THUMB_GAP = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("MediaResultCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._state = "running"
        self._paths: List[str] = []
        self._thumbs: List[QWidget] = []
        self._has_video = False
        self._cols = 0
        self._maxw = 0
        self._spec: Optional[dict] = None       # 控制器挂载的生成参数（重新生成时用）

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(7)
        self._dot = QLabel("●")
        self._dot.setObjectName("MediaDot")
        head.addWidget(self._dot)
        self.status = QLabel("正在生成…")
        self.status.setObjectName("MediaState")
        self.status.setWordWrap(True)
        head.addWidget(self.status, 1)
        outer.addLayout(head)

        # 提示行：参考图被忽略 / 跳过等「没有按预期生效」的情况（黄色，仅在有内容时显示）
        self.notice = QLabel("")
        self.notice.setObjectName("MediaNotice")
        self.notice.setWordWrap(True)
        self.notice.hide()
        outer.addWidget(self.notice)

        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(self.THUMB_GAP)
        self._grid_host = QWidget()
        self._grid_host.setStyleSheet("background: transparent;")
        self._grid_host.setLayout(self._grid)
        self._grid_host.hide()
        outer.addWidget(self._grid_host)

        tools = QHBoxLayout()
        tools.setContentsMargins(0, 2, 0, 0)
        tools.setSpacing(2)
        self.btn_save = QPushButton("另存为…")
        self.btn_reveal = QPushButton("打开所在文件夹")
        self.btn_use_ref = QPushButton("用作参考图")
        for b in (self.btn_save, self.btn_reveal, self.btn_use_ref):
            b.setObjectName("MediaToolBtn")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            tools.addWidget(b)
        tools.addStretch(1)
        self._tools = QWidget()
        self._tools.setStyleSheet("background: transparent;")
        self._tools.setLayout(tools)
        self._tools.hide()
        outer.addWidget(self._tools)

        self.error = QLabel("")
        self.error.setObjectName("MediaError")
        self.error.setWordWrap(True)
        self.error.hide()
        outer.addWidget(self.error)

        self.btn_save.clicked.connect(lambda: self.save_requested.emit(list(self._paths)))
        self.btn_reveal.clicked.connect(lambda: self.reveal_requested.emit(list(self._paths)))
        self.btn_use_ref.clicked.connect(lambda: self.use_ref_requested.emit(list(self._paths)))
        # 保存 / 打开文件夹是纯界面行为，默认在这里直接处理；控制器可以覆盖
        self.save_requested.connect(lambda ps: save_images_dialog(self, ps))
        self.reveal_requested.connect(reveal_paths)
        self.retheme()

    # ---- 状态 ----
    def state(self) -> str:
        return self._state

    def paths(self) -> List[str]:
        return list(self._paths)

    def set_running(self, text: str = "正在生成…") -> None:
        self._set_state("running", text)

    def set_progress(self, text: str) -> None:
        if self._state == "running" and text:
            self.status.setText(text)

    def set_done(self, paths: Sequence[str], note: str = "") -> None:
        self.stop_playback()
        self._paths = [p for p in paths if p and os.path.isfile(p)]
        for t in self._thumbs:
            try:
                t.clicked.disconnect()
            except (RuntimeError, TypeError):
                pass
            t.deleteLater()
        self._thumbs = []
        self._cols = 0
        self._has_video = False
        for p in self._paths:
            if _is_video(p):
                self._has_video = True
                t: QWidget = _VideoThumb(p, self._grid_host)
                t.clicked.connect(self._play_video)
            else:
                t = _ImageThumb(p, self._grid_host)
                t.clicked.connect(self._preview)
            self._thumbs.append(t)
        self._grid_host.setVisible(bool(self._thumbs))
        self._tools.setVisible(bool(self._thumbs))
        n_img = sum(1 for p in self._paths if not _is_video(p))
        n_vid = len(self._paths) - n_img
        if n_vid and not n_img:
            text = "已生成视频" if n_vid == 1 else f"已生成 {n_vid} 个视频"
        elif n_img and not n_vid:
            text = f"已生成 {n_img} 张图片"
        else:
            text = f"已生成 {n_img} 张图片、{n_vid} 个视频"
        self.btn_use_ref.setText("截取首帧用作参考图" if (self._has_video and not n_img) else "用作参考图")
        self.btn_use_ref.setToolTip(
            "抽取视频的第一帧作为参考图（生成的图片文件与视频放在同一文件夹）"
            if self._has_video else "把生成结果放进输入框的附件条，作为下一条消息的参考图")
        self._set_state("done", text if self._paths else "未生成内容")
        if note:
            self.status.setToolTip(note)
        self._relayout()

    def stop_playback(self) -> None:
        """停止卡内正在播放的视频（重新生成 / 删除 / 切换会话前调用）。"""
        for t in self._thumbs:
            if isinstance(t, _VideoThumb):
                t.stop()

    def set_stopped(self) -> None:
        self._set_state("stopped", "已停止")

    def set_notice(self, text: str) -> None:
        """显示一条提示（可多次调用，逐条追加）。"""
        text = (text or "").strip()
        if not text:
            return
        old = self.notice.text()
        self.notice.setText(f"{old}\n{text}" if old else text)
        self.notice.setVisible(True)

    def set_error(self, message: str) -> None:
        self._set_state("error", "生成失败")
        self.error.setText(message or "未知错误")
        self.error.setVisible(bool(message))

    def _set_state(self, state: str, text: str) -> None:
        self._state = state
        self.status.setText(text)
        for w in (self._dot, self.status):
            w.setProperty("state", state)
            w.style().unpolish(w)
            w.style().polish(w)
        if state != "running":
            self.error.setVisible(bool(self.error.text()) and state == "error")

    # ---- 宽度 / 布局 ----
    def set_content_max_width(self, maxw: int) -> None:
        """由对话区在加入 / 宽度变化时调用：卡片撑满可用宽度，缩略图按宽度决定每行张数。"""
        self._maxw = max(240, int(maxw))
        self.setFixedWidth(self._maxw)
        self._relayout()

    def _relayout(self) -> None:
        if self._has_video:
            # 视频封面占满卡片宽度（按 16:9 定高）；宽度变化时需要重新定尺寸
            for t in self._thumbs:
                if isinstance(t, _VideoThumb):
                    t.set_width(self._maxw - 24)
            cols = 1
        else:
            cols = max(1, min(3, (self._maxw - 24 + self.THUMB_GAP) // (_ImageThumb.SIDE + self.THUMB_GAP)))
        if cols == self._cols and self._grid.count():
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for i, t in enumerate(self._thumbs):
            self._grid.addWidget(t, i // cols, i % cols)

    # ---- 交互 ----
    def _play_video(self, path: str) -> None:
        for t in self._thumbs:
            if isinstance(t, _VideoThumb) and t.path() != path:
                t.stop()
            if isinstance(t, _VideoThumb) and t.path() == path:
                t.play()
    def _preview(self, path: str) -> None:
        dlg = MediaPreviewDialog(self._paths, path, self.window())
        dlg.save_requested.connect(lambda ps: save_images_dialog(dlg, ps))
        dlg.reveal_requested.connect(reveal_paths)
        dlg.use_ref_requested.connect(self.use_ref_requested)
        dlg.exec()

    def retheme(self) -> None:
        p = _palette()
        self.setStyleSheet(f"""
        QFrame#MediaResultCard {{
            background: {p['card']}; border: 1px solid {p['line']}; border-radius: 10px;
        }}
        QLabel#MediaDot {{ font-size: 11px; }}
        QLabel#MediaDot[state="running"] {{ color: {p['accent_txt']}; }}
        QLabel#MediaDot[state="done"] {{ color: {p['ok']}; }}
        QLabel#MediaDot[state="stopped"] {{ color: {p['warn']}; }}
        QLabel#MediaDot[state="error"] {{ color: {p['err']}; }}
        QLabel#MediaState {{ color: {p['sub']}; font-size: 12.5px; background: transparent; }}
        QLabel#MediaState[state="done"] {{ color: {p['txt']}; }}
        QLabel#MediaState[state="error"] {{ color: {p['err']}; }}
        QLabel#MediaError {{ color: {p['err']}; font-size: 12px; background: transparent; }}
        QLabel#MediaNotice {{ color: {p['warn']}; font-size: 12px; background: transparent; }}
        QFrame#MediaThumb {{ background: {p['hover']}; border: none; border-radius: 8px; }}
        QFrame#MediaVideo {{ background: {p['hover']}; border: none; border-radius: 8px; }}
        QPushButton#MediaToolBtn {{
            color: {p['sub']}; background: transparent; border: none; border-radius: 6px;
            padding: 3px 8px; font-size: 12px;
        }}
        QPushButton#MediaToolBtn:hover {{ color: {p['txt']}; background: {p['hover']}; }}
        """)
