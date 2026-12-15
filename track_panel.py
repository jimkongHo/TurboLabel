# -*- coding: utf-8 -*-
"""跟踪标注 P0：TrackController + TrackPanel（AI dock 第二 tab）+ 浮动时间轴条。

零新增 dock：面板嵌入现有 AI dock 的 QTabWidget；时间轴为画布底部居中悬浮条
（挂在画布 view 上、不随图像平移移动，仅跟踪模式显示、可收起/展开）。
落盘：逐帧 LabelMe JSON（group_id=track ID）+ tracks.json sidecar（track_store）。
本模块不 import TurboLabel（主程序注入 rw/ctrl/manager）。
"""

import os

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QComboBox, QListWidget, QListWidgetItem, QSpinBox, QDoubleSpinBox,
    QSlider, QProgressBar, QFileDialog, QSizePolicy, QGraphicsPolygonItem,
    QGraphicsRectItem, QGraphicsSimpleTextItem, QGraphicsItem,
    QDialog, QDialogButtonBox, QGroupBox, QRadioButton, QFrame,
)
# 提示弹窗统一走 AppMessageBox（app_dialog），本文件里的 QMessageBox 即它
from app_dialog import AppMessageBox as QMessageBox
from PySide6.QtCore import Qt, QThread, Signal, QEvent, QTimer, QRectF, QPointF
from PySide6.QtGui import QColor, QPen, QBrush, QPolygonF, QFont, QPainter

from auto_labeling import tracking, track_store, video_source
from auto_labeling.tracking_backend import (
    DetTrackBackend, SingleTrackBackend, Sam2VideoBackend)
from auto_labeling.yolo_sam2 import YoloSam2Combo

_GRAN_LABELS = (("rect", "矩形"), ("polygon", "多边形"), ("both", "矩形+多边形"))


class _ExtractWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(list, dict)
    failed = Signal(str)

    def __init__(self, path, stride, out_dir=None, prefix="frame", naming="seq",
                 fmt="jpg", digits=6):
        super().__init__()
        self._path, self._stride, self._out_dir = path, stride, out_dir
        self._prefix, self._naming, self._fmt = prefix, naming, fmt
        self._digits = digits
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            paths, meta = video_source.extract_frames(
                self._path, stride=self._stride, out_dir=self._out_dir,
                prefix=self._prefix, naming=self._naming, fmt=self._fmt,
                digits=self._digits,
                on_progress=lambda a, b: self.progress.emit(a, b),
                cancel=lambda: self._cancel)
            self.finished_ok.emit(paths, meta)
        except Exception as e:
            self.failed.emit(str(e))


class VideoOpenDialog(QDialog):
    """[文件]→[打开视频]：选视频（单文件/文件夹）→ 视频信息 + 抽帧频率 + 保存目录
    + 帧命名 → (path, stride, out_dir, prefix, naming, fmt, digits)。

    复用 video_source 的探测口径；抽帧本身仍由 TrackController.set_source
    （_ExtractWorker）执行，本对话框只负责选源与抽帧参数：
    - 文件夹仅扫描当前层（不含子目录），无视频弹提示，多个视频下拉选择；
    - 频率三档：逐帧（原始帧率）/ 每 N 帧抽 1 帧 / 每秒 xx 帧（按源帧率折算 stride）；
    - 保存目录：默认视频旁 <视频名>_frames，可改；**不走缓存**，每次重新抽帧
      直接保存到该目录（只覆盖同名帧文件）；预计输出帧数实时估算；
    - 帧命名：前缀（默认视频名，可改）+ 编号方式（输出序号/源帧号/毫秒时间戳）
      + 编号位数（1..12 位零填充，默认 6；时间戳至少 7 位）+ 格式（保存后缀
      jpg/png/bmp，默认 jpg；png 无损、bmp 无压缩），组合为 前缀_编号.格式，
      示例文件名实时预览；源帧率未知时时间戳档禁用。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtCore import QSettings
        self.setWindowTitle("打开视频")
        self.setMinimumWidth(620)
        self._video_path = ""
        self._info = None
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.ed_path = QLineEdit()
        self.ed_path.setReadOnly(True)
        self.ed_path.setPlaceholderText("选择视频文件，或包含视频的文件夹…")
        b_file = QPushButton("选择视频…")
        b_dir = QPushButton("选择文件夹…")
        row.addWidget(self.ed_path, 1)
        row.addWidget(b_file)
        row.addWidget(b_dir)
        lay.addLayout(row)
        rowo = QHBoxLayout()
        rowo.addWidget(QLabel("保存到目录"))
        self.ed_out = QLineEdit()
        self.ed_out.setPlaceholderText("抽帧输出目录（默认视频旁 <视频名>_frames）")
        self.b_out = QPushButton("浏览…")
        rowo.addWidget(self.ed_out, 1)
        rowo.addWidget(self.b_out)
        lay.addLayout(rowo)
        rowm = QHBoxLayout()
        rowm.addWidget(QLabel("帧命名"))
        rowm.addWidget(QLabel("前缀"))
        self.ed_prefix = QLineEdit()
        self.ed_prefix.setPlaceholderText("默认视频名称")
        self.cmb_naming = QComboBox()
        self.cmb_naming.addItem("序号", "seq")
        self.cmb_naming.addItem("源帧号", "src")
        self.cmb_naming.addItem("时间戳（毫秒）", "time")
        self.cmb_naming.setToolTip(
            "序号：输出帧从 000000 连续编号；\n"
            "源帧号：用原视频中的帧号命名，抽帧间隔>1 时可回溯到视频第几帧；\n"
            "时间戳：用帧在视频中的毫秒时刻命名，按文件名排序即时间序。")
        rowm.addWidget(self.ed_prefix, 1)
        rowm.addWidget(self.cmb_naming)
        self.sp_digits = QSpinBox()
        self.sp_digits.setRange(1, 12)
        self.sp_digits.setValue(6)
        self.sp_digits.setSuffix(" 位")
        self.sp_digits.setToolTip(
            "编号零填充位数（序号/源帧号）；\n时间戳至少 7 位，保证按名排序即时间序。")
        rowm.addWidget(self.sp_digits)
        rowm.addWidget(QLabel("格式"))
        self.cmb_fmt = QComboBox()
        self.cmb_fmt.addItem("jpg", "jpg")
        self.cmb_fmt.addItem("png", "png")
        self.cmb_fmt.addItem("bmp", "bmp")
        self.cmb_fmt.setToolTip(
            "图片保存格式（文件后缀）：\n"
            "jpg：有损压缩，体积小（默认）；\npng：无损；bmp：无压缩。")
        rowm.addWidget(self.cmb_fmt)
        lay.addLayout(rowm)
        self.lbl_name = QLabel("")
        self.lbl_name.setWordWrap(True)
        lay.addWidget(self.lbl_name)
        rowp = QHBoxLayout()
        self.lbl_pick = QLabel("文件夹内多个视频：")
        self.cmb_videos = QComboBox()
        rowp.addWidget(self.lbl_pick)
        rowp.addWidget(self.cmb_videos, 1)
        lay.addLayout(rowp)
        self.lbl_pick.hide()
        self.cmb_videos.hide()
        grp_info = QGroupBox("视频信息")
        gi = QVBoxLayout(grp_info)
        self.lbl_info1 = QLabel("未选择视频")
        self.lbl_info2 = QLabel("")
        for w in (self.lbl_info1, self.lbl_info2):
            w.setWordWrap(True)
            gi.addWidget(w)
        lay.addWidget(grp_info)
        grp_rate = QGroupBox("抽帧频率")
        gr = QVBoxLayout(grp_rate)
        self.rb_all = QRadioButton("逐帧（原始帧率，每帧都抽）")
        rown = QHBoxLayout()
        self.rb_every = QRadioButton("每")
        self.sp_every = QSpinBox()
        self.sp_every.setRange(2, 9999)
        self.sp_every.setValue(2)
        rown.addWidget(self.rb_every)
        rown.addWidget(self.sp_every)
        rown.addWidget(QLabel("帧抽 1 帧"))
        rown.addStretch(1)
        rowf = QHBoxLayout()
        self.rb_fps = QRadioButton("每秒")
        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.1, 240.0)
        self.sp_fps.setDecimals(1)
        self.sp_fps.setValue(5.0)
        self.sp_fps.setToolTip("目标帧率：按源帧率折算为每 N 帧抽 1 帧")
        rowf.addWidget(self.rb_fps)
        rowf.addWidget(self.sp_fps)
        rowf.addWidget(QLabel("帧"))
        rowf.addStretch(1)
        gr.addWidget(self.rb_all)
        gr.addLayout(rown)
        gr.addLayout(rowf)
        self.lbl_est = QLabel("")
        self.lbl_est.setWordWrap(True)
        gr.addWidget(self.lbl_est)
        lay.addWidget(grp_rate)
        btns = QDialogButtonBox()
        self.btn_ok = btns.addButton("开始抽帧", QDialogButtonBox.ButtonRole.AcceptRole)
        btns.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        self.btn_ok.setEnabled(False)
        b_file.clicked.connect(self._pick_file)
        b_dir.clicked.connect(self._pick_folder)
        self.b_out.clicked.connect(self._pick_out)
        self.ed_out.textEdited.connect(self._on_out_edited)
        self.ed_out.textChanged.connect(self._update_ok)
        self.ed_prefix.textEdited.connect(self._on_prefix_edited)
        self.cmb_fmt.currentIndexChanged.connect(self._update_est)
        self.sp_digits.valueChanged.connect(self._update_est)
        self.cmb_naming.currentIndexChanged.connect(self._update_est)
        self.cmb_videos.currentIndexChanged.connect(self._on_combo)
        self.sp_every.valueChanged.connect(self._update_est)
        self.sp_fps.valueChanged.connect(self._update_est)
        for rb in (self.rb_all, self.rb_every, self.rb_fps):
            rb.toggled.connect(self._update_est)
        # 偏好记忆：上次目录 / 频率档 / 参数 / 保存目录
        s = QSettings("TurboLabel", "TurboLabelReview")
        self._last_dir = str(s.value("video_open_last_dir", "") or "")
        self._out_manual = False
        self._prefix_manual = False
        last_out = str(s.value("video_open_out_dir", "") or "")
        if last_out:
            self.ed_out.setText(last_out)
            self._out_manual = True   # 用户上次选定的目录：换视频时不自动覆盖
        self.sp_every.setValue(int(s.value("video_open_every", 2)))
        self.sp_fps.setValue(float(s.value("video_open_fps", 5.0)))
        mode = str(s.value("video_open_mode", "all") or "all")
        {"all": self.rb_all, "every": self.rb_every,
         "fps": self.rb_fps}.get(mode, self.rb_all).setChecked(True)
        nm = str(s.value("video_open_naming", "seq") or "seq")
        self.cmb_naming.setCurrentIndex(
            max(0, self.cmb_naming.findData(nm)))
        fmt = str(s.value("video_open_fmt", "jpg") or "jpg")
        self.cmb_fmt.setCurrentIndex(max(0, self.cmb_fmt.findData(fmt)))
        self.sp_digits.setValue(int(s.value("video_open_digits", 6)))

    # ---- 选源 ----
    def _pick_file(self):
        exts = " ".join("*" + e for e in sorted(video_source.VIDEO_EXTS))
        path, _f = QFileDialog.getOpenFileName(
            self, "选择视频文件", self._last_dir, f"视频 ({exts})")
        if path:
            self._last_dir = os.path.dirname(path)
            self._hide_combo()
            self._set_video(path)

    def _pick_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择包含视频的文件夹（不含子目录）", self._last_dir)
        if not folder:
            return
        self._last_dir = folder
        try:
            vids = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                    if video_source.is_video(f)
                    and os.path.isfile(os.path.join(folder, f))]
        except OSError as e:
            QMessageBox.warning(self, "提示", f"无法读取文件夹：{e}")
            return
        if not vids:
            QMessageBox.warning(
                self, "提示",
                "该文件夹内没有视频文件（仅扫描当前层，不含子目录）。\n"
                "支持格式：" + " ".join(sorted(video_source.VIDEO_EXTS)))
            return
        if len(vids) == 1:
            self._hide_combo()
            self._set_video(vids[0])
            return
        self.cmb_videos.blockSignals(True)
        self.cmb_videos.clear()
        for p in vids:
            self.cmb_videos.addItem(os.path.basename(p), p)
        self.cmb_videos.blockSignals(False)
        self.lbl_pick.show()
        self.cmb_videos.show()
        self._set_video(vids[0])

    def _hide_combo(self):
        self.lbl_pick.hide()
        self.cmb_videos.hide()
        self.cmb_videos.clear()

    def _pick_out(self):
        start = self.ed_out.text().strip() or self._last_dir
        d = QFileDialog.getExistingDirectory(self, "选择抽帧保存目录", start)
        if d:
            self.ed_out.setText(d)
            self._out_manual = True

    def _on_out_edited(self, _t):
        self._out_manual = True

    def _on_prefix_edited(self, _t):
        self._prefix_manual = True
        self._update_est()

    def _update_ok(self, *_):
        self.btn_ok.setEnabled(
            bool(self._video_path) and bool(self.ed_out.text().strip()))

    def _on_combo(self, _i):
        p = self.cmb_videos.currentData()
        if p:
            self._set_video(str(p))

    # ---- 信息 / 频率 ----
    def _set_video(self, path):
        self._video_path = ""
        self._info = None
        self.ed_path.setText(str(path))
        try:
            info = video_source.probe_video(path)
        except Exception as e:
            self.lbl_info1.setText(f"无法解析视频：{e}")
            self.lbl_info2.setText("")
            self._update_ok()
            self._update_est()
            return
        self._video_path = str(path)
        self._info = info
        fps = float(info.get("fps", 0.0) or 0.0)
        n = int(info.get("frame_count", 0) or 0)
        ext = os.path.splitext(str(path))[1].lstrip(".").upper() or "未知"
        try:
            size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
        except OSError:
            size_mb = 0.0
        dur = (n / fps) if fps > 0 else 0.0
        mm, ss = divmod(int(round(dur)), 60)
        hh, mm = divmod(mm, 60)
        fps_txt = f"{fps:.2f} fps" if fps > 0 else "未知"
        self.lbl_info1.setText(
            f"格式：{ext}    分辨率：{info.get('width', 0)}×{info.get('height', 0)}"
            f"    帧率：{fps_txt}")
        self.lbl_info2.setText(
            f"时长：{hh:02d}:{mm:02d}:{ss:02d}    总帧数：{n}    大小：{size_mb:.1f} MB")
        self.rb_fps.setEnabled(fps > 0)
        self.rb_fps.setToolTip("" if fps > 0 else "源帧率未知，无法按目标帧率折算")
        if fps <= 0 and self.rb_fps.isChecked():
            self.rb_all.setChecked(True)
        # 时间戳命名依赖源帧率：未知时禁用该档（与 rb_fps 同口径）
        self.cmb_naming.model().item(2).setEnabled(fps > 0)
        if fps <= 0 and self.cmb_naming.currentData() == "time":
            self.cmb_naming.setCurrentIndex(0)
        if not self._out_manual:
            self.ed_out.setText(video_source.cache_dir_for(path))
        if not self._prefix_manual:
            self.ed_prefix.setText(os.path.splitext(os.path.basename(str(path)))[0])
        self._update_ok()
        self._update_est()

    def _current_stride(self):
        if self.rb_every.isChecked():
            return max(1, int(self.sp_every.value()))
        if self.rb_fps.isChecked() and self._info and self._info.get("fps", 0) > 0:
            return max(1, int(round(self._info["fps"] / float(self.sp_fps.value()))))
        return 1

    def _current_naming(self):
        """(清洗后前缀, 命名方式, 编号位数, 保存格式)；前缀空回退 "frame"。"""
        prefix = video_source.sanitize_prefix(self.ed_prefix.text())
        naming = str(self.cmb_naming.currentData() or "seq")
        fmt = str(self.cmb_fmt.currentData() or "jpg")
        return prefix, naming, int(self.sp_digits.value()), fmt

    def _update_est(self, *_):
        if not self._info:
            self.lbl_est.setText("")
            self.lbl_name.setText("")
            return
        stride = self._current_stride()
        n = int(self._info.get("frame_count", 0) or 0)
        est = (n + stride - 1) // stride if n > 0 else 0
        out = self.ed_out.text().strip() or "（未选择保存目录）"
        self.lbl_est.setText(
            f"预计输出 {est} 帧（每 {stride} 帧抽 1 帧）\n"
            f"每次打开都重新抽帧，直接保存到：{out}")
        prefix, naming, digits, fmt = self._current_naming()
        fps = float(self._info.get("fps", 0.0) or 0.0)
        n1 = video_source.frame_filename(prefix, naming, 0, 0, fps, digits, fmt)
        n2 = video_source.frame_filename(prefix, naming, 1, stride, fps, digits, fmt)
        self.lbl_name.setText(f"命名示例：{n1}、{n2} …")

    def result_video(self):
        """Accepted 后取结果：(视频路径, stride, 保存目录, 前缀, 命名方式, 格式, 位数)。"""
        prefix, naming, digits, fmt = self._current_naming()
        return (self._video_path, self._current_stride(),
                self.ed_out.text().strip(), prefix, naming, fmt, digits)

    def accept(self):
        from PySide6.QtCore import QSettings
        s = QSettings("TurboLabel", "TurboLabelReview")
        s.setValue("video_open_last_dir", self._last_dir)
        s.setValue("video_open_out_dir", self.ed_out.text().strip())
        s.setValue("video_open_mode",
                   "every" if self.rb_every.isChecked()
                   else ("fps" if self.rb_fps.isChecked() else "all"))
        s.setValue("video_open_every", self.sp_every.value())
        s.setValue("video_open_fps", self.sp_fps.value())
        s.setValue("video_open_naming", str(self.cmb_naming.currentData() or "seq"))
        s.setValue("video_open_fmt", str(self.cmb_fmt.currentData() or "jpg"))
        s.setValue("video_open_digits", self.sp_digits.value())
        super().accept()


class _PropWorker(QThread):
    """逐帧传播：与 Ctrl+←/→ 走帧跟随同一条链路（SingleTrackBackend 逐帧 chain 源）。

    图像按帧序懒加载：不再一次性把所有帧读进内存（300 帧 1080p 原先常驻数 GB，
    长序列/大分辨率下直接 MemoryError）。每帧所有 track 共用一次 encode。
    """
    progress = Signal(int, int, int)   # done, total, frame_idx
    finished_ok = Signal(int)
    failed = Signal(str)

    def __init__(self, backend, indices, paths, session, opts):
        super().__init__()
        self._b, self._idx, self._paths = backend, indices, paths
        self._s, self._opts = session, opts
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            from auto_labeling.base import AutoLabelModel
            total = len(self._idx)
            n = 0
            for k, i in enumerate(self._idx):
                if self._cancel:
                    break
                img = AutoLabelModel.load_cv_image(self._paths[i])
                if self._b.run_frame(i, img, self._s, self._opts):
                    n += 1
                self.progress.emit(k + 1, total, i)
            self.finished_ok.emit(n)
        except Exception as e:
            self.failed.emit(str(e))


class _FollowWorker(QThread):
    """走帧跟随：单帧补标（lite 用 follow_src prompt；video 先 seed(src) 建记忆再推理）。

    提速口径：当前帧/src 帧编码一次多目标复用（follow_emb/seed emb），
    命中控制器邻帧预取缓存时跳过 encode；每补完一个 track 发 job_done 即时刷叠加。
    """
    finished_ok = Signal(int)
    job_done = Signal(int)
    failed = Signal(str)

    def __init__(self, backend, idx, paths, session, opts, emb_cache=None, model_dir=""):
        super().__init__()
        self._b, self._idx, self._paths = backend, idx, paths
        self._s, self._opts = session, opts
        self._cache = emb_cache if emb_cache is not None else {}
        self._mdir = model_dir

    def _cached_encode(self, path, img):
        key = (self._b.name, self._mdir, path)
        emb = self._cache.get(key)
        if emb is None:
            emb = self._b.encode_image(img)
            self._cache[key] = emb
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
        return emb

    def run(self):
        try:
            from auto_labeling.base import AutoLabelModel
            from auto_labeling.tracking_backend import _rect_detector, _fast_label_ok
            img = AutoLabelModel.load_cv_image(self._paths[self._idx])
            det = _rect_detector(getattr(self._b, "_combo", None),
                                 self._opts.get("granularity", "both"))
            # 全部 job track 标签都在检测器类别内才算快路；有模型外标签时
            # 该 track 退 SAM2 兜底（矩形=掩码 bbox），编码/源帧加载照常
            fast = det is not None and all(
                t is None or _fast_label_ok(det, t.label)
                for t in (self._s.get(tid)
                          for tid, _src in self._opts.get("follow_jobs", [])))
            emb = None if fast else self._cached_encode(self._paths[self._idx], img)
            n = 0
            for tid, src in self._opts.get("follow_jobs", []):
                t = self._s.get(tid)
                if t is None or src not in t.frames:
                    continue
                # 源帧图像：video 后端 seed 要用，lite 还要用它做运动估计
                # （相邻帧位移大时先把 prompt 框挪到目标新位置）
                simg = None
                if src != self._idx and not fast:
                    simg = AutoLabelModel.load_cv_image(self._paths[src])
                if simg is not None and hasattr(self._b, "seed"):
                    semb = self._cached_encode(self._paths[src], simg)
                    self._b.seed(src, simg, self._s, tid, t.frames[src]["box"], emb=semb)
                ok = self._b.run_frame(
                    self._idx, img, self._s,
                    dict(self._opts, only_track=tid, follow_src=src,
                         follow_lenient=True, follow_emb=emb, follow_src_img=simg))
                n += ok
                if ok:
                    self.job_done.emit(tid)
            self.finished_ok.emit(n)
        except Exception as e:
            self.failed.emit(str(e))


class _PrefetchWorker(QThread):
    """邻帧预取编码：切帧/跟随收尾后后台编下一/上一帧，走帧时缓存命中免 encode。

    失败静默降级（走帧时实时编码）；不持任何 UI 引用，finished 槽释放引用。
    """

    def __init__(self, backend, targets, paths, cache, model_dir=""):
        super().__init__()
        self._b, self._targets, self._paths, self._cache = backend, targets, paths, cache
        self._mdir = model_dir

    def run(self):
        try:
            from auto_labeling.base import AutoLabelModel
            for i in self._targets:
                key = (self._b.name, self._mdir, self._paths[i])
                if key in self._cache:
                    continue
                img = AutoLabelModel.load_cv_image(self._paths[i])
                self._cache[key] = self._b.encode_image(img)
                if len(self._cache) > 6:
                    self._cache.pop(next(iter(self._cache)))
        except Exception:
            pass


class _KeySlider(QSlider):
    """带关键帧刻度的帧滑杆（刻度=全部 track 关键帧并集）。"""

    def __init__(self, orient):
        super().__init__(orient)
        self._keys = []

    def set_keys(self, keys):
        self._keys = sorted(set(int(k) for k in keys))
        self.update()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if not self._keys or self.maximum() <= 0:
            return
        p = QPainter(self)
        p.setPen(QPen(QColor("#ffd54a"), 2))
        w = self.width()
        for k in self._keys:
            x = int(round(k / self.maximum() * (w - 12))) + 6
            p.drawLine(x, self.height() - 5, x, self.height() - 1)
        p.end()


class TrackTimelineBar(QWidget):
    """画布内底部浮动时间轴条：帧导航 + 传播 + 进度 + 收起。"""

    def __init__(self, controller):
        view = controller.ctrl.view
        super().__init__(view.viewport())
        self._c = controller
        self._view = view
        self._collapsed = False
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "TrackTimelineBar { background: rgba(32,32,32,200); border-radius: 8px; }"
            "TrackTimelineBar QLabel { color: #eee; background: transparent; }"
            "TrackTimelineBar QPushButton { color: #eee; background: rgba(255,255,255,28);"
            " border: 1px solid rgba(255,255,255,40); border-radius: 4px; padding: 2px 8px; }"
            "TrackTimelineBar QPushButton:hover { background: rgba(255,255,255,60); }"
            "TrackTimelineBar QSpinBox, TrackTimelineBar QDoubleSpinBox { color: #eee;"
            " background: rgba(255,255,255,28); border: 1px solid rgba(255,255,255,40); }"
            "TrackTimelineBar QProgressBar { color: #eee; background: rgba(255,255,255,28);"
            " border: none; border-radius: 3px; text-align: center; }"
            "TrackTimelineBar QProgressBar::chunk { background: #2f6fed; border-radius: 3px; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(6)
        self.btn_pk = QPushButton("|◀")
        self.btn_prev = QPushButton("◀")
        self.slider = _KeySlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.btn_next = QPushButton("▶")
        self.btn_nk = QPushButton("▶|")
        self.spin = QSpinBox()
        self.spin.setMinimum(0)
        self.btn_back = QPushButton("向后传播")
        self.btn_fwd = QPushButton("向前传播")
        self.btn_all = QPushButton("全片")
        self.stride = QSpinBox()
        self.stride.setMinimum(1)
        self.stride.setMaximum(60)
        self.stride.setValue(1)
        self.stride.setToolTip("传播步长（帧）")
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.prog = QProgressBar()
        self.prog.setFixedWidth(120)
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.lbl = QLabel("帧 0/0")
        self.btn_collapse = QPushButton("˅")
        self.btn_collapse.setFixedWidth(24)
        self.btn_collapse.setToolTip(
            "收起时间轴条（收起后画布底部中央保留「▲ 时间轴」按钮，可再点开）")
        for w in (self.btn_pk, self.btn_prev, self.slider, self.btn_next,
                  self.btn_nk, self.spin, self.btn_back, self.btn_fwd,
                  self.btn_all, self.stride, self.btn_cancel, self.prog,
                  self.lbl, self.btn_collapse):
            lay.addWidget(w)
        self.slider.setMinimumWidth(220)
        self.slider.setToolTip(
            "拖动/点击定位帧（正常切图，不跟随）\n"
            "Ctrl+←/→：走帧跟随（逐帧并补当前帧缺失标注）\n"
            "Ctrl+Shift+←/→：关键帧（种子/人工纠正帧）间跳转，不跟随")
        self.lbl.setToolTip("Ctrl+←/→ 走帧跟随；Ctrl+Shift+←/→ 关键帧跳转")
        self.btn_pk.setToolTip("上一关键帧（Ctrl+Shift+←，不跟随）")
        self.btn_nk.setToolTip("下一关键帧（Ctrl+Shift+→，不跟随）")
        self.btn_pk.clicked.connect(lambda: self._c.jump_keyframe(-1))
        self.btn_nk.clicked.connect(lambda: self._c.jump_keyframe(1))
        self.btn_prev.setToolTip("上一帧（正常切图，不跟随）")
        self.btn_next.setToolTip("下一帧（正常切图，不跟随）")
        self.btn_prev.clicked.connect(lambda: self._c.goto_frame(self._c.frame_index() - 1))
        self.btn_next.clicked.connect(lambda: self._c.goto_frame(self._c.frame_index() + 1))
        self.slider.valueChanged.connect(self._c.goto_frame)
        self.spin.valueChanged.connect(self._c.goto_frame)
        self.btn_back.setToolTip(
            "帧号递减方向批量跟随（与 Ctrl+←/→ 同一条链）：每帧用上一个已记录帧的框\n"
            "作 prompt，漂移跳过该帧继续跟，人工关键帧为锚点不覆盖")
        self.btn_fwd.setToolTip(
            "帧号递增方向批量跟随（与 Ctrl+←/→ 同一条链，全部 active track；\n"
            "选中列表某 track 后点「单目标传播」只跟它）")
        self.btn_all.setToolTip(
            "全片：从第 1 帧起按帧号递增逐帧跟随所有 track（关键帧为锚点，不覆盖）")
        self.btn_back.clicked.connect(lambda: self._c.propagate("back"))
        self.btn_fwd.clicked.connect(lambda: self._c.propagate("fwd"))
        self.btn_all.clicked.connect(lambda: self._c.propagate("all"))
        self.btn_cancel.clicked.connect(self._c.cancel_propagate)
        self.btn_collapse.clicked.connect(self._c.toggle_collapse)
        # 收起态的「展开」把手：与条同一父控件，锚在画布底部居中，条收起后仍可点开
        self.handle = QPushButton("▲ 时间轴", self.parentWidget())
        self.handle.setToolTip("展开跟踪时间轴条（帧导航 / 传播 / 进度）")
        self.handle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.handle.setFixedHeight(26)
        self.handle.setStyleSheet(
            "QPushButton { color: #eee; background: rgba(32,32,32,200);"
            " border: 1px solid rgba(255,255,255,40); border-radius: 8px;"
            " padding: 2px 14px; }"
            "QPushButton:hover { background: rgba(70,70,70,220); }")
        self.handle.clicked.connect(self._c.toggle_collapse)
        self.handle.hide()
        vp = controller.ctrl.view.viewport()
        vp.installEventFilter(self)
        # 画布平移（手型拖拽/滚轮滚动）会滚动 viewport，QWidget::scroll 会把 viewport
        # 的子控件一起搬走 → 悬浮条跟着画布跑。滚动值一变就重算锚点，钉住底部居中。
        for _sb in (controller.ctrl.view.horizontalScrollBar(),
                    controller.ctrl.view.verticalScrollBar()):
            _sb.valueChanged.connect(self.reposition)
        self.hide()

    def eventFilter(self, obj, ev):
        if obj is self._c.ctrl.view.viewport() and ev.type() == QEvent.Type.Resize:
            self.reposition()
        return super().eventFilter(obj, ev)

    def reposition(self):
        """锚定画布可视区底部居中。

        QGraphicsView 平移走 viewport 滚动，而 viewport 滚动（QWidget::scroll）会把
        它的子控件一起搬走，所以滚动值一变就重算锚点，保证条始终钉在底部居中。
        """
        vp = self._view.viewport()
        w = min(max(200, vp.width() - 24), 1060)
        if self.width() != w:
            self.setFixedWidth(w)
            self.adjustSize()
        self.move((vp.width() - self.width()) // 2,
                  vp.height() - self.height() - 12)
        self.raise_()
        self.handle.adjustSize()
        self.handle.move((vp.width() - self.handle.width()) // 2,
                         vp.height() - self.handle.height() - 12)
        self.handle.raise_()

    def set_collapsed(self, on):
        """收起=隐藏条、显示「展开」把手；展开反之。位置统一交给 reposition 锚定。"""
        self._collapsed = bool(on)
        if self._collapsed:
            self.hide()
            self.handle.show()
        else:
            self.handle.hide()
            self.show()
        self.reposition()

    def sync_frame(self, idx, total):
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setMaximum(max(0, total - 1))
        self.spin.setMaximum(max(0, total - 1))
        self.slider.setValue(idx)
        self.spin.setValue(idx)
        for w in (self.slider, self.spin):
            w.blockSignals(False)
        self.lbl.setText(f"帧 {idx + 1}/{total}")


class _TrackList(QListWidget):
    """track 列表：点空白处（或按 Esc）取消选中。

    QListWidget 单选模式点空白不会清选中，纠正后列表一直锁在该 track 上，
    走帧跟随（_maybe_follow）便只补它一个。这里左键点空白即清选中+当前项，
    恢复全部 active track 跟随；点条目仍正常单选，手动选中语义不变。
    """

    def _clear_current(self):
        self.clearSelection()
        self.setCurrentRow(-1)   # 触发 currentRowChanged → 刷叠加/按钮置灰

    def mousePressEvent(self, ev):
        if (ev.button() == Qt.MouseButton.LeftButton
                and not self.indexAt(ev.position().toPoint()).isValid()):
            self._clear_current()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape and self.currentRow() >= 0:
            self._clear_current()
            ev.accept()
            return
        super().keyPressEvent(ev)


class TrackPanel(QWidget):
    """AI dock 第二 tab：模型 / track 列表（右列操作按钮 + 参数设置弹窗）/ 落盘。

    顶部模型行与「自动标注」tab 一致（蓝色模型按钮+齿轮，委托同一弹层/菜单，
    镜像同步），在本 tab 即可切换模型。
    数据源经主菜单 [文件]→[打开视频]（VideoOpenDialog）摄入；
    面板不显示数据源/抽帧文字信息（进度走时间轴条，错误走 lbl_status）。
    """

    def __init__(self, controller):
        super().__init__()
        self._c = controller
        # 控件级透明（与交互/自动标注 tab 的滚动视口、Agent 面板按钮同一逻辑）：
        # 本面板不经滚动区、直接挂在 tab 上，自身按 objectName 作用同一套规则，
        # 按钮/下拉框等叶级控件透明以透出壁纸；自带样式表的控件（蓝色模型按钮、
        # 齿轮）不受影响，QDialog 等弹窗亦不被波及。
        from auto_label_panel import ai_scroll_viewport_style
        self.setObjectName("anno_ai_track_panel")
        self.setStyleSheet(ai_scroll_viewport_style("anno_ai_track_panel"))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        # 模型行：与「自动标注」tab 完全一致（蓝色高亮模型按钮 + 齿轮管理）。
        # 点击委托自动标注面板的同一弹层/菜单（单一数据源），文本/提示/可用态
        # 经 register_model_mirror 镜像同步——在本 tab 即可切换模型。
        from auto_label_panel import _GearButton
        rowm = QHBoxLayout()
        rowm.setContentsMargins(0, 0, 0, 0)
        rowm.setSpacing(6)
        self.btn_model = QPushButton("选择模型…  ▾")
        self.btn_model.setToolTip("点击选择自动标注模型（可搜索，与「自动标注」tab 同步）")
        self.btn_model.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_model.setStyleSheet(
            "QPushButton { background-color: #2f6fed; color: #ffffff;"
            " font-weight: bold; border: none; border-radius: 4px;"
            " padding: 7px 10px; text-align: left; }"
            "QPushButton:hover { background-color: #4a83f2; }"
            "QPushButton:pressed { background-color: #2559c4; }"
            "QPushButton:disabled { background-color: #a8bfe6; color: #f2f2f2; }")
        rowm.addWidget(self.btn_model, 1)
        self.btn_manage = _GearButton()
        self.btn_manage.setToolTip("模型管理：移除自定义模型 / 删除已下载权重 / 刷新列表")
        rowm.addWidget(self.btn_manage, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(rowm)
        ap = self._auto_panel()
        if ap is not None and hasattr(ap, "register_model_mirror"):
            ap.register_model_mirror(self.btn_model, self.btn_manage)
        # 后端/输出/SAM2/置信/IoU/coast 全部移入「参数设置」弹窗（_build_params_dialog）；
        # 控件仍是面板属性：信号连接、控制器读写与 refresh_sam_choices 均不受影响
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem("lite（检测+关联）", "lite")
        self.cmb_backend.addItem("SAM2 视频记忆", "sam2_video")
        self.cmb_gran = QComboBox()
        for _k, name in _GRAN_LABELS:
            self.cmb_gran.addItem(name, _k)
        self.cmb_gran.setCurrentIndex(2)
        for _cb in (self.cmb_backend, self.cmb_gran):
            _cb.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            _cb.setMinimumContentsLength(3)
            _cb.setMinimumWidth(64)
        self.cmb_backend.setToolTip("lite=逐帧检测关联+组合分割；\n"
                                    "SAM2 视频记忆=记忆链传播（models/sam2_video_tiny-r20261122）")
        self.cmb_gran.setToolTip("输出：矩形 / 多边形 / 矩形+多边形（同 track 形状口径）")
        self.cmb_sam = QComboBox()
        self.cmb_sam.setToolTip("走帧跟随/单目标传播的 SAM2 来源（不影响 F1/F3 共享实例）；\n"
                                "默认=交互标注 tab 已加载的共享模型；选 tiny 可独立给跟随提速；\n"
                                "矩形粒度走检测快路时本选择不起作用（不跑 SAM2）；\n"
                                "标签不在模型类别中时矩形退 SAM2 兜底，本选择生效")
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.05, 0.95)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setValue(0.5)
        self.sp_iou = QDoubleSpinBox()
        self.sp_iou.setRange(0.05, 0.9)
        self.sp_iou.setSingleStep(0.05)
        self.sp_iou.setValue(0.3)
        self.sp_coast = QSpinBox()
        self.sp_coast.setRange(0, 120)
        self.sp_coast.setValue(15)
        self._build_params_dialog()
        lay.addWidget(QLabel("track 列表"))
        # 列表 + 右侧竖排按钮列：定位/删除（同行）→ ＋新track → 当前帧检测
        # → 纠正/落盘（同行）→ 单目标传播 → 参数设置；统一间距不分组，列宽取最宽按钮
        rowl = QHBoxLayout()
        self.lst = _TrackList()
        self.lst.setMinimumHeight(120)
        self.lst.setToolTip(
            "选中某 track：走帧跟随/单目标传播/纠正只针对它；\n"
            "点列表空白处（或按 Esc）取消选中：走帧跟随恢复补全部 track")
        rowl.addWidget(self.lst, 1)
        colb = QVBoxLayout()
        colb.setSpacing(4)
        self.btn_locate = QPushButton("定位")
        self.btn_del = QPushButton("删除")
        row_ld = QHBoxLayout()
        row_ld.setSpacing(4)
        row_ld.addWidget(self.btn_locate, 1)
        row_ld.addWidget(self.btn_del, 1)
        colb.addLayout(row_ld)
        self.btn_adopt = QPushButton("＋新track")
        self.btn_det = QPushButton("当前帧检测")
        self.btn_det.setToolTip(
            "当前帧跑一次检测+关联建轨（唯一保留检测语义的入口：起种子 / 补新目标）")
        colb.addWidget(self.btn_adopt)
        colb.addWidget(self.btn_det)
        self.btn_correct = QPushButton("纠正")
        self.btn_save = QPushButton("落盘")
        row_cs = QHBoxLayout()
        row_cs.setSpacing(4)
        row_cs.addWidget(self.btn_correct, 1)
        row_cs.addWidget(self.btn_save, 1)
        colb.addLayout(row_cs)
        self.btn_single = QPushButton("单目标传播")
        self.btn_params = QPushButton("参数设置…")
        colb.addWidget(self.btn_single)
        colb.addWidget(self.btn_params)
        colb.addStretch(1)
        rowl.addLayout(colb)
        lay.addLayout(rowl, 1)
        self.btn_single.setToolTip(
            "只跟随列表选中的 track（帧号递增方向），与 Ctrl+←/→ 完全同一条链：\n"
            "上一记录帧的框作 prompt 逐帧分割，漂移/空掩码只跳过该帧（不标 lost），\n"
            "遇到人工关键帧以它为锚点继续跟")
        self.btn_correct.setToolTip(
            "把当前帧选中的框/多边形登记为该 track 的最新关键帧（种子）：\n"
            "跟随丢失目标后重新标注 / 中途调整标注，都可用它重建种子；\n"
            "该 track 在本帧之后、下一个关键帧之前的旧传播结果会被清除，\n"
            "之后 Ctrl+←/→ 走帧跟随可继续逐帧补标（或「单目标传播」批量向前）")
        self.btn_adopt.setToolTip("把当前选中的框/多边形采纳为新 track 关键帧")
        # 落盘已并入右列（纠正/落盘同行）；底部只留状态文本
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        self.btn_model.clicked.connect(self._pick_model)
        self.btn_manage.clicked.connect(self._manage_model)
        self.btn_locate.clicked.connect(self._locate)
        self.btn_del.clicked.connect(self._delete)
        self.btn_adopt.clicked.connect(controller.adopt_selected_shape)
        self.btn_det.clicked.connect(lambda: controller.propagate("current"))
        self.btn_single.clicked.connect(lambda: controller.propagate("fwd", single=True))
        self.btn_correct.clicked.connect(controller.correct_track)
        self.btn_params.clicked.connect(self._show_params_dialog)
        self.cmb_backend.currentIndexChanged.connect(self._backend_changed)
        self.cmb_sam.currentIndexChanged.connect(self._sam_changed)
        self.btn_save.clicked.connect(controller.flush)
        self.cmb_gran.currentIndexChanged.connect(self._gran_changed)
        self.lst.currentRowChanged.connect(lambda _r: controller.refresh_overlay())
        self.lst.currentRowChanged.connect(self._sync_track_buttons)
        # 参数设置按钮 tooltip 动态反映当前值（参数移入弹窗后的可发现性补偿）
        for _w in (self.cmb_backend, self.cmb_gran, self.cmb_sam):
            _w.currentIndexChanged.connect(self._update_params_tip)
        for _w in (self.sp_conf, self.sp_iou, self.sp_coast):
            _w.valueChanged.connect(self._update_params_tip)
        self._update_params_tip()
        self._sync_track_buttons()

    def _auto_panel(self):
        """自动标注面板（模型选择单一数据源）；离屏假件/未构建时为 None。"""
        return getattr(getattr(self._c, "rw", None), "_auto_label_panel", None)

    def _pick_model(self):
        ap = self._auto_panel()
        if ap is None:
            self.lbl_status.setText("自动标注面板不可用，无法选择模型")
            return
        ap._show_dropdown(self.btn_model)   # 同一弹层，锚定本 tab 按钮下方

    def _manage_model(self):
        ap = self._auto_panel()
        if ap is not None:
            ap._show_manage_menu(self.btn_manage)

    def _sync_track_buttons(self, *_):
        """单目标传播 / 纠正均针对列表选中的 track：未选中时置灰。"""
        has = self._selected_track() is not None
        self.btn_single.setEnabled(has)
        self.btn_correct.setEnabled(has)

    def _gran_changed(self, _i):
        g = self.cmb_gran.currentData()
        self._c.opts["granularity"] = g
        self._c.save_prefs()

    def _backend_changed(self, _i):
        self._c.opts["backend"] = self.cmb_backend.currentData()
        self._c.save_prefs()

    def _sam_changed(self, _i):
        self._c._on_sam_choice(self.cmb_sam.currentData())

    def _build_params_dialog(self):
        """参数设置弹窗：后端/SAM2 来源/输出 + 置信/IoU/coast，即改即生效。

        控件在 __init__ 创建后搬入本弹窗（仍是面板属性），既有信号连接与
        控制器读写 / refresh_sam_choices 逻辑不受影响；非模态，可边看画布边调。
        """
        dlg = QDialog(self)
        dlg.setWindowTitle("跟踪参数设置")
        from auto_label_panel import _theme_dialog_bg
        _theme_dialog_bg(dlg)
        dlg.setMinimumWidth(300)
        pl = QVBoxLayout(dlg)
        pl.setSpacing(6)

        def _row(label, w):
            r = QHBoxLayout()
            lb = QLabel(label)
            lb.setFixedWidth(64)
            r.addWidget(lb)
            r.addWidget(w, 1)
            pl.addLayout(r)

        _row("后端", self.cmb_backend)
        _row("SAM2 来源", self.cmb_sam)
        _row("输出", self.cmb_gran)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        pl.addWidget(line)
        _row("置信", self.sp_conf)
        _row("IoU", self.sp_iou)
        _row("coast", self.sp_coast)
        btns = QHBoxLayout()
        btns.addStretch(1)
        b_close = QPushButton("关闭")
        b_close.clicked.connect(dlg.hide)
        btns.addWidget(b_close)
        pl.addLayout(btns)
        self._params_dlg = dlg

    def _show_params_dialog(self):
        self._update_params_tip()
        self._params_dlg.show()
        self._params_dlg.raise_()
        self._params_dlg.activateWindow()

    def _update_params_tip(self, *_):
        sam = self.cmb_sam.currentText() or "—"
        self.btn_params.setToolTip(
            f"后端: {self.cmb_backend.currentText()}\n"
            f"SAM2: {sam}\n"
            f"输出: {self.cmb_gran.currentText()}\n"
            f"置信: {self.sp_conf.value():.2f} · IoU: {self.sp_iou.value():.2f}"
            f" · coast: {self.sp_coast.value()}")

    def _selected_track(self):
        it = self.lst.currentItem()
        return self._c.session.get(it.data(Qt.ItemDataRole.UserRole)) if it else None

    def _locate(self):
        t = self._selected_track()
        if t and t.frames:
            self._c.goto_frame(min(t.frames))

    def _delete(self):
        t = self._selected_track()
        if t:
            self._c.session.remove_track(t.id)
            self._c.refresh_track_list()
            self._c.refresh_overlay()

    def refresh_track_list(self):
        cur = self.lst.currentItem()
        keep = cur.data(Qt.ItemDataRole.UserRole) if cur is not None else None
        self.lst.blockSignals(True)
        self.lst.clear()
        row = -1
        for i, t in enumerate(self._c.session.tracks):
            it = QListWidgetItem(f"#{t.id} {t.label}  {len(t.frames)}帧"
                                 f"{'（lost）' if t.state == 'lost' else ''}")
            it.setData(Qt.ItemDataRole.UserRole, t.id)
            it.setForeground(QColor(t.color))
            self.lst.addItem(it)
            if t.id == keep:
                row = i
        self.lst.blockSignals(False)
        if row >= 0:
            self.lst.setCurrentRow(row)
        self._sync_track_buttons()


class TrackController:
    """跟踪会话总控：模式开关 / 源摄入 / 传播 / 叠加层 / 落盘 / 偏好记忆。"""

    def __init__(self, rw, ctrl, manager):
        self.rw, self.ctrl, self.mgr = rw, ctrl, manager
        self.session = tracking.TrackSession()
        self.opts = {"granularity": "both", "high_score": 0.5,
                     "iou_thr": 0.3, "coast_frames": 15,
                     "backend": "lite", "only_track": None, "follow": True}
        self.active = False
        self.collapsed = False
        self.disposed = False
        self._worker = None
        self._extract = None
        self._overlay_items = []
        self._ov_cache = {}
        self._ov_scene = None
        self._ov_idx = -1
        self._video_backend = None
        self._follow_worker = None
        self._follow_pending = False
        self._follow_once = False
        self._emb_cache = {}
        self._prefetch_worker = None
        self._sam_dir_cur = ""
        self._track_sam_cache = {}
        self._pending_prop = None
        self._wait_model_load = False      # 懒加载兜底：等 model_loaded 自动续跑
        self._prop_after_load = None
        self._sync_guard = False
        self.panel = TrackPanel(self)
        self.bar = TrackTimelineBar(self)
        self._load_prefs()
        self.refresh_sam_choices()

    # ---- 偏好 ----
    def _settings(self):
        from PySide6.QtCore import QSettings
        return QSettings("TurboLabel", "TurboLabelReview")

    def _load_prefs(self):
        s = self._settings()
        self.opts["granularity"] = s.value("track_granularity", "both")
        self.opts["high_score"] = float(s.value("track_conf", 0.5))
        self.opts["iou_thr"] = float(s.value("track_iou", 0.3))
        self.opts["coast_frames"] = int(s.value("track_coast", 15))
        idx = [k for k, _n in _GRAN_LABELS].index(self.opts["granularity"]) \
            if self.opts["granularity"] in [k for k, _n in _GRAN_LABELS] else 2
        self.panel.cmb_gran.setCurrentIndex(idx)
        self.panel.sp_conf.setValue(self.opts["high_score"])
        self.panel.sp_iou.setValue(self.opts["iou_thr"])
        self.panel.sp_coast.setValue(self.opts["coast_frames"])
        self.bar.stride.setValue(int(s.value("track_stride", 1)))
        self.opts["backend"] = s.value("track_backend", "lite")
        self.opts["track_sam_dir"] = str(s.value("track_sam_dir", "") or "")
        bi = [self.panel.cmb_backend.itemData(i)
              for i in range(self.panel.cmb_backend.count())].index(self.opts["backend"]) \
            if self.opts["backend"] in ("lite", "sam2_video") else 0
        self.panel.cmb_backend.setCurrentIndex(bi)
        # 上次源仅作偏好记忆（不自动加载）；数据源经 [文件]→[打开视频] 摄入
        self._source_path = str(s.value("track_last_source", "") or "")

    def save_prefs(self):
        s = self._settings()
        s.setValue("track_granularity", self.opts["granularity"])
        s.setValue("track_conf", self.panel.sp_conf.value())
        s.setValue("track_iou", self.panel.sp_iou.value())
        s.setValue("track_coast", self.panel.sp_coast.value())
        s.setValue("track_stride", self.bar.stride.value())
        s.setValue("track_backend", self.opts.get("backend", "lite"))
        s.setValue("track_sam_dir", self.opts.get("track_sam_dir", ""))
        s.setValue("track_last_source", getattr(self, "_source_path", ""))
        self.opts["high_score"] = self.panel.sp_conf.value()
        self.opts["iou_thr"] = self.panel.sp_iou.value()
        self.opts["coast_frames"] = self.panel.sp_coast.value()

    # ---- 模式 ----
    def set_active(self, on):
        self.active = bool(on)
        if on:
            if getattr(self, "disposed", False):
                return                     # 画布已销毁的旧控制器不再响应
            # 记住上次收起状态：收起时显示「展开」把手，不显示条
            self.bar.set_collapsed(self.collapsed)
            self.sync_frame()
            self.refresh_model_label()
            self.refresh_track_list()
            self.refresh_overlay()
        else:
            self.bar.hide()
            self.bar.handle.hide()
            self._clear_overlay()
            if self.session.dirty:
                self.flush()

    def has_running_workers(self):
        """是否还有后台线程在跑（关闭窗口时据此决定能否立刻丢弃控制器）。"""
        for name in ("_worker", "_follow_worker", "_extract", "_prefetch_worker"):
            w = getattr(self, name, None)
            try:
                if w is not None and w.isRunning():
                    return True
            except Exception:
                pass
        return False

    def dispose(self):
        """标注画布即将销毁：解除绑定。

        本控制器的时间轴条 / 展开把手挂在旧画布 viewport 上，画布一销毁这些 C++ 对象就
        没了；若 `rw._track_controller` 还指着它，切图回调再 `tc.sync_frame()` 就会抛
        `wrapped C/C++ object ... has been deleted` 并闪退。这里停用、取消后台任务、
        断开 worker 信号，之后由 TurboLabel 侧换成新建实例。
        """
        self.disposed = True
        self.active = False
        if self._wait_model_load:
            try:
                self.mgr.model_loaded.disconnect(self._on_model_loaded_resume)
            except Exception:
                pass
            self._wait_model_load = False
        try:
            if self.session.dirty:
                self.flush()
        except Exception:
            pass
        for name in ("_worker", "_follow_worker", "_extract", "_prefetch_worker"):
            w = getattr(self, name, None)
            if w is None:
                continue
            for sig in ("progress", "finished_ok", "failed", "job_done", "finished"):
                s = getattr(w, sig, None)
                if s is None:
                    continue
                try:
                    s.disconnect()
                except Exception:
                    pass
            try:
                if hasattr(w, "cancel"):
                    w.cancel()
            except Exception:
                pass
            try:
                w.wait(1500)
            except Exception:
                pass

    def _maybe_follow(self):
        """走帧跟随钩子（仅 step_follow 触发）：为缺当前帧记录的 track 起后台补标。"""
        if not self.active:
            return
        if self._worker is not None and self._worker.isRunning():
            self._follow_pending = True
            return
        if self._follow_worker is not None and self._follow_worker.isRunning():
            self._follow_pending = True
            return
        idx = self.frame_index()
        paths = self.frame_paths()
        if not paths or not self.session.tracks:
            return
        sel = self.panel._selected_track()
        targets = [sel] if sel is not None else list(self.session.active_tracks())
        step_dir = int(getattr(self, "_follow_step_dir", 1) or 1)
        jobs = []
        for t in targets:
            if t is None or t.state == "lost" or idx in t.frames or not t.frames:
                continue
            # 与传播同一条链：按走帧方向取「上一个已记录帧」（不拿前方未走到的帧框）
            src = tracking.chain_source_frame(t.frames, idx, step_dir)
            if src is None:
                continue
            jobs.append((t.id, src))
        if not jobs:
            return
        try:
            backend = self._make_backend()
            if hasattr(backend, "reset"):
                backend.reset()
        except Exception as e:
            self.panel.lbl_status.setText(str(e))
            return
        self._follow_worker = _FollowWorker(
            backend, idx, paths, self.session, dict(self.opts, follow_jobs=jobs),
            emb_cache=self._emb_cache, model_dir=self._backend_model_dir())
        self._follow_worker.finished.connect(
            lambda w=self._follow_worker: self._on_follow_thread_finished(w))
        self._follow_worker.finished_ok.connect(self._on_follow_done)
        self._follow_worker.job_done.connect(self._on_follow_job)
        self._follow_worker.failed.connect(self._on_follow_fail)
        self._follow_worker.start()

    def _on_follow_job(self, tid):
        """单目标补完即刷叠加/列表（不等整批，首条标注尽快可见）。"""
        self.refresh_overlay()
        self.refresh_track_list()

    def _on_follow_done(self, n):
        self.refresh_track_list()
        self.refresh_overlay()
        if n:
            self.flush()
            self.panel.lbl_status.setText(f"走帧跟随：补标 {n} 个 track，已落盘")

    def _on_follow_thread_finished(self, w):
        # finished 晚于 run 结束，此时释放引用才安全（见 _on_extract_finished 注释）
        if self._follow_worker is w:
            self._follow_worker = None
        if self._pending_prop is not None:
            args = self._pending_prop
            self._pending_prop = None
            self.propagate(*args)
        if self._follow_pending:
            self._follow_pending = False
            self._maybe_follow()
        self._prefetch_neighbors()

    def _prefetch_neighbors(self):
        """后台预取邻帧编码（走帧暖启动：缓存命中免 ~1s/帧 encode）。"""
        if not self.active or not self.session.tracks:
            return
        if self._prefetch_worker is not None and self._prefetch_worker.isRunning():
            return
        if self._follow_worker is not None and self._follow_worker.isRunning():
            return
        if self._worker is not None and self._worker.isRunning():
            return
        paths = self.frame_paths()
        idx = self.frame_index()
        try:
            backend = self._make_backend()
        except Exception:
            return
        from auto_labeling.tracking_backend import _rect_detector, _fast_label_ok
        det = _rect_detector(getattr(backend, "_combo", None),
                             self.opts.get("granularity", "both"))
        # 全部 track 走矩形快路（不跑 SAM2）才免预取；有模型外标签时
        # 矩形退 SAM2 兜底，照常预取编码
        if det is not None and all(_fast_label_ok(det, t.label)
                                   for t in self.session.active_tracks()):
            return
        name, mdir = backend.name, self._backend_model_dir()
        targets = [i for i in (idx + 1, idx - 1)
                   if 0 <= i < len(paths)
                   and (name, mdir, paths[i]) not in self._emb_cache]
        if not targets:
            return
        self._prefetch_worker = _PrefetchWorker(backend, targets, paths, self._emb_cache,
                                                model_dir=mdir)
        self._prefetch_worker.finished.connect(
            lambda w=self._prefetch_worker: self._on_prefetch_finished(w))
        self._prefetch_worker.start()

    def _on_prefetch_finished(self, w):
        if self._prefetch_worker is w:
            self._prefetch_worker = None

    def _on_follow_fail(self, msg):
        self._follow_pending = False
        self.panel.lbl_status.setText(f"走帧跟随失败: {msg}")

    def toggle_collapse(self):
        self.collapsed = not self.collapsed
        self.bar.set_collapsed(self.collapsed)

    # ---- 源 ----
    def set_source(self, path, stride=None, out_dir=None, prefix="frame",
                   naming="seq", fmt="jpg", digits=6):
        """数据源摄入：视频 → 抽帧；帧目录直接进管线。

        stride / out_dir / prefix / naming / fmt / digits 由 [文件]→[打开视频]
        对话框显式传入（抽帧频率/保存目录/帧命名与格式，指定 out_dir 时不走缓存
        直接保存）；stride 未传时沿用时间轴条步长（旧口径）。
        面板不显示源文字：抽帧进度走时间轴条进度条，错误走 lbl_status。
        """
        if self._extract is not None and self._extract.isRunning():
            return
        self._source_path = str(path)
        self.save_prefs()
        if video_source.is_video(path):
            self.bar.prog.setRange(0, 100)
            self.bar.prog.setValue(0)
            self._extract = _ExtractWorker(
                path, int(stride) if stride else self.bar.stride.value(),
                out_dir=out_dir, prefix=prefix, naming=naming, fmt=fmt,
                digits=digits)
            self._extract.finished.connect(
                lambda w=self._extract: self._on_extract_finished(w))
            self._extract.progress.connect(self._on_extract_progress)
            self._extract.finished_ok.connect(self._on_extracted)
            self._extract.failed.connect(self._on_extract_failed)
            self._extract.start()
        else:
            self._apply_frame_dir(path, {"type": "frames", "path": path})

    def _on_extract_progress(self, done, total):
        # 进度=已读帧/总帧（每帧上报，与 stride 无关）；总帧数未知转忙碌态
        if total > 0:
            self.bar.prog.setRange(0, 100)
            self.bar.prog.setValue(min(100, int(done * 100 / total)))
        else:
            self.bar.prog.setRange(0, 0)

    def _on_extract_failed(self, e):
        self.bar.prog.setRange(0, 100)
        self.bar.prog.setValue(0)
        self.panel.lbl_status.setText(f"抽帧失败: {e}")

    def _on_extract_finished(self, w):
        # finished 槽晚于 run 结束：此时释放 Python 引用才安全（QThread 无父对象，
        # Python 侧持有所有权，提前置 None 会在线程收尾期间析构 C++ 对象致崩溃）
        if self._extract is w:
            self._extract = None

    def _on_extracted(self, paths, meta):
        d = meta.get("out_dir") or video_source.cache_dir_for(meta["source"])
        self.bar.prog.setRange(0, 100)
        self.bar.prog.setValue(100)
        self._apply_frame_dir(d, {"type": "video", "path": meta["source"],
                                  "fps": meta.get("fps", 0.0),
                                  "frame_count": len(paths),
                                  "stride": meta.get("stride", 1),
                                  "prefix": meta.get("prefix", "frame"),
                                  "naming": meta.get("naming", "seq"),
                                  "fmt": meta.get("fmt", "jpg"),
                                  "digits": meta.get("digits", 6)}, paths=paths)

    def _apply_frame_dir(self, directory, source_meta, paths=None):
        self._emb_cache.clear()   # 源变更：预取编码缓存失效
        if paths is None:
            paths = [os.path.join(directory, f) for f in sorted(os.listdir(directory))
                     if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not paths:
            self.panel.lbl_status.setText("目录内无图片帧")
            return
        self.session = tracking.TrackSession(source_meta)
        sc = track_store.load_sidecar(directory)
        if sc:
            self.session = tracking.TrackSession.from_dict(sc)
            self.session.source = source_meta
        # 与「打开文件夹」同口径进图片列表：优先 reload_image_paths（归一化去重
        # + 推荐后端重启）；离屏假 ctrl 无该方法时退回直接赋值
        reload_fn = getattr(self.ctrl, "reload_image_paths", None)
        if callable(reload_fn):
            reload_fn(paths, preserve_order=True)
        else:
            self.ctrl.image_paths = paths
            self.ctrl.image_index = 0
            self.ctrl._load_image(0, first=True)
        if hasattr(self.rw, "all_images"):
            self.rw.all_images = list(paths)
        refresh = getattr(self.rw, "_refresh_all_image_list_for_annotation", None)
        if callable(refresh):
            try:
                refresh(force=True)
            except Exception:
                pass
        self.refresh_track_list()
        self.sync_frame()
        self.refresh_overlay()

    # ---- 模型 ----
    def _maybe_lazy_load_model(self, direction, single, start):
        """模型未加载时的懒加载兜底（与自动标注「运行当前图」同口径）。

        启动后权重懒加载：有上次模型（面板 _pending_restore）则走同一条
        load_model 链路后台加载，完成后自动续跑本次传播/检测；已在加载中
        则只排队等待。返回 True=已接管（调用方直接 return）；False=模型
        已加载或无上次模型可恢复（走原有报错提示）。
        """
        try:
            if self.mgr._loaded_model() is not None:
                return False
        except Exception:
            return False
        if self._wait_model_load:
            return True                    # 已在等待加载完成：不重复触发
        ap = getattr(self.rw, "_auto_label_panel", None)
        pending = str(getattr(ap, "_pending_restore", "") or "")
        try:
            loading = bool(self.mgr.is_busy())
        except Exception:
            loading = False
        loading = loading or bool(getattr(ap, "_loading_model", False))
        if not pending and not loading:
            return False
        self._wait_model_load = True
        self._prop_after_load = (direction, single, start)
        self.mgr.model_loaded.connect(self._on_model_loaded_resume)
        if pending and not loading:
            if hasattr(ap, "select_model"):
                ap.select_model(pending)   # 与「运行当前图」同一条加载链路
            else:
                self.mgr.load_model(pending)
        self.panel.lbl_status.setText("正在加载上次模型，完成后自动继续")
        return True

    def _on_model_loaded_resume(self, payload):
        try:
            self.mgr.model_loaded.disconnect(self._on_model_loaded_resume)
        except TypeError:
            pass
        self._wait_model_load = False
        args, self._prop_after_load = self._prop_after_load, None
        if getattr(self, "disposed", False):
            return
        if not payload:
            self.panel.lbl_status.setText("模型加载未完成，请重试")
            return
        if args is not None:
            QTimer.singleShot(0, lambda: self.propagate(*args))

    def _lite_parts(self):
        info = self.mgr.loaded_model_info() or {}
        model = self.mgr._loaded_model()
        if model is None or info.get("model_type") not in ("yolo_det", "yolo_sam2"):
            raise ValueError("请先选择 YOLO 检测或组合分割模型（顶部模型按钮）")
        sam_model, sam_dir = None, ""
        want = self.opts.get("track_sam_dir") or ""
        base_sam, base_dir = self.mgr.get_loaded_sam2()
        if base_sam is None:
            shared = self.ctrl._get_shared_sam_model()
            # 主程序口径返回 (model, norm_dir) 二元组；离屏测试假 ctrl 可能返回裸模型
            if isinstance(shared, tuple):
                base_sam, base_dir = shared
            else:
                base_sam, base_dir = shared, ""
        if want:
            if (base_sam is not None and base_dir
                    and os.path.normpath(base_dir) == os.path.normpath(want)):
                # 与共享/面板同目录：复用实例，避免同文件双会话
                sam_model, sam_dir = base_sam, base_dir
            else:
                inst = self._track_sam_cache.get(want)
                if inst is None:
                    maker = getattr(self.ctrl, "_make_sam_model_for_dir", None)
                    inst = maker(want) if maker is not None else None
                    if inst is None:
                        raise ValueError(f"SAM2 目录无效或缺 encoder/decoder：{want}")
                    self._track_sam_cache[want] = inst
                sam_model, sam_dir = inst, want
        else:
            sam_model, sam_dir = base_sam, base_dir
        if sam_model is None:
            raise ValueError("SAM2 不可用：请检查模型文件")
        # 模型目录入预取缓存键：换模型（交互标注 tab / 面板加载）后旧编码不复用
        self._sam_dir_cur = os.path.normpath(sam_dir) if sam_dir else ""
        if info.get("model_type") == "yolo_sam2":
            combo = model
        else:
            cfg = dict(model.config)
            cfg["_sam2_provider"] = lambda: sam_model
            combo = YoloSam2Combo(cfg)
            combo._yolo = model  # 复用已加载检测会话，不重复推理建会话
        return combo, sam_model

    def _backend(self):
        combo, sam_model = self._lite_parts()
        return DetTrackBackend(combo, sam_model)

    def _make_backend(self, follow=True):
        """按面板后端档构造后端。

        follow=True：逐帧跟随（lite=SingleTrackBackend / sam2_video=记忆链），
        走帧跟随、预取、传播全部走这条；follow=False：检测+关联（仅「当前帧检测」，
        固定走 lite 检测，与面板后端档无关）。
        """
        if follow and self.opts.get("backend") == "sam2_video":
            if self._video_backend is None:
                self._video_backend = Sam2VideoBackend()
            Sam2VideoBackend.ensure_model(self._video_backend._dir)
            return self._video_backend
        combo, sam_model = self._lite_parts()
        if follow:
            return SingleTrackBackend(combo, sam_model)
        return DetTrackBackend(combo, sam_model)

    def _backend_model_dir(self):
        """当前后端 SAM2 模型目录（预取缓存键的一部分，换模型即隔离）。"""
        if self.opts.get("backend") == "sam2_video":
            return self._video_backend._dir if self._video_backend is not None else ""
        return self._sam_dir_cur

    def refresh_model_label(self):
        """模型行与「自动标注」tab 镜像同步（兼做注册兜底：面板晚于控制器创建）。"""
        ap = getattr(self.rw, "_auto_label_panel", None)
        if ap is not None and hasattr(ap, "register_model_mirror"):
            ap.register_model_mirror(self.panel.btn_model, self.panel.btn_manage)

    # ---- 跟随 SAM2 来源（面板下拉，独立于 F1/F3 共享实例） ----
    @staticmethod
    def _sam_dir_valid(d):
        try:
            fs = os.listdir(d)
        except OSError:
            return False
        return (any(f.endswith(".encoder.onnx") for f in fs)
                and any(f.endswith(".decoder.onnx") for f in fs))

    def _sam_candidates(self):
        roots = []
        if self.opts.get("track_sam_dir"):
            roots.append(self.opts["track_sam_dir"])
        roots += [os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam")]
        # 模型默认根目录（turbolabel_data/models）下的 SAM2 目录也列入候选
        mgr_models = getattr(getattr(self, "mgr", None), "models_dir", "")
        if mgr_models:
            roots.append(mgr_models)
        out, seen = [], set()
        for root in roots:
            if not os.path.isdir(root):
                continue
            subs = [root] + [os.path.join(root, d) for d in sorted(os.listdir(root))
                             if os.path.isdir(os.path.join(root, d))]
            for d in subs:
                nd = os.path.normpath(d)
                if nd in seen or not self._sam_dir_valid(nd):
                    continue
                seen.add(nd)
                out.append(nd)
        return out

    def refresh_sam_choices(self):
        cur = self.opts.get("track_sam_dir") or ""
        cb = self.panel.cmb_sam
        cb.blockSignals(True)
        cb.clear()
        cb.addItem("共享交互 SAM2（默认）", "")
        for d in self._sam_candidates():
            cb.addItem(os.path.basename(d.rstrip("\\/")), d)
        cb.addItem("自定义目录…", "__custom__")
        idx = cb.findData(cur)
        cb.setCurrentIndex(idx if idx >= 0 else 0)
        cb.blockSignals(False)
        # blockSignals 期间不触发 currentIndexChanged：手动补一次参数按钮 tooltip
        if hasattr(self.panel, "_update_params_tip"):
            self.panel._update_params_tip()

    def _on_sam_choice(self, data):
        if data == "__custom__":
            d = QFileDialog.getExistingDirectory(
                self.panel, "选择 SAM2 目录（含 encoder/decoder .onnx）")
            if not d or not self._sam_dir_valid(d):
                self.refresh_sam_choices()
                return
            data = os.path.normpath(d)
        self.opts["track_sam_dir"] = data or ""
        self._track_sam_cache = {}
        self._emb_cache.clear()
        self.save_prefs()
        self.refresh_sam_choices()
        self.refresh_model_label()

    # ---- 帧导航 / 叠加 ----
    def frame_index(self):
        return int(getattr(self.ctrl, "image_index", 0))

    def frame_paths(self):
        return list(getattr(self.ctrl, "image_paths", []) or [])

    def goto_frame(self, idx):
        paths = self.frame_paths()
        if not paths or self._sync_guard:
            return
        idx = max(0, min(int(idx), len(paths) - 1))
        if idx == self.frame_index():
            self.sync_frame()
            return
        self.ctrl._save_current_if_valid()
        self.ctrl._load_image(idx)

    def jump_keyframe(self, step):
        """关键帧（种子/人工纠正）间跳转（Ctrl+Shift+←/→）；属正常切图，不触发跟随。"""
        keys = sorted({k for t in self.session.tracks for k in t.keyframes})
        cur = self.frame_index()
        fwd = [k for k in keys if k > cur]
        bwd = [k for k in keys if k < cur]
        tgt = (fwd[0] if step > 0 else bwd[-1]) if (fwd if step > 0 else bwd) else cur
        self.goto_frame(tgt)

    def step_follow(self, step):
        """Ctrl+←/→：逐帧走帧并跟随补标当前帧；正常切图不触发。"""
        paths = self.frame_paths()
        if not paths or self._sync_guard:
            return
        idx = max(0, min(self.frame_index() + int(step), len(paths) - 1))
        self._follow_once = True
        self._follow_step_dir = 1 if int(step) >= 0 else -1
        self.goto_frame(idx)

    def sync_frame(self):
        if self._sync_guard:
            return
        self._sync_guard = True
        try:
            self.bar.sync_frame(self.frame_index(), len(self.frame_paths()))
        finally:
            self._sync_guard = False
        self.refresh_overlay()
        if self._follow_once:
            self._follow_once = False
            self._maybe_follow()
        self._prefetch_neighbors()

    def _clear_overlay(self):
        for it in self._overlay_items:
            try:
                if it.scene() is not None:
                    it.scene().removeItem(it)
            except Exception:
                pass
        self._overlay_items = []
        self._ov_cache = {}
        self._ov_scene = None
        self._ov_idx = -1

    @staticmethod
    def _remove_items(items):
        for it in items:
            try:
                if it.scene() is not None:
                    it.scene().removeItem(it)
            except Exception:
                pass

    def _build_track_items(self, t, rec, idx, scene):
        col = QColor(t.color)
        lost = t.state == "lost"
        box = rec["box"]
        items = []
        rect = QGraphicsRectItem(QRectF(box[0], box[1],
                                        box[2] - box[0], box[3] - box[1]))
        pen = QPen(col, 2)
        pen.setStyle(Qt.PenStyle.DashLine if lost else Qt.PenStyle.SolidLine)
        rect.setPen(pen)
        rect.setZValue(1200)
        scene.addItem(rect)
        items.append(rect)
        if rec["poly"]:
            poly = QGraphicsPolygonItem(QPolygonF(
                [QPointF(x, y) for x, y in rec["poly"]]))
            fill = QColor(col)
            fill.setAlpha(40 if lost else 70)
            poly.setBrush(QBrush(fill))
            poly.setPen(QPen(col, 2))
            poly.setZValue(1199)
            scene.addItem(poly)
            items.append(poly)
        badge = QGraphicsSimpleTextItem(f"#{t.id}")
        badge.setBrush(QBrush(QColor("#ffffff")))
        f = QFont()
        f.setPointSize(10)
        f.setBold(True)
        badge.setFont(f)
        badge.setPos(box[0], max(0.0, box[1] - 16))
        badge.setZValue(1201)
        bg = QGraphicsRectItem(badge.boundingRect().adjusted(-2, -1, 2, 1))
        bg.setBrush(QBrush(col))
        bg.setPen(QPen(Qt.PenStyle.NoPen))
        bg.setPos(badge.pos())
        bg.setZValue(1200.5)
        scene.addItem(bg)
        scene.addItem(badge)
        items.extend([bg, badge])
        if idx in t.keyframes:
            kf = QGraphicsSimpleTextItem("▮")
            kf.setBrush(QBrush(col))
            kf.setPos(box[2] - 10, max(0.0, box[1] - 16))
            kf.setZValue(1201)
            scene.addItem(kf)
            items.append(kf)
        return items

    def refresh_overlay(self):
        """增量更新：同帧同 scene 仅重建记录变化的 track；切帧全量重建。"""
        scene = getattr(self.ctrl, "scene", None)
        idx = self.frame_index()
        if not self.active or scene is None:
            self._clear_overlay()
            return
        same = (scene is self._ov_scene and idx == self._ov_idx)
        if not same:
            self._clear_overlay()
        self._ov_scene, self._ov_idx = scene, idx
        live = set()
        for t in self.session.tracks:
            rec = t.frames.get(idx)
            if rec is None:
                old = self._ov_cache.pop(t.id, None)
                if old:
                    self._remove_items(old[1])
                continue
            sig = (rec["box"],
                   tuple(tuple(p) for p in rec["poly"]) if rec["poly"] else None,
                   t.state, idx in t.keyframes, t.color)
            old = self._ov_cache.get(t.id)
            if same and old is not None and old[0] == sig:
                live.add(t.id)
                continue
            if old is not None:
                self._remove_items(old[1])
            items = self._build_track_items(t, rec, idx, scene)
            self._ov_cache[t.id] = (sig, items)
            live.add(t.id)
        for tid in list(self._ov_cache):
            if tid not in live:
                self._remove_items(self._ov_cache.pop(tid)[1])
        self._overlay_items = [it for _s, its in self._ov_cache.values() for it in its]

    # ---- track 操作 ----
    def adopt_selected_shape(self):
        idx = self.frame_index()
        shapes = []
        try:
            _p, shapes = self.ctrl._read_shapes()
        except Exception:
            shapes = []
        sel = getattr(self.ctrl, "shape_idx", -1)
        if not shapes or not (0 <= sel < len(shapes)):
            self.panel.lbl_status.setText("请先在画布选中一个框/多边形")
            return
        s = shapes[sel]
        pts = s.get("points") or []
        if s.get("shape_type") == "rectangle" and len(pts) == 2:
            box = (pts[0][0], pts[0][1], pts[1][0], pts[1][1])
            poly = None
        elif s.get("shape_type") == "polygon" and len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            box = (min(xs), min(ys), max(xs), max(ys))
            poly = [(p[0], p[1]) for p in pts]
        else:
            self.panel.lbl_status.setText("仅支持框/多边形采纳")
            return
        t = self.session.add_track(s.get("label", "track"), box, idx,
                                   granularity=self.opts["granularity"], poly=poly)
        t.mark_keyframe(idx)
        self.refresh_track_list()
        self.refresh_overlay()
        self.panel.lbl_status.setText(f"已建 track #{t.id}（关键帧 {idx + 1}）")
        self._prefetch_neighbors()   # 建种子后即预取邻帧，首步走帧暖启动

    def refresh_track_list(self):
        self.panel.refresh_track_list()
        self.bar.slider.set_keys(
            [k for t in self.session.tracks for k in t.keyframes])

    # ---- 传播 ----
    def propagate(self, direction, single=False, start=None):
        """传播 = 批量走帧跟随，与 Ctrl+←/→ 同一条链路。

        - direction=="current"：当前帧检测建轨（DetTrackBackend：YOLO 检测 + 关联）；
          这是唯一保留「检测」语义的入口，用来起种子/补新目标。
        - direction in (fwd/back/all)：逐帧 follow —— 每帧按方向取「上一个已记录帧」
          作 prompt（tracking.chain_source_frame）、宽容漂移（不标 lost、下帧重试）、
          不覆盖人工关键帧。向前/向后/全片不再走「检测+关联」，那会按检测框和检测
          标签重排目标、还给未匹配检测另建 track，看起来就像没跟 track 的目标。
        """
        if self._worker is not None and self._worker.isRunning():
            return
        if self._follow_worker is not None and self._follow_worker.isRunning():
            self._pending_prop = (direction, single, start)
            self.panel.lbl_status.setText("走帧跟随补标中，完成后自动传播")
            return
        paths = self.frame_paths()
        if not paths:
            self.panel.lbl_status.setText("请先选择数据源")
            return
        only = None
        if single:
            t = self.panel._selected_track()
            if t is None:
                self.panel.lbl_status.setText("请先在列表选中一个 track")
                return
            only = t.id
        follow = direction != "current"        # 只有「当前帧检测」走检测档
        if follow and not self.session.tracks:
            self.panel.lbl_status.setText(
                "还没有 track：先「当前帧检测」或「＋新track」建种子，再传播")
            return
        if self._maybe_lazy_load_model(direction, single, start):
            return
        try:
            backend = self._make_backend(follow=follow)
            if hasattr(backend, "reset"):
                backend.reset()
        except Exception as e:
            self.panel.lbl_status.setText(str(e))
            return
        self.save_prefs()
        cur = self.frame_index() if start is None else int(start)
        stride = max(1, self.bar.stride.value())
        if direction == "current":
            indices = [self.frame_index()]
        elif direction == "fwd":
            indices = list(range(cur, len(paths), stride))
        elif direction == "back":
            indices = list(range(cur, -1, -stride))
        else:
            indices = list(range(0, len(paths), stride))
        if not indices:
            self.panel.lbl_status.setText("无待传播帧")
            return
        opts = dict(self.opts, only_track=only)
        if follow:
            # 与 Ctrl+←/→ 完全同口径：方向链源 + 宽容守卫（本帧失败跳过、不标 lost、下帧重试）
            opts.update(follow_dir=(-1 if direction == "back" else 1),
                        follow_lenient=True)
        self.panel.lbl_status.setText("传播中…")
        self.bar.btn_cancel.setEnabled(True)
        self.bar.prog.setValue(0)
        self._worker = _PropWorker(backend, indices, paths, self.session, opts)
        self._worker.finished.connect(
            lambda w=self._worker: self._on_prop_thread_finished(w))
        self._worker.progress.connect(self._on_prop_progress)
        self._worker.finished_ok.connect(self._on_prop_done)
        self._worker.failed.connect(self._on_prop_fail)
        self._worker.start()

    def correct_track(self):
        """纠正：把当前帧的人工调整/新标注登记为该 track 的最新关键帧（种子）。

        两类场景：① 走帧跟随丢失目标（track 标 lost）后重新画框/多边形接续；
        ② 跟随中途漂移/漏标，人工调整当前帧标注后以此为新基准。
        处理：形状归属该 track（人工新画形状补 group_id，避免落盘重复）→
        记录当前帧并标关键帧（lost 自动恢复 active）→ 清除本帧之后、下一个
        人工关键帧之前的旧传播结果（落盘时旧形状同步删除）→ 之后 Ctrl+←/→
        走帧跟随继续逐帧补标，或用「单目标传播」批量向前重跑。
        """
        t = self.panel._selected_track()
        if t is None:
            self.panel.lbl_status.setText("请先在列表选中要纠正的 track")
            return
        if self._worker is not None and self._worker.isRunning():
            self.panel.lbl_status.setText("传播中，完成后再纠正")
            return
        if self._follow_worker is not None and self._follow_worker.isRunning():
            self.panel.lbl_status.setText("走帧跟随补标中，完成后再纠正")
            return
        if not self.frame_paths():
            self.panel.lbl_status.setText("请先选择数据源")
            return
        cur = self.frame_index()
        try:
            self.ctrl._save_current_if_valid()
        except Exception:
            pass
        data = None
        try:
            data, shapes = self.ctrl._read_shapes()
        except Exception:
            shapes = []
        shapes = shapes or []

        def _usable(s):
            if not isinstance(s, dict):
                return False
            pts = s.get("points") or []
            st = s.get("shape_type")
            return ((st == "rectangle" and len(pts) == 2)
                    or (st == "polygon" and len(pts) >= 3))

        # 画布选中的形状优先（人工新画形状通常无 group_id）；否则取该 track 本帧形状
        sel = getattr(self.ctrl, "shape_idx", -1)
        sel_shape = None
        if isinstance(sel, int) and 0 <= sel < len(shapes):
            cand = shapes[sel]
            if _usable(cand) and cand.get("group_id") in (None, "", t.id):
                sel_shape = cand
        rect = poly_s = None
        if sel_shape is not None:
            if sel_shape.get("shape_type") == "rectangle":
                rect = sel_shape
            else:
                poly_s = sel_shape
        else:
            mine = [s for s in shapes
                    if s.get("group_id") == t.id and _usable(s)]
            rect = next((s for s in mine
                         if s.get("shape_type") == "rectangle"), None)
            poly_s = next((s for s in mine
                           if s.get("shape_type") == "polygon"), None)
        if rect is None and poly_s is None:
            self.panel.lbl_status.setText(
                "当前帧没有该 track 的标注：先画好框/多边形并选中，再点纠正")
            return
        if rect is not None:
            (x1, y1), (x2, y2) = rect["points"]
            box = (min(float(x1), float(x2)), min(float(y1), float(y2)),
                   max(float(x1), float(x2)), max(float(y1), float(y2)))
        else:
            xs = [p[0] for p in poly_s["points"]]
            ys = [p[1] for p in poly_s["points"]]
            box = (min(xs), min(ys), max(xs), max(ys))
        poly = ([[float(p[0]), float(p[1])] for p in poly_s["points"]]
                if poly_s is not None else None)
        label = next((str(s.get("label")).strip() for s in (rect, poly_s)
                      if s is not None and str(s.get("label") or "").strip()),
                     "")
        if label and label != t.label:
            t.label = label
        # 形状归入该 track：人工新画形状补 group_id，否则落盘会与 track 形状重复
        rebound = False
        for s in (rect, poly_s):
            if s is not None and s.get("group_id") != t.id:
                s["group_id"] = int(t.id)
                s["groupIdentifiers"] = [int(t.id)]
                rebound = True
        if rebound and isinstance(data, dict):
            try:
                self.ctrl._write_json(data, refresh_hist=False,
                                      refresh_shape_list=True, notify_ui=True)
            except Exception:
                pass

        # 以当前帧人工标注为新种子（record 会把 lost 状态恢复 active）
        self.session.record(cur, t, box, poly)
        # 旧传播作废：清掉本帧之后、下一个关键帧之前的记录（更后的人工关键帧保留）
        later = [k for k in t.keyframes if k > cur]
        nxt = min(later) if later else None
        dropped = [f for f in list(t.frames)
                   if f > cur and (nxt is None or f < nxt)]
        for f in dropped:
            t.frames.pop(f, None)
        if dropped:
            self.session.touched.update(dropped)
            self.session.dirty = True
        t.mark_keyframe(cur)
        self.refresh_track_list()
        self.refresh_overlay()
        msg = f"帧 {cur + 1} 已设为 track #{t.id} 的最新关键帧"
        if dropped:
            msg += f"，清除其后 {len(dropped)} 帧旧结果"
        self.panel.lbl_status.setText(
            msg + "；Ctrl+→ 继续跟随该 track（点列表空白处取消选中可恢复全部），"
            "或「单目标传播」批量向前")

    def _on_prop_progress(self, done, total, idx):
        self.bar.prog.setValue(int(done * 100 / max(1, total)))
        self.panel.lbl_status.setText(f"传播 {done}/{total}")
        if idx == self.frame_index():
            self.refresh_overlay()
            self.refresh_track_list()

    def _on_prop_done(self, n):
        self.bar.btn_cancel.setEnabled(False)
        self.bar.prog.setValue(100)
        self.flush()
        self.panel.lbl_status.setText(f"传播完成 {n} 帧，已落盘")
        self.refresh_track_list()
        self.refresh_overlay()

    def _on_prop_thread_finished(self, w):
        if self._worker is w:
            self._worker = None
        if self._follow_pending:
            self._follow_pending = False
            self._maybe_follow()
        self._prefetch_neighbors()   # 传播收尾后预取邻帧，走帧暖启动

    def _on_prop_fail(self, msg):
        self.bar.btn_cancel.setEnabled(False)
        self.panel.lbl_status.setText(f"传播失败: {msg}")

    def cancel_propagate(self):
        if self._worker is not None:
            self._worker.cancel()

    # ---- 落盘 ----
    def flush(self):
        paths = self.frame_paths()
        if not paths or not self.session.touched:
            return 0
        directory = os.path.dirname(paths[0])
        n = track_store.flush_session(directory, paths, self.session,
                                      granularity=self.opts["granularity"])
        try:
            self.ctrl._invalidate_json_cache()
            self.ctrl._load_image(self.frame_index())
        except Exception:
            pass
        self.refresh_overlay()
        return n
