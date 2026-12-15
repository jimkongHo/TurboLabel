"""统一的提示弹窗与轻提示。

外观（用户确认的方案二）：无系统标题栏的圆角卡片 + 柔和投影，左侧是淡色底的圆角图标徽标
（SVG 细线图标），右侧为标题 + 正文，右下角是胶囊按钮（次要按钮浅灰、主按钮主题高亮色、
危险操作红色）。深 / 浅主题颜色全部取自 app_theme。

分级（方案四）：只有需要用户做决定的提示才弹窗；纯通知（导出完成、已复制等）改为窗口顶部的
轻提示条，不遮挡操作。

提醒动效：弹窗等待回应时用户点击了弹窗以外的位置，卡片会轻微「呼吸」三次（见
AppMessageBox._start_nudge）。

AppMessageBox 继承 QMessageBox，调用方的用法（静态方法 / 实例 + addButton / clickedButton /
非模态 show）全部保持不变；各模块把 `QMessageBox` 这个名字指向 AppMessageBox 即可完成替换。
"""

from typing import Optional

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QVariantAnimation, Property
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox as _QtMessageBox,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# 弹窗整体尺寸比例：下面的边距、徽标、间距和样式表里的字号 / 按钮尺寸都由它换算——要整体调大调小只改这一处。
_SCALE = 0.85


def _px(base):
    """整数像素尺寸：原设计值 × 整体比例。"""
    return max(1, round(base * _SCALE))


def _css(base):
    """样式表里的长度：原设计值 × 整体比例，最多保留一位小数。"""
    return f"{round(base * _SCALE, 1):g}px"


_SHADOW = _px(16)      # 窗口四周留给投影的透明边距
_PAD = _px(18)         # 卡片内边距
_RADIUS = _px(12)      # 卡片圆角
_BADGE = _px(38)       # 图标徽标边长
_GAP = _px(14)         # 徽标与文字列之间的间距
_MIN_WIDTH = _px(330)  # 弹窗最小宽度（不含投影边距）
_NUDGE_COUNT = 3        # 点击弹窗以外位置时的「呼吸」次数
_NUDGE_BREATH_MS = 420  # 每次呼吸的时长
_NUDGE_DEBOUNCE = 0.15  # 同一次点击的按下 / 抬起合并为一次；之后的点击会立刻重新开始

import sys
import time

_Icon = _QtMessageBox.Icon
_Std = _QtMessageBox.StandardButton
_Role = _QtMessageBox.ButtonRole


class _OutsideClickHook:
    """监听「被系统跳过的鼠标点击」，每次回调一次（仅 Windows）。

    模态弹窗显示期间，点击程序里被它阻塞的窗口时，系统会直接丢弃这次点击（鼠标消息根本
    不会进入消息队列），所以：Qt 层收不到，消息队列钩子（WH_GETMESSAGE）也收不到。能收到
    的只有线程级 WH_CBT 钩子的 HCBT_CLICKSKIPPED 通知。真实鼠标点击验证过；程序投递的
    点击消息（PostMessage）不会触发它，不能用 PostMessage 测试这个钩子。

    不要改用 QAbstractNativeEventFilter——在 PySide6 6.11 / Windows 上原生事件过滤器一被调用
    就会中止进程（0xC0000409，复现过）。钩子只作用于当前线程（界面线程），回调里必须自行
    捕获所有异常。
    """

    _WH_CBT = 5
    _HCBT_CLICKSKIPPED = 6

    def __init__(self, on_skipped):
        self._hook = None
        self._proc = None  # 必须持有 ctypes 回调引用
        self._user32 = None
        self._on_skipped = on_skipped  # 回调：无参数

    def start(self):
        if sys.platform != "win32" or self._hook:
            return False
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            user32.SetWindowsHookExW.restype = ctypes.c_void_p
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, ctypes.c_void_p,
                                                 ctypes.c_void_p, wintypes.DWORD]
            user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
            user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM,
                                              wintypes.LPARAM]

            proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM,
                                           wintypes.LPARAM)
            self._user32 = user32
            self._proc = proc_type(self._cb)
            self._hook = user32.SetWindowsHookExW(self._WH_CBT, self._proc, None,
                                                  kernel32.GetCurrentThreadId())
            return bool(self._hook)
        except Exception:
            self._hook = None
            self._proc = None
            return False

    def stop(self):
        hook, self._hook = self._hook, None
        if hook and self._user32 is not None:
            try:
                self._user32.UnhookWindowsHookEx(hook)
            except Exception:
                pass
        self._proc = None

    def _cb(self, n_code, w_param, l_param):
        try:
            if n_code == self._HCBT_CLICKSKIPPED and self._hook:
                self._on_skipped()
        except Exception:
            pass
        try:
            return self._user32.CallNextHookEx(self._hook, n_code, w_param, l_param)
        except Exception:
            return 0


# 各图标类型 → SVG 图标名（ui_icons）；NoIcon 不显示图标
_ICON_NAME = {
    _Icon.Information: "info-circle",
    _Icon.Warning: "warning",
    _Icon.Critical: "x-circle",
    _Icon.Question: "help-circle",
}
# 各图标类型在配色表 badge 里对应的键
_BADGE_KEY = {
    _Icon.Information: "info",
    _Icon.Warning: "warning",
    _Icon.Critical: "critical",
    _Icon.Question: "question",
}

# 轻提示里不需要重复显示的泛化标题
_GENERIC_TITLES = {"", "提示", "信息", "完成", "通知", "结果"}
# 按钮文字含这些词时按「危险操作」着红色（调用方常把它挂在 Yes 上，光看角色判断不出来）
_DANGER_WORDS = ("删除", "清除", "清空", "移除", "覆盖", "放弃", "丢弃", "不保存", "卸载")
_STANDARD_NAMES = (
    "Ok", "Save", "SaveAll", "Open", "Yes", "YesToAll", "No", "NoToAll", "Abort", "Retry",
    "Ignore", "Close", "Cancel", "Discard", "Help", "Apply", "Reset", "RestoreDefaults",
)

_LIGHT = {
    "surface": "#ffffff", "border": "rgba(0,0,0,26)", "title": "#212121", "body": "#5f6368",
    "sec_bg": "#f1f3f5", "sec_bg_h": "#e6e9ed", "sec_bg_p": "#dfe3e8", "dim": "#9aa0a6",
    "primary": "#2196f3", "primary_h": "#1e88e5", "danger": "#e5484d", "danger_h": "#d93c41",
    "link": "#2196f3", "badge": {
        "info": ("rgba(33,150,243,0.13)", "#2196f3"),
        "warning": ("rgba(255,152,0,0.16)", "#e07c00"),
        "critical": ("rgba(229,72,77,0.13)", "#e5484d"),
        "question": ("rgba(33,150,243,0.13)", "#2196f3"),
    },
}
_DARK = {
    "surface": "#282828", "border": "rgba(255,255,255,26)", "title": "#eeeeee", "body": "#a8a8a8",
    "sec_bg": "#3a3a3a", "sec_bg_h": "#444444", "sec_bg_p": "#4c4c4c", "dim": "#6f6f6f",
    "primary": "#1976d2", "primary_h": "#1e88e5", "danger": "#e5484d", "danger_h": "#ef5350",
    "link": "#64b5f6", "badge": {
        "info": ("rgba(33,150,243,0.26)", "#64b5f6"),
        "warning": ("rgba(255,152,0,0.24)", "#ffb74d"),
        "critical": ("rgba(229,72,77,0.26)", "#ef5350"),
        "question": ("rgba(33,150,243,0.26)", "#64b5f6"),
    },
}


def _palette():
    """当前主题的弹窗配色；app_theme 不可用时按浅色显示。"""
    try:
        from app_theme import AppTheme

        p = dict(_DARK if AppTheme.is_dark_mode() else _LIGHT)
        # 主按钮沿用界面高亮色，与主题色保持一致
        p["primary"] = AppTheme.safe_color("highlight", p["primary"])
        return p
    except Exception:
        return _LIGHT


def _rgba(text):
    """'rgba(r,g,b,a)' → QColor（a 可以是小数，QColor 自己的字符串解析只认 0-255 的整数）。"""
    parts = [s.strip() for s in text[text.find("(") + 1:text.rfind(")")].split(",")]
    alpha = float(parts[3])
    if alpha <= 1.0:
        alpha = round(alpha * 255)
    return QColor(int(parts[0]), int(parts[1]), int(parts[2]), int(alpha))


def _badge_pixmap(kind, tint, fg):
    """淡色圆角方块 + 细线图标；图标库不可用时只画淡色底。"""
    pm = QPixmap(_BADGE * 2, _BADGE * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_rgba(tint))
    p.drawRoundedRect(QRectF(0, 0, _BADGE, _BADGE), _BADGE * 0.27, _BADGE * 0.27)
    p.end()
    try:
        from ui_icons import icon_pixmap

        # 徽标里的图标约占徽标的一半
        ic_px = round(_BADGE * 0.5)
        ic = icon_pixmap(kind, fg, ic_px)
        if not ic.isNull():
            q = QPainter(pm)
            q.drawPixmap((_BADGE - ic_px) // 2, (_BADGE - ic_px) // 2, ic)
            q.end()
    except Exception:
        pass
    return pm


def _toast_text_ok(text):
    """轻提示只承载短通知：过长 / 多行的内容仍用弹窗，避免提示条撑满窗口或一闪而过看不完。"""
    body = (text or "").strip()
    if not body or len(body) > 90 or body.count("\n") > 1:
        return False
    px = sum(15 if ord(ch) > 0x2E80 else 8 for ch in body)
    return px <= 620


def _toast_host(widget):
    """从触发提示的控件向上找轻提示的宿主：主窗口（show_floating_toast）优先，
    其次是 AI 助理窗口（show_toast）；宿主窗口未显示时视为找不到。"""
    w = widget if isinstance(widget, QWidget) else None
    while w is not None:
        if hasattr(w, "show_floating_toast") or hasattr(w, "show_toast"):
            return w if w.window().isVisible() else None
        w = w.parentWidget()
    return None


def notify(parent, title, text):
    """把纯通知显示为顶部轻提示；返回是否已显示（内容过长或找不到宿主时返回 False）。"""
    if not _toast_text_ok(text):
        return False
    host = _toast_host(parent)
    if host is None:
        return False
    t = (title or "").strip()
    body = (text or "").strip()
    if t and t not in _GENERIC_TITLES and not body.startswith(t):
        body = f"{t}：{body}"
    ms = min(6000, 2400 + 40 * max(0, len(body) - 14))
    if hasattr(host, "show_floating_toast"):
        try:
            host.show_floating_toast(body, duration_ms=ms, icon="check-circle")
        except TypeError:
            return False
    else:
        host.show_toast(body, ms=ms, kind="success")
    return True


class _CardSurface:
    """无边框圆角卡片弹窗的公共外观：卡片 + 柔和投影、提醒动效、点外部提示。

    与 QMessageBox / QDialog 组合使用（放在基类列表的第一位），子类在自己的 __init__ 里
    调用 _init_card()。
    """

    _app_icon = _Icon.NoIcon

    def _init_card(self):
        self._nudge_val = 0.0          # 提醒动效进度 0→1→0
        self._nudge_anim = None
        self._nudge_at = 0.0
        self._outside_filter = None    # 模态期间的「点击弹窗以外」监听

    def showEvent(self, event):
        super().showEvent(event)
        self._install_outside_filter()

    def hideEvent(self, event):
        self._remove_outside_filter()
        super().hideEvent(event)

    # ---- 提醒动效：弹窗等待回应时点击了弹窗以外的位置 ----
    def _get_nudge(self):
        return self._nudge_val

    def _set_nudge(self, v):
        self._nudge_val = float(v)
        self.update()

    nudge = Property(float, fget=_get_nudge, fset=_set_nudge)

    def _start_nudge(self):
        """卡片轻微「呼吸」三次：向外扩 3px + 描边亮起图标色后淡出（共约 1.26 秒）。

        播放中再次点击会立刻从当前进度重新开始一轮。不做左右抖动——抖动通常表示
        「输入有误」，而这里的语义是「请先处理这个弹窗」。
        """
        now = time.monotonic()
        if now - self._nudge_at < _NUDGE_DEBOUNCE:
            return  # 同一次点击的按下 / 抬起只算一次
        self._nudge_at = now
        if self._nudge_anim is None:
            self._nudge_anim = QVariantAnimation(self)
            # 每次呼吸 420ms（→峰值 90ms，→回落 310ms，收尾留 20ms 间隔），共三次。
            # 第 0 毫秒处不放关键帧：起始值取当前进度，中途重新开始时不会先跳回原状。
            total = _NUDGE_BREATH_MS * _NUDGE_COUNT
            self._nudge_anim.setDuration(total)
            for i in range(_NUDGE_COUNT):
                t0 = i * _NUDGE_BREATH_MS
                if i:
                    self._nudge_anim.setKeyValueAt(t0 / total, 0.0)
                self._nudge_anim.setKeyValueAt((t0 + 90) / total, 1.0)
                self._nudge_anim.setKeyValueAt((t0 + _NUDGE_BREATH_MS - 20) / total, 0.0)
            self._nudge_anim.setEndValue(0.0)
            self._nudge_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._nudge_anim.valueChanged.connect(self._set_nudge)
        self._nudge_anim.stop()
        self._nudge_anim.setStartValue(float(self._nudge_val))
        self._nudge_anim.start()

    def _install_outside_filter(self):
        """模态显示期间监听「点击弹窗以外位置」（仅 Windows，见 _OutsideClickHook）。"""
        if self._outside_filter is not None or not self.isModal():
            return
        try:
            f = _OutsideClickHook(self._on_outside_click)
            self._outside_filter = f if f.start() else None
        except Exception:
            self._outside_filter = None

    def _remove_outside_filter(self):
        f, self._outside_filter = self._outside_filter, None
        if f is not None:
            f.stop()

    def _on_outside_click(self):
        """系统跳过了一次鼠标点击（点在了被本弹窗阻塞的窗口上）：提醒一下。"""
        try:
            # 弹窗之上还有别的模态弹窗时（多层弹窗），只提醒最上面那一个
            am = QApplication.activeModalWidget()
            if am is not None and am is not self:
                return
            # 弹窗自己弹出的菜单 / 下拉框关闭时，点击也可能被系统跳过，不算「点到外面」
            if QApplication.activePopupWidget() is not None:
                return
            self._start_nudge()
        except Exception:
            pass

    # ---- 卡片与投影（窗口四周是透明边距） ----
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        k = float(self._nudge_val)
        inset = _SHADOW - round(3 * k)  # 提醒动效：卡片向外扩最多 3px
        card = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        if card.width() > 0 and card.height() > 0:
            pal = _palette()
            p.setPen(Qt.PenStyle.NoPen)
            steps = 10
            for i in range(steps):
                grow = _SHADOW * (1 - (i + 1) / steps)
                p.setBrush(QColor(0, 0, 0, int((2 + (i + 1) * 1.2) * (1 + 0.5 * k))))
                p.drawRoundedRect(card.adjusted(-grow, -grow + 3, grow, grow + 3),
                                  _RADIUS + grow, _RADIUS + grow)
            p.setBrush(QColor(pal["surface"]))
            border = _rgba(pal["border"])
            if k > 0.01:
                spec = pal["badge"].get(_BADGE_KEY.get(getattr(self, "_app_icon", _Icon.NoIcon)))
                if spec:
                    lit = QColor(spec[1])
                    lit.setAlpha(int(215 * k))
                    border = lit
            p.setPen(QPen(border, 1 + 0.6 * k))
            p.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), _RADIUS, _RADIUS)
        p.end()


def _button_qss(p):
    """卡片弹窗的胶囊按钮样式（不含容器选择器）。"""
    return f"""
        QPushButton {{
            min-height: {_css(26)}; min-width: {_css(56)}; padding: 0 {_css(16)};
            border-radius: {_css(13)}; border: 1px solid transparent;
            font-size: {_css(13)}; color: {p['title']}; background: {p['sec_bg']};
        }}
        QPushButton:hover {{ background: {p['sec_bg_h']}; }}
        QPushButton:pressed {{ background: {p['sec_bg_p']}; }}
        QPushButton:disabled {{ color: {p['dim']}; background: {p['sec_bg']}; }}
        QPushButton[appRole="primary"] {{ background: {p['primary']}; color: #ffffff; }}
        QPushButton[appRole="primary"]:hover {{ background: {p['primary_h']}; }}
        QPushButton[appRole="primary"]:pressed {{ background: {p['primary_h']}; }}
        QPushButton[appRole="danger"] {{ background: {p['danger']}; color: #ffffff; }}
        QPushButton[appRole="danger"]:hover {{ background: {p['danger_h']}; }}
        QPushButton[appRole="danger"]:pressed {{ background: {p['danger_h']}; }}
    """


class AppConfirmDialog(_CardSurface, QDialog):
    """确认对话框，外观与 AppMessageBox 完全一致（卡片 + 徽标 + 胶囊按钮）。

    比消息框多一个可滚动的大段预览区（detail），用于确认回退 / 确认执行等需要先看内容的场景。
    用法：dialog.exec() == QDialog.DialogCode.Accepted 表示用户点了「确定」。
    """

    def __init__(self, parent, title: str, message: str, detail: Optional[str] = None,
                 detail_label: str = "脚本预览:", detail_height: int = 520,
                 ok_text: str = "确定", cancel_text: str = "取消", danger: bool = False):
        super().__init__(parent)
        self._init_card()
        self._app_icon = _Icon.Question
        self.setWindowTitle(title or "")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self.setMinimumWidth(_px(340) if detail is None else _px(560))

        pal = _palette()
        tint, fg = pal["badge"]["question"]

        root = QVBoxLayout(self)
        root.setContentsMargins(_SHADOW + _PAD, _SHADOW + _PAD, _SHADOW + _PAD, _SHADOW + _PAD)
        root.setSpacing(_px(10))

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(_GAP)
        badge = QLabel(self)
        badge.setFixedSize(_BADGE, _BADGE)
        badge.setPixmap(_badge_pixmap("help-circle", tint, fg))
        badge.setContentsMargins(0, 2, 0, 0)
        head.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(_px(6))
        title_label = QLabel((title or "").strip(), self)
        title_label.setObjectName("AppMsgTitle")
        title_label.setTextFormat(Qt.TextFormat.PlainText)
        title_label.setWordWrap(True)
        title_label.setVisible(bool((title or "").strip()))
        text_col.addWidget(title_label)
        body = QLabel(message or "", self)
        body.setObjectName("AppCardBody")
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(
            body.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # 长路径 / 长行不允许把弹窗撑满屏幕：给正文一个最大宽度，超出后折行
        body.setMaximumWidth(_px(470) if detail is None else _px(600))
        text_col.addWidget(body)
        head.addLayout(text_col, 1)
        # 头部末尾的弹性占位：徽标固定尺寸、正文列有最大宽度（长路径折行），弹窗更宽时
        # （预览区撑宽 / 窗口默认宽度）QBoxLayout 会把剩余宽度塞进项目间距，徽标与文字
        # 之间被撑出大空白；由它吸收剩余宽度，间距恒为 _GAP。
        tail = QWidget(self)
        tail.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        head.addWidget(tail, 0)
        root.addLayout(head)

        if detail is not None:
            cap = QLabel(detail_label, self)
            cap.setObjectName("AppCardCaption")
            root.addWidget(cap)
            edit = QTextEdit(self)
            edit.setObjectName("AppCardDetail")
            edit.setPlainText(detail)
            edit.setReadOnly(True)
            edit.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
            # 预览区高度跟随屏幕：小屏上不至于把按钮挤出屏幕
            try:
                avail = self.screen().availableGeometry().height()
            except Exception:
                avail = 900
            edit.setFixedHeight(max(_px(160), min(detail_height, avail - _px(240))))
            root.addWidget(edit)

        row = QHBoxLayout()
        row.setContentsMargins(0, _px(4), 0, 0)
        row.setSpacing(_px(10))
        row.addStretch(1)
        self._ok_btn = QPushButton(ok_text, self)
        self._ok_btn.setProperty("appRole", "danger" if danger else "primary")
        self._ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ok_btn.setDefault(True)
        self._ok_btn.clicked.connect(self.accept)
        self._cancel_btn = QPushButton(cancel_text, self)
        self._cancel_btn.setProperty("appRole", "secondary")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self.reject)
        # 按钮顺序与 AppMessageBox 一致：确定（主）在左，取消（次）在右
        row.addWidget(self._ok_btn)
        row.addWidget(self._cancel_btn)
        root.addLayout(row)

        self.setStyleSheet(f"""
        QDialog {{ background: transparent; }}
        QLabel {{ color: {pal['body']}; font-size: {_css(13.5)}; background: transparent; }}
        QLabel#AppMsgTitle {{ color: {pal['title']}; font-size: {_css(15)}; font-weight: 600; }}
        QLabel#AppCardCaption {{ color: {pal['title']}; font-size: {_css(12.5)}; }}
        QTextEdit#AppCardDetail {{
            color: {pal['body']}; background: {pal['sec_bg']};
            border: 1px solid {pal['border']}; border-radius: {_css(8)}; padding: {_css(6)};
            font-size: {_css(12.5)};
        }}
        {_button_qss(pal)}
        """)


class AppMessageBox(_CardSurface, _QtMessageBox):
    """圆角卡片样式的消息框，接口与 QMessageBox 完全一致。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_card()
        self._app_ready = False        # 样式已套用
        self._app_flags_done = False   # 无边框窗口标志已设置
        self._app_icon = _Icon.NoIcon
        self._app_custom_pixmap = False
        self._app_custom = []          # 经 addButton 加入的自定义按钮

    def addButton(self, *args):
        btn = super().addButton(*args)
        if btn is not None:
            self._app_custom.append(btn)   # 持有引用，便于后面按对象区分
        return btn

    def showEvent(self, event):
        super().showEvent(event)
        # 未指定按钮时 QMessageBox 在这里才自动补「确定」，需要再着色一次
        if self._app_ready:
            self._style_buttons()

    # ---- 静态入口：与 QMessageBox 等价；纯通知（information + 仅确定）改为轻提示 ----
    @staticmethod
    def information(parent, title, text, buttons=_Std.NoButton, default=_Std.NoButton):
        if buttons in (_Std.NoButton, _Std.Ok) and default in (_Std.NoButton, _Std.Ok):
            if notify(parent, title, text):
                return _Std.Ok
        return AppMessageBox._run_static(parent, _Icon.Information, title, text, buttons, default)

    @staticmethod
    def warning(parent, title, text, buttons=_Std.Ok, default=_Std.NoButton):
        return AppMessageBox._run_static(parent, _Icon.Warning, title, text, buttons, default)

    @staticmethod
    def critical(parent, title, text, buttons=_Std.Ok, default=_Std.NoButton):
        return AppMessageBox._run_static(parent, _Icon.Critical, title, text, buttons, default)

    @staticmethod
    def question(parent, title, text, buttons=_Std.Yes | _Std.No, default=_Std.NoButton):
        return AppMessageBox._run_static(parent, _Icon.Question, title, text, buttons, default)

    @staticmethod
    def about(parent, title, text):
        AppMessageBox._run_static(parent, _Icon.Information, title, text, _Std.NoButton, _Std.NoButton)

    @classmethod
    def _run_static(cls, parent, icon, title, text, buttons, default):
        box = cls(parent)
        box.setWindowTitle(title or "")
        box.setText(text)
        box.setIcon(icon)
        if buttons:
            box.setStandardButtons(buttons)
        else:
            box.setStandardButtons(_Std.Ok)
        if default:
            box.setDefaultButton(default)
        box.exec()
        return _Std(box.result())

    # ---- 图标：记录类型，显示前按当前主题生成徽标 ----
    def setIcon(self, icon):
        self._app_icon = icon
        self._app_custom_pixmap = False

    def icon(self):
        return self._app_icon

    def setIconPixmap(self, pixmap):
        self._app_custom_pixmap = True
        self._app_icon = _Icon.NoIcon
        super().setIconPixmap(pixmap)
        self._restyle()

    def setInformativeText(self, text):
        super().setInformativeText(text)
        self._restyle()

    def setDetailedText(self, text):
        super().setDetailedText(text)
        self._restyle()

    def setCheckBox(self, cb):
        super().setCheckBox(cb)
        self._restyle()

    def _restyle(self):
        """显示后才改内容时重新套用版式（QMessageBox 内部会重建布局）。"""
        if self._app_ready:
            self._app_ready = False
            self._ensure_style()

    # ---- 显示入口：套用样式 ----
    def exec(self):
        self._ensure_style()
        return super().exec()

    def show(self):
        self._ensure_style()
        super().show()

    def open(self, *args):
        self._ensure_style()
        super().open(*args)

    def _ensure_style(self):
        if self._app_ready:
            return
        self._app_ready = True
        try:
            self._apply_style()
        except Exception:
            # 样式出错时退回系统消息框，保证提示一定能显示
            self._app_ready = False
            if self._app_flags_done:
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
                self.setWindowFlags(Qt.WindowType.Dialog)
                self.layout().setColumnMinimumWidth(1, 0)
                self._app_flags_done = False

    def _apply_style(self):
        pal = _palette()
        if not self._app_flags_done:
            self._app_flags_done = True
            self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAutoFillBackground(False)

        # 自带图标的调用方保持原图标；否则用柔色徽标替换系统大图标。
        # 不能走 QMessageBox::setIconPixmap——它先重建布局再把位图放进标签，图标标签进不了网格，
        # 这里直接改图标标签，并在 _relayout 里手动摆到左上角。
        icon_label = self.findChild(QLabel, "qt_msgboxex_icon_label")
        if icon_label is not None:
            spec = pal["badge"].get(_BADGE_KEY.get(self._app_icon))
            name = _ICON_NAME.get(self._app_icon)
            if not self._app_custom_pixmap and spec and name:
                icon_label.setPixmap(_badge_pixmap(name, spec[0], spec[1]))
                icon_label.setFixedSize(_BADGE, _BADGE)
                icon_label.setContentsMargins(0, 2, 0, 0)
                icon_label.show()
            elif not self._app_custom_pixmap:
                icon_label.setFixedSize(0, 0)
                icon_label.hide()

        self._relayout()
        self._style_buttons()
        self.setStyleSheet(self._qss(pal))

    # ---- 版式：标题单独一行，正文及以下各行下移一行 ----
    def _relayout(self):
        grid = self.layout()
        if grid is None:
            return
        # 图标固定在左上角，与标题、正文两行等高并顶对齐；没有图标时移出布局
        icon_label = self.findChild(QLabel, "qt_msgboxex_icon_label")
        if icon_label is not None:
            if icon_label.pixmap().isNull():
                icon_label.hide()
                grid.removeWidget(icon_label)
            else:
                grid.addWidget(icon_label, 0, 0, 2, 1,
                               Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        title = self.findChild(QLabel, "AppMsgTitle")
        title_text = (self.windowTitle() or "").strip()
        has_icon = icon_label is not None and not icon_label.pixmap().isNull()
        text_col = 1 if has_icon else 0   # 无图标时正文直接顶到卡片内边距，不留空列间距
        span = 2 if has_icon else 1
        widgets = []
        for i in range(grid.count()):
            it = grid.itemAt(i)
            if it is None:
                continue
            w = it.widget()
            if w is not None:
                widgets.append((w, grid.getItemPosition(i)))
        if not (title is not None and any(w is title for w, _ in widgets)):
            # 尚未排版（含 QMessageBox 重建网格后）。注意：图标标签已有位图时 Qt 重建出的是
            # [图标 | 占位列 | 正文] 三列——先去掉图标行的占位 spacer，再把正文类控件统一
            # 收拢到第 1 列、跨列控件（按钮区 / 详情区）跨 0–1 两列，否则图标与正文之间
            # 会多出一条空白占位列，标题也会落在占位列上与正文错位。
            for i in reversed(range(grid.count())):
                it = grid.itemAt(i)
                if it is None or it.spacerItem() is None:
                    continue
                r, _c, _rs, _cs = grid.getItemPosition(i)
                if r == 0:  # 只清图标行的横向占位；复选框上方的纵向 spacer 保留
                    grid.removeItem(it)
            for w, (r, c, rs, cs) in widgets:
                if w is title or w is icon_label:
                    continue
                # 正文、补充说明、按钮区等整体下移一行，给标题让位
                if cs > 1:
                    grid.addWidget(w, r + 1, 0, rs, span)
                else:
                    grid.addWidget(w, r + 1, text_col, rs, 1)
            if title is None:
                title = QLabel(self)
                title.setObjectName("AppMsgTitle")
                title.setTextFormat(Qt.TextFormat.PlainText)
            title.setText(title_text)
            title.setWordWrap(True)
            if title_text:
                grid.addWidget(title, 0, text_col)
                title.show()
            else:
                title.hide()
        # 边距 / 间距 / 列宽每次都要重设：QMessageBox 重建网格（迟到的 informativeText /
        # checkBox / detailedText）会丢掉它们。最小宽度用正文列的最小宽度来保证：
        # QMessageBox 在 showEvent 里会把窗口的 minimumWidth 改回它自己的值，
        # 直接 setMinimumWidth 会被覆盖。
        grid.setContentsMargins(_SHADOW + _PAD, _SHADOW + _PAD - _px(2),
                                _SHADOW + _PAD, _SHADOW + _PAD - _px(4))
        grid.setHorizontalSpacing(_GAP)
        grid.setVerticalSpacing(_px(6))
        # 剩余宽度只给正文列：否则弹窗被撑宽时 QGridLayout 会把多余宽度分给图标列，
        # 徽标与正文之间出现大空白
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(0, 0 if has_icon else _MIN_WIDTH - _PAD * 2)
        grid.setColumnMinimumWidth(1, _MIN_WIDTH - _PAD * 2 - _BADGE - _GAP if has_icon else 0)
        grid.invalidate()
        grid.activate()

    # ---- 按钮：次要 / 主 / 危险 / 链接 ----
    def _style_buttons(self):
        # 按钮盒里的按钮 = 标准按钮 + addButton 加入的按钮；「显示详细内容…」不在其中。
        # 不能用 buttons() 判断——它把「显示详细内容…」也算进去了。
        std = self.standardButtons()
        in_box = set()
        for name in _STANDARD_NAMES:
            flag = getattr(_Std, name, None)
            if flag is not None and (std & flag):
                b = self.button(flag)
                if b is not None:
                    in_box.add(b)
        in_box.update(self._app_custom)
        default = self.defaultButton()
        if default is None:
            # 未指定默认按钮时，QMessageBox 把第一个「接受」类按钮当作默认按钮
            default = next((b for b in self.buttons()
                            if self.buttonRole(b) in (_Role.AcceptRole, _Role.YesRole)), None)
        for b in self.findChildren(QPushButton):
            if b not in in_box:
                role = "link"
            elif self._is_danger(b):
                role = "danger"
            elif b is default:
                role = "primary"
            else:
                role = "secondary"
            if b.property("appRole") != role:
                b.setProperty("appRole", role)
                b.style().unpolish(b)
                b.style().polish(b)

    def _is_danger(self, btn):
        if self.buttonRole(btn) == _Role.DestructiveRole:
            return True
        text = (btn.text() or "").replace("&", "")
        return any(w in text for w in _DANGER_WORDS)

    @staticmethod
    def _qss(p):
        return f"""
        QMessageBox {{ background: transparent; }}
        QMessageBox QLabel {{ color: {p['body']}; font-size: {_css(13.5)}; background: transparent; }}
        QLabel#AppMsgTitle {{ color: {p['title']}; font-size: {_css(15)}; font-weight: 600; }}
        QMessageBox QCheckBox {{ color: {p['title']}; font-size: {_css(12.5)}; background: transparent; spacing: 6px; }}
        QMessageBox QTextEdit {{ color: {p['body']}; background: transparent; border: none; }}
        QMessageBox QPushButton {{
            min-height: {_css(26)}; min-width: {_css(56)}; padding: 0 {_css(16)};
            border-radius: {_css(13)}; border: 1px solid transparent;
            font-size: {_css(13)}; color: {p['title']}; background: {p['sec_bg']};
        }}
        QMessageBox QPushButton:hover {{ background: {p['sec_bg_h']}; }}
        QMessageBox QPushButton:pressed {{ background: {p['sec_bg_p']}; }}
        QMessageBox QPushButton:disabled {{ color: {p['dim']}; background: {p['sec_bg']}; }}
        QMessageBox QPushButton[appRole="primary"] {{ background: {p['primary']}; color: #ffffff; }}
        QMessageBox QPushButton[appRole="primary"]:hover {{ background: {p['primary_h']}; }}
        QMessageBox QPushButton[appRole="primary"]:pressed {{ background: {p['primary_h']}; }}
        QMessageBox QPushButton[appRole="danger"] {{ background: {p['danger']}; color: #ffffff; }}
        QMessageBox QPushButton[appRole="danger"]:hover {{ background: {p['danger_h']}; }}
        QMessageBox QPushButton[appRole="danger"]:pressed {{ background: {p['danger_h']}; }}
        QMessageBox QPushButton[appRole="link"] {{
            background: transparent; color: {p['link']}; border: none;
            padding: 0 {_css(4)}; min-height: {_css(18)}; font-size: {_css(12)};
        }}
        QMessageBox QPushButton[appRole="link"]:hover {{ color: {p['primary_h']}; background: transparent; }}
        """
