"""
Label Agent 悬浮窗 UI 组件（纯界面层，不含 LLM 调用 / 脚本执行等业务逻辑）。

按《Agent悬浮窗界面方案.html》实现：
- AgentPillButton：画布底部居中的 macOS 扁平胶囊按钮（✦ AI 助理；运行态内部为
  游动星空 + 蓝光沿外轮廓循环扫过），展开/收起悬浮窗。
- AgentOverlayHost：主窗口内的悬浮层宿主，负责在窗口外沿绘制柔和投影；投影区域
  （窗口四周的留白）不拦截鼠标，事件转发给主窗口下方真正的控件（画布/dock）。
- AgentFloatWindow：悬浮窗本体（左侧栏 + 标题栏 + 对话区 + 底部输入卡片），只负责
  外观与基础交互（侧栏折叠、Work/Chat 切换、窗口按钮、弹层菜单、Toast）；业务动作
  通过 Signal 交给 LabelAgentPanel 处理。
- 对话消息组件：UserBubble / AiMessage / ScriptCard / SystemNote / ThinkingRow /
  EmptyState，以及承载它们的 ChatScrollArea。

样式跟随全局深/浅主题（app_theme.AppTheme.is_dark_mode）：深色取方案稿配色，
浅色按同一层次推导一套浅色配色。
"""

from __future__ import annotations

import html as _html
import math
import os
import random
import re
import tempfile
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    QSizeF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QContextMenuEvent,
    QCursor,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QHelpEvent,
    QHoverEvent,
    QIcon,
    QLinearGradient,
    QImage,
    QMouseEvent,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QTextObjectInterface,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

try:
    from app_theme import AppTheme
except Exception:  # pragma: no cover - app_theme 缺失时退回深色
    AppTheme = None


# ---------------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------------

_DARK = dict(
    win="#1f2126", side="#1a1c20", card="#26282e", line="#2f3238", line_soft="#262930",
    txt="#e7e9ee", sub="#9aa0aa", dim="#6f7580", body="#d5d9e0", nav="#cfd3da",
    item="#b9bec7",
    accent="#3d7bff", accent2="#5b8dff", accent_txt="#8fb7ff",
    accent_border="rgba(93,140,255,0.65)",
    accent_soft="rgba(61,123,255,0.16)", accent_soft2="rgba(61,123,255,0.26)",
    hover="#2c2f35", input_bg="#24262b", seg_bg="#26282e", seg_on="#3a3e46",
    seg_border="transparent", nav_active="#2b3140",
    nav_active_txt="#dfe6f5",
    mini="#31343b", mini_hover="#3a3e46", mini_border="transparent", mini_primary_border="transparent",
    code_bg="#202227", code_txt="#c8d0dc", code_head="#26282e",
    bar_bg="#2c2f36", bar_hover="#343841",
    syn_kw="#c678dd", syn_type="#56b6c2", syn_str="#98c379",
    syn_num="#d19a66", syn_com="#5f6672", syn_func="#61afef",
    pop="#2a2d33", pop_hover="#343841", scroll="#33363d",
    ok="#39c07a", err="#ff6b6b", warn="#e8a23c",
    pill_bg="rgba(38,40,46,0.72)", pill_hover="rgba(54,57,64,0.85)",
    pill_border="rgba(255,255,255,0.16)", pill_txt="#dfe2e8",
    pill_active_border="rgba(93,140,255,0.65)", icon="#b6bcc6", shadow_alpha=150,
    # 运行态胶囊「星空 + 蓝光扫边」：内部统一为深空底（深/浅主题都用暗色星空，
    # 仅色相微调），文字切浅色；扫光沿外轮廓循环。
    pill_sky1="#141d3a", pill_sky2="#0a1126",
    pill_star="#e6eeff", pill_nebula="#3d7bff", pill_nebula2="#8a6bff",
    pill_sweep="#5b8dff", pill_sweep_head="#d6e4ff", pill_rim="#5d8cff",
    pill_run_txt="#eaf0ff", pill_run_spark="#a9c6ff",
)

# 浅色配色：文字 / 图标 / 次要文字都比常见「灰底灰字」深一档，保证在白卡片与浅灰底色上
# 对比度足够（正文 ≈ 14:1，次要 ≈ 7:1，占位/分区标签 ≈ 4.6:1）；灰底控件（分段开关、
# 小按钮）用「灰槽 + 白色选中块」或描边区分，避免白底上白块看不见。
_LIGHT = dict(
    win="#f1f3f6", side="#e8ebef", card="#ffffff", line="#c9d0da", line_soft="#dde1e7",
    txt="#16191f", sub="#4b5260", dim="#6b7280", body="#1f2329", nav="#2f3540",
    item="#3a414c",
    accent="#2f6fed", accent2="#4b82f5", accent_txt="#1f5bd0",
    accent_border="rgba(47,111,237,0.60)",
    accent_soft="rgba(47,111,237,0.14)", accent_soft2="rgba(47,111,237,0.24)",
    hover="#dfe3e9", input_bg="#e3e7ed", seg_bg="#e3e7ed", seg_on="#ffffff",
    seg_border="rgba(0,0,0,0.10)", nav_active="#dbe4f4",
    nav_active_txt="#16191f",
    mini="#e4e8ee", mini_hover="#d6dce4", mini_border="#c4ccd6",
    mini_primary_border="rgba(47,111,237,0.45)",
    code_bg="#eef0f4", code_txt="#1f2329", code_head="#e6e9ee",
    bar_bg="#eceff3", bar_hover="#dfe3e9",
    syn_kw="#a626a4", syn_type="#0184bc", syn_str="#50a14f",
    syn_num="#986801", syn_com="#8a9099", syn_func="#4078f2",
    pop="#ffffff", pop_hover="#e9edf2", scroll="#aeb6c2",
    ok="#15844a", err="#c93333", warn="#b8720c",
    pill_bg="rgba(255,255,255,0.92)", pill_hover="rgba(255,255,255,1)",
    pill_border="rgba(0,0,0,0.26)", pill_txt="#16191f",
    pill_active_border="rgba(47,111,237,0.75)", icon="#3f4652", shadow_alpha=90,
    # 运行态胶囊「星空 + 蓝光扫边」：与深色共用暗色星空思路，色相更亮一档，
    # 保证浅色画布上胶囊轮廓清晰；文字同样切浅色。
    pill_sky1="#1b2b58", pill_sky2="#0f1a38",
    pill_star="#eef4ff", pill_nebula="#2f6fed", pill_nebula2="#7a5cf0",
    pill_sweep="#4b82f5", pill_sweep_head="#e0ecff", pill_rim="#2f6fed",
    pill_run_txt="#f0f5ff", pill_run_spark="#b7d0ff",
)


def _is_dark() -> bool:
    if AppTheme is not None:
        try:
            return bool(AppTheme.is_dark_mode())
        except Exception:
            pass
    return True


def agent_palette() -> dict:
    """当前主题下悬浮窗使用的配色字典。"""
    return _DARK if _is_dark() else _LIGHT


def _with_alpha(color: str, alpha: float) -> str:
    """把 #rrggbb 色值转成带 alpha 的 rgba()；alpha≥1 或非 # 色值原样返回。

    用于「背景不透明度」：只让底色/卡片变透明，文字与按钮保持不透明。
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    if alpha >= 0.999 or not isinstance(color, str):
        return color
    color = color.strip()
    if len(color) == 7 and color.startswith("#"):
        try:
            r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        except ValueError:
            return color
        return f"rgba({r},{g},{b},{alpha:.2f})"
    return color


# ---------------------------------------------------------------------------
# 提供商 Logo：resources/providers/<id>-color.svg（官方彩色图标，@lobehub/icons，MIT）；
# 没有对应文件时退回首字母圆形徽标（自定义提供商）。
# ---------------------------------------------------------------------------

_PROVIDER_LOGO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "resources", "providers")
_LOGO_BADGE_COLORS = ("#4F6BED", "#16A34A", "#D97706", "#0E7490", "#9333EA", "#DC2626")
_logo_cache: dict = {}
# 图标文件名（去掉 -color.svg）→ 识别关键词：匹配提供商 ID、名称（不区分大小写）或 API 地址域名。
# 这样自定义提供商只要指向同一家的接口，也能显示对应 Logo。
_LOGO_MATCHERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("deepseek", ("deepseek",)),
    ("agnes", ("agnes", "agnes-ai")),
    ("qwen", ("qwen", "通义", "千问", "dashscope", "aliyun", "阿里")),
    ("zhipu", ("zhipu", "智谱", "glm", "bigmodel", "chatglm")),
    ("sensenova", ("sensenova", "商汤", "sensecore")),
    ("meta", ("llama", "meta", "facebook")),
    ("mistral", ("mistral",)),
    ("openrouter", ("openrouter",)),
)


def _logo_key_for(pid: str, name: str, base_url: str = "") -> str:
    """按 ID 直接命中 → ID/名称/地址关键词 依次匹配图标；返回图标名，未命中返回空串。"""
    pid_l = (pid or "").strip().lower()
    if pid_l and os.path.isfile(os.path.join(_PROVIDER_LOGO_DIR, f"{pid_l}-color.svg")):
        return pid_l   # 目录里有 <id>-color.svg：无需登记关键词即可使用
    hay_name = (name or "").lower()
    hay_url = (base_url or "").lower()
    for key, words in _LOGO_MATCHERS:
        if pid_l == key or pid_l.startswith(key):
            return key
        if any(w in hay_name for w in words):
            return key
        if any(w in hay_url for w in words):
            return key
    return ""


def provider_logo_pixmap(pid: str, name: str, size: int = 18, base_url: str = "") -> QPixmap:
    """返回 size×size（逻辑像素）的提供商 Logo；按 2x 渲染保证高分屏清晰。

    图标来源 resources/providers/<key>-color.svg；没有可匹配的图标时退回首字母圆形徽标。
    """
    key = (pid or "", name or "", size, base_url or "")
    pm = _logo_cache.get(key)
    if pm is not None:
        return pm
    px = max(8, int(size)) * 2
    svg = ""
    logo_key = _logo_key_for(pid, name, base_url)
    if logo_key:
        svg = os.path.join(_PROVIDER_LOGO_DIR, f"{logo_key}-color.svg")
        if not os.path.isfile(svg):
            svg = ""
    out = QPixmap(px, px)
    out.fill(Qt.GlobalColor.transparent)
    if svg:
        try:
            from PySide6.QtSvg import QSvgRenderer  # 延迟导入：仅这里用到

            r = QSvgRenderer(svg)
            if r.isValid():
                p = QPainter(out)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                r.render(p)
                p.end()
                out.setDevicePixelRatio(2.0)
                _logo_cache[key] = out
                return out
        except Exception:
            pass
    # 首字母徽标
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    letter = (name or pid or "?").strip()[:1].upper() or "?"
    idx = sum(ord(c) for c in (pid or name or letter)) % len(_LOGO_BADGE_COLORS)
    path = QPainterPath()
    path.addRoundedRect(0, 0, px, px, px * 0.28, px * 0.28)
    p.fillPath(path, QColor(_LOGO_BADGE_COLORS[idx]))
    f = QFont(p.font())
    f.setBold(True)
    f.setPixelSize(int(px * 0.58))
    p.setFont(f)
    p.setPen(QColor("#ffffff"))
    p.drawText(out.rect(), Qt.AlignmentFlag.AlignCenter, letter)
    p.end()
    out.setDevicePixelRatio(2.0)
    _logo_cache[key] = out
    return out


def make_provider_logo(pid: str, name: str, size: int = 18, base_url: str = "") -> QLabel:
    lbl = QLabel()
    lbl.setObjectName("ProviderLogo")
    lbl.setPixmap(provider_logo_pixmap(pid, name, size, base_url))
    lbl.setFixedSize(size, size)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return lbl


# ---------------------------------------------------------------------------
# 图标：按 24×24 网格用 QPainter 绘制（与方案稿内联 SVG 同款线条）
# ---------------------------------------------------------------------------

def _draw_icon(p: QPainter, kind: str) -> None:
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "sidebar":
        p.drawRoundedRect(QRectF(3.5, 4.5, 17, 15), 2, 2)
        p.drawLine(QPointF(9.5, 4.5), QPointF(9.5, 19.5))
    elif kind == "search":
        p.drawEllipse(QPointF(11, 11), 7, 7)
        p.drawLine(QPointF(16.5, 16.5), QPointF(21, 21))
    elif kind == "plus":
        p.drawLine(QPointF(12, 5), QPointF(12, 19))
        p.drawLine(QPointF(5, 12), QPointF(19, 12))
    elif kind == "switch":
        path = QPainterPath()
        path.moveTo(7, 8); path.lineTo(17, 8); path.lineTo(14, 5)
        path.moveTo(17, 16); path.lineTo(7, 16); path.lineTo(10, 19)
        p.drawPath(path)
    elif kind == "chevron":
        path = QPainterPath()
        path.moveTo(6, 9); path.lineTo(12, 15); path.lineTo(18, 9)
        p.drawPath(path)
    elif kind == "chevron_right":
        path = QPainterPath()
        path.moveTo(9, 6); path.lineTo(15, 12); path.lineTo(9, 18)
        p.drawPath(path)
    elif kind == "chevron_up":
        path = QPainterPath()
        path.moveTo(6, 15); path.lineTo(12, 9); path.lineTo(18, 15)
        p.drawPath(path)
    elif kind == "code":
        # </> ：左右尖括号 + 中间斜杠
        path = QPainterPath()
        path.moveTo(8, 7); path.lineTo(3, 12); path.lineTo(8, 17)
        path.moveTo(16, 7); path.lineTo(21, 12); path.lineTo(16, 17)
        path.moveTo(13.5, 5); path.lineTo(10.5, 19)
        p.drawPath(path)
    elif kind == "doc":
        # 文档：折角页 + 两条正文线
        path = QPainterPath()
        path.moveTo(6, 3); path.lineTo(14, 3); path.lineTo(19, 8)
        path.lineTo(19, 21); path.lineTo(6, 21); path.closeSubpath()
        path.moveTo(14, 3); path.lineTo(14, 8); path.lineTo(19, 8)
        p.drawPath(path)
        p.drawLine(QPointF(9, 12.5), QPointF(16, 12.5))
        p.drawLine(QPointF(9, 16.5), QPointF(16, 16.5))
    elif kind == "info_circle":
        p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
        p.setBrush(p.pen().color())
        p.drawEllipse(QPointF(12, 8), 1.1, 1.1)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(12, 11.5), QPointF(12, 16.5))
    elif kind == "check":
        path = QPainterPath()
        path.moveTo(5, 12.5); path.lineTo(10, 17.5); path.lineTo(19, 7)
        p.drawPath(path)
    elif kind == "dots":
        p.setBrush(p.pen().color())
        for x in (5, 12, 19):
            p.drawEllipse(QPointF(x, 12), 1.7, 1.7)
    elif kind == "opacity":
        p.drawEllipse(QPointF(12, 12), 8, 8)
        path = QPainterPath()
        path.moveTo(12, 4)
        path.arcTo(QRectF(4, 4, 16, 16), 90, 180)
        path.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(path)
    elif kind == "maximize":
        path = QPainterPath()
        path.moveTo(4, 9); path.lineTo(4, 4); path.lineTo(9, 4)
        path.moveTo(15, 4); path.lineTo(20, 4); path.lineTo(20, 9)
        path.moveTo(20, 15); path.lineTo(20, 20); path.lineTo(15, 20)
        path.moveTo(9, 20); path.lineTo(4, 20); path.lineTo(4, 15)
        p.drawPath(path)
    elif kind == "restore":
        p.drawRoundedRect(QRectF(9, 9, 11, 11), 1.5, 1.5)
        path = QPainterPath()
        path.moveTo(5, 15); path.lineTo(5, 5); path.lineTo(15, 5)
        p.drawPath(path)
    elif kind == "minimize":
        p.drawLine(QPointF(5, 12), QPointF(19, 12))
    elif kind == "close":
        p.drawLine(QPointF(6, 6), QPointF(18, 18))
        p.drawLine(QPointF(18, 6), QPointF(6, 18))
    elif kind == "folder":
        path = QPainterPath()
        path.moveTo(3, 19); path.lineTo(3, 7); path.lineTo(5, 5); path.lineTo(9, 5)
        path.lineTo(11, 7); path.lineTo(19, 7); path.lineTo(21, 9); path.lineTo(21, 19)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "bolt":
        path = QPainterPath()
        pts = [(13, 2), (4, 14), (10, 14), (9, 22), (18, 10), (12, 10)]
        path.moveTo(*pts[0])
        for pt in pts[1:]:
            path.lineTo(*pt)
        path.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(path)
    elif kind == "send":
        p.drawLine(QPointF(12, 19), QPointF(12, 5))
        path = QPainterPath()
        path.moveTo(5, 12); path.lineTo(12, 5); path.lineTo(19, 12)
        p.drawPath(path)
    elif kind == "stop":
        p.setBrush(p.pen().color())
        p.drawRoundedRect(QRectF(7, 7, 10, 10), 2, 2)
    elif kind == "play":
        path = QPainterPath()
        path.moveTo(8, 5); path.lineTo(19, 12); path.lineTo(8, 19)
        path.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(path)
    elif kind == "rollback":
        path = QPainterPath()
        path.moveTo(9, 14); path.lineTo(4, 9); path.lineTo(9, 4)
        path.moveTo(4, 9); path.lineTo(14, 9)
        path.arcTo(QRectF(9, 9, 10, 10), 90, -90)
        path.lineTo(19, 20)
        p.drawPath(path)
    elif kind == "skill":
        for x, y in ((3, 3), (14, 3), (3, 14), (14, 14)):
            p.drawRoundedRect(QRectF(x, y, 7, 7), 1.5, 1.5)
    elif kind == "copy":
        p.drawRoundedRect(QRectF(9, 9, 11, 11), 1.5, 1.5)
        path = QPainterPath()
        path.moveTo(5, 15); path.lineTo(5, 5); path.lineTo(15, 5)
        p.drawPath(path)
    elif kind == "refresh":
        # 重新生成：缺口在右上角的圆弧 + 贴着弧末端的 L 形箭头
        path = QPainterPath()
        path.arcMoveTo(QRectF(4.5, 4.5, 15, 15), 90)
        path.arcTo(QRectF(4.5, 4.5, 15, 15), 90, 300)
        p.drawPath(path)
        path = QPainterPath()
        path.moveTo(19.5, 3.5); path.lineTo(19.5, 9.0); path.lineTo(14.3, 9.0)
        p.drawPath(path)
    elif kind == "trash":
        # 删除：桶盖 + 提手 + 桶身 + 两条竖线
        p.drawLine(QPointF(4, 7), QPointF(20, 7))
        p.drawLine(QPointF(10, 4), QPointF(14, 4))
        p.drawRoundedRect(QRectF(6, 7, 12, 13), 1.5, 1.5)
        p.drawLine(QPointF(10, 11), QPointF(10, 16))
        p.drawLine(QPointF(14, 11), QPointF(14, 16))
    elif kind == "edit":
        # 编辑：斜放的铅笔轮廓 + 笔尖分隔线
        path = QPainterPath()
        path.moveTo(4, 20); path.lineTo(5.2, 15.6); path.lineTo(16, 4.8)
        path.lineTo(19.2, 8); path.lineTo(8.4, 18.8); path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(14.2, 6.6), QPointF(17.4, 9.8))
    elif kind == "dock":
        # 抽屉式窗口：圆角面板 + 右侧实心侧栏
        p.drawRoundedRect(QRectF(4, 5, 16, 14), 2, 2)
        p.setBrush(p.pen().color())
        p.drawRect(QRectF(14.5, 7.5, 3.5, 9))
    elif kind == "float":
        # 悬浮式窗口：圆角面板 + 中间悬浮的小窗
        p.drawRoundedRect(QRectF(4, 5, 16, 14), 2, 2)
        p.setBrush(p.pen().color())
        p.drawRoundedRect(QRectF(9, 9, 6, 6), 1, 1)


def icon_pixmap(kind: str, color: str, px: int = 15) -> QPixmap:
    """渲染 24 网格线性图标为 QPixmap（2 倍采样，按需显示）。"""
    size = max(8, int(px))
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QColor(color))
    pen = painter.pen()
    pen.setWidthF(1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    s = size / 24.0
    painter.scale(s, s)
    _draw_icon(painter, kind)
    painter.end()
    return pm


def make_icon(kind: str, color: str, px: int = 15) -> QIcon:
    return QIcon(icon_pixmap(kind, color, px))


def _send_button_icon(kind: str, px: int) -> QIcon:
    """发送 / 停止按钮图标：取自统一 SVG 细线图标库（ui_icons：arrow-up / stop）。

    颜色沿用按钮文字的白色（QSS 里 #AgentSend / #AgentUserEditSend 的 color），
    上箭头描边略粗（2.0）以贴近原粗体「↑」的视觉重量；QtSvg 不可用时返回空 QIcon。"""
    try:
        from ui_icons import icon_pixmap as _svg_pixmap
        pm = _svg_pixmap(kind, "#ffffff", px, stroke_w=2.0 if kind == "arrow-up" else None)
        if not pm.isNull():
            return QIcon(pm)
    except Exception:
        pass
    return QIcon()


def _apply_send_button_icon(btn: QPushButton, kind: str, px: int, fallback_text: str) -> bool:
    """给圆形发送按钮换上 SVG 图标；没有图标（QtSvg 不可用）时回退为原来的文字符号。"""
    icon = _send_button_icon(kind, px)
    if icon.isNull():
        btn.setText(fallback_text)
        return False
    btn.setText("")
    btn.setIconSize(QSize(px, px))
    btn.setIcon(icon)
    return True


class _IconButton(QPushButton):
    """方形图标按钮（28×28），随主题重绘图标；color_key 指定调色板键。"""

    def __init__(self, kind: str, tip: str = "", size: int = 28, icon_px: int = 15,
                 parent=None, color_key: str = "icon"):
        super().__init__(parent)
        self.setObjectName("AgentIconBtn")
        self._kind = kind
        self._icon_px = icon_px
        self._color_key = color_key
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tip)
        self.setIconSize(QSize(icon_px, icon_px))
        self.retheme()

    def set_kind(self, kind: str) -> None:
        self._kind = kind
        self.retheme()

    def retheme(self) -> None:
        self.setIcon(make_icon(self._kind, agent_palette()[self._color_key], self._icon_px))


class _TitleBar(QFrame):
    """可整行点击的分区标题栏：点击空白/标题/行数/箭头均触发展开收起。

    栏内的操作图标按钮自行消费鼠标事件，不会误触发折叠。
    """

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentCardHead")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _IconLabel(QLabel):
    """只放图标的标签（搜索框 / 导航项），随主题重绘；color_key 指定调色板键。"""

    def __init__(self, kind: str, px: int = 15, color_key: str = "icon"):
        super().__init__()
        self._kind = kind
        self._px = px
        self._color_key = color_key
        self.setFixedSize(px, px)
        self.setStyleSheet("background: transparent;")
        self.retheme()

    def set_kind(self, kind: str) -> None:
        self._kind = kind
        self.retheme()

    def retheme(self) -> None:
        self.setPixmap(icon_pixmap(self._kind, agent_palette()[self._color_key], self._px))


class _ScopePopRow(QFrame):
    """作用范围弹层的一行：[✓] 名称 ......... 灰色提示（对齐方案稿 .pop-item）。"""

    clicked = Signal(str)

    def __init__(self, key: str, label: str, hint: str, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentPopRow")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._key = key
        self._checked = False
        self.setFixedHeight(32)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(8)
        # ✓ 固定占 14px 宽：未勾选的行也保留这个空位，各行名称才能左对齐
        self.ck = _IconLabel("check", 13, color_key="accent_txt")
        self.ck.setFixedSize(14, 13)
        lay.addWidget(self.ck)
        self.lbl = QLabel(label)
        self.lbl.setObjectName("AgentPopRowLabel")
        lay.addWidget(self.lbl)
        lay.addStretch(1)
        self.hint = QLabel(hint)
        self.hint.setObjectName("AgentPopRowHint")
        lay.addWidget(self.hint)
        self._hover = False
        self.setChecked(False)

    def _set_hover(self, on: bool) -> None:
        if on != self._hover:
            self._hover = on
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        # 悬浮浅底自绘：样式表里的 `QFrame#AgentPopRow:hover` 在这个弹层上画不出背景
        # （用户反馈滑过没有颜色），与其它菜单项的悬浮效果保持一致。
        if not self._hover:
            return
        from PySide6.QtGui import QPainter, QPainterPath
        p = agent_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p["pop_hover"]))
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.width(), self.height()), 7, 7)
        painter.drawPath(path)
        painter.end()

    def enterEvent(self, event) -> None:
        self._set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_hover(False)
        super().leaveEvent(event)

    def setChecked(self, on: bool) -> None:
        # 不隐藏控件（隐藏会让布局收掉占位），只清空 / 恢复图标像素
        self._checked = bool(on)
        if self._checked:
            self.ck.retheme()
        else:
            self.ck.setPixmap(QPixmap())

    def retheme(self) -> None:
        if self._checked:
            self.ck.retheme()

    def mouseReleaseEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton
                and self.rect().contains(event.position().toPoint())):
            self.clicked.emit(self._key)
        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------
# 文本工具
# ---------------------------------------------------------------------------

# 围栏：3 个及以上反引号（语言标记可有可无）。开口沿用旧版的宽松规则——不要求
# 卡在行首（模型偶尔写成「代码如下：```python」），但收尾那一串必须结束当前行，
# 免得把代码里的 ``` 字符串误当收尾。
_FENCE_OPEN_RE = re.compile(r"(?m)(?<!`)(`{3,})[^\n`]*\n")
# 没有围栏、但明显是一整篇 HTML 文档（模型常直接吐 <!DOCTYPE html> … </html>）
_HTML_DOC_START_RE = re.compile(r"(?im)^[ \t]*(?:<!doctype\s+html\b|<html\b)")
_HTML_DOC_END_RE = re.compile(r"(?i)</html\s*>")

_CLOSE_CACHE: Dict[int, "re.Pattern[str]"] = {}
# 未收尾的围栏后面那一段像不像代码（用来区分「回复被截断」和「正文里提了一句 ```」）
_CODEISH_RE = re.compile(
    r"[<>{}()\[\]=;:/*#|&]|^\s{2,}"
    r"|^\s*(?:import|from|def|class|return|const|let|var|print|for|if|while)\b",
    re.M,
)


def _looks_like_code(body: str) -> bool:
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    hits = sum(1 for ln in lines if _CODEISH_RE.search(ln))
    return hits * 2 >= len(lines)


def _fence_close_re(ticks: int) -> "re.Pattern[str]":
    """收尾围栏：同长度或更长的反引号串，且后面到行尾只剩空白。"""
    pat = _CLOSE_CACHE.get(ticks)
    if pat is None:
        pat = re.compile(r"(?m)`{%d,}[ \t]*$" % ticks)
        _CLOSE_CACHE[ticks] = pat
    return pat


def _iter_fence_parts(text: str) -> List[Tuple[str, str]]:
    """按围栏把文本切成 text / code 交替片段（原始内容，未 strip）。"""
    out: List[Tuple[str, str]] = []
    pos = 0
    while True:
        m = _FENCE_OPEN_RE.search(text, pos)
        if not m:
            out.append(("text", text[pos:]))
            return out
        ticks = len(m.group(1))
        body_start = m.end()
        close = _fence_close_re(ticks).search(text, body_start)
        if close is None:
            # 流式被截断 / 模型漏写收尾：剩余内容仍是代码；但正文里顺手提了一句
            # ``` 也会落在这里，只有像代码时才切成卡，否则整段留作正文
            body = text[body_start:]
            if body.strip() and _looks_like_code(body):
                out.append(("text", text[pos:m.start()]))
                out.append(("code", body))
            else:
                out.append(("text", text[pos:]))
            return out
        out.append(("text", text[pos:m.start()]))
        out.append(("code", text[body_start:close.start()]))
        pos = close.end()


def is_html_document(code: str) -> bool:
    """代码段看起来是不是一整篇 HTML 文档（用来给卡片起名）。"""
    head = (code or "").lstrip()[:400].lower()
    return head.startswith("<!doctype html") or head.startswith("<html")


def _split_bare_html(text: str) -> List[Tuple[str, str]]:
    """把没有围栏、但明显是整篇 HTML 文档的段落切出来当代码块。"""
    parts: List[Tuple[str, str]] = []
    pos = 0
    while True:
        m = _HTML_DOC_START_RE.search(text, pos)
        if not m:
            break
        end = _HTML_DOC_END_RE.search(text, m.end())
        if not end:
            break
        block = text[m.start():end.end()]
        if "\n" not in block and len(block) < 80:
            # 正文里顺嘴提一句 <html> 不算文档
            pos = end.end()
            continue
        if text[pos:m.start()].strip():
            parts.append(("text", text[pos:m.start()].strip()))
        parts.append(("code", block.strip()))
        pos = end.end()
    if text[pos:].strip():
        parts.append(("text", text[pos:].strip()))
    return parts


def split_code_parts(text: str) -> List[Tuple[str, str]]:
    """把回复拆成 [("text", 说明), ("code", 代码), ...]（Chat 模式代码块单独成卡）。

    - 围栏接受 3 个及以上反引号，语言标记可省；
    - 围栏未收尾（截断 / 漏写）时，剩余内容整段按代码处理，不再当正文渲染成
      一屏尖括号；
    - 没有围栏的整篇 HTML 文档也会切成代码卡，见 _split_bare_html。
    """
    src = text or ""
    parts: List[Tuple[str, str]] = []
    for kind, payload in _iter_fence_parts(src):
        if kind == "code":
            if payload.strip():
                parts.append(("code", payload.rstrip("\n")))
        else:
            parts.extend(_split_bare_html(payload))
    if not parts and src.strip():
        parts.append(("text", src.strip()))
    return parts


def md_lite(text: str) -> str:
    """极简 Markdown → HTML（段落 / 列表 / 标题 / 粗体 / 行内代码），供 QLabel 富文本。"""
    p = agent_palette()
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")

    def inline(s: str) -> str:
        s = _html.escape(s)
        s = re.sub(
            r"`([^`]+)`",
            lambda m: (f'<span style="font-family:Consolas,\'Courier New\',monospace;'
                       f'color:{p["accent_txt"]}">{m.group(1)}</span>'),
            s,
        )
        s = re.sub(r"\*\*([^*\n]+)\*\*", r"<b>\1</b>", s)
        return s

    blocks: List[str] = []
    for blk in re.split(r"\n\s*\n", text):
        lines = blk.strip("\n").split("\n")
        out: List[str] = []
        for ln in lines:
            hm = re.match(r"^\s{0,3}(#{1,6})\s+(.*)$", ln)
            lm = re.match(r"^\s{0,3}([-*+]|\d+\.)\s+(.*)$", ln)
            if hm:
                out.append(
                    f'<span style="font-size:14px;font-weight:600;color:{p["txt"]}">'
                    f'{inline(hm.group(2))}</span>'
                )
            elif lm:
                mark = "• " if lm.group(1) in "-*+" else f"{lm.group(1)} "
                out.append(mark + inline(lm.group(2)))
            else:
                out.append(inline(ln))
        blocks.append("<br>".join(out))
    return "<br><br>".join(blocks)


def _code_line_height(edit: QPlainTextEdit) -> int:
    fm = edit.fontMetrics()
    return max(12, fm.lineSpacing())


def _fit_code_height(edit: QPlainTextEdit, max_h: int = 150) -> None:
    """代码框高度随行数自适应，封顶 max_h（方案稿 .sc-code max-height:150px）。"""
    lines = max(1, edit.document().lineCount())
    h = min(max_h, lines * _code_line_height(edit) + 22)
    edit.setFixedHeight(h)


def _set_placeholder_color(widget, color: str) -> None:
    pal = widget.palette()
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(color))
    widget.setPalette(pal)


class _SelectableLabel(QLabel):
    """可用鼠标划选的文本标签（回复正文 / 用户消息 / 系统提示行）。

    主窗口把 Ctrl+C 注册成了 WindowShortcut（~/.turbolabelrc 的 copy_polygon → 复制标注），
    而悬浮窗是主窗口的子控件、同属一个顶层窗口：Qt 的快捷键系统会先发 ShortcutOverride，
    QLabel 不处理它，于是快捷键先触发「复制标注」，按键事件根本到不了正文的选区，
    用户划选后按 Ctrl+C 复制不到文字。这里有选区时接管 Copy 的 ShortcutOverride
    （与 QLineEdit 的做法一致），让按键正常送达 QLabel 自带的复制；
    没有选区则放行，保持画布上 Ctrl+C 复制标注的原有行为。"""

    def event(self, ev):
        if (ev.type() == QEvent.Type.ShortcutOverride
                and ev.matches(QKeySequence.StandardKey.Copy)
                and self.hasSelectedText()):
            ev.accept()
            return True
        return super().event(ev)

    def contextMenuEvent(self, ev) -> None:
        """右键菜单：复制 / 全选。不依赖键盘焦点与快捷键系统，是 Ctrl+C 之外的保底复制入口。"""
        m = QMenu(self)
        m.setObjectName("AgentPop")
        has_sel = self.hasSelectedText()
        a_copy = m.addAction("复制")
        a_copy.setEnabled(has_sel)
        a_copy.triggered.connect(
            lambda: QApplication.clipboard().setText(self.selectedText()))
        a_all = m.addAction("全选")
        a_all.triggered.connect(lambda: self.setSelection(0, len(self.text())))
        m.exec(ev.globalPos())


# ---------------------------------------------------------------------------
# 对话消息组件
# ---------------------------------------------------------------------------

class _Row(QWidget):
    """对话区里的一行：左对齐（AI/系统）或右对齐（用户），限制内容最大宽度。"""

    def __init__(self, content: QWidget, align_right: bool = False,
                 ratio: float = 0.88, bottom: int = 16, top: int = 0):
        super().__init__()
        self.setObjectName("AgentRow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._content = content
        self._ratio = ratio
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, top, 0, bottom)
        lay.setSpacing(0)
        if align_right:
            lay.addStretch(1)
            lay.addWidget(content, 0, Qt.AlignmentFlag.AlignRight)
        else:
            lay.addWidget(content, 0, Qt.AlignmentFlag.AlignLeft)
            lay.addStretch(1)
        content.show()

    @property
    def content(self) -> QWidget:
        return self._content

    def set_content_max_width(self, avail_w: int) -> None:
        maxw = max(120, int(avail_w * self._ratio))
        fn = getattr(self._content, "set_content_max_width", None)
        if callable(fn):
            fn(maxw)
        else:
            self._content.setMaximumWidth(maxw)


class UserBubble(QFrame):
    """用户消息气泡（蓝底白字，右下角小圆角）。"""

    def __init__(self, text: str):
        super().__init__()
        self.setObjectName("AgentUserBubble")
        self._text = text
        lay = QHBoxLayout(self)
        lay.setContentsMargins(13, 8, 13, 8)
        lay.setSpacing(0)
        self.label = _SelectableLabel(text)
        self.label.setObjectName("AgentUserText")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.label)

    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        self._text = text
        self.label.setText(text)

    def set_content_max_width(self, maxw: int) -> None:
        fm = self.label.fontMetrics()
        natural = max((fm.horizontalAdvance(ln) for ln in self._text.split("\n")),
                      default=20) + 28
        w = min(maxw, natural)
        self.setFixedWidth(w)


class _UserEditKeyFilter(QObject):
    """编辑卡片快捷键：Enter 发送、Shift+Enter 换行、Esc 取消。"""

    def __init__(self, on_submit, on_cancel):
        super().__init__()
        self._on_submit = on_submit
        self._on_cancel = on_cancel

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            mods = event.modifiers()
            if key == Qt.Key.Key_Escape and not (mods & Qt.KeyboardModifier.ShiftModifier):
                self._on_cancel()
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                    mods & Qt.KeyboardModifier.ShiftModifier):
                self._on_submit()
                return True
        return super().eventFilter(obj, event)


class UserMessage(QWidget):
    """用户发送的一条消息：气泡 + 底部操作条（复制 / 编辑 / 删除）。

    操作条常显、右对齐在气泡下方（与气泡同侧）。点「编辑」进入编辑态：气泡原位换成
    一张圆角输入卡片（原文 + 右下角 ↑ 发送），卡片下方右对齐「✕ 取消」；提交 / 取消
    只发信号，由控制器决定重新发送或还原。按钮与编辑框均不发业务请求。
    """

    copy_requested = Signal()
    edit_requested = Signal()
    delete_requested = Signal()
    edit_submit_requested = Signal(str)
    edit_cancel_requested = Signal()
    edit_mention_requested = Signal(object)   # 编辑框里键入「@」：(编辑框控件)，由窗口弹标注模型候选

    def __init__(self, text: str, images: Optional[Sequence[str]] = None):
        super().__init__()
        self.setObjectName("AgentUserMsg")
        self._text = text
        self._maxw = 400
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(2)

        # ---- 展示态：气泡 + 操作条 ----
        # 本轮附带的图片：只读缩略图行（点击打开），显示在气泡上方；编辑态随气泡一起隐藏
        self.img_strip = _ThumbStrip(removable=False, align_right=True)
        self.img_strip.open_requested.connect(self._open_image)
        if images:
            self.img_strip.set_paths(images)
        self._lay.addWidget(self.img_strip)
        self.bubble = UserBubble(text)
        self.actions = QWidget()
        a_row = QHBoxLayout(self.actions)
        a_row.setContentsMargins(0, 0, 6, 0)
        a_row.setSpacing(2)
        a_row.addStretch(1)
        self.btn_copy = _IconButton("copy", "复制", size=22, icon_px=13)
        self.btn_edit = _IconButton("edit", "编辑这条提问", size=22, icon_px=13)
        self.btn_delete = _IconButton("trash", "删除这条提问及其回复", size=22, icon_px=13)
        for b in (self.btn_copy, self.btn_edit, self.btn_delete):
            a_row.addWidget(b)
        self._lay.addWidget(self.bubble)
        self._lay.addWidget(self.actions)
        self.btn_copy.clicked.connect(self.copy_requested.emit)
        self.btn_edit.clicked.connect(self.edit_requested.emit)
        self.btn_delete.clicked.connect(self.delete_requested.emit)

        # ---- 编辑态：输入卡片 + 取消 ----
        self.edit_card = QFrame()
        self.edit_card.setObjectName("AgentUserEditCard")
        c_lay = QVBoxLayout(self.edit_card)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)
        self.edit_box = AgentInputEdit()
        self.edit_box.setObjectName("AgentUserEdit")
        self.edit_box.setFixedHeight(72)
        self.edit_box.setPlaceholderText("修改后 Enter 发送，Shift+Enter 换行，Esc 取消")
        _set_placeholder_color(self.edit_box, agent_palette()["dim"])
        c_lay.addWidget(self.edit_box)
        b_row = QHBoxLayout()
        b_row.setContentsMargins(8, 0, 10, 8)
        b_row.addStretch(1)
        self.btn_edit_send = QPushButton("↑")
        # 独立 objectName：28px 的按钮若沿用 32px 按钮的 16px 圆角，半径超过边长一半，
        # QSS 会退化成方形；这里按边长一半（14px）写成真正的圆形
        self.btn_edit_send.setObjectName("AgentUserEditSend")
        self.btn_edit_send.setFixedSize(28, 28)
        self.btn_edit_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_edit_send.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_edit_send.setToolTip("发送（Enter）")
        # 发送图标：SVG 圆角上箭头（大小 / 白色沿用原「↑」文字），与主输入框发送按钮同款
        _apply_send_button_icon(self.btn_edit_send, "arrow-up", 14, "↑")
        b_row.addWidget(self.btn_edit_send)
        c_lay.addLayout(b_row)
        self.edit_cancel = QPushButton("✕ 取消")
        self.edit_cancel.setObjectName("AgentToggleLink")
        self.edit_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_cancel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.edit_cancel.setToolTip("放弃修改（Esc）")
        cancel_row = QHBoxLayout()
        cancel_row.setContentsMargins(0, 0, 6, 0)
        cancel_row.addStretch(1)
        cancel_row.addWidget(self.edit_cancel)
        self._lay.addWidget(self.edit_card)
        self._lay.addLayout(cancel_row)
        self.edit_card.hide()
        self.edit_cancel.hide()
        self._key_filter = _UserEditKeyFilter(self._submit_edit, self.edit_cancel_requested.emit)
        self.edit_box.installEventFilter(self._key_filter)
        self.edit_box.mention_requested.connect(
            lambda: self.edit_mention_requested.emit(self.edit_box))
        self.btn_edit_send.clicked.connect(self._submit_edit)
        self.edit_cancel.clicked.connect(self.edit_cancel_requested.emit)

    # ---- 编辑态 ----
    @property
    def editing(self) -> bool:
        return self.edit_card.isVisible()

    def start_editing(self) -> None:
        """进入编辑态：气泡 / 操作条隐藏，原位显示输入卡片（不预选文本，光标置于末尾，
        避免一次误按键就覆盖掉整条原文）。

        原文里的「@[显示名]」若对应用户当时 @ 指定的模型（_user_model），还原为同款 chip。"""
        self.edit_box.set_text_with_mentions(self._text, getattr(self, "_user_model", None))
        self.bubble.hide()
        self.img_strip.hide()
        self.actions.hide()
        self.edit_card.show()
        self.edit_cancel.show()
        self._apply_width()
        cur = self.edit_box.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        self.edit_box.setTextCursor(cur)
        self.edit_box.setFocus()

    def stop_editing(self) -> None:
        """退出编辑态（取消或已提交），恢复气泡与操作条。"""
        self.edit_box.clear()
        self.edit_card.hide()
        self.edit_cancel.hide()
        self.bubble.show()
        self.img_strip.setVisible(bool(self.img_strip.paths()))
        self.actions.show()
        self._apply_width()

    def _submit_edit(self) -> None:
        text = self.edit_box.text_with_mentions().strip()   # chip 以 @[显示名] 提交
        self.edit_submit_requested.emit(text)

    def edit_model(self) -> Optional[Tuple[str, str]]:
        """编辑框里当前 @ 指定的标注模型 (id, 显示名)；没有 chip 则为 None。"""
        return self.edit_box.selected_model()

    # ---- 文本 / 宽度 ----
    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        self._text = text
        self.bubble.set_text(text)
        self._apply_width()

    def set_content_max_width(self, maxw: int) -> None:
        self._maxw = maxw
        self._apply_width()

    def _apply_width(self) -> None:
        if self.editing:
            self.setFixedWidth(self._maxw)
        else:
            self.bubble.set_content_max_width(self._maxw)
            w = self.bubble.width()
            if self.img_strip.isVisibleTo(self) and self.img_strip.paths():
                w = max(w, min(self._maxw, self.img_strip.sizeHint().width()))
            self.setFixedWidth(w)

    @staticmethod
    def _open_image(path: str) -> None:
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def retheme(self) -> None:
        for b in (self.btn_copy, self.btn_edit, self.btn_delete):
            b.retheme()
        _set_placeholder_color(self.edit_box, agent_palette()["dim"])


class _StateIcon(QWidget):
    """结果卡头部的实心状态圆点：ok=绿✓ / warn=橙! / error=红× / 其余=蓝…。

    用 paintEvent 现取配色，主题切换时 update() 即重绘，无需重建 pixmap。
    """

    def __init__(self, px: int = 16, parent=None):
        super().__init__(parent)
        self._px = px
        self._state = ""
        self.setFixedSize(px, px)

    def set_state(self, state: str) -> None:
        self._state = state or ""
        self.update()

    def retheme(self) -> None:
        self.update()

    def paintEvent(self, _event) -> None:
        p = agent_palette()
        fill = {"ok": p["ok"], "warn": p["warn"], "error": p["err"]}.get(
            self._state, p["accent"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        d = self._px
        painter.drawEllipse(QRectF(0, 0, d, d))
        pen = painter.pen()
        pen.setColor(QColor(p["card"]))
        pen.setWidthF(max(1.6, d * 0.14))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        s = d / 24.0
        painter.scale(s, s)
        path = QPainterPath()
        if self._state == "ok":
            path.moveTo(7, 12.5); path.lineTo(10.5, 16); path.lineTo(17, 8.5)
            painter.drawPath(path)
        elif self._state == "warn":
            painter.drawLine(QPointF(12, 7.5), QPointF(12, 13.5))
            painter.setBrush(QColor(p["card"]))
            painter.drawEllipse(QPointF(12, 16.6), 1.1, 1.1)
        elif self._state == "error":
            path.moveTo(8.5, 8.5); path.lineTo(15.5, 15.5)
            path.moveTo(15.5, 8.5); path.lineTo(8.5, 15.5)
            painter.drawPath(path)
        else:
            painter.setBrush(QColor(p["card"]))
            for x in (8, 12, 16):
                painter.drawEllipse(QPointF(x, 12), 1.2, 1.2)
        painter.end()


class _PythonHighlighter(QSyntaxHighlighter):
    """轻量 Python 语法高亮（关键字 / 类型 / 字符串 / 数字 / 注释 / 函数名）。"""

    _KW = (
        "False None True and as assert async await break class continue def del "
        "elif else except finally for from global if import in is lambda nonlocal "
        "not or pass raise return try while with yield"
    ).split()
    _TYPE = (
        "int float str bool list dict tuple set bytes object type super Exception "
        "ValueError TypeError KeyError RuntimeError self cls"
    ).split()

    def __init__(self, document):
        super().__init__(document)
        self._rules: List[Tuple[object, QTextCharFormat]] = []
        self.retheme()

    def _fmt(self, color: str, bold: bool = False, italic: bool = False) -> QTextCharFormat:
        f = QTextCharFormat()
        f.setForeground(QColor(color))
        if bold:
            f.setFontWeight(QFont.Weight.DemiBold)
        if italic:
            f.setFontItalic(True)
        return f

    def retheme(self) -> None:
        p = agent_palette()
        rules: List[Tuple[object, QTextCharFormat]] = []
        kw = self._fmt(p["syn_kw"], bold=True)
        for w in self._KW:
            rules.append((re.compile(rf"\b{w}\b"), kw))
        ty = self._fmt(p["syn_type"])
        for w in self._TYPE:
            rules.append((re.compile(rf"\b{w}\b"), ty))
        rules.append((re.compile(r"\b[A-Za-z_]\w*(?=\s*\()"), self._fmt(p["syn_func"])))
        rules.append((re.compile(r"\b\d+(?:\.\d+)?\b"), self._fmt(p["syn_num"])))
        rules.append((re.compile(r"[fFrRbBuU]?\"(?:\\.|[^\"\\])*\""), self._fmt(p["syn_str"])))
        rules.append((re.compile(r"[fFrRbBuU]?'(?:\\.|[^'\\])*'"), self._fmt(p["syn_str"])))
        self._com_fmt = self._fmt(p["syn_com"], italic=True)
        self._com_re = re.compile(r"#[^\n]*")
        self._rules = rules
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        for rx, fmt in self._rules:
            for m in rx.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)
        for m in self._com_re.finditer(text):
            self.setFormat(m.start(), m.end() - m.start(), self._com_fmt)


class _LineNumberArea(QWidget):
    """代码框左侧行号槽，随滚动/块数重绘。"""

    def __init__(self, editor: "_CodeEdit"):
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self):
        return QSize(self._editor.gutter_width(), 0)

    def paintEvent(self, event) -> None:
        self._editor.paint_gutter(event)


class _CodeEdit(QPlainTextEdit):
    """带行号 + Python 高亮的只读代码框（opencode 风格）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._gutter = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_gutter_width)
        self.updateRequest.connect(self._scroll_gutter)
        self._update_gutter_width()
        self._highlighter = _PythonHighlighter(self.document())

    def gutter_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_gutter_width(self) -> None:
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def _scroll_gutter(self, rect: QRect, dy: int) -> None:
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_gutter_width()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._gutter.setGeometry(QRect(cr.left(), cr.top(), self.gutter_width(), cr.height()))

    def paint_gutter(self, event) -> None:
        p = agent_palette()
        painter = QPainter(self._gutter)
        painter.fillRect(event.rect(), QColor(p["code_bg"]))
        painter.setPen(QColor(p["dim"]))
        font = self.font()
        painter.setFont(font)
        block = self.firstVisibleBlock()
        num = block.blockNumber()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        bottom = top + self.blockBoundingRect(block).height()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.drawText(0, int(top), self._gutter.width() - 8,
                                 self.fontMetrics().height(),
                                 Qt.AlignmentFlag.AlignRight, str(num + 1))
            block = block.next()
            top = bottom
            bottom = top + self.blockBoundingRect(block).height()
            num += 1
        painter.end()

    def retheme(self) -> None:
        self._highlighter.retheme()
        self._gutter.update()


class ScriptCard(QFrame):
    """脚本 / 代码 / 输出卡片。

    mode="script"：Python 脚本卡（默认折叠代码；▶ 执行 / 保存脚本 / 复制）
    mode="code"  ：Chat 模式回复中的代码块（默认展开；复制）
    mode="output"：脚本输出（始终展开；无操作）
    """

    execute_requested = Signal(str)
    save_requested = Signal(str)
    copy_clicked = Signal()

    def __init__(self, code: str, mode: str = "script", title: Optional[str] = None,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("AgentScriptCard")
        self._code = code or ""
        self._mode = mode
        self._expanded = mode != "script"
        if title is None:
            title = {"script": "Python 脚本", "code": "代码", "output": "脚本输出"}[mode]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # ---- 分区标题栏：整行可点展开/收起；右侧 操作图标(执行/保存/复制) + 行数 + 箭头 ----
        head = _TitleBar()
        h_lay = QHBoxLayout(head)
        h_lay.setContentsMargins(6, 4, 6, 4)
        h_lay.setSpacing(6)
        self.sec_icon = _IconLabel("doc" if mode == "output" else "code", 14, color_key="sub")
        h_lay.addWidget(self.sec_icon)
        self.tag = QLabel(title)
        self.tag.setObjectName("AgentCardTag")
        h_lay.addWidget(self.tag)
        h_lay.addStretch(1)
        self._action_btns: List[_IconButton] = []
        if mode == "script":
            b_exec = _IconButton("play", "执行该脚本（沿用现有执行 / 自动备份逻辑）",
                                 size=24, icon_px=14, color_key="accent_txt")
            b_exec.clicked.connect(lambda: self.execute_requested.emit(self._code))
            h_lay.addWidget(b_exec)
            self._action_btns.append(b_exec)
            b_save = _IconButton("skill", "保存脚本", size=24, icon_px=14)
            b_save.clicked.connect(lambda: self.save_requested.emit(self._code))
            h_lay.addWidget(b_save)
            self._action_btns.append(b_save)
        # 复制：脚本 / 代码 / 输出 三种分区都提供（输出复制的是输出文本）
        b_copy = _IconButton("copy", "复制输出" if mode == "output" else "复制",
                             size=24, icon_px=14)
        b_copy.clicked.connect(self._on_copy)
        h_lay.addWidget(b_copy)
        self._action_btns.append(b_copy)
        n_lines = len([ln for ln in self._code.splitlines() if ln.strip()])
        self.meta = QLabel(f"{n_lines} 行")
        self.meta.setObjectName("AgentCardMeta")
        h_lay.addWidget(self.meta)
        self.toggle_icon = _IconLabel("chevron", 12, color_key="dim")
        h_lay.addWidget(self.toggle_icon)
        head.clicked.connect(self._on_toggle)
        self._head_bar = head
        lay.addWidget(head)

        # ---- 内容：output 为纯文本；script/code 为带行号+高亮的代码框 ----
        if mode == "output":
            self.code = QPlainTextEdit()
            self.code.setObjectName("AgentOutput")
            self.code.setReadOnly(True)
            self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
            self.code.setTabChangesFocus(True)
            self.code.setPlainText(self._code)
            self._content = self.code
            lay.addWidget(self.code)
        else:
            self.box = QFrame()
            self.box.setObjectName("AgentCodeBox")
            b_lay = QVBoxLayout(self.box)
            b_lay.setContentsMargins(0, 0, 0, 0)
            b_lay.setSpacing(0)
            self.code = _CodeEdit()
            self.code.setObjectName("AgentCode")
            self.code.setReadOnly(True)
            self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.code.setTabChangesFocus(True)
            self.code.setPlainText(self._code)
            b_lay.addWidget(self.code)
            self._content = self.box
            lay.addWidget(self.box)
        # 必须先进布局再显示：无父的 QPlainTextEdit 在 setVisible(True) 时会先以
        # 独立顶层窗口（带标题栏）闪现一下，再被 addWidget 收编时隐藏
        self._content.setVisible(self._expanded)
        _fit_code_height(self.code, 260)
        self._update_toggle_icon()

    def code_text(self) -> str:
        return self._code

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # QSS 的等宽字体在 polish 后才生效，构造时按默认字体算的高度会留空白尾，
        # 首次显示时按真实字体重算一次
        _fit_code_height(self.code, 260)

    def _update_toggle_icon(self) -> None:
        self.toggle_icon._kind = "chevron" if self._expanded else "chevron_right"
        self.toggle_icon.retheme()
        self._head_bar.setToolTip("收起" if self._expanded else "展开")

    def _on_toggle(self) -> None:
        self._expanded = not self._expanded
        self._content.setVisible(self._expanded)
        self._update_toggle_icon()

    def _on_copy(self) -> None:
        QApplication.clipboard().setText(self._code)
        self.copy_clicked.emit()

    def retheme(self) -> None:
        self.sec_icon.retheme()
        self.toggle_icon.retheme()
        for b in self._action_btns:
            b.retheme()
        fn = getattr(self.code, "retheme", None)
        if callable(fn):
            fn()


class AiMessage(QWidget):
    """Agent 消息：状态行 + 说明段落 + 脚本/代码卡片。

    重新生成 / 删除不在这里：它们是整轮（回复 + 执行结果 + 脚本输出）的页脚，
    见 AiActions；由控制器在该轮收尾时追加到最后一条记录之后。
    """

    def __init__(self, status: str = "", state: str = ""):
        super().__init__()
        self.setObjectName("AgentAiMsg")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._parts: List[QWidget] = []
        self._steps: List[QWidget] = []
        self._info: Optional[QWidget] = None
        self._collapsed = False

        # ---- 统一结果卡 ----
        self.card = QFrame()
        self.card.setObjectName("AgentTurnCard")
        c_lay = QVBoxLayout(self.card)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)
        outer.addWidget(self.card)

        head = QWidget()
        head.setObjectName("AgentTurnHead")
        h_lay = QHBoxLayout(head)
        h_lay.setContentsMargins(12, 9, 10, 9)
        h_lay.setSpacing(7)
        self.state_icon = _StateIcon(18)
        self.state_icon.set_state(state)
        h_lay.addWidget(self.state_icon)
        # 带父创建：无父 QLabel 在 setVisible(True) 时会先以独立顶层窗口闪现
        self.status = QLabel(status, head)
        self.status.setObjectName("AgentStatus")
        self.status.setProperty("state", state)
        h_lay.addWidget(self.status)
        self.meta = QLabel("", head)
        self.meta.setObjectName("AgentTurnMeta")
        h_lay.addWidget(self.meta)
        h_lay.addStretch(1)
        self.collapse = _IconButton("chevron", "收起 / 展开结果", size=22, icon_px=13)
        self.collapse.clicked.connect(self._on_collapse)
        h_lay.addWidget(self.collapse)
        c_lay.addWidget(head)
        self._head = head
        head.setVisible(bool(status))
        self.status.setVisible(bool(status))

        self.body = QWidget()
        self.body.setObjectName("AgentTurnBody")
        self._body_lay = QVBoxLayout(self.body)
        self._body_lay.setContentsMargins(12, 4, 12, 12)
        self._body_lay.setSpacing(8)
        c_lay.addWidget(self.body)

    # ---- 状态 ----
    def set_status(self, text: str, state: str = "") -> None:
        self.status.setText(text)
        self.status.setProperty("state", state)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.state_icon.set_state(state)
        self.status.setVisible(bool(text))
        self._head.setVisible(bool(text))

    def _on_collapse(self) -> None:
        self._collapsed = not self._collapsed
        self.body.setVisible(not self._collapsed)
        self.collapse.set_kind("chevron_right" if self._collapsed else "chevron")
        self.collapse.setToolTip("展开结果" if self._collapsed else "收起结果")

    def _refresh_meta(self) -> None:
        n = sum(1 for w in self._parts if isinstance(w, ScriptCard))
        self.meta.setText(f"· {n} 个步骤" if n else "")
        self.meta.setVisible(bool(n))

    # ---- 正文 ----
    def clear_body(self) -> None:
        for w in self._parts:
            self._body_lay.removeWidget(w)
            w.hide()
            w.deleteLater()
        self._parts = []
        self._refresh_meta()

    def _insert(self, w: QWidget) -> None:
        # 内容分区（正文 / 脚本 / 输出）始终排在步骤与信息行之前
        self._body_lay.insertWidget(len(self._parts), w)
        self._parts.append(w)
        self._refresh_meta()

    def add_text(self, text: str) -> QLabel:
        lbl = _SelectableLabel()
        lbl.setObjectName("AgentBody")
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setText(md_lite(text))
        self._insert(lbl)
        return lbl

    def add_code_block(self, code: str, mode: str = "script",
                       title: Optional[str] = None) -> ScriptCard:
        card = ScriptCard(code, mode=mode, title=title)
        self._insert(card)
        return card

    def add_step(self, text: str, kind: str = "info") -> QWidget:
        """轮内执行记录（执行成功 / 提示等）：弱化的图标+文字行，排在内容分区之后。"""
        note = SystemNote(text, kind)
        if self._info is not None:
            self._body_lay.insertWidget(self._body_lay.indexOf(self._info), note)
        else:
            self._body_lay.addWidget(note)
        self._steps.append(note)
        return note

    def add_info(self, text: str) -> QWidget:
        """卡片底部的灰色备份 / 回退信息行（始终最后）。"""
        if self._info is not None:
            lbl = self._info.findChild(QLabel, "AgentNote")
            if lbl is not None:
                lbl.setText(text)
            return self._info
        note = SystemNote(text, "info")
        self._body_lay.addWidget(note)
        self._info = note
        return note

    def set_body(self, text: str) -> None:
        """纯说明正文（Work 模式 / 流式阶段）。

        流式阶段会以更高频率重复调用：已有单个正文标签时原地 setText，
        不销毁重建（重建会让高度瞬间塌缩再撑开，滚动区跟着跳动、看起来一闪一闪）。"""
        if not text or not text.strip():
            self.clear_body()
            return
        lbl = None
        if len(self._parts) == 1 and isinstance(self._parts[0], QLabel) \
                and self._parts[0].objectName() == "AgentBody":
            lbl = self._parts[0]
        if lbl is None:
            self.clear_body()
            self.add_text(text)
        else:
            lbl.setText(md_lite(text))

    def set_content_max_width(self, maxw: int) -> None:
        # 方案稿 .msg-ai 是 max-width:88% 的块级元素：始终按 88% 宽排布
        self.setFixedWidth(maxw)

    def set_parts(self, parts: Sequence[Tuple[str, str]]) -> List[ScriptCard]:
        """按 [("text", ..), ("code", ..)] 渲染（Chat 模式收尾）。"""
        self.clear_body()
        cards: List[ScriptCard] = []
        for kind, payload in parts:
            if kind == "code":
                title = "HTML 代码" if is_html_document(payload) else None
                cards.append(self.add_code_block(payload, mode="code", title=title))
            else:
                self.add_text(payload)
        return cards

    def retheme(self) -> None:
        self.state_icon.retheme()
        self.collapse.retheme()
        for w in list(self._parts) + list(self._steps):
            fn = getattr(w, "retheme", None)
            if callable(fn):
                fn()
        if self._info is not None:
            fn = getattr(self._info, "retheme", None)
            if callable(fn):
                fn()


class AiActions(QWidget):
    """回复页脚：整轮最后面的左下角三个图标按钮（复制 / 重新生成 / 删除）。

    作用于整轮（回复 + 执行结果 + 脚本输出），所以由控制器放在该轮最后一条记录之后，
    而不是贴在回复卡片下面。`ai` 指向它当前服务的那条 AiMessage（自动修复链上是最后一条）；
    按钮只发信号，业务在 LabelAgentPanel 处理。左对齐与卡片左沿对齐。
    """

    copy_requested = Signal()
    regenerate_requested = Signal()
    delete_requested = Signal()

    def __init__(self, ai: Optional["AiMessage"] = None):
        super().__init__()
        self.setObjectName("AgentAiActions")
        self.ai = ai
        a_lay = QHBoxLayout(self)
        a_lay.setContentsMargins(0, 0, 6, 0)
        a_lay.setSpacing(2)
        self.btn_copy = _IconButton("copy", "复制这条回复", size=24, icon_px=14)
        self.btn_regen = _IconButton("refresh", "重新生成", size=24, icon_px=14)
        self.btn_delete = _IconButton("trash", "删除这条回复及其执行记录", size=24, icon_px=14)
        a_lay.addWidget(self.btn_copy)
        a_lay.addWidget(self.btn_regen)
        a_lay.addWidget(self.btn_delete)
        a_lay.addStretch(1)
        self.btn_copy.clicked.connect(self.copy_requested.emit)
        self.btn_regen.clicked.connect(self.regenerate_requested.emit)
        self.btn_delete.clicked.connect(self.delete_requested.emit)

    def retheme(self) -> None:
        self.btn_copy.retheme()
        self.btn_regen.retheme()
        self.btn_delete.retheme()

    def set_content_max_width(self, maxw: int) -> None:
        # 撑满整行（与结果卡同宽），内部 stretch 才能把图标推到右下沿
        self.setFixedWidth(maxw)


class SystemNote(QWidget):
    """系统提示行（执行结果 / 失败 / 回退 / 备份信息）：小图标 + 弱化文字。

    成功不再用整行亮绿，而是绿色小✓ + 灰字；信息用灰色ⓘ；失败/警告保留红/橙但
    只在小图标与文字上体现，整体更克制、更接近 opencode 的结果卡信息行。
    """

    def __init__(self, text: str, kind: str = "info"):
        super().__init__()
        self.setObjectName("AgentNoteRow")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        icon_kind = {"success": "check", "error": "close",
                     "warn": "info_circle"}.get(kind, "info_circle")
        color_key = {"success": "ok", "error": "err", "warn": "warn"}.get(kind, "dim")
        self._icon = _IconLabel(icon_kind, 13, color_key=color_key)
        lay.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.label = _SelectableLabel(text)
        self.label.setObjectName("AgentNote")
        self.label.setProperty("type", kind)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.label, 1)

    def set_content_max_width(self, maxw: int) -> None:
        self.setFixedWidth(maxw)

    def retheme(self) -> None:
        self._icon.retheme()


class _FlowBar(QWidget):
    """「正在思考」右侧 120×4 流光条。"""

    def __init__(self, width: int = 120, height: int = 4):
        super().__init__()
        self.setFixedSize(width, height)
        self._t = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._t = 0.0
        self._timer.start()
        self.show()

    def stop(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        self._t = (self._t + 0.027) % 1.0
        self.update()

    def paintEvent(self, _event) -> None:
        p = agent_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 2, 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p["hover"]))
        painter.drawPath(clip)
        painter.save()
        painter.setClipPath(clip)
        band = w * 0.4
        x0 = -band + self._t * (w + band)
        grad = QLinearGradient(x0, 0, x0 + band, 0)
        edge = QColor(p["accent2"]); edge.setAlpha(0)
        mid = QColor(p["accent2"]); mid.setAlpha(255)
        grad.setColorAt(0.0, edge)
        grad.setColorAt(0.5, mid)
        grad.setColorAt(1.0, edge)
        painter.fillRect(QRectF(x0, 0, band, h), QBrush(grad))
        painter.restore()
        painter.end()


class ThinkingRow(QWidget):
    """等待模型回字时的「正在思考 ▬▬▬」行。"""

    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(1, 0, 0, 0)
        lay.setSpacing(8)
        lbl = QLabel("正在思考")
        lbl.setObjectName("AgentStatus")
        lay.addWidget(lbl)
        self.bar = _FlowBar()
        lay.addWidget(self.bar)
        lay.addStretch(1)

    def start(self) -> None:
        self.bar.start()

    def stop(self) -> None:
        self.bar.stop()


class EmptyState(QWidget):
    """空状态：Logo + 标题 + 说明（不再提供预置示例问题）。"""

    def __init__(self):
        super().__init__()
        self.setObjectName("AgentEmpty")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 24)
        lay.setSpacing(6)
        lay.addStretch(1)
        logo = QLabel("✦")
        logo.setObjectName("AgentEmptyLogo")
        logo.setFixedSize(56, 56)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row0 = QHBoxLayout()
        row0.addStretch(1)
        row0.addWidget(logo)
        row0.addStretch(1)
        lay.addLayout(row0)
        lay.addSpacing(6)
        self.title = QLabel("有标注问题，尽管问")
        title = self.title
        title.setObjectName("AgentEmptyTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        sub = QLabel("我可以批量修改 LabelMe JSON、调用脚本，执行前自动备份、支持一键回退。")
        self.sub = sub
        sub.setObjectName("AgentEmptySub")
        sub.setWordWrap(True)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setMaximumWidth(380)
        row1 = QHBoxLayout()
        row1.addStretch(1)
        row1.addWidget(sub)
        row1.addStretch(1)
        lay.addLayout(row1)
        lay.addStretch(1)

    def set_texts(self, title: str, sub: str) -> None:
        """按模式更换空状态文案（Work / Chat / Create）。"""
        self.title.setText(title)
        self.sub.setText(sub)


# ---------------------------------------------------------------------------
# 对话滚动区
# ---------------------------------------------------------------------------

class ChatScrollArea(QScrollArea):
    """对话区：内容变化时保持贴底；宽度变化时重新限制各行内容宽度。"""

    def __init__(self):
        super().__init__()
        self.setObjectName("AgentChat")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # 注意：不要在 body/viewport 上写无选择器的 background: transparent——
        # Qt 会把它级联到所有子孙并就近覆盖气泡/卡片背景；一律用 objectName 限定。
        self.viewport().setObjectName("AgentChatViewport")
        self.setStyleSheet(
            "QScrollArea#AgentChat { background: transparent; border: none; }\n"
            "QWidget#AgentChatViewport { background: transparent; }\n"
            "QWidget#AgentChatBody { background: transparent; }")
        self._body = QWidget()
        self._body.setObjectName("AgentChatBody")
        self._lay = QVBoxLayout(self._body)
        self._lay.setContentsMargins(22, 16, 14, 8)
        self._lay.setSpacing(0)
        self._empty: Optional[QWidget] = None
        self._messages: List[QWidget] = []
        self._lay.addStretch(1)
        self.setWidget(self._body)
        self._stick = True
        sb = self.verticalScrollBar()
        sb.valueChanged.connect(self._on_value_changed)
        sb.rangeChanged.connect(self._on_range_changed)
        self.viewport().installEventFilter(self)

    # ---- 空状态 ----
    def set_empty_widget(self, w: QWidget) -> None:
        self._empty = w
        w.hide()
        self._lay.insertWidget(0, w)

    def show_empty(self, on: bool) -> None:
        if self._empty is not None:
            self._empty.setVisible(bool(on))

    # ---- 消息 ----
    def messages(self) -> List[QWidget]:
        return list(self._messages)

    def add_message(self, w: QWidget) -> None:
        self._lay.insertWidget(self._lay.count() - 1, w)
        w.show()
        self._messages.append(w)
        self._apply_width(w)
        self._stick = True
        self.scroll_to_bottom()

    def remove_message(self, w: QWidget) -> None:
        if w in self._messages:
            self._messages.remove(w)
        self._lay.removeWidget(w)
        w.hide()

    def insert_message(self, index: int, w: QWidget) -> None:
        """插到第 index 条消息之前（越界则追加）；用于「重新生成」把新回复放回原位置。"""
        index = max(0, min(int(index), len(self._messages)))
        if index < len(self._messages):
            pos = self._lay.indexOf(self._messages[index])
        else:
            pos = self._lay.count() - 1
        self._lay.insertWidget(pos, w)
        self._messages.insert(index, w)
        w.show()
        self._apply_width(w)
        self._stick = True
        self.scroll_to_bottom()

    def set_messages(self, widgets: Sequence[QWidget]) -> None:
        for w in self._messages:
            self._lay.removeWidget(w)
            w.hide()
        self._messages = list(widgets)
        for w in self._messages:
            self._lay.insertWidget(self._lay.count() - 1, w)
            w.show()
            self._apply_width(w)
        self._stick = True
        self.scroll_to_bottom()

    def clear_all(self) -> None:
        for w in self._messages:
            self._lay.removeWidget(w)
            w.hide()
            w.deleteLater()
        self._messages = []

    def scroll_to_bottom(self) -> None:
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())
        QTimer.singleShot(0, lambda: sb.setValue(sb.maximum()))

    def ensure_widget_visible(self, w: QWidget) -> None:
        """让某条消息完整进入视口：已可见则保持当前滚动位置不动，否则做最小滚动。

            用于进入原位编辑等场景——不能像新消息那样滚到底部，用户要停留在正在编辑的
            那条消息上。滚动后 _stick 由 valueChanged 自动重算。
        """
        if w is None or w not in self._messages:
            return
        lay = self._lay
        lay.activate()
        # 行是 body 的直接子控件，mapTo 得到的就是滚动条坐标系（0 = body 顶部）
        top = max(0, w.mapTo(self._body, QPoint(0, 0)).y() - 8)
        bottom = top + w.height() + 16
        sb = self.verticalScrollBar()
        if sb.value() <= top and bottom <= sb.value() + self.viewport().height():
            return
        sb.setValue(sb.minimum() if top <= sb.minimum() else top)

    def keep_editing_in_view(self, w: QWidget) -> None:
        """布局稳定后再确保可见（编辑卡片刚显示时高度尚未最终确定）。"""
        self.ensure_widget_visible(w)
        QTimer.singleShot(0, lambda: self.ensure_widget_visible(w))

    def reapply_widths(self) -> None:
        """各行宽度比例变化后（如用户消息进入编辑态）重新限制内容宽度。"""
        for w in self._messages:
            self._apply_width(w)

    # ---- 内部 ----
    def _on_value_changed(self, v: int) -> None:
        sb = self.verticalScrollBar()
        self._stick = v >= sb.maximum() - 8

    def _on_range_changed(self, _mn: int, mx: int) -> None:
        if self._stick:
            self.verticalScrollBar().setValue(mx)

    def eventFilter(self, obj, event):
        if obj is self.viewport() and event.type() == QEvent.Type.Resize:
            for w in self._messages:
                self._apply_width(w)
        return super().eventFilter(obj, event)

    def avail_width(self) -> int:
        """body 内部可用宽度（视口宽扣除左右边距），各行按此宽度取比例。"""
        m = self._lay.contentsMargins()
        return max(120, self.viewport().width() - m.left() - m.right())

    def _apply_width(self, w: QWidget) -> None:
        fn = getattr(w, "set_content_max_width", None)
        if callable(fn):
            fn(self.avail_width())


# ---------------------------------------------------------------------------
# 可点击的导航项 / 回退按钮
# ---------------------------------------------------------------------------

class _NavButton(QFrame):
    """侧栏导航项（新建会话 / 脚本库）：整行可点，右侧可带计数。"""

    clicked = Signal()

    def __init__(self, icon: str, text: str, count: str = ""):
        super().__init__()
        self.setObjectName("AgentNav")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFixedHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.icon = _IconLabel(icon, 15)
        self.label = QLabel(text)
        self.label.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(9)
        lay.addWidget(self.icon)
        lay.addWidget(self.label)
        lay.addStretch(1)
        self.count = QLabel(count)
        self.count.setObjectName("AgentNavCount")
        self.count.setStyleSheet("background: transparent;")
        lay.addWidget(self.count)
        self._dim_effect = None

    def set_count(self, n) -> None:
        self.count.setText(str(n) if n not in (None, "") else "")

    def set_dim(self, on: bool) -> None:
        """Chat 模式下脚本库置灰（方案稿 .sb-nav.disabled opacity .38）。"""
        self.setEnabled(not on)
        if on and self._dim_effect is None:
            self._dim_effect = QGraphicsOpacityEffect(self)
            self._dim_effect.setOpacity(0.38)
            self.setGraphicsEffect(self._dim_effect)
        elif not on and self._dim_effect is not None:
            self.setGraphicsEffect(None)
            self._dim_effect = None

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _RollbackButton(QFrame):
    """「↩ 回退」+ 可回退次数徽标。"""

    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("AgentRollbackBtn")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFixedHeight(24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("回退最近一次执行（从备份栈恢复）")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 8, 0)
        lay.setSpacing(6)
        self.text_lbl = QLabel("↩ 回退")
        self.text_lbl.setObjectName("AgentRollbackText")
        self.text_lbl.setStyleSheet("background: transparent;")
        lay.addWidget(self.text_lbl)
        self.badge = QLabel("0")
        self.badge.setObjectName("AgentBadgeCount")
        self.badge.setStyleSheet("background: transparent;")
        self.badge.hide()
        lay.addWidget(self.badge)

    def set_count(self, n: int) -> None:
        self.badge.setText(str(n))
        self.badge.setVisible(n > 0)

    def setEnabled(self, on: bool) -> None:  # noqa: N802 - Qt API
        super().setEnabled(on)
        self.text_lbl.setProperty("off", "1" if not on else "")
        self.text_lbl.style().unpolish(self.text_lbl)
        self.text_lbl.style().polish(self.text_lbl)

    def mouseReleaseEvent(self, event) -> None:
        if (self.isEnabled() and event.button() == Qt.MouseButton.LeftButton
                and self.rect().contains(event.position().toPoint())):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------
# QSS
# ---------------------------------------------------------------------------

def build_surface_qss(p: dict, bg_alpha: float = 1.0) -> str:
    """悬浮窗主体 QSS。

    bg_alpha 是「背景不透明度」：只作用于浮窗底色、侧栏底色与对话卡片（气泡 /
    脚本卡片 / 代码块），卡片有 0.6 的下限保证文字可读；文字、图标、按钮、
    输入卡片、标题栏一律保持不透明，这样调低背景后仍能清楚操作。
    """
    mono = "Consolas, 'Courier New', monospace"
    bg = _with_alpha
    bg_a = max(0.0, min(1.0, float(bg_alpha)))
    card_a = 0.6 + 0.4 * bg_a
    return f"""
#AgentFloatWin {{
    background: {bg(p['win'], bg_a)}; border: 1px solid {p['line']}; border-radius: 16px;
}}
QWidget#AgentSidebarInner, QWidget#AgentMain, QWidget#AgentTitlebar, QWidget#AgentCtxRow,
QWidget#AgentChatBody, QWidget#AgentChatViewport, QWidget#AgentRow, QWidget#AgentAiMsg,
QWidget#AgentEmpty, QWidget#AgentOpacityWidget {{ background: transparent; }}
#AgentSidebar {{
    background: {bg(p['side'], bg_a)}; border-right: 1px solid {p['line_soft']};
    border-top-left-radius: 15px; border-bottom-left-radius: 15px;
}}
/* 悬浮预览：整块圆角卡片 + 四边描边（从标题栏下方弹出，不盖住「展开侧栏」按钮） */
#AgentSidebar[peek="true"] {{
    background: {bg(p['side'], bg_a)};
    border: 1px solid {p['line']}; border-radius: 14px;
}}
QLabel#AgentLogo {{
    background: qradialgradient(cx:0.32, cy:0.3, radius:1.2, fx:0.32, fy:0.3,
        stop:0 #6ea0ff, stop:1 #2f66e8);
    color: #ffffff; border-radius: 13px; font-size: 13px; font-weight: 700;
}}
QLabel#AgentName {{ color: {p['txt']}; font-size: 14px; font-weight: 600; }}
QLabel#AgentBadge {{
    color: {p['sub']}; font-size: 10px; border: 1px solid {p['line']};
    border-radius: 4px; padding: 0 5px;
}}
QPushButton#AgentIconBtn {{ background: transparent; border: none; border-radius: 7px; padding: 0; margin: 0; }}
QPushButton#AgentIconBtn:hover {{ background: {p['hover']}; }}
QFrame#AgentSearch {{ background: {p['input_bg']}; border: none; border-radius: 8px; }}
QLineEdit#AgentSearchEdit {{ background: transparent; border: none; color: {p['txt']}; font-size: 12.5px; padding: 0; }}
QFrame#AgentNav {{ background: transparent; border: none; border-radius: 8px; }}
QFrame#AgentNav:hover {{ background: {p['hover']}; }}
QFrame#AgentNav QLabel {{ color: {p['nav']}; font-size: 13px; }}
QFrame#AgentNav QLabel#AgentNavCount {{ color: {p['dim']}; font-size: 11px; }}
QLabel#AgentSec {{ color: {p['dim']}; font-size: 11px; }}
QListWidget#AgentRecent {{
    background: transparent; border: none; outline: none; color: {p['item']}; font-size: 12.5px;
}}
QListWidget#AgentRecent::item {{ min-height: 32px; padding: 0 10px; border-radius: 8px; }}
QListWidget#AgentRecent::item:hover {{ background: {p['hover']}; }}
QListWidget#AgentRecent::item:selected {{ background: {p['nav_active']}; color: {p['nav_active_txt']}; }}
QPushButton#AgentModelBtn {{ background: transparent; border: none; border-radius: 8px; padding: 0 9px; text-align: left; }}
QPushButton#AgentModelBtn:hover {{ background: {p['hover']}; }}
QPushButton#AgentModelBtn QLabel {{ color: {p['item']}; font-size: 12px; }}
QFrame#AgentSeg {{ background: {p['seg_bg']}; border: 1px solid {p['seg_border']}; border-radius: 9px; }}
QPushButton#AgentSegBtn {{ background: transparent; border: none; border-radius: 7px; padding: 3px 16px; font-size: 12.5px; color: {p['sub']}; }}
QPushButton#AgentSegBtn:checked {{ background: {p['seg_on']}; border: none; color: {p['txt']}; }}
QFrame#AgentUserBubble {{ background: {bg(p['accent'], card_a)}; border: none; border-radius: 12px; border-bottom-right-radius: 3px; }}
QFrame#AgentAttachThumb {{ background: {p['line']}; border: 1px solid {p['line']}; border-radius: 8px; }}
QFrame#AgentAttachFile {{ background: {p['card']}; border: 1px solid {p['line']}; border-radius: 10px; }}
QFrame#AgentAttachFile QLabel#AgentAttachFileName {{ color: {p['txt']}; font-size: 12px; font-weight: 600; background: transparent; }}
QFrame#AgentAttachFile QLabel#AgentAttachFileType {{ color: {p['dim']}; font-size: 11px; background: transparent; }}
QPushButton#AgentAttachRemove {{ background: rgba(20, 22, 26, 0.82); color: #ffffff; border: 1px solid rgba(255, 255, 255, 0.35); border-radius: 8px; font-size: 11px; padding: 0; }}
QPushButton#AgentAttachRemove:hover {{ background: rgba(220, 60, 60, 0.95); }}
QLabel#AgentUserText {{ color: #ffffff; font-size: 13px; background: transparent; }}
QLabel#AgentStatus {{ color: {p['txt']}; font-size: 13px; font-weight: 600; }}
QLabel#AgentStatus[state="error"] {{ color: {p['err']}; }}
QLabel#AgentStatus[state="warn"] {{ color: {p['warn']}; }}
QLabel#AgentStatus[state="ok"] {{ color: {p['txt']}; }}
QLabel#AgentBody {{ color: {p['body']}; font-size: 13px; background: transparent; }}
QFrame#AgentTurnCard {{ background: {bg(p['card'], card_a)}; border: 1px solid {p['line']}; border-radius: 10px; }}
QWidget#AgentTurnHead, QWidget#AgentTurnBody, QWidget#AgentNoteRow {{ background: transparent; }}
QLabel#AgentTurnMeta {{ color: {p['dim']}; font-size: 12px; background: transparent; }}
QFrame#AgentScriptCard {{ background: transparent; border: none; }}
QFrame#AgentCardHead {{ background: {p['bar_bg']}; border: none; border-radius: 6px; }}
QFrame#AgentCardHead:hover {{ background: {p['bar_hover']}; }}
QLabel#AgentCardTag {{ color: {p['txt']}; font-size: 13px; font-weight: 600; background: transparent; }}
QLabel#AgentCardMeta {{ color: {p['dim']}; font-size: 12px; background: transparent; }}
QPushButton#AgentToggleLink {{ background: transparent; border: none; color: {p['accent_txt']}; font-size: 12px; padding: 2px 4px; }}
QPushButton#AgentToggleLink:hover {{ color: {p['accent2']}; }}
QFrame#AgentCodeBox {{ background: {bg(p['code_bg'], card_a)}; border: 1px solid {p['line']}; border-radius: 8px; }}
QPlainTextEdit#AgentCode {{
    background: transparent; color: {p['code_txt']}; border: none; border-radius: 0;
    font-family: {mono}; font-size: 12px; padding: 8px 12px 8px 6px; selection-background-color: {p['accent']};
}}
QPlainTextEdit#AgentOutput {{
    background: transparent; color: {p['body']}; border: none; border-radius: 0;
    font-family: {mono}; font-size: 12px; padding: 0; selection-background-color: {p['accent']};
}}
QPushButton#AgentMini {{ background: {p['mini']}; color: {p['nav']}; border: 1px solid {p['mini_border']}; border-radius: 6px; padding: 2px 10px; font-size: 12px; }}
QPushButton#AgentMini:hover {{ background: {p['mini_hover']}; }}
QPushButton#AgentMini[primary="true"] {{ background: {p['accent_soft']}; color: {p['accent_txt']}; border: 1px solid {p['mini_primary_border']}; }}
QPushButton#AgentMini[primary="true"]:hover {{ background: {p['accent_soft2']}; }}
QLabel#AgentNote {{ color: {p['dim']}; font-size: 12px; background: transparent; }}
QLabel#AgentNote[type="error"] {{ color: {p['err']}; }}
QLabel#AgentNote[type="success"] {{ color: {p['sub']}; }}
QLabel#AgentNote[type="warn"] {{ color: {p['warn']}; }}
QLabel#AgentEmptyTitle {{ color: {p['txt']}; font-size: 17px; font-weight: 600; }}
QLabel#AgentEmptySub {{ color: {p['sub']}; font-size: 12.5px; }}
QLabel#AgentEmptyLogo {{
    background: qradialgradient(cx:0.32, cy:0.3, radius:1.2, fx:0.32, fy:0.3,
        stop:0 #6ea0ff, stop:1 #2f66e8);
    color: #ffffff; border-radius: 16px; font-size: 26px;
}}
QFrame#AgentInputCard {{ background: {p['card']}; border: 1px solid {p['line']}; border-radius: 12px; }}
QFrame#AgentUserEditCard {{ background: {p['card']}; border: 1px solid {p['accent_border']}; border-radius: 12px; }}
QTextEdit#AgentUserEdit {{ background: transparent; border: none; color: {p['txt']}; font-size: 13px; padding: 9px 12px; }}
QLabel#AgentCtxLabel {{ color: {p['dim']}; font-size: 12px; }}
QPushButton#AgentScopeChip {{ background: transparent; border: none; border-radius: 6px; padding: 2px 6px; font-size: 12.5px; color: {p['accent_txt']}; }}
QPushButton#AgentScopeChip:hover {{ background: {p['accent_soft']}; }}
QLabel#AgentScopeText {{ color: {p['accent_txt']}; font-size: 12.5px; background: transparent; }}
QTextEdit#AgentInput {{ background: transparent; border: none; color: {p['txt']}; font-size: 13px; padding: 9px 13px; }}
QFrame#AgentRollbackBtn {{ background: {p['mini']}; border: 1px solid {p['mini_border']}; border-radius: 8px; }}
QFrame#AgentRollbackBtn:hover {{ background: {p['mini_hover']}; }}
QLabel#AgentRollbackText {{ color: {p['nav']}; font-size: 12px; }}
QLabel#AgentRollbackText[off="1"] {{ color: {p['dim']}; }}
QLabel#AgentBadgeCount {{ background: {p['accent_soft2']}; color: {p['accent_txt']}; font-size: 10.5px; border-radius: 8px; padding: 0 4px; min-width: 16px; max-height: 16px; }}
QPushButton#AgentSend {{ background: {p['accent']}; color: #ffffff; border: none; border-radius: 16px; font-size: 14px; font-weight: 700; padding: 0; }}
QPushButton#AgentSend:hover {{ background: {p['accent2']}; }}
QPushButton#AgentUserEditSend {{ background: {p['accent']}; color: #ffffff; border: none; border-radius: 14px; font-size: 14px; font-weight: 700; padding: 0; }}
QPushButton#AgentUserEditSend:hover {{ background: {p['accent2']}; }}
#AgentFloatWin QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
#AgentFloatWin QScrollBar::handle:vertical {{ background: {p['scroll']}; border-radius: 4px; min-height: 20px; }}
#AgentFloatWin QScrollBar::add-line, #AgentFloatWin QScrollBar::sub-line {{ height: 0; width: 0; }}
#AgentFloatWin QScrollBar::add-page, #AgentFloatWin QScrollBar::sub-page {{ background: none; }}
#AgentFloatWin QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
#AgentFloatWin QScrollBar::handle:horizontal {{ background: {p['scroll']}; border-radius: 4px; min-width: 20px; }}
#AgentFloatWin QToolTip {{ background: {p['pop']}; color: {p['txt']}; border: 1px solid {p['line']}; padding: 4px 8px; }}
"""


def build_popup_qss(p: dict) -> str:
    return f"""
QMenu {{
    background: {p['pop']}; border: 1px solid {p['line']}; border-radius: 10px; padding: 6px;
}}
QMenu::item {{ padding: 7px 10px; border-radius: 7px; color: {p['nav']}; font-size: 12.5px; }}
QMenu::item:selected {{ background: {p['pop_hover']}; color: {p['txt']}; }}
QMenu::item:disabled {{ color: {p['dim']}; }}
QMenu::separator {{ height: 1px; background: {p['line']}; margin: 5px 6px; }}
QMenu::indicator {{ width: 0; }}
QLabel#ModelGroupHead {{ color: {p['txt']}; font-size: 13.5px; font-weight: 600; background: transparent; }}
QWidget#ModelGroupHeadWrap {{ background: transparent; }}
QWidget#ModelSearchWrap {{ background: transparent; }}
QLineEdit#ModelSearchEdit {{
    background: transparent; color: {p['txt']}; border: none; padding: 8px 10px;
    font-size: 12.5px; selection-background-color: {p['accent']};
}}
QLineEdit#ModelSearchEdit:focus {{ border: none; }}
QLineEdit#ModelSearchEdit QToolButton {{ background: transparent; border: none; }}
"""


def build_scope_pop_qss(p: dict) -> str:
    """作用范围弹层：复用弹层外观，内容由自绘行（_ScopePopRow）组成，item 不加内边距。"""
    return build_popup_qss(p) + f"""
QMenu::item {{ padding: 0; }}
QFrame#AgentPopRow {{ background: transparent; border: none; border-radius: 7px; }}
# 悬浮浅底由 _ScopePopRow.paintEvent 自绘（样式表的 :hover 在该弹层上不生效）
QLabel#AgentPopRowLabel {{ color: {p['nav']}; font-size: 12.5px; background: transparent; }}
QLabel#AgentPopRowHint {{ color: {p['dim']}; font-size: 11px; background: transparent; }}
"""


def build_pill_qss(p: dict) -> str:
    return f"""
QPushButton#AgentPill {{
    background: {p['pill_bg']}; border: 1px solid {p['pill_border']}; border-radius: 16px;
    color: {p['pill_txt']}; font-size: 13px; padding: 0;
}}
QPushButton#AgentPill:hover {{ background: {p['pill_hover']}; }}
QPushButton#AgentPill[open="true"] {{ border-color: {p['pill_active_border']}; }}
QPushButton#AgentPill[running="true"], QPushButton#AgentPill[running="true"]:hover {{
    background: {p['pill_sky2']}; border-color: transparent;
}}
QLabel#AgentPillSpark {{ color: {p['accent_txt']}; font-size: 14px; background: transparent; }}
QLabel#AgentPillText {{ color: {p['pill_txt']}; font-size: 13px; background: transparent; }}
"""


# ---------------------------------------------------------------------------
# 画布底部胶囊按钮
# ---------------------------------------------------------------------------

class AgentPillButton(QPushButton):
    """macOS 扁平胶囊：✦ AI 助理；展开态描边高亮。

    运行态（模型回复中）不再显示绿色指示灯，改为：
    - 胶囊内部变成缓慢游动 + 闪烁的星空（深空渐变底 + 两团漂移星云 + 星点）；
    - 一道蓝光彗尾沿胶囊外轮廓匀速循环扫过（恒定暗蓝底环 + 亮头拖尾）。
    动画按 time.monotonic() 取时，30fps 定时器只负责触发重绘；星点在 set_running
    时随机生成，位置/闪烁全部由时间推导，无累积误差。深/浅主题内部都用暗色星空
    （配色见 _DARK/_LIGHT 的 pill_sky*/pill_star/pill_sweep* 键），文字切浅色。"""

    _ANIM_MS = 33          # ~30fps
    _SWEEP_PERIOD = 2.6    # 蓝光绕外轮廓一圈的秒数
    _SWEEP_TRAIL = 0.30    # 彗尾占周长的比例
    _SWEEP_SEGS = 40       # 彗尾分段数（越多越平滑）
    _STAR_COUNT = 34

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentPill")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(32)
        self.setToolTip("展开 / 收起 AI 助理悬浮窗")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(7)
        self._spark = QLabel("✦")
        self._spark.setObjectName("AgentPillSpark")
        self._text = QLabel("AI 助理")
        self._text.setObjectName("AgentPillText")
        for w in (self._spark, self._text):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            lay.addWidget(w)
        self._running = False
        self._stars: List[dict] = []
        self._anim_t0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(self._ANIM_MS)
        self._timer.timeout.connect(self.update)
        self.retheme()

    def set_running(self, on: bool) -> None:
        on = bool(on)
        if on == self._running:
            return
        self._running = on
        self.setProperty("running", "true" if on else "")
        self._apply_run_text_style()
        self.style().unpolish(self)
        self.style().polish(self)
        if on:
            self._stars = self._make_stars()
            self._anim_t0 = time.monotonic()
            self._timer.start()
        else:
            self._timer.stop()
            self._stars = []
        self.update()

    def set_open(self, on: bool) -> None:
        self.setProperty("open", "1" if on else "")
        self.style().unpolish(self)
        self.style().polish(self)

    # ---- 运行态文字配色（QLabel 不支持按父控件属性选择，直接写内联样式）----
    def _apply_run_text_style(self) -> None:
        p = agent_palette()
        if self._running:
            self._spark.setStyleSheet(f"color: {p['pill_run_spark']};")
            self._text.setStyleSheet(f"color: {p['pill_run_txt']};")
        else:
            self._spark.setStyleSheet("")
            self._text.setStyleSheet("")

    def _make_stars(self) -> List[dict]:
        rng = random.Random()
        stars = []
        for i in range(self._STAR_COUNT):
            big = i < 3  # 前 3 颗为带光晕的亮星
            stars.append(dict(
                x=rng.random(), y=rng.random(),
                r=rng.uniform(1.3, 1.8) if big else rng.uniform(0.4, 1.2),
                a=rng.uniform(0.55, 0.95) if big else rng.uniform(0.30, 0.85),
                tw=rng.uniform(0.6, 2.2), ph=rng.uniform(0.0, 2.0 * math.pi),
                vx=rng.uniform(-7.0, 7.0), vy=rng.uniform(-2.5, 2.5),
                big=big,
            ))
        return stars

    # ---- 胶囊外轮廓周长参数化（解析式，保证扫光匀速；f∈[0,1) 顺时针）----
    @staticmethod
    def _capsule_point(f: float, w: float, h: float) -> QPointF:
        inset = 0.7
        x0, y0 = inset, inset
        ww, hh = w - 2.0 * inset, h - 2.0 * inset
        r = hh / 2.0
        straight = max(0.0, ww - 2.0 * r)
        arc = math.pi * r
        s = (f % 1.0) * (2.0 * straight + 2.0 * arc)
        cy = y0 + r
        if s < straight:                      # 顶边：左 → 右
            return QPointF(x0 + r + s, y0)
        s -= straight
        if s < arc:                           # 右半圆：-90° → 90°
            a = -math.pi / 2.0 + s / r
            return QPointF(x0 + ww - r + r * math.cos(a), cy + r * math.sin(a))
        s -= arc
        if s < straight:                      # 底边：右 → 左
            return QPointF(x0 + ww - r - s, y0 + hh)
        s -= straight
        a = math.pi / 2.0 + s / r             # 左半圆：90° → 270°
        return QPointF(x0 + r + r * math.cos(a), cy + r * math.sin(a))

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)  # QSS 底色 / 边框（运行态边框透明，由自绘底环替代）
        if not self._running:
            return
        p = agent_palette()
        t = time.monotonic() - self._anim_t0
        w, h = float(self.width()), float(self.height())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = h / 2.0 - 1.0
        inner = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        path = QPainterPath()
        path.addRoundedRect(inner, r, r)
        # -- 星空内部（裁剪到胶囊内，子控件文字随后由 Qt 画在上层）--
        painter.save()
        painter.setClipPath(path)
        g = QLinearGradient(0.0, 0.0, w, h)
        g.setColorAt(0.0, QColor(p["pill_sky1"]))
        g.setColorAt(1.0, QColor(p["pill_sky2"]))
        painter.fillPath(path, QBrush(g))
        painter.setPen(Qt.PenStyle.NoPen)
        # 两团缓慢漂移的星云
        for key, alpha, cx, cy, rad, spd, ph in (
            ("pill_nebula", 0.20, 0.30, 0.60, 0.55, 0.35, 0.0),
            ("pill_nebula2", 0.13, 0.74, 0.35, 0.45, 0.27, 2.1),
        ):
            nx = (cx + 0.07 * math.sin(t * spd + ph)) * w
            ny = (cy + 0.10 * math.cos(t * spd * 0.8 + ph)) * h
            rg = QRadialGradient(QPointF(nx, ny), rad * w)
            c0 = QColor(p[key]); c0.setAlphaF(alpha)
            c1 = QColor(p[key]); c1.setAlphaF(0.0)
            rg.setColorAt(0.0, c0)
            rg.setColorAt(1.0, c1)
            painter.setBrush(QBrush(rg))
            painter.drawRect(inner)
        # 星点：缓慢游动（出界回绕）+ 正弦闪烁
        star_base = QColor(p["pill_star"])
        for s in self._stars:
            x = (s["x"] * w + s["vx"] * t) % w
            y = (s["y"] * h + s["vy"] * t) % h
            tw = 0.55 + 0.45 * math.sin(s["ph"] + t * s["tw"])
            col = QColor(star_base)
            col.setAlphaF(max(0.0, min(1.0, s["a"] * tw)))
            painter.setBrush(col)
            painter.drawEllipse(QPointF(x, y), s["r"], s["r"])
            if s["big"]:
                halo = QColor(star_base)
                halo.setAlphaF(0.16 * tw)
                painter.setBrush(halo)
                painter.drawEllipse(QPointF(x, y), s["r"] * 2.6, s["r"] * 2.6)
        painter.restore()
        # -- 蓝光循环扫边 --
        # 恒定暗蓝底环先画在控件上：彗尾图层用 Source 合成，近透明的尾段会把
        # 图层内同位置像素擦掉，底环若也在图层里会被尾段擦出缺口。
        rim = QColor(p["pill_rim"])
        rim.setAlpha(64)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(rim, 1.3))
        border = QRectF(0.7, 0.7, w - 1.4, h - 1.4)
        br = (h - 1.4) / 2.0
        painter.drawRoundedRect(border, br, br)
        # 彗尾画在透明图层上并用 Source 合成：相邻分段圆帽重叠处不会二次叠加
        # alpha（直接画在控件上会在接缝处出现一串亮珠/虚线感）。
        layer = QImage(self.size(), QImage.Format.Format_ARGB32_Premultiplied)
        layer.fill(Qt.GlobalColor.transparent)
        lp = QPainter(layer)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        head = (t / self._SWEEP_PERIOD) % 1.0
        n = self._SWEEP_SEGS
        lp.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        prev = self._capsule_point(head, w, h)
        for i in range(1, n + 1):
            f = head - self._SWEEP_TRAIL * i / n
            pt = self._capsule_point(f, w, h)
            k = 1.0 - (i - 0.5) / n          # 头部 1 → 尾部 0
            col = QColor(p["pill_sweep"])
            col.setAlphaF(0.9 * k ** 1.5)
            pen = QPen(col, 1.1 + 1.7 * k)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            lp.setPen(pen)
            lp.drawLine(prev, pt)
            prev = pt
        lp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        hp = self._capsule_point(head, w, h)
        halo = QRadialGradient(hp, 7.0)
        h0 = QColor(p["pill_sweep_head"]); h0.setAlphaF(0.55)
        h1 = QColor(p["pill_sweep"]); h1.setAlphaF(0.0)
        halo.setColorAt(0.0, h0)
        halo.setColorAt(1.0, h1)
        lp.setPen(Qt.PenStyle.NoPen)
        lp.setBrush(QBrush(halo))
        lp.drawEllipse(hp, 7.0, 7.0)
        lp.setBrush(QColor(p["pill_sweep_head"]))
        lp.drawEllipse(hp, 1.6, 1.6)
        lp.end()
        painter.drawImage(0, 0, layer)
        painter.end()

    def retheme(self) -> None:
        self.setStyleSheet(build_pill_qss(agent_palette()))
        self._apply_run_text_style()
        # QPushButton 自身 sizeHint 不含子布局，宽度按内部布局的 sizeHint 固定
        lay = self.layout()
        hint = lay.sizeHint() if lay is not None else self.sizeHint()
        self.setFixedSize(max(72, hint.width() + 6), 32)


def _global_pos(ev) -> Optional[QPoint]:
    """各类鼠标/悬停/菜单/提示事件的全局坐标（兼容 globalPosition / globalPos）。"""
    try:
        if hasattr(ev, "globalPosition"):
            return ev.globalPosition().toPoint()
        if hasattr(ev, "globalPos"):
            return QPoint(ev.globalPos())
    except Exception:
        pass
    return None


def _widget_alive(w) -> bool:
    """QWidget 的 C++ 对象是否仍存在（销毁后 Python wrapper 还在，调用任意方法会抛 RuntimeError）。"""
    if w is None:
        return False
    try:
        w.objectName()
        return True
    except RuntimeError:
        return False


# ---------------------------------------------------------------------------
# 悬浮层宿主（投影 + 鼠标转发）
# ---------------------------------------------------------------------------

class AgentOverlayHost(QWidget):
    """悬浮窗宿主：窗口外沿 MARGIN 像素内只画投影；落在留白上的鼠标事件转发给
    主窗口下方的真实控件（画布 / dock / 胶囊按钮），悬浮窗本体正常接收事件。"""

    MARGIN = 44

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentOverlayHost")
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._surface: Optional[QWidget] = None
        self._shadow_alpha = agent_palette()["shadow_alpha"]
        self._last_hover_target: Optional[QWidget] = None
        self._last_hover_local = QPoint()
        self._rm = self.MARGIN  # 右侧留白（抽屉式贴 dock 时可为 0，避免盖住 dock 边缘）
        self.hide()

    # ---- 几何 ----
    def set_surface(self, surface: QWidget) -> None:
        self._surface = surface
        surface.setParent(self)
        surface.setGeometry(self.surface_rect())
        surface.show()

    def surface_rect(self) -> QRect:
        m = self.MARGIN
        rm = getattr(self, "_rm", m)
        return QRect(m, m, max(1, self.width() - m - rm), max(1, self.height() - 2 * m))

    def set_window_rect(self, r: QRect, right_margin: Optional[int] = None) -> None:
        """把宿主摆到 r（窗口本体矩形）外扩一圈留白的位置；right_margin 可单独指定
        右侧留白（抽屉式贴着右侧 dock 时传 0，避免留白压住 dock 分隔条）。"""
        m = self.MARGIN
        rm = m if right_margin is None else max(0, int(right_margin))
        self._rm = rm
        self.setGeometry(r.adjusted(-m, -m, rm, m))
        if self._surface is not None:
            self._surface.setGeometry(self.surface_rect())

    def window_rect(self) -> QRect:
        return self.surface_rect()

    def refresh_theme(self) -> None:
        self._shadow_alpha = agent_palette()["shadow_alpha"]
        self.update()

    # ---- 整窗不透明度（仅开合淡入 / 淡出用；用户设置的「背景不透明度」走 QSS alpha）----
    def set_opacity(self, opacity: float) -> None:
        """<1 时挂 QGraphicsOpacityEffect（整窗含文字统一变淡）；≥1 时移除效果。"""
        if opacity is None or opacity >= 0.999:
            if self.graphicsEffect() is not None:
                self.setGraphicsEffect(None)
            return
        eff = self.graphicsEffect()
        if isinstance(eff, QGraphicsOpacityEffect):
            eff.setOpacity(float(opacity))
            return
        eff = QGraphicsOpacityEffect(self)
        eff.setOpacity(float(opacity))
        self.setGraphicsEffect(eff)

    # ---- 投影 ----
    def paintEvent(self, _event) -> None:
        # 悬浮窗不画投影（按需求去掉阴影）：宿主只提供留白区与鼠标转发，背景保持透明
        return

    # ---- 鼠标转发 ----
    def _relay(self, ev) -> None:
        main = self.parentWidget()
        if main is None:
            return
        t = ev.type()
        gpos = _global_pos(ev)
        if gpos is None:
            return
        # 宿主的留白区（悬浮式四周 / 抽屉式左侧 44px）本身盖在下方控件上，childAt 会先命中宿主自己；
        # 查找时临时对鼠标透明，让 childAt 跳过宿主（含窗口本体子树）落到真正位于下方的控件
        # （画布视口 / dock 等），否则留白区内的鼠标事件会被整段丢弃——抽屉式下相机热区
        # 靠近画布右缘，被留白盖住的那一半就永远激活不了（用户反馈）。
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        try:
            target = main.childAt(main.mapFromGlobal(gpos))
        finally:
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        if target is None or target is self:
            return
        if self._surface is not None and (
                target is self._surface or self._surface.isAncestorOf(target)):
            return
        local = target.mapFromGlobal(gpos)
        if t in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                 QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove):
            new = QMouseEvent(t, QPointF(local), QPointF(gpos), ev.button(),
                              ev.buttons(), ev.modifiers())
        elif t == QEvent.Type.Wheel:
            new = QWheelEvent(QPointF(local), QPointF(gpos), ev.pixelDelta(),
                              ev.angleDelta(), ev.buttons(), ev.modifiers(),
                              ev.phase(), ev.inverted())
        elif t == QEvent.Type.ContextMenu:
            new = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, local, gpos,
                                    ev.modifiers())
        elif t == QEvent.Type.ToolTip:
            new = QHelpEvent(QEvent.Type.ToolTip, local, gpos)
        elif t in (QEvent.Type.HoverEnter, QEvent.Type.HoverMove, QEvent.Type.HoverLeave):
            # 上次悬停的控件可能已被销毁（如关闭窗口时画布视口被 deleteLater），
            # 对已析构的 C++ 对象 sendEvent 会抛 RuntimeError 并直接 abort 进程，先判活
            if not _widget_alive(self._last_hover_target):
                self._last_hover_target = None
            if t == QEvent.Type.HoverLeave:
                target = self._last_hover_target
                if target is None:
                    return
                local = self._last_hover_local
                new = QHoverEvent(t, QPointF(local), QPointF(local), ev.modifiers())
            else:
                if (t == QEvent.Type.HoverMove and self._last_hover_target is not None
                        and self._last_hover_target is not target):
                    old_local = self._last_hover_local
                    self._send_safe(self._last_hover_target,
                                    QHoverEvent(QEvent.Type.HoverLeave, QPointF(old_local),
                                                QPointF(old_local), ev.modifiers()))
                    t = QEvent.Type.HoverEnter
                self._last_hover_target = target
                self._last_hover_local = local
                new = QHoverEvent(t, QPointF(local), QPointF(local), ev.modifiers())
        else:
            return
        self._send_safe(target, new)

    @staticmethod
    def _send_safe(target, ev) -> None:
        """向转发目标派发事件；目标在派发前一刻被销毁时静默放弃，不让异常逃到 event()。"""
        if not _widget_alive(target):
            return
        try:
            QApplication.sendEvent(target, ev)
        except RuntimeError:
            pass

    def mousePressEvent(self, event):
        self._relay(event)
        event.accept()

    def mouseReleaseEvent(self, event):
        self._relay(event)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self._relay(event)
        event.accept()

    def mouseMoveEvent(self, event):
        self._relay(event)
        event.accept()

    def wheelEvent(self, event):
        self._relay(event)
        event.accept()

    def contextMenuEvent(self, event):
        self._relay(event)
        event.accept()

    def event(self, e):
        if e.type() in (QEvent.Type.HoverEnter, QEvent.Type.HoverLeave, QEvent.Type.HoverMove):
            # 留白区域：转发到下方控件；悬停进入悬浮窗本体时由子控件自行处理
            self._relay(e)
            return True
        return super().event(e)


# ---------------------------------------------------------------------------
# 悬浮窗本体
# ---------------------------------------------------------------------------

class _AttachThumb(QFrame):
    """附件缩略图：圆角裁切的图片，右上角悬浮显示「×」移除；点击可用系统默认程序打开。"""

    remove_requested = Signal(str)
    clicked = Signal(str)
    SIZE = 56

    def __init__(self, path: str, removable: bool = True):
        super().__init__()
        self._path = path
        self.setObjectName("AgentAttachThumb")
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        pm = QPixmap(path)
        self._pixmap = pm.scaled(
            self.SIZE, self.SIZE, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        ) if not pm.isNull() else pm
        self.setToolTip(os.path.basename(path) + "\n点击用默认程序打开")
        self._btn = None
        if removable:
            self._btn = QPushButton("×")
            self._btn.setObjectName("AgentAttachRemove")
            self._btn.setFixedSize(16, 16)
            self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._btn.setToolTip("移除这张图片")
            self._btn.setParent(self)
            self._btn.move(self.SIZE - 11, -5)
            self._btn.hide()
            self._btn.clicked.connect(lambda _=False: self.remove_requested.emit(self._path))

    def path(self) -> str:
        return self._path

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.SIZE, self.SIZE), 8, 8)
        p.setClipPath(path)
        if self._pixmap.isNull():
            p.fillRect(self.rect(), QColor(0, 0, 0, 60))
        else:
            x = (self.SIZE - self._pixmap.width()) / 2
            y = (self.SIZE - self._pixmap.height()) / 2
            p.drawPixmap(QPointF(x, y), self._pixmap)
        p.end()

    def enterEvent(self, event) -> None:
        if self._btn is not None:
            self._btn.show()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._btn is not None:
            self._btn.hide()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._path)
        super().mouseReleaseEvent(event)


class _AttachFileChip(QFrame):
    """非图片附件（文档 / 文本）：角标图标 + 文件名（最多两行）+ 类型，右上角悬浮「×」。
    粘贴进来的文档不能再走图片缩略图路径——QPixmap 解不出就是一块黑方块。"""

    remove_requested = Signal(str)
    clicked = Signal(str)
    H = 56
    W = 190

    def __init__(self, path: str, removable: bool = True):
        super().__init__()
        from llm_agent_client import attachment_icon_style, attachment_type_label
        self._path = path
        self.setObjectName("AgentAttachFile")
        self.setFixedSize(self.W, self.H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        color, letter = attachment_icon_style(path)
        name = os.path.basename(path)
        try:
            size_kb = os.path.getsize(path) // 1024
        except OSError:
            size_kb = 0
        self.setToolTip(f"{name}\n{attachment_type_label(path)} · {size_kb} KB\n点击用默认程序打开")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 22, 6)
        lay.setSpacing(8)
        icon = QLabel(letter)
        icon.setObjectName("AgentAttachFileIcon")
        icon.setFixedSize(34, 34)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"background: {color}; color: #ffffff; border-radius: 8px;"
                           " font-size: 15px; font-weight: 700;")
        icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(icon, 0, Qt.AlignmentFlag.AlignVCenter)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(1)
        self._name_lbl = QLabel()
        self._name_lbl.setObjectName("AgentAttachFileName")
        self._name_lbl.setWordWrap(True)
        self._name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(self._name_lbl)
        self._name_lbl.setText(self._elide_two_lines(name, 112))
        kind = QLabel(attachment_type_label(path))
        kind.setObjectName("AgentAttachFileType")
        kind.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(kind)
        lay.addLayout(col, 1)

        self._btn = None
        if removable:
            self._btn = QPushButton("×")
            self._btn.setObjectName("AgentAttachRemove")
            self._btn.setFixedSize(16, 16)
            self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._btn.setToolTip("移除这个附件")
            self._btn.setParent(self)
            # 卡片右侧预留 22px，× 放在卡片内右上角（像缩略图那样探出 5px 会压到下一张卡片）
            self._btn.move(self.W - 19, -5)
            self._btn.hide()
            self._btn.clicked.connect(lambda _=False: self.remove_requested.emit(self._path))

    def path(self) -> str:
        return self._path

    def _elide_two_lines(self, text: str, width: int) -> str:
        """文件名最多两行：放得下原样返回，放不下截断加省略号。"""
        fm = self._name_lbl.fontMetrics()
        limit = width * 2
        if fm.horizontalAdvance(text) <= limit:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fm.horizontalAdvance(text[:mid]) <= limit - fm.horizontalAdvance("…"):
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"

    def enterEvent(self, event) -> None:
        if self._btn is not None:
            self._btn.show()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._btn is not None:
            self._btn.hide()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._path)
        super().mouseReleaseEvent(event)


def _make_attach_item(path: str, removable: bool = True):
    """图片 → 方形缩略图；其它文件 → 文档卡片。"""
    from llm_agent_client import is_image_path
    if is_image_path(path):
        return _AttachThumb(path, removable=removable)
    return _AttachFileChip(path, removable=removable)


class _ThumbStrip(QWidget):
    """一行附件（图片缩略图 / 文档卡片；无附件时隐藏）。removable=True 时悬浮显示 ×。"""

    changed = Signal()
    open_requested = Signal(str)

    def __init__(self, removable: bool = True, align_right: bool = False, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._removable = removable
        # 横向撑满父布局：否则窄的附件条会被布局居中摆放，缩略图看起来"飘"在中间
        sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sp.setHeightForWidth(False)
        self.setSizePolicy(sp)
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(14, 6, 8, 0)
        self._lay.setSpacing(6)
        if align_right:
            self._lay.addStretch(1)
        self._thumbs: List[QWidget] = []
        # 非 right 对齐时末尾必须有弹性占位吃掉剩余宽度——否则多余空间会平均分给每个缩略图的
        # 格子并各自居中（用户两次反馈"缩略图居中/分散"）。注意 QBoxLayout.addStretch 无返回值，
        # 只能用标记位记录；缩略图必须插在占位之前（addWidget 会追加到占位后面，被挤到右侧）。
        self._tail_last = not align_right
        if self._tail_last:
            self._lay.addStretch(1)
            self._lay.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.hide()

    def sizeHint(self) -> QSize:
        if not self._thumbs:
            return QSize(0, 0)
        return QSize(super().sizeHint().width(), _AttachThumb.SIZE)
    def paths(self) -> List[str]:
        return [t.path() for t in self._thumbs]

    def set_paths(self, paths: Sequence[str]) -> None:
        for t in self._thumbs:
            self._lay.removeWidget(t)
            t.deleteLater()
        self._thumbs = []
        for p in paths:
            if not os.path.isfile(p):
                continue
            t = _make_attach_item(p, removable=self._removable)
            t.remove_requested.connect(self._on_remove)
            t.clicked.connect(self.open_requested.emit)
            # 插在末尾弹性占位之前（addWidget 会追加到占位后面，被挤到右侧）
            if self._tail_last:
                self._lay.insertWidget(self._lay.count() - 1, t)
            else:
                self._lay.addWidget(t)
            self._thumbs.append(t)
        self.setVisible(bool(self._thumbs))
        self.changed.emit()

    def add_paths(self, paths: Sequence[str]) -> int:
        cur = self.paths()
        added = 0
        for p in paths:
            p = os.path.normpath(p)
            if p not in cur:
                cur.append(p)
                added += 1
        self.set_paths(cur)
        return added

    def _on_remove(self, path: str) -> None:
        self.set_paths([p for p in self.paths() if p != path])


_ATTACH_TEMP_DIR = os.path.join(tempfile.gettempdir(), "TurboLabel", "agent_images")


def save_clipboard_image(img: QImage) -> str:
    """把剪贴板位图存为临时 PNG（发给模型需要文件路径），返回路径。"""
    os.makedirs(_ATTACH_TEMP_DIR, exist_ok=True)
    name = time.strftime("paste_%Y%m%d_%H%M%S") + f"_{random.randint(100, 999)}.png"
    path = os.path.join(_ATTACH_TEMP_DIR, name)
    img.save(path, "PNG")
    return path


# 「@模型」chip：以 QTextCharFormat 自定义对象插入正文（一个 U+FFFC 字符占位），
# 光标不会落进 chip 内部，退格 / 删除一次即整块删除；由 _ModelChipPainter 按主题调色板绘制。
MODEL_CHIP_TYPE = int(QTextFormat.ObjectTypes.UserObject) + 1
MODEL_CHIP_ID = int(QTextFormat.Property.UserProperty) + 1        # 模型 id
MODEL_CHIP_NAME = int(QTextFormat.Property.UserProperty) + 2      # 显示名
_CHIP_CHAR = "\ufffc"


class _ModelChipPainter(QObject, QTextObjectInterface):
    """输入框里「@模型名」chip 的尺寸计算与绘制（颜色取输入框调色板，随深浅主题切换）。"""

    def __init__(self, edit: "AgentInputEdit") -> None:
        super().__init__(edit)
        self._edit = edit

    def _parts(self, fmt) -> Tuple[str, QFont]:
        """(显示名, 字体)。Qt 回调传入的是普通 QTextFormat（PySide6 不允许用 QTextCharFormat(fmt) 转换），
        字体因此取输入框自身的 font()（已含 QSS 字号），名称用 QTextFormat.property 读取。"""
        name = fmt.property(MODEL_CHIP_NAME) or ""
        return str(name), self._edit.font()

    def intrinsicSize(self, doc, posInDocument: int, fmt) -> QSizeF:
        # 接口实现里绝不能抛异常：PySide6 对虚函数里的未处理异常直接 qFatal（进程 0xC0000409 退出）
        try:
            name, font = self._parts(fmt)
            fm = QFontMetrics(font)
            return QSizeF(fm.horizontalAdvance("@" + name) + 18, fm.height() + 8)
        except Exception:
            return QSizeF(40, 20)

    def drawObject(self, painter: QPainter, rect: QRectF, doc, posInDocument: int,
                   fmt) -> None:
        # 注意：PySide6 的 QTextObjectInterface.drawObject 只有 5 个参数（没有 Qt C++ 里的 layout 形参），
        # 签名多一个参数会让绑定层无法匹配虚函数实现，排版时直接中止进程（0xC0000409）。
        try:
            name, font = self._parts(fmt)
            pal = self._edit.palette()
            text_c = pal.color(QPalette.ColorRole.Text)
            accent = pal.color(QPalette.ColorRole.Highlight)
            bg = QColor(accent)
            bg.setAlpha(52)
            border = QColor(accent)
            border.setAlpha(150)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            path = QPainterPath()
            path.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
            painter.setPen(QPen(border, 1))
            painter.setBrush(QBrush(bg))
            painter.drawPath(path)
            painter.setFont(font)
            painter.setPen(text_c)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "@" + name)
            painter.restore()
        except Exception:
            pass


class AgentInputEdit(QTextEdit):
    """需求输入框：Ctrl+Enter 发送，单独 Enter 换行；无滚动条，高度随内容自适应。

    保留原 _AgentInputEdit 的中文输入法处理：组合输入时把 IME 锚点矩形向下
    扩展并滚动留出候选窗空间，避免候选窗遮挡已输入文字。

    粘贴 / 拖入图片时不往文本里插内容，而是发 image_dropped(路径列表)，由窗口加到附件条。

    键入「@」（前面不是字母数字，排除邮箱）发出 mention_requested，由窗口弹出标注模型
    候选；选中后 insert_model_chip 在原位插入一个 chip（每条消息只保留一个，再选即替换）。
    """

    submit_requested = Signal()
    image_dropped = Signal(list)
    mention_requested = Signal()
    _IME_BOTTOM_GAP = 20
    MIN_H = 56
    MAX_H = 132

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentInput")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAcceptRichText(False)
        self.setFixedHeight(self.MIN_H)
        self._ime_composing = False
        self._mention_popup_open = False
        self.textChanged.connect(self._fit_height)
        self._chip_painter = _ModelChipPainter(self)
        self.document().documentLayout().registerHandler(MODEL_CHIP_TYPE, self._chip_painter)

    # ---- @模型 chip ----
    def _iter_chips(self):
        """遍历正文里的 chip：(id, name, 起始位置, 长度)。"""
        block = self.document().begin()
        while block != self.document().end():
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                cf = frag.charFormat()
                if (int(cf.objectType()) == MODEL_CHIP_TYPE and _CHIP_CHAR in frag.text()):
                    yield cf.property(MODEL_CHIP_ID), cf.property(MODEL_CHIP_NAME), frag.position(), frag.length()
                it += 1
            block = block.next()

    def _remove_chips(self) -> None:
        for _mid, _name, pos, length in list(self._iter_chips()):
            cur = self.textCursor()
            cur.setPosition(pos)
            cur.setPosition(pos + length, QTextCursor.MoveMode.KeepAnchor)
            cur.removeSelectedText()

    def selected_model(self) -> Optional[Tuple[str, str]]:
        """当前输入里 @ 指定的标注模型 (id, 显示名)；没有则为 None。"""
        for mid, name, _pos, _len in self._iter_chips():
            return (mid, name)
        return None

    def text_with_mentions(self) -> str:
        """纯文本，chip 以「@[显示名]」呈现（发给模型 / 气泡显示 / 历史记录都用这个形式）。"""
        names = [name for _mid, name, _p, _l in self._iter_chips()]
        out: List[str] = []
        i = 0
        for ch in self.toPlainText():
            if ch == _CHIP_CHAR:
                out.append(f"@[{names[i] if i < len(names) else ''}]")
                i += 1
            else:
                out.append(ch)
        return "".join(out)

    def insert_model_chip(self, model_id: str, name: str, trailing_space: bool = True) -> None:
        """在光标处插入 chip：先去掉刚键入的触发符「@」，再替换掉已有的 chip；默认在后面补一个空格
        （回填原文时原文自带空格，传 False 以免出现双空格）。"""
        self._remove_chips()
        cur = self.textCursor()
        if cur.position() > 0 and self.document().characterAt(cur.position() - 1) == "@":
            cur.movePosition(QTextCursor.MoveOperation.Left, QTextCursor.MoveMode.KeepAnchor, 1)
            cur.removeSelectedText()
        fmt = QTextCharFormat()
        fmt.setObjectType(MODEL_CHIP_TYPE)
        fmt.setProperty(MODEL_CHIP_ID, model_id)
        fmt.setProperty(MODEL_CHIP_NAME, name)
        cur.insertText(_CHIP_CHAR, fmt)
        if trailing_space:
            cur.insertText(" ", QTextCharFormat())
        self.setTextCursor(cur)
        self._fit_height()

    def cancel_mention(self) -> None:
        """候选菜单未选中即关闭：把光标前残留的触发符「@」去掉（光标已移开则不动）。"""
        cur = self.textCursor()
        pos = cur.position()
        if pos > 0 and self.document().characterAt(pos - 1) == "@":
            cur.deletePreviousChar()

    def set_text_with_mentions(self, text: str, model: Optional[Tuple[str, str]]) -> None:
        """回填文本；若 text 里仍含「@[显示名]」且给定模型，则把该段还原为 chip。"""
        self.setPlainText(text or "")
        if not model:
            return
        name = model[1] or ""
        token = f"@[{name}]"
        idx = (text or "").find(token)
        if not name or idx < 0:
            return
        cur = self.textCursor()
        cur.setPosition(idx)
        cur.setPosition(idx + len(token), QTextCursor.MoveMode.KeepAnchor)
        cur.removeSelectedText()
        self.setTextCursor(cur)
        self.insert_model_chip(model[0], name, trailing_space=False)

    def _mention_check(self) -> None:
        """光标前刚出现「@」且不是邮箱 / 标识的一部分时触发候选菜单。"""
        if self._mention_popup_open or self._ime_composing:
            return
        pos = self.textCursor().position()
        doc = self.document()
        if pos < 1 or doc.characterAt(pos - 1) != "@":
            return
        prev = doc.characterAt(pos - 2) if pos >= 2 else "\0"
        if prev.isascii() and (prev.isalnum() or prev == "_"):
            return
        self.mention_requested.emit()

    # ---- 图片粘贴 / 拖放 ----
    def _image_paths_from_mime(self, source) -> List[str]:
        from PySide6.QtCore import QMimeData  # noqa: F401 （类型提示用）
        paths: List[str] = []
        if source.hasImage():
            img = source.imageData()
            if isinstance(img, QImage) and not img.isNull():
                paths.append(save_clipboard_image(img))
        for url in source.urls() or []:
            lp = url.toLocalFile() if hasattr(url, "toLocalFile") else ""
            if lp and os.path.isfile(lp):
                # QUrl.toLocalFile 返回正斜杠路径，规范化后才能与上传 / 粘贴得到的路径去重
                paths.append(os.path.normpath(lp))
        return paths

    def insertFromMimeData(self, source) -> None:
        try:
            paths = self._image_paths_from_mime(source)
        except Exception:
            paths = []
        if paths:
            self.image_dropped.emit(paths)
            return
        super().insertFromMimeData(source)

    def canInsertFromMimeData(self, source) -> bool:
        if source.hasImage():
            return True
        return super().canInsertFromMimeData(source)

    def setAcceptDropsImages(self, enabled: bool) -> None:
        self.setAcceptDrops(enabled)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasImage() or event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        paths = self._image_paths_from_mime(event.mimeData())
        if paths:
            self.image_dropped.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _fit_height(self) -> None:
        doc_h = int(self.document().documentLayout().documentSize().height()) + 24
        self.setFixedHeight(max(self.MIN_H, min(self.MAX_H, doc_h)))

    def inputMethodQuery(self, query):
        """将 IME 锚点矩形向下扩展，避免候选窗紧贴并遮挡已输入文字。"""
        result = super().inputMethodQuery(query)
        if query in (
            Qt.InputMethodQuery.ImCursorRectangle,
            Qt.InputMethodQuery.ImAnchorRectangle,
        ) and result is not None:
            rect = QRectF(result) if not isinstance(result, QRectF) else result
            return QRectF(rect.x(), rect.y(), rect.width(), rect.height() + self._IME_BOTTOM_GAP)
        return result

    def inputMethodEvent(self, event):
        was_composing = self._ime_composing
        self._ime_composing = bool(event.preeditString())
        super().inputMethodEvent(event)
        if self._ime_composing or was_composing:
            self._ensure_ime_space()
        if not self._ime_composing and event.commitString().endswith("@"):
            self._mention_check()

    def _ensure_ime_space(self):
        """组合输入时滚动，使光标下方留出候选窗空间。"""
        rect = self.cursorRect()
        gap = self._IME_BOTTOM_GAP + 6
        overflow = rect.bottom() + gap - self.viewport().height()
        if overflow > 0:
            sb = self.verticalScrollBar()
            sb.setValue(sb.value() + int(overflow))
        self.ensureCursorVisible()

    def keyPressEvent(self, event) -> None:
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            self.submit_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)
        if event.text() == "@":
            self._mention_check()


class AgentFloatWindow(QFrame):
    """悬浮窗本体（左侧栏 + 主区）。业务动作以信号形式发出，由 LabelAgentPanel 处理。"""

    send_requested = Signal()
    stop_requested = Signal()
    execute_requested = Signal()
    rollback_requested = Signal()
    invoke_skill_requested = Signal()
    save_skill_requested = Signal()
    clear_backup_requested = Signal()
    api_settings_requested = Signal()
    scope_change_requested = Signal(str)
    mode_change_requested = Signal(str)
    new_session_requested = Signal()
    recent_selected = Signal(int)
    model_select_requested = Signal(str, str)   # (provider_id, model_id)
    about_requested = Signal()
    auto_execute_changed = Signal(bool)   # 「生成脚本后自动执行」开关
    auto_attach_changed = Signal(bool)    # 「自动附带当前图片」开关
    kb_lookup_changed = Signal(bool)      # 「回答时参考工具手册」开关（默认开）
    dock_mode_changed = Signal(bool)      # True=抽屉式（停靠画布右侧、图片自适应），False=悬浮式
    opacity_changed = Signal(float)
    minimize_requested = Signal()
    close_requested = Signal()
    maximize_changed = Signal(bool)
    ratio_change_requested = Signal(str)    # 「创作」：画面比例（1:1 / 16:9 …）
    count_change_requested = Signal(int)    # 「创作」：一次生成的张数
    duration_change_requested = Signal(int)  # 「创作」：视频时长（秒）

    SIDEBAR_W = 232
    OPACITY_MIN = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AgentFloatWin")
        self._themed: List[QWidget] = []
        self._sidebar_collapsed = False
        self._maximized = False
        self._opacity = 1.0
        self._toast_timer = None
        self._toast_anim = None

        self._build_sidebar()
        self._build_main()
        self._build_toast()
        self._build_menus()

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.sidebar)
        root.addWidget(self.main, 1)
        self._root_lay = root
        # 侧栏悬浮预览：收起后鼠标悬停「展开侧栏」按钮时，侧栏以浮层形式盖在对话区上，移开即收起
        self._sidebar_peek = False
        self._peek_timer = QTimer(self)
        self._peek_timer.setSingleShot(True)
        self._peek_timer.timeout.connect(self._peek_maybe_end)
        self.setMinimumSize(520, 360)
        self.refresh_theme()

    # ================= 左侧栏 =================
    def _build_sidebar(self) -> None:
        self.sidebar = QFrame()
        self.sidebar.setObjectName("AgentSidebar")
        self._sidebar_anim = None
        side_lay = QHBoxLayout(self.sidebar)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(0)
        inner = QWidget()
        inner.setObjectName("AgentSidebarInner")
        inner.setFixedWidth(self.SIDEBAR_W)
        side_lay.addWidget(inner)
        # 最小宽保持 0，折叠时只动画 maximumWidth（内层 inner 固定宽负责裁切）
        self.sidebar.setMaximumWidth(self.SIDEBAR_W)
        self.sidebar.setMinimumWidth(0)
        self.sidebar.installEventFilter(self)   # Leave → 悬浮预览收起
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 12, 10, 10)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(4, 2, 4, 10)
        head.setSpacing(8)
        logo = QLabel("✦")
        logo.setObjectName("AgentLogo")
        logo.setFixedSize(26, 26)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(logo)
        name = QLabel("Label Agent")
        name.setObjectName("AgentName")
        head.addWidget(name)
        badge = QLabel("Beta")
        badge.setObjectName("AgentBadge")
        badge.setFixedHeight(18)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(badge)
        head.addStretch(1)
        # 侧栏的展开/收起按钮不在侧栏头部，而在标题栏「Work」左侧（两种状态都常驻）
        lay.addLayout(head)

        search = QFrame()
        search.setObjectName("AgentSearch")
        search.setFixedHeight(32)
        s_lay = QHBoxLayout(search)
        s_lay.setContentsMargins(10, 0, 10, 0)
        s_lay.setSpacing(7)
        self._search_icon = _IconLabel("search", 14)
        s_lay.addWidget(self._search_icon)
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("AgentSearchEdit")
        self.search_edit.setPlaceholderText("搜索脚本 / 会话")
        self.search_edit.setFrame(False)
        self.search_edit.setClearButtonEnabled(True)
        s_lay.addWidget(self.search_edit, 1)
        lay.addWidget(search)
        lay.addSpacing(10)
        self._themed.append(self._search_icon)

        self.btn_new_session = _NavButton("plus", "新建会话")
        self.btn_skill_library = _NavButton("skill", "脚本库", "0")
        for b in (self.btn_new_session, self.btn_skill_library):
            lay.addWidget(b)
            self._themed.append(b.icon)

        sec = QLabel("最近")
        sec.setObjectName("AgentSec")
        lay.addWidget(sec)

        self.recent_list = QListWidget()
        self.recent_list.setObjectName("AgentRecent")
        self.recent_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.recent_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.recent_list.setMouseTracking(True)
        self.recent_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.recent_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_list.itemClicked.connect(
            lambda it: self.recent_selected.emit(int(it.data(Qt.ItemDataRole.UserRole) or 0)))
        lay.addWidget(self.recent_list, 1)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 6, 0, 0)
        bottom.setSpacing(4)
        self.btn_more = _IconButton("dots", "更多", size=28, icon_px=15)
        bottom.addWidget(self.btn_more)   # 「更多 ⋯」固定在该行最左
        bottom.addStretch(1)
        lay.addLayout(bottom)
        self._themed.append(self.btn_more)

        self.btn_new_session.clicked.connect(self.new_session_requested.emit)
        self.btn_skill_library.clicked.connect(self.invoke_skill_requested.emit)
        self.btn_more.clicked.connect(self._show_more_menu)
        self.search_edit.textChanged.connect(self._apply_recent_filter)

    def _build_model_button(self) -> QPushButton:
        """模型切换入口：无边框文字按钮「模型名 ⌄」，放在输入卡片右下角（发送按钮左侧）。"""
        btn = QPushButton()
        btn.setObjectName("AgentModelBtn")
        btn.setFixedHeight(32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip("点击切换模型")
        m_lay = QHBoxLayout(btn)
        m_lay.setContentsMargins(8, 0, 6, 0)
        m_lay.setSpacing(5)
        self._model_icon = _IconLabel("switch", 14)
        self._model_icon.hide()   # 入口移到输入框角落后只保留「模型名 ⌄」，更接近常见聊天产品的样式
        m_lay.addWidget(self._model_icon)
        self.lbl_model_name = QLabel("未选择模型")
        self.lbl_model_name.setStyleSheet("background: transparent;")
        # 入口不再靠布局拉伸占满整行：宽度由 _fit_model_btn 按文字实际宽度设定（上限 _MODEL_LABEL_MAX），
        # 超长名字直接裁掉，不换行、不把左侧「执行 / 回退 / 清除备份」挤出卡片
        m_lay.addWidget(self.lbl_model_name)
        self._model_chevron = _IconLabel("chevron_up", 11)
        m_lay.addWidget(self._model_chevron)
        self._model_chevron.retheme()
        for w in (self._model_icon, self.lbl_model_name, self._model_chevron):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._themed.extend([self._model_icon, self._model_chevron])
        self.btn_model = btn
        self._fit_model_btn()
        return btn

    _MODEL_LABEL_MAX = 260

    def _model_label_w(self, text: str) -> int:
        fm = self.lbl_model_name.fontMetrics()
        return max(0, min(fm.horizontalAdvance(text), self._MODEL_LABEL_MAX) + 2)

    def _fit_model_btn(self) -> None:
        """QPushButton.sizeHint 不看子布局（原侧栏靠 stretch=1 撑满），入口改到输入行后宽度必须显式给定：
        左边距 + 标签 + 间距 + 箭头 + 右边距（switch 图标已隐藏，QLayout 不为隐藏控件预留间距）。
        标签宽度再按输入卡片剩余宽度收紧：窄窗口（抽屉式最小 360）下优先压缩模型名，
        而不是把「执行 / 回退 / 清除备份」或发送按钮挤出卡片。"""
        w = min(self._model_label_w(self.lbl_model_name.text()), self._MODEL_LABEL_MAX)
        lay = getattr(self, "_in_bottom", None)
        card = getattr(self, "input_card", None)
        if lay is not None and card is not None and card.width() > 20:
            left = n_left = 0
            for i in range(self._bottom_stretch_idx):
                wdg = lay.itemAt(i).widget()
                # Chat 模式下「执行 / 回退 / 清除备份」被隐藏，QLayout 不为它们留宽度和间距
                if wdg is not None and self.isVisible() and not wdg.isVisibleTo(card):
                    continue
                left += lay.itemAt(i).sizeHint().width()
                n_left += 1
            m = lay.contentsMargins()
            gaps = lay.spacing() * (n_left + 2)
            avail = card.width() - m.left() - m.right() - left - gaps - self.btn_send.width()
            w = max(0, min(w, avail - (8 + 5 + 11 + 6)))
        self.lbl_model_name.setFixedWidth(w)
        self.btn_model.setFixedWidth(8 + w + 5 + 11 + 6)
        self._model_fit_card_w = card.width() if card is not None else None

    # ================= 主区 =================
    def _build_main(self) -> None:
        self.main = QWidget()
        self.main.setObjectName("AgentMain")
        m_lay = QVBoxLayout(self.main)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(0)

        # --- 标题栏 ---
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 0, 12, 0)
        bar.setSpacing(6)
        self.titlebar = QWidget()
        self.titlebar.setObjectName("AgentTitlebar")
        self.titlebar.setFixedHeight(44)
        self.titlebar.setLayout(bar)
        # 侧栏展开/收起按钮：常驻标题栏最左（「Work」左侧）；侧栏收起时悬停可预览
        self.btn_sidebar_expand = _IconButton("sidebar", "收起侧栏", size=28, icon_px=15)
        self.btn_sidebar_expand.clicked.connect(self._on_sidebar_toggle_clicked)
        self.btn_sidebar_expand.installEventFilter(self)   # 悬停 → 侧栏悬浮预览（仅收起状态）
        bar.addWidget(self.btn_sidebar_expand)
        self.btn_sidebar_collapse = self.btn_sidebar_expand   # 旧名保留：指向同一个常驻按钮
        self._themed.append(self.btn_sidebar_expand)

        self.seg = QFrame()
        self.seg.setObjectName("AgentSeg")
        seg_lay = QHBoxLayout(self.seg)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(0)
        self.btn_mode_work = QPushButton("Work")
        self.btn_mode_chat = QPushButton("Chat")
        self.btn_mode_create = QPushButton("Create")
        # 自动互斥：点击已选中的分段不会把它取消勾选（否则两个都不亮）
        for b in (self.btn_mode_work, self.btn_mode_chat, self.btn_mode_create):
            b.setObjectName("AgentSegBtn")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setFixedHeight(22)
            seg_lay.addWidget(b)
        self._mode = "work"
        self.btn_mode_work.setChecked(True)
        bar.addWidget(self.seg)
        bar.addStretch(1)
        # 悬浮式 / 抽屉式 切换（图标随当前模式变化）
        self._dock_mode = False
        self.btn_dock = _IconButton("dock", "切换为抽屉式窗口", size=28, icon_px=15)
        self.btn_opacity = _IconButton("opacity", "背景不透明度", size=28, icon_px=15)
        self.btn_maximize = _IconButton("maximize", "放大 / 还原", size=28, icon_px=15)
        self.btn_minimize = _IconButton("minimize", "收起为画布按钮", size=28, icon_px=15)
        # 「关闭」按钮已移除：它与「收起」行为完全相同（都收起为画布胶囊），保留两者只会造成困惑
        for b in (self.btn_dock, self.btn_opacity, self.btn_maximize, self.btn_minimize):
            bar.addWidget(b)
            self._themed.append(b)
        m_lay.addWidget(self.titlebar)
        self.btn_dock.clicked.connect(self._on_dock_clicked)
        self.btn_opacity.clicked.connect(self._show_opacity_menu)
        self.btn_maximize.clicked.connect(self.toggle_maximized)
        self.btn_minimize.clicked.connect(self.minimize_requested.emit)
        self.btn_mode_work.clicked.connect(lambda: self.request_mode("work"))
        self.btn_mode_chat.clicked.connect(lambda: self.request_mode("chat"))
        self.btn_mode_create.clicked.connect(lambda: self.request_mode("create"))

        # --- 对话区 ---
        self.chat = ChatScrollArea()
        self.empty = EmptyState()
        self.chat.set_empty_widget(self.empty)
        self.chat.show_empty(True)
        m_lay.addWidget(self.chat, 1)

        # --- 输入卡片 ---
        self.input_card = QFrame()
        self.input_card.setObjectName("AgentInputCard")
        c_lay = QVBoxLayout(self.input_card)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)

        self.ctx_row = QWidget()
        self.ctx_row.setObjectName("AgentCtxRow")
        x_lay = QHBoxLayout(self.ctx_row)
        x_lay.setContentsMargins(12, 9, 12, 0)
        x_lay.setSpacing(8)
        ctx_lbl = QLabel("添加")
        ctx_lbl.setObjectName("AgentCtxLabel")
        x_lay.addWidget(ctx_lbl)
        self.btn_scope = QPushButton()
        self.btn_scope.setObjectName("AgentScopeChip")
        self.btn_scope.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scope.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_scope.setFixedHeight(24)
        s_lay = QHBoxLayout(self.btn_scope)
        s_lay.setContentsMargins(6, 0, 4, 0)
        s_lay.setSpacing(5)
        self.lbl_scope = QLabel("作用范围：目录全部")
        self.lbl_scope.setObjectName("AgentScopeText")
        s_lay.addWidget(self.lbl_scope)
        self._scope_chevron = _IconLabel("chevron", 11, color_key="accent_txt")
        s_lay.addWidget(self._scope_chevron)
        for w in (self.lbl_scope, self._scope_chevron):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        x_lay.addWidget(self.btn_scope)
        self._fit_scope_chip()
        self.btn_folder = _IconButton("folder", "选择外部目录", size=24, icon_px=14)
        self.btn_folder.hide()
        x_lay.addWidget(self.btn_folder)
        x_lay.addStretch(1)
        c_lay.addWidget(self.ctx_row)
        self._themed.extend([self._scope_chevron, self.btn_folder])
        self.btn_scope.clicked.connect(self._show_scope_menu)

        # 附件条：待发送的图片缩略图（悬浮显示 ×），位于输入框上方；无附件时隐藏
        self.attach_strip = _ThumbStrip(removable=True)
        c_lay.addWidget(self.attach_strip)
        self.attach_strip.changed.connect(self._on_attachments_changed)
        self.attach_strip.open_requested.connect(self._open_attachment)

        self.input_edit = AgentInputEdit()
        self.input_edit.setAcceptDropsImages(True)
        self.input_edit.image_dropped.connect(self.add_pending_images)
        self.input_edit.mention_requested.connect(self._show_mention_menu)
        c_lay.addWidget(self.input_edit)

        in_bottom = QHBoxLayout()
        in_bottom.setContentsMargins(10, 6, 10, 9)
        in_bottom.setSpacing(7)
        self.btn_plus = _IconButton("plus", "更多功能", size=24, icon_px=16)
        in_bottom.addWidget(self.btn_plus)
        self.btn_execute = QPushButton("▶ 执行")
        self.btn_execute.setObjectName("AgentMini")
        self.btn_execute.setFixedHeight(24)
        self.btn_execute.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_execute.setToolTip("执行最近一次生成的脚本")
        self.btn_execute.setEnabled(False)
        in_bottom.addWidget(self.btn_execute)
        self.btn_rollback = _RollbackButton()
        self.btn_rollback.setEnabled(False)
        in_bottom.addWidget(self.btn_rollback)
        # 「清除备份」：回退按钮右侧的常驻按钮（沿用原菜单项的确认逻辑）
        self.btn_clear_backup = QPushButton("清除备份")
        self.btn_clear_backup.setObjectName("AgentMini")
        self.btn_clear_backup.setFixedHeight(24)
        self.btn_clear_backup.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_backup.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_clear_backup.setToolTip("清除当前作用目录下所有 Agent 备份（需确认）")
        in_bottom.addWidget(self.btn_clear_backup)
        # 「创作」模式专用：画面比例 / 生成张数（其他模式隐藏），位于伸缩项之前
        self.btn_ratio = QPushButton("1:1 ⌄")
        self.btn_ratio.setObjectName("AgentMini")
        self.btn_ratio.setFixedHeight(24)
        self.btn_ratio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ratio.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_ratio.setToolTip("画面比例")
        self.btn_ratio.hide()
        in_bottom.addWidget(self.btn_ratio)
        self.btn_count = QPushButton("1 张 ⌄")
        self.btn_count.setObjectName("AgentMini")
        self.btn_count.setFixedHeight(24)
        self.btn_count.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_count.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_count.setToolTip("一次生成的张数")
        self.btn_count.hide()
        in_bottom.addWidget(self.btn_count)
        # 视频模型生效时「张数」换成「时长」（视频一次只生成一个）
        self.btn_duration = QPushButton("5 秒 ⌄")
        self.btn_duration.setObjectName("AgentMini")
        self.btn_duration.setFixedHeight(24)
        self.btn_duration.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_duration.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_duration.setToolTip("视频时长")
        self.btn_duration.hide()
        in_bottom.addWidget(self.btn_duration)
        in_bottom.addStretch(1)
        # 模型切换入口：发送按钮左侧（原在侧栏底部）
        self.btn_model = self._build_model_button()
        self.btn_model.clicked.connect(self._show_model_menu)
        in_bottom.addWidget(self.btn_model)
        self.btn_send = QPushButton("↑")
        self.btn_send.setObjectName("AgentSend")
        self.btn_send.setFixedSize(32, 32)
        self.btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_send.setToolTip("发送（Ctrl+Enter）")
        # 发送 / 停止图标：SVG（ui_icons arrow-up / stop），大小与白色沿用原「↑」「■」文字；
        # 忙态切换见 set_send_busy。没有图标时保持文字符号。
        self._send_busy = False
        _apply_send_button_icon(self.btn_send, "arrow-up", 16, "↑")
        in_bottom.addWidget(self.btn_send)
        c_lay.addLayout(in_bottom)
        self._in_bottom = in_bottom
        self._bottom_stretch_idx = in_bottom.count() - 3   # stretch 的下标：其后依次是 btn_model、btn_send
        self.input_card.installEventFilter(self)
        self._fit_model_btn()
        self._themed.append(self.btn_plus)

        wrap = QHBoxLayout()
        wrap.setContentsMargins(16, 10, 16, 16)
        wrap.addWidget(self.input_card)
        m_lay.addLayout(wrap)

        self.btn_plus.clicked.connect(self._show_plus_menu)
        self.btn_send.clicked.connect(self._on_send_button)
        self.input_edit.submit_requested.connect(self._on_send_button)
        self.btn_execute.clicked.connect(self.execute_requested.emit)
        self.btn_rollback.clicked.connect(self.rollback_requested.emit)
        self.btn_clear_backup.clicked.connect(self.clear_backup_requested.emit)

    # ================= Toast =================
    def _build_toast(self) -> None:
        # 必须以浮窗为父：无父的 QLabel 在 show() 时会变成带系统标题栏「python」的
        # 独立顶层窗口，而不是浮窗内的渐隐提示
        self.toast = QLabel(self)
        self.toast.setObjectName("AgentToast")
        self.toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.toast.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)
        self._toast_anim = None

    _TOAST_ICON = {"info": "ℹ", "success": "✓", "warn": "!", "error": "✕"}

    def show_toast(self, text: str, ms: int = 2200, kind: str = "info") -> None:
        """窗口顶部居中的胶囊轻提示，自动淡出。

        kind: info / success / warn / error，决定左侧小图标与强调色；
        底色沿用主界面 show_floating_toast 的「黑底白字」半透明胶囊（不随明暗主题变化），
        与主界面的渐隐提示保持同一风格。"""
        # 黑底上用更亮的同系色，避免暗色主题的深色强调色在黑底上看不清
        icon_color = {"info": "#8db4ff", "success": "#5fd38a",
                      "warn": "#ffc65c", "error": "#ff7b72"}.get(kind, "#8db4ff")
        icon = self._TOAST_ICON.get(kind, self._TOAST_ICON["info"])
        if self._toast_anim is not None:
            self._toast_anim.stop()
            self._toast_anim = None
        self.toast.setStyleSheet(
            f"QLabel#AgentToast {{ background: rgba(0, 0, 0, 185); color: #ffffff; "
            f"border: none; border-radius: 9px; "
            f"padding: 8px 18px 8px 15px; font-size: 12.5px; "
            f"max-width: {max(160, int(self.width() * 0.8))}px; }}"
        )
        self.toast.setTextFormat(Qt.TextFormat.RichText)
        self.toast.setText(
            f"<span style='color:{icon_color}; font-weight:700; font-size:13px'>{icon}</span>"
            f"&nbsp;&nbsp;<span style='color:#ffffff'>{_html.escape(text)}</span>"
        )
        # 富文本 sizeHint 偶尔偏窄：按正文字宽兜底，保证单行胶囊完整显示
        fm = self.toast.fontMetrics()
        maxw = max(160, int(self.width() * 0.8))
        self.toast.setMinimumWidth(min(maxw, fm.horizontalAdvance(text) + 56))
        self.toast.adjustSize()
        self.toast.move(max(8, (self.width() - self.toast.width()) // 2), 14)
        self.toast.show()
        self.toast.raise_()
        effect = QGraphicsOpacityEffect(self.toast)
        effect.setOpacity(0.0)
        self.toast.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self.toast)
        anim.setDuration(160)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()
        self._toast_anim = anim
        self._toast_timer.start(ms)

    def _hide_toast(self) -> None:
        if self._toast_anim is not None:
            self._toast_anim.stop()
        effect = self.toast.graphicsEffect()
        if effect is None:
            self.toast.hide()
            return
        anim = QPropertyAnimation(effect, b"opacity", self.toast)
        anim.setDuration(180)
        anim.setStartValue(1.0)
        anim.setEndValue(0.0)
        anim.finished.connect(self.toast.hide)
        anim.start()
        self._toast_anim = anim

    # ================= 弹层菜单 =================
    def _build_menus(self) -> None:
        self.model_menu = QMenu(self)
        self.model_menu.aboutToHide.connect(self._on_model_menu_hidden)
        self.more_menu = QMenu(self)
        self.plus_menu = QMenu(self)
        # 作用范围：自绘行列表（✓ + 名称 + 右对齐灰色提示），见 set_scope_options
        self.scope_menu = QMenu(self)
        self.scope_menu.setMinimumWidth(190)
        self._scope_rows: list = []
        self._scope_actions = {}
        self._scope_pop_body = QWidget()
        self._scope_pop_body.setObjectName("AgentPopBody")
        self._scope_pop_body.setStyleSheet("background: transparent;")
        self._scope_pop_lay = QVBoxLayout(self._scope_pop_body)
        self._scope_pop_lay.setContentsMargins(0, 0, 0, 0)
        self._scope_pop_lay.setSpacing(0)
        _wa = QWidgetAction(self.scope_menu)
        _wa.setDefaultWidget(self._scope_pop_body)
        self.scope_menu.addAction(_wa)
        self.opacity_menu = QMenu(self)
        for m in (self.model_menu, self.more_menu, self.plus_menu, self.scope_menu,
                  self.opacity_menu):
            m.setObjectName("AgentPop")
            m.setToolTipsVisible(True)

        # 「更多」⋯：只保留「关于」——两个开关已移到 ＋ 菜单（见下），
        # 「API 设置…」在 ⇄ 模型菜单底部，「清除备份」是输入框上方的常驻按钮
        a = self.more_menu.addAction("关于 Label Agent")
        a.triggered.connect(self.about_requested.emit)

        # ＋ 更多功能（弹层 QSS 隐藏了勾选指示器，开关状态直接写进菜单文字）
        self.act_upload = self.plus_menu.addAction("上传文件 / 图片…")
        self.act_upload.setToolTip("添加图片（发给多模态模型）或小体积文本文件（随消息发给模型）；也可直接粘贴 / 拖入图片")
        self.act_upload.triggered.connect(self._pick_attachments)
        self._plus_sep_upload = self.plus_menu.addSeparator()
        self.act_invoke_skill = self.plus_menu.addAction("调用脚本…")
        self.act_invoke_skill.setToolTip("打开「调用脚本」对话框（脚本树 / 搜索 / 管理 / 调用）")
        self.act_invoke_skill.triggered.connect(self.invoke_skill_requested.emit)
        self.act_save_skill = self.plus_menu.addAction("保存脚本…")
        self.act_save_skill.triggered.connect(self.save_skill_requested.emit)
        self._plus_sep_skill = self.plus_menu.addSeparator()
        self.act_auto_execute = self.plus_menu.addAction("生成脚本后自动执行：开")
        self.act_auto_execute.setCheckable(True)
        self.act_auto_execute.setChecked(True)
        self.act_auto_execute.setToolTip(
            "开启：Work 模式生成的脚本立即执行（关闭后只生成脚本卡，需手动点「执行」）。\n"
            "打招呼、寒暄类消息不会被自动执行，无论此开关状态如何。")
        self.act_auto_execute.toggled.connect(self._on_auto_execute_toggled)
        self.act_auto_attach = self.plus_menu.addAction("自动附带当前图片：开")
        self.act_auto_attach.setCheckable(True)
        self.act_auto_attach.setChecked(True)
        self.act_auto_attach.setToolTip(
            "作用范围为「当前」时，每条消息自动把当前样本的图片以图片形式发给模型（多模态模型可直接看到画面）。\n"
            "「目录全部 / 外部目录」范围图片较多，不会自动附带；需要看图请粘贴截图。")
        self.act_auto_attach.toggled.connect(self._on_auto_attach_toggled)
        self.act_kb_lookup = self.plus_menu.addAction("回答时参考工具手册：开")
        self.act_kb_lookup.setCheckable(True)
        self.act_kb_lookup.setChecked(True)
        self.act_kb_lookup.setToolTip(
            "开启（默认）：直接在对话里问「某功能在哪 / 某按钮有什么用」，系统会自动从工具手册（docs/知识库）"
            "检索相关条目附给模型，回答功能位置 / 按键作用 / 操作步骤。\n"
            "关闭后不再检索工具手册，按普通对话回答。")
        self.act_kb_lookup.toggled.connect(self._on_kb_lookup_toggled)
        # 「清除备份…」「API 设置…」已从 ＋ 菜单移除：前者是输入框上方的常驻按钮，后者在 ⇄ 模型菜单底部

        # 背景不透明度：标题行 + 滑块 + 重置 + 说明
        w = QWidget()
        w.setObjectName("AgentOpacityWidget")
        w.setMouseTracking(True)
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 10)
        v.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl = QLabel("背景不透明度")
        lbl.setObjectName("AgentOpacityLbl")
        lbl.setStyleSheet("background: transparent;")
        row.addWidget(lbl)
        row.addStretch(1)
        self.lbl_opacity = QLabel("100%")
        self.lbl_opacity.setObjectName("AgentOpacityVal")
        self.lbl_opacity.setStyleSheet("background: transparent;")
        row.addWidget(self.lbl_opacity)
        v.addLayout(row)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(self.OPACITY_MIN, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_slider)
        v.addWidget(self.opacity_slider)
        self.btn_opacity_reset = QPushButton("重置 100%")
        self.btn_opacity_reset.setObjectName("AgentOpacityReset")
        self.btn_opacity_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_opacity_reset.clicked.connect(lambda: self.opacity_slider.setValue(100))
        v.addWidget(self.btn_opacity_reset, 0, Qt.AlignmentFlag.AlignRight)
        hint = QLabel("只让底色和对话卡片变透明，文字与按钮保持清晰")
        hint.setObjectName("AgentOpacityHint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        wa = QWidgetAction(self.opacity_menu)
        wa.setDefaultWidget(w)
        self.opacity_menu.addAction(wa)

        # 「创作」：画面比例 / 生成张数（单选，状态写在按钮文字上）
        self.ratio_menu = QMenu(self)
        self._ratio_actions: dict = {}
        for ratio in ("1:1", "3:4", "4:3", "16:9", "9:16", "2:3", "3:2"):
            a = self.ratio_menu.addAction(ratio)
            a.triggered.connect(lambda _=False, r=ratio: self.set_ratio(r, emit=True))
            self._ratio_actions[ratio] = a
        self.count_menu = QMenu(self)
        self._count_actions: dict = {}
        for n in (1, 2, 3, 4):
            a = self.count_menu.addAction(f"{n} 张")
            a.triggered.connect(lambda _=False, k=n: self.set_media_count(k, emit=True))
            self._count_actions[n] = a
        for m in (self.ratio_menu, self.count_menu):
            m.setObjectName("AgentPop")
            m.setToolTipsVisible(True)
        self.btn_ratio.clicked.connect(lambda: self._popup_above(self.ratio_menu, self.btn_ratio))
        self.btn_count.clicked.connect(lambda: self._popup_above(self.count_menu, self.btn_count))
        self.duration_menu = QMenu(self)
        self._duration_actions: dict = {}
        for sec in (5, 10):
            a = self.duration_menu.addAction(f"{sec} 秒")
            a.triggered.connect(lambda _=False, k=sec: self.set_duration(k, emit=True))
            self._duration_actions[sec] = a
        self.duration_menu.setObjectName("AgentPop")
        self.btn_duration.clicked.connect(lambda: self._popup_above(self.duration_menu, self.btn_duration))

    # ---- 「创作」参数 ----
    def set_duration(self, seconds: int, emit: bool = False) -> None:
        """设置视频时长；emit=True 时（用户在菜单里选择）发出 duration_change_requested。"""
        seconds = 10 if int(seconds) >= 8 else 5
        for k, a in getattr(self, "_duration_actions", {}).items():
            a.setText(("✓ " if k == seconds else "    ") + f"{k} 秒")
        self.btn_duration.setText(f"{seconds} 秒 ⌄")
        self.btn_duration.setToolTip(f"视频时长：{seconds} 秒")
        if emit:
            self.duration_change_requested.emit(seconds)

    def set_media_kind(self, kind: str) -> None:
        """「创作」当前生效的模型类型：image 显示「张数」，video 显示「时长」。"""
        video = kind == "video"
        self._media_kind = "video" if video else "image"
        if hasattr(self, "btn_duration"):
            self.btn_duration.setVisible(video and getattr(self, "_mode", "") == "create")
        if hasattr(self, "btn_count"):
            self.btn_count.setVisible(not video and getattr(self, "_mode", "") == "create")
        self.act_upload.setText("上传首帧图…" if video and getattr(self, "_mode", "") == "create"
                                else "上传参考图…" if getattr(self, "_mode", "") == "create"
                                else "上传文件 / 图片…")
        self.input_edit.setPlaceholderText(
            "描述想要的画面…（Ctrl+Enter 生成视频）"
            if video and getattr(self, "_mode", "") == "create" else
            "描述想要的画面…（Ctrl+Enter 生成）" if getattr(self, "_mode", "") == "create"
            else "想聊点什么…（Ctrl+Enter 发送）" if getattr(self, "_mode", "") == "chat"
            else "让 Agent 帮你改点什么…（Ctrl+Enter 发送）")
        _set_placeholder_color(self.input_edit, agent_palette()["dim"])
        if hasattr(self, "btn_model") and getattr(self, "_in_bottom", None) is not None:
            self._fit_model_btn()
    def set_ratio(self, ratio: str, emit: bool = False) -> None:
        """设置画面比例；emit=True 时（用户在菜单里选择）发出 ratio_change_requested。"""
        for r, a in getattr(self, "_ratio_actions", {}).items():
            a.setText(("✓ " if r == ratio else "    ") + r)
        self.btn_ratio.setText(f"{ratio} ⌄")
        self.btn_ratio.setToolTip(f"画面比例：{ratio}")
        if emit:
            self.ratio_change_requested.emit(ratio)

    def set_media_count(self, n: int, emit: bool = False) -> None:
        """设置一次生成的张数；emit=True 时发出 count_change_requested。"""
        n = max(1, min(4, int(n)))
        for k, a in getattr(self, "_count_actions", {}).items():
            a.setText(("✓ " if k == n else "    ") + f"{k} 张")
        self.btn_count.setText(f"{n} 张 ⌄")
        self.btn_count.setToolTip(f"一次生成 {n} 张")
        if emit:
            self.count_change_requested.emit(n)

    # ---- 模型菜单 ----
    def set_model_groups(self, groups: Sequence[Tuple[str, str, Sequence[Tuple[str, str]]]],
                         current_pid: str, current_mid: str,
                         empty_hint: str = "尚未配置模型提供商") -> None:
        """按提供商分组重建「切换模型」菜单：顶部搜索栏 → 分组模型 → 管理模型提供商。

        groups: [(provider_id, provider_name, [(model_id, display_name), ...][, base_url])]；
        当前 (current_pid, current_mid) 对应项前加 ✓。
        empty_hint：没有任何模型时菜单顶部的提示文字（创作模式下由面板换成图像模型的说法）。
        """
        m = self.model_menu
        m.clear()
        # 顶部搜索栏：按厂商名 / 模型 ID / 显示名称即时过滤，回车选中第一个匹配项
        search = QLineEdit()
        search.setObjectName("ModelSearchEdit")
        search.setPlaceholderText("搜索模型…")
        search.setClearButtonEnabled(True)
        search.textChanged.connect(self._apply_model_filter)
        search.returnPressed.connect(self._pick_first_visible_model)
        search.installEventFilter(self)
        self._model_search = search
        search_wrap = QWidget()
        search_wrap.setObjectName("ModelSearchWrap")
        sl = QHBoxLayout(search_wrap)
        sl.setContentsMargins(4, 2, 4, 0)
        sl.setSpacing(6)
        # 无边框简约样式：左侧放大镜 + 占位文字，与菜单背景融为一体
        self._model_search_icon = _IconLabel("search", 14, color_key="dim")
        sl.addWidget(self._model_search_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        sl.addWidget(search, 1)
        wa = QWidgetAction(m)
        wa.setDefaultWidget(search_wrap)
        m.addAction(wa)

        # [(厂商名, 标题 action, [(搜索文本, 模型 action)])]
        self._model_groups_ui: list = []
        shown = 0
        for group in groups:
            pid, pname, models = group[0], group[1], group[2]
            purl = group[3] if len(group) > 3 else ""
            if not models:
                continue
            shown += 1
            # 厂商标题：自绘行「Logo + 名称」（与 API 设置里提供商卡片同款：正文色 + 加粗），
            # 不用 disabled action——那会落进 QMenu::item:disabled 的暗色样式
            wrap = QWidget()
            wrap.setObjectName("ModelGroupHeadWrap")
            wl = QHBoxLayout(wrap)
            wl.setContentsMargins(10, 8, 8, 2)
            wl.setSpacing(7)
            wl.addWidget(make_provider_logo(pid, pname, 16, purl))
            lbl = QLabel(pname)
            lbl.setObjectName("ModelGroupHead")
            wl.addWidget(lbl)
            wl.addStretch(1)
            head = QWidgetAction(m)
            head.setDefaultWidget(wrap)
            m.addAction(head)
            items: list = []
            for mid, disp in models:
                mark = "✓ " if (pid, mid) == (current_pid, current_mid) else "    "
                label = mid if not disp or disp == mid else f"{mid}  ({disp})"
                a = m.addAction(mark + label)
                a.triggered.connect(lambda _=False, p=pid, i=mid: self.model_select_requested.emit(p, i))
                items.append((f"{pname} {pid} {mid} {disp}".lower(), a, pid, mid))
            self._model_groups_ui.append((pname, head, items))
        self._model_empty_hint = None
        if not shown:
            self._model_empty_hint = m.addAction(empty_hint)
            self._model_empty_hint.setEnabled(False)
            self._model_empty_hint.setToolTip("在「管理模型提供商…」中添加")
        self._model_nomatch = m.addAction("无匹配的模型")
        self._model_nomatch.setEnabled(False)
        self._model_sep = m.addSeparator()
        a = m.addAction("管理模型提供商…")
        a.setToolTip("添加 / 编辑模型提供商：地址 / 密钥 / 模型目录")
        a.triggered.connect(self.api_settings_requested.emit)
        # 菜单内动作的固定顺序（搜索栏除外），过滤时按它决定重新插入的位置
        self._model_slots: list = []
        for _p, head, items in self._model_groups_ui:
            self._model_slots.append(head)
            self._model_slots.extend(a for _h, a, _pid, _mid in items)
        for extra in (self._model_empty_hint, self._model_nomatch, self._model_sep):
            if extra is not None:
                self._model_slots.append(extra)
        self._model_slots.append(a)
        self._apply_model_filter("")

    def _sync_model_menu_actions(self, wanted: dict) -> None:
        """按期望可见性把动作从菜单中移除 / 重新插入。

        不能只靠 setVisible + resize：已弹出的 QMenu 不会因动作隐藏而重算条目矩形，
        手动缩小菜单只会让条目按旧位置绘制而互相重叠。removeAction / insertAction 走
        QMenu::actionEvent，菜单会自行重排并缩放。
        """
        m = self.model_menu
        present = set(id(x) for x in m.actions())
        for act in self._model_slots:
            if not wanted.get(id(act), True) and id(act) in present:
                m.removeAction(act)
        pending: list = []
        for act in self._model_slots:
            if not wanted.get(id(act), True):
                continue
            if id(act) in present:
                for p in pending:
                    m.insertAction(act, p)
                pending = []
            else:
                pending.append(act)
        for p in pending:
            m.addAction(p)

    def _apply_model_filter(self, text: str) -> None:
        """按搜索词显示/隐藏分组标题与模型项；空搜索词时全部显示。"""
        q = (text or "").strip().lower()
        wanted: dict = {}
        matched = 0
        for _pname, head, items in getattr(self, "_model_groups_ui", []):
            vis = 0
            for hay, a, _pid, _mid in items:
                ok = (not q) or (q in hay)
                a.setVisible(ok)
                wanted[id(a)] = ok
                vis += 1 if ok else 0
            head.setVisible(vis > 0)
            wanted[id(head)] = vis > 0
            matched += vis
        if getattr(self, "_model_nomatch", None) is not None:
            self._model_nomatch.setVisible(bool(q) and matched == 0)
            wanted[id(self._model_nomatch)] = bool(q) and matched == 0
        if getattr(self, "_model_empty_hint", None) is not None:
            self._model_empty_hint.setVisible(not q)
            wanted[id(self._model_empty_hint)] = not q
        if getattr(self, "_model_slots", None) is not None:
            self._sync_model_menu_actions(wanted)

    def _pick_first_visible_model(self) -> None:
        """回车：选中第一个可见模型。直接发信号而不走 QAction.trigger()——面板槽会重建
        菜单，动作在 triggered 发射途中被销毁会让后续连接收不到。"""
        for _pname, _head, items in getattr(self, "_model_groups_ui", []):
            for _hay, a, pid, mid in items:
                if a.isVisible():
                    self.model_menu.hide()
                    self.model_select_requested.emit(pid, mid)
                    return

    def eventFilter(self, obj, ev):
        # 模型搜索栏：Esc 先清空搜索词，再次 Esc 才关闭菜单
        if obj is getattr(self, "_model_search", None) and ev.type() == QEvent.Type.KeyPress:
            if ev.key() == Qt.Key.Key_Escape:
                if obj.text():
                    obj.clear()
                else:
                    self.model_menu.hide()
                return True
        if obj is getattr(self, "input_card", None) and ev.type() == QEvent.Type.Resize:
            # 窗口 resizeEvent 时卡片还是旧宽度（子布局随后才激活），模型入口宽度要跟卡片自身的 Resize 走。
            # 只对宽度变化响应并加重入保护：fit 改子控件宽度会再次触发布局，否则会在事件过滤器里递归到栈溢出
            if ev.size().width() != getattr(self, "_model_fit_card_w", None) and not getattr(self, "_model_fit_busy", False):
                self._model_fit_busy = True
                try:
                    self._fit_model_btn()
                except Exception:
                    pass   # 事件过滤器里抛异常会让 Qt 绑定层直接中止进程（0xC0000409）
                finally:
                    self._model_fit_busy = False
        # 侧栏悬浮预览：悬停「展开侧栏」按钮 → 浮层展开；离开按钮和侧栏 → 延时收起
        if obj is getattr(self, "btn_sidebar_expand", None) and ev.type() == QEvent.Type.Enter:
            self._peek_timer.stop()
            self._start_sidebar_peek()
        elif obj is getattr(self, "btn_sidebar_expand", None) and ev.type() == QEvent.Type.Leave:
            self._schedule_peek_check()
        elif obj is getattr(self, "sidebar", None) and ev.type() == QEvent.Type.Enter:
            self._peek_timer.stop()
        elif obj is getattr(self, "sidebar", None) and ev.type() == QEvent.Type.Leave:
            self._schedule_peek_check()
        return super().eventFilter(obj, ev)

    def set_model_name(self, name: str, provider: str = "") -> None:
        self.lbl_model_name.setText(name or "未设置模型")
        self._fit_model_btn()
        tip = name or ""
        if name and provider:
            tip = f"提供商：{provider}\n模型：{name}"
        self.lbl_model_name.setToolTip(tip)
        self.btn_model.setToolTip(f"点击切换模型\n当前：{name}" if name else "点击切换模型")

    # ---- 作用范围菜单 ----
    def set_scope_options(self, options: Sequence[Tuple[str, str, str]], current: str) -> None:
        """options: [(key, label, hint)]；按方案稿重建弹层行，当前项显示 ✓。"""
        for row in self._scope_rows:
            self._scope_pop_lay.removeWidget(row)
            row.deleteLater()
        self._scope_rows = []
        self._scope_actions = {}
        for key, label, hint in options:
            row = _ScopePopRow(key, label, hint)
            row.clicked.connect(self._on_scope_row)
            row.setChecked(key == current)
            self._scope_pop_lay.addWidget(row)
            self._scope_rows.append(row)
            self._scope_actions[key] = row

    def _on_scope_row(self, key: str) -> None:
        self.scope_menu.hide()
        self.scope_change_requested.emit(key)

    def set_scope_label(self, label: str, tip: str = "") -> None:
        self.lbl_scope.setText(f"作用范围：{label}")
        self.btn_scope.setToolTip(tip or f"作用范围：{label}")
        self._fit_scope_chip()

    def _fit_scope_chip(self) -> None:
        """QPushButton 自身 sizeHint 不含子布局：按内部布局 sizeHint 固定宽度。"""
        lay = self.btn_scope.layout()
        if lay is None:
            return
        for w in (self.btn_scope, self.lbl_scope):
            w.ensurePolished()
        self.btn_scope.setFixedWidth(lay.sizeHint().width() + 2)

    # ---- 脚本库计数 ----
    def set_skill_count(self, n: int) -> None:
        self.btn_skill_library.set_count(n)

    # ---- 回退徽标 ----
    def set_rollback_count(self, n: int) -> None:
        self.btn_rollback.set_count(int(n))

    # ---- 发送按钮忙态 ----
    def set_send_busy(self, busy: bool) -> None:
        # 忙态用状态位记录（不再依赖按钮文字判断），图标在 上箭头 / 停止 之间切换
        self._send_busy = bool(busy)
        _apply_send_button_icon(self.btn_send, "stop" if busy else "arrow-up", 16,
                                "■" if busy else "↑")
        self.btn_send.setToolTip("停止生成" if busy else "发送（Ctrl+Enter）")
        if not busy and self.isVisible():
            self.input_edit.setFocus()

    # ---- 模式 ----
    def request_mode(self, mode: str) -> None:
        """分段按钮点击入口：同一模式只恢复勾选态，不重复发信号。"""
        if mode == getattr(self, "_mode", None):
            self.set_mode(mode)
            return
        self.mode_change_requested.emit(mode)
        # 控制器若未接受切换（未调用 set_mode），下一拍按真实模式恢复勾选
        QTimer.singleShot(0, self._sync_mode_buttons)

    def _sync_mode_buttons(self) -> None:
        self.set_mode(getattr(self, "_mode", "work"))

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        is_chat = mode == "chat"
        is_create = mode == "create"
        work_only = not (is_chat or is_create)
        self.btn_mode_work.setChecked(work_only)
        self.btn_mode_chat.setChecked(is_chat)
        self.btn_mode_create.setChecked(is_create)
        self.ctx_row.setVisible(work_only)
        self.btn_execute.setVisible(work_only)
        self.btn_rollback.setVisible(work_only)
        self.btn_clear_backup.setVisible(work_only)
        self.btn_skill_library.set_dim(is_chat or is_create)
        # 「创作」：比例 / 张数入口出现；＋ 菜单只保留「上传参考图」，脚本与两个开关隐藏
        self.btn_ratio.setVisible(is_create)
        self.btn_count.setVisible(is_create)
        for a in (self.act_invoke_skill, self.act_save_skill, self._plus_sep_skill,
                  self.act_auto_execute, self.act_auto_attach, self.act_kb_lookup):
            a.setVisible(not is_create)
        # 「回答时参考工具手册」Work / Chat 都可用（问功能位置是 Chat 的常见用法），两模式都显示
        # Chat 是纯对话：「生成脚本后自动执行」「自动附带当前图片」是 Work 专属开关，不在底部显示
        # （用户要求：Chat 模式不出现 Work 才有的信息）；脚本入口保留——调用脚本会自动切到 Work
        for a in (self.act_auto_execute, self.act_auto_attach, self._plus_sep_skill):
            a.setVisible(work_only)
        self.act_upload.setText("上传参考图…" if is_create else "上传文件 / 图片…")
        self.act_upload.setToolTip(
            "添加参考图：以它为基础生成新图（图生图）；也可直接粘贴 / 拖入图片"
            if is_create else
            "添加图片（发给多模态模型）或小体积文本文件（随消息发给模型）；也可直接粘贴 / 拖入图片")
        self.input_edit.setPlaceholderText(
            "描述想要的画面…（Ctrl+Enter 生成）" if is_create
            else "想聊点什么…（Ctrl+Enter 发送）" if is_chat
            else "让 Agent 帮你改点什么…（Ctrl+Enter 发送）")
        _set_placeholder_color(self.input_edit, agent_palette()["dim"])
        # 切换模式后按当前生效的模型类型恢复「张数 / 时长」与占位文字
        self.set_media_kind(getattr(self, "_media_kind", "image"))
        if hasattr(self, "btn_model"):
            self._fit_model_btn()

    # ---- 侧栏折叠 ----
    def set_sidebar_collapsed(self, collapsed: bool, animate: bool = True) -> None:
        self._end_sidebar_peek()
        # 收起状态悬停会直接弹出侧栏预览，不再显示提示文本（用户要求）
        self.btn_sidebar_expand.setToolTip("" if collapsed else "收起侧栏")
        if collapsed == self._sidebar_collapsed:
            return
        self._sidebar_collapsed = collapsed
        target = 0 if collapsed else self.SIDEBAR_W
        if self._sidebar_anim is not None:
            self._sidebar_anim.stop()
            self._sidebar_anim = None
        if animate and self.isVisible():
            anim = QPropertyAnimation(self.sidebar, b"maximumWidth", self)
            anim.setDuration(180)
            anim.setStartValue(self.sidebar.maximumWidth())
            anim.setEndValue(target)
            anim.start()
            self._sidebar_anim = anim
        else:
            self.sidebar.setMaximumWidth(target)

    # ---- 侧栏悬浮预览 ----
    def _on_sidebar_toggle_clicked(self) -> None:
        # 标题栏常驻按钮：收起 / 预览中 → 固定展开；已展开 → 收起
        if self._sidebar_peek or self._sidebar_collapsed:
            self.set_sidebar_collapsed(False)
        else:
            self.set_sidebar_collapsed(True)

    def _sidebar_under_cursor(self) -> bool:
        return self.sidebar.rect().contains(self.sidebar.mapFromGlobal(QCursor.pos()))

    _PEEK_SLIDE_MS = 160

    def _stop_peek_anim(self) -> None:
        anim = getattr(self, "_peek_anim", None)
        if anim is not None:
            self._peek_anim = None
            anim.stop()          # stop 不触发 finished，不会被回调二次收尾
            anim.deleteLater()

    def _start_sidebar_peek(self) -> None:
        """侧栏已收起时，以浮层形式展开：从根布局里临时摘掉侧栏并固定宽度，
        这样对话区保持原有宽度（不被挤窄），侧栏盖在它上面。
        浮层从标题栏下方弹出，标题栏上的侧栏按钮不被遮挡，原地点击即可固定展开。
        出现时从窗口左边缘水平滑入（移出时反向滑出，见 _end_sidebar_peek）。"""
        if self._sidebar_peek or not self._sidebar_collapsed:
            return
        if self._sidebar_anim is not None:
            self._sidebar_anim.stop()
            self._sidebar_anim = None
        # 上一次滑出还没结束就再次悬停：先立即完成收尾，再重新滑入
        if getattr(self, "_peek_anim", None) is not None:
            self._stop_peek_anim()
            self._finish_end_sidebar_peek()
        self._sidebar_peek = True
        self._root_lay.removeWidget(self.sidebar)
        # 浮层卡片有 1px 描边，比内层固定宽度多 2px，避免内层右侧被裁掉
        self.sidebar.setMinimumWidth(self.SIDEBAR_W + 2)
        self.sidebar.setMaximumWidth(self.SIDEBAR_W + 2)
        self._set_sidebar_peek_style(True)
        self.sidebar.raise_()
        if self.isVisible():
            from PySide6.QtCore import QEasingCurve
            self._place_peek_sidebar(at_x=-self.sidebar.width())   # 先整个藏在左边缘外
            anim = QPropertyAnimation(self.sidebar, b"pos", self)
            anim.setDuration(self._PEEK_SLIDE_MS)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.setStartValue(self.sidebar.pos())
            anim.setEndValue(QPoint(self._PEEK_X, self._PEEK_TOP))
            anim.finished.connect(lambda: setattr(self, "_peek_anim", None))
            anim.start()
            self._peek_anim = anim
        else:
            self._place_peek_sidebar()

    # 悬浮预览浮层的几何：从标题栏（44px）下方弹出，左右各留边，底部留白，整体比窗口矮；
    # 不盖住标题栏里的侧栏按钮，鼠标留在原位即可点击固定展开
    _PEEK_X = 6
    _PEEK_TOP = 44
    _PEEK_BOTTOM = 16

    def _place_peek_sidebar(self, at_x: int | None = None) -> None:
        if getattr(self, "_sidebar_peek", False):
            self.sidebar.setGeometry(self._PEEK_X if at_x is None else at_x, self._PEEK_TOP, self.SIDEBAR_W + 2,
                                     max(100, self.height() - self._PEEK_TOP - self._PEEK_BOTTOM))

    def _set_sidebar_peek_style(self, on: bool) -> None:
        self.sidebar.setProperty("peek", bool(on))
        st = self.sidebar.style()
        st.unpolish(self.sidebar); st.polish(self.sidebar)

    def _end_sidebar_peek(self, animate: bool = False) -> None:
        """收回浮层。animate=True（鼠标移开）时先水平滑出左边缘，滑完再做布局收尾；
        固定展开 / 窗口隐藏 / 切换抽屉式时不动画，立即收尾。"""
        if not self._sidebar_peek:
            if getattr(self, "_peek_anim", None) is not None:   # 滑出进行中被打断（固定展开 / 隐藏）
                self._stop_peek_anim()
                self._finish_end_sidebar_peek()
            return
        self._sidebar_peek = False
        self._peek_timer.stop()
        if animate and self.isVisible():
            from PySide6.QtCore import QEasingCurve
            anim = QPropertyAnimation(self.sidebar, b"pos", self)
            anim.setDuration(self._PEEK_SLIDE_MS)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.setStartValue(self.sidebar.pos())
            anim.setEndValue(QPoint(-self.sidebar.width(), self.sidebar.y()))
            anim.finished.connect(self._finish_end_sidebar_peek)
            anim.start()
            self._peek_anim = anim
        else:
            self._stop_peek_anim()
            self._finish_end_sidebar_peek()

    def _finish_end_sidebar_peek(self) -> None:
        self._peek_anim = None
        if getattr(self, "_sidebar_peek", False):
            return   # 滑出途中又被重新悬停：浮层已归 _start_sidebar_peek 管理
        self._set_sidebar_peek_style(False)
        self.sidebar.setMinimumWidth(0)
        self.sidebar.setMaximumWidth(0 if self._sidebar_collapsed else self.SIDEBAR_W)
        self._root_lay.insertWidget(0, self.sidebar)

    def _peek_maybe_end(self) -> None:
        """鼠标离开侧栏按钮 / 侧栏后延时复查：光标既不在按钮上也不在侧栏上才收起浮层。
        用几何位置而不是 underMouse()：浮层在光标下方弹出的瞬间 Qt 可能还没给侧栏发 Enter。"""
        if not self._sidebar_peek:
            return
        btn_pos = self.btn_sidebar_expand.mapFromGlobal(QCursor.pos())
        if self.btn_sidebar_expand.isVisible() and self.btn_sidebar_expand.rect().contains(btn_pos):
            return
        if self._sidebar_under_cursor():
            return
        self._end_sidebar_peek(animate=True)

    def _schedule_peek_check(self) -> None:
        self._peek_timer.start(180)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_peek_anim", None) is None:   # 滑入 / 滑出动画中不改 x，否则会被拉回终点
            self._place_peek_sidebar()

    def hideEvent(self, event) -> None:
        self._end_sidebar_peek()
        super().hideEvent(event)

    # ---- 不透明度 ----
    def set_background_alpha(self, a: float) -> None:
        """设置「背景不透明度」(0.3~1)：只影响底色与对话卡片，重刷 QSS 即时生效。"""
        a = max(0.3, min(1.0, float(a)))
        if abs(getattr(self, "_bg_alpha", 1.0) - a) < 1e-6:
            return
        self._bg_alpha = a
        self.refresh_theme()

    def _on_opacity_slider(self, v: int) -> None:
        self.lbl_opacity.setText(f"{v}%")
        self.opacity_changed.emit(v / 100.0)

    def set_dock_mode(self, on: bool) -> None:
        """同步悬浮式 / 抽屉式状态到按钮图标与提示（不发信号）。"""
        self._dock_mode = bool(on)
        # 抽屉宽度按画布 42% 计算（440～680），画布被 dock 挤窄时可到 440 以下：悬浮式的最小宽 520
        # 会让窗口本体撑出宿主、右侧被裁掉，抽屉式放宽到 360
        self.setMinimumSize(360 if on else 520, 360)
        # 抽屉式宽度有限（440～680px），232px 的侧栏会把会话区挤到只剩两百多像素：
        # 进入抽屉式时自动收起侧栏（左上角「展开」按钮仍可手动展开），
        # 切回悬浮式时恢复用户进入前的侧栏状态
        if on:
            if not getattr(self, "_dock_sidebar_saved", False):
                self._sidebar_before_dock = self._sidebar_collapsed
                self._dock_sidebar_saved = True
            self.set_sidebar_collapsed(True, animate=False)
        elif getattr(self, "_dock_sidebar_saved", False):
            self._dock_sidebar_saved = False
            self.set_sidebar_collapsed(bool(self._sidebar_before_dock), animate=False)
        if not hasattr(self, "btn_dock"):
            return
        # 图标表示「点击后切换到的模式」：当前悬浮式显示抽屉图标，反之亦然
        self.btn_dock.set_kind("float" if on else "dock")
        self.btn_dock.setToolTip("当前：抽屉式窗口（点击切换为悬浮式）" if on
                                 else "当前：悬浮式窗口（点击切换为抽屉式）")
        if hasattr(self, "btn_opacity"):
            self.btn_opacity.setToolTip(
                "背景不透明度（抽屉式下窗口后面是空白画布而非图片，变化不明显；"
                "悬浮式压在图片上时效果最直观）" if on else "背景不透明度")

    def _on_dock_clicked(self) -> None:
        self.set_dock_mode(not self._dock_mode)
        self.dock_mode_changed.emit(self._dock_mode)

    def set_auto_execute(self, on: bool) -> None:
        """同步「生成脚本后自动执行」菜单状态（不发信号）。"""
        if not hasattr(self, "act_auto_execute"):
            return
        self.act_auto_execute.blockSignals(True)
        self.act_auto_execute.setChecked(bool(on))
        self.act_auto_execute.blockSignals(False)
        self.act_auto_execute.setText("生成脚本后自动执行：开" if on else "生成脚本后自动执行：关")

    def _on_auto_execute_toggled(self, on: bool) -> None:
        self.act_auto_execute.setText("生成脚本后自动执行：开" if on else "生成脚本后自动执行：关")
        self.auto_execute_changed.emit(bool(on))

    def set_auto_attach(self, on: bool) -> None:
        """同步「自动附带当前图片」菜单状态（不发信号）。"""
        if not hasattr(self, "act_auto_attach"):
            return
        self.act_auto_attach.blockSignals(True)
        self.act_auto_attach.setChecked(bool(on))
        self.act_auto_attach.blockSignals(False)
        self.act_auto_attach.setText("自动附带当前图片：开" if on else "自动附带当前图片：关")

    def _on_auto_attach_toggled(self, on: bool) -> None:
        self.act_auto_attach.setText("自动附带当前图片：开" if on else "自动附带当前图片：关")
        self.auto_attach_changed.emit(bool(on))

    def set_kb_lookup(self, on: bool) -> None:
        """同步「回答时参考工具手册」菜单状态（不发信号）。"""
        if not hasattr(self, "act_kb_lookup"):
            return
        self.act_kb_lookup.blockSignals(True)
        self.act_kb_lookup.setChecked(bool(on))
        self.act_kb_lookup.blockSignals(False)
        self.act_kb_lookup.setText("回答时参考工具手册：开" if on else "回答时参考工具手册：关")

    def _on_kb_lookup_toggled(self, on: bool) -> None:
        self.act_kb_lookup.setText("回答时参考工具手册：开" if on else "回答时参考工具手册：关")
        self.kb_lookup_changed.emit(bool(on))

    def set_opacity_value(self, v: float) -> None:
        iv = int(round(max(self.OPACITY_MIN, min(100, v * 100))))
        self.opacity_slider.blockSignals(True)
        self.opacity_slider.setValue(iv)
        self.opacity_slider.blockSignals(False)
        self.lbl_opacity.setText(f"{iv}%")

    # ---- 放大 / 还原 ----
    def toggle_maximized(self) -> None:
        self._maximized = not self._maximized
        self.btn_maximize.set_kind("restore" if self._maximized else "maximize")
        self.btn_maximize.setToolTip("还原" if self._maximized else "放大")
        self.maximize_changed.emit(self._maximized)

    @property
    def maximized(self) -> bool:
        return self._maximized

    # ---- 菜单弹出位置 ----
    def _popup_above(self, menu: QMenu, btn: QWidget, dx: int = 0) -> None:
        menu.adjustSize()
        g = btn.mapToGlobal(QPoint(dx, -menu.sizeHint().height() - 6))
        menu.popup(g)

    def _popup_below(self, menu: QMenu, btn: QWidget, dx: int = 0) -> None:
        g = btn.mapToGlobal(QPoint(dx, btn.height() + 6))
        menu.popup(g)

    def _show_model_menu(self) -> None:
        self._popup_above(self.model_menu, self.btn_model, dx=-8)
        # 菜单从按钮上方展开：收起时箭头朝上（提示内容在上方），展开后反转为常规 V
        self._model_chevron.set_kind("chevron")
        # 打开后焦点落在搜索栏，直接敲键盘即可过滤
        search = getattr(self, "_model_search", None)
        if search is not None:
            QTimer.singleShot(0, search.setFocus)

    def _on_model_menu_hidden(self) -> None:
        # 退出时菜单随窗口销毁也会触发 aboutToHide，此时子控件可能已被回收——槽内不能抛异常
        try:
            self._model_chevron.set_kind("chevron_up")
        except RuntimeError:
            pass

    def _show_more_menu(self) -> None:
        self._popup_above(self.more_menu, self.btn_more, dx=0)

    def _show_plus_menu(self) -> None:
        self._popup_above(self.plus_menu, self.btn_plus, dx=-8)

    # ---- 输入框「@」选择标注模型 ----
    def set_model_catalog_provider(self, fn) -> None:
        """注入标注模型目录的提供函数（面板传入，返回 list_models() 的字典列表）；窗口只管 UI。"""
        self._mention_catalog_fn = fn

    def _show_mention_menu(self, target=None) -> None:
        """键入「@」后在光标上方弹出标注模型候选（搜索 / 分组 / 状态），选中后插入 chip。

        target: 接收 chip 的输入框（AgentInputEdit）；None 时为主输入框，用户消息的原位编辑框
        通过 edit_mention_requested 传入自身。"""
        edit = target if target is not None else self.input_edit
        self._mention_target = edit
        fn = getattr(self, "_mention_catalog_fn", None)
        try:
            models = list(fn()) if callable(fn) else []
        except Exception:
            models = []
        old = getattr(self, "_mention_menu", None)
        if old is not None:
            # 每次按最新目录重建（与 ⇄ 模型菜单同样的做法），旧菜单直接销毁
            try:
                old.hide()
                old.deleteLater()
            except RuntimeError:
                pass
        m = QMenu(self)
        m.setObjectName("AgentPop")
        m.setToolTipsVisible(True)
        m.setMinimumWidth(280)
        self._mention_menu = m
        self._mention_picked = False
        edit._mention_popup_open = True
        m.aboutToHide.connect(self._on_mention_hidden)

        # 顶部搜索栏：与 ⇄ 模型菜单同款（放大镜 + 无边框输入框），直接敲键盘过滤
        search = QLineEdit()
        search.setObjectName("ModelSearchEdit")
        search.setPlaceholderText("搜索图像模型…" if self._mode == "create" else "搜索标注模型…")
        search.setClearButtonEnabled(True)
        search.textChanged.connect(self._apply_mention_filter)
        search.returnPressed.connect(self._pick_first_visible_mention)
        search.installEventFilter(self)
        self._mention_search = search
        search_wrap = QWidget()
        search_wrap.setObjectName("ModelSearchWrap")
        sl = QHBoxLayout(search_wrap)
        sl.setContentsMargins(4, 2, 4, 0)
        sl.setSpacing(6)
        sl.addWidget(_IconLabel("search", 14, color_key="dim"), 0, Qt.AlignmentFlag.AlignVCenter)
        sl.addWidget(search, 1)
        wa = QWidgetAction(m)
        wa.setDefaultWidget(search_wrap)
        m.addAction(wa)

        # 按分组（检测 / 分割 / 抠图 / 组合…）列出；权重未下载的置灰并在提示里说明
        self._mention_slots: list = []       # [(标题 action 或 None, 模型 action, 搜索文本)]
        media = getattr(self, "_mode", "") == "create"   # 创作模式：候选是图像 / 视频模型
        groups: dict = {}
        for md in models:
            groups.setdefault(md.get("group") or "其他", []).append(md)
        for gname, items in groups.items():
            wrap = QWidget()
            wrap.setObjectName("ModelGroupHeadWrap")
            wl = QHBoxLayout(wrap)
            wl.setContentsMargins(10, 8, 8, 2)
            head_lbl = QLabel(gname)
            head_lbl.setObjectName("ModelGroupHead")
            wl.addWidget(head_lbl)
            wl.addStretch(1)
            head = QWidgetAction(m)
            head.setDefaultWidget(wrap)
            m.addAction(head)
            for md in items:
                mid, title = md.get("id") or "", md.get("title") or md.get("id") or ""
                media = bool(md.get("media")) or media   # 「创作」模式：图像模型，没有权重 / 加载状态
                if md.get("state"):
                    state = md["state"]
                elif md.get("loaded"):
                    state = "已加载"
                elif md.get("weights_present"):
                    state = "可加载"
                else:
                    state = "权重未下载"
                a = m.addAction(f"{title}  ·  {state}")
                a.setData((mid, title))
                a.setEnabled(bool(md.get("weights_present")) if not media else True)
                if media:
                    a.setToolTip(f"{state}模型：{mid}\n提供商：{gname}")
                else:
                    outs = "/".join(md.get("output_modes") or []) or "-"
                    labels = md.get("labels") or []
                    tip = f"ID: {mid}\n类型: {md.get('model_type') or '-'}　输出: {outs}\n类别 {len(labels)} 个"
                    if not md.get("weights_present"):
                        tip += "\n权重未下载：请先在「AI 标注」面板下载后再选用"
                    a.setToolTip(tip)
                a.triggered.connect(lambda _=False, d=a.data(): self._pick_mention(d))
                self._mention_slots.append((head, a, f"{title} {mid} {gname} {state}".lower()))
        self._mention_nomatch = m.addAction("无匹配的模型")
        self._mention_nomatch.setEnabled(False)
        self._mention_empty = None
        if not models:
            self._mention_empty = m.addAction(
                "没有可用的图像 / 视频模型" if media else "没有可用的标注模型")
            self._mention_empty.setEnabled(False)
            self._mention_empty.setToolTip(
                "请先在「管理模型提供商…」中添加类型为「图像」或「视频」的模型" if media
                else "请先在「AI 标注」面板下载模型权重")
        self._apply_mention_filter("")

        # 弹在光标上方；夹在屏幕可用区域内
        m.adjustSize()
        cur = edit.cursorRect()
        gp = edit.mapToGlobal(cur.center())
        size = m.sizeHint()
        screen = QGuiApplication.screenAt(gp) or QGuiApplication.primaryScreen()
        x, y = gp.x() - 24, gp.y() - size.height() - 8
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left(), min(x, avail.right() - size.width()))
            if y < avail.top():
                y = gp.y() + cur.height() + 8
            y = min(y, avail.bottom() - size.height())
        m.popup(QPoint(x, y))
        QTimer.singleShot(0, search.setFocus)

    def _apply_mention_filter(self, text: str) -> None:
        q = (text or "").strip().lower()
        m = getattr(self, "_mention_menu", None)
        if m is None:
            return
        wanted: dict = {}
        matched = 0
        for head, a, hay in getattr(self, "_mention_slots", []):
            ok = (not q) or (q in hay)
            a.setVisible(ok)
            wanted[id(a)] = ok
            matched += 1 if ok else 0
            if head is not None:
                wanted[id(head)] = wanted.get(id(head), False) or ok
        if getattr(self, "_mention_nomatch", None) is not None:
            self._mention_nomatch.setVisible(bool(q) and matched == 0)
            wanted[id(self._mention_nomatch)] = bool(q) and matched == 0
        if getattr(self, "_mention_empty", None) is not None:
            self._mention_empty.setVisible(not q)
            wanted[id(self._mention_empty)] = not q
        # 与 ⇄ 模型菜单相同：已弹出的 QMenu 不能只 setVisible + resize，必须移除 / 重新插入让其重排
        present = set(id(x) for x in m.actions())
        pending: list = []
        for act in self._mention_all_actions():
            if not wanted.get(id(act), True):
                if id(act) in present:
                    m.removeAction(act)
                continue
            if id(act) in present:
                for p in pending:
                    m.insertAction(act, p)
                pending = []
            else:
                pending.append(act)
        for p in pending:
            m.addAction(p)

    def _mention_all_actions(self) -> list:
        """菜单内（搜索栏除外）动作的固定顺序。"""
        out: list = []
        for head, a, _hay in getattr(self, "_mention_slots", []):
            if head is not None:
                out.append(head)
            out.append(a)
        for extra in (getattr(self, "_mention_nomatch", None), getattr(self, "_mention_empty", None)):
            if extra is not None:
                out.append(extra)
        return out

    def _pick_first_visible_mention(self) -> None:
        m = getattr(self, "_mention_menu", None)
        if m is None:
            return
        for _head, a, _hay in getattr(self, "_mention_slots", []):
            if a.isVisible() and a.isEnabled():
                self._pick_mention(a.data())
                return
        m.hide()

    def _pick_mention(self, data) -> None:
        m = getattr(self, "_mention_menu", None)
        self._mention_picked = True
        if m is not None:
            try:
                m.hide()
            except RuntimeError:
                pass
        mid, title = data if data else ("", "")
        edit = self._mention_target
        edit.insert_model_chip(mid, title)
        edit.setFocus()

    def _on_mention_hidden(self) -> None:
        # 菜单随窗口销毁 / 目标编辑框（用户消息已删除）已回收时也会触发，槽内不能抛异常
        try:
            edit = self._mention_target
            edit._mention_popup_open = False
            if not getattr(self, "_mention_picked", False):
                edit.cancel_mention()
                edit.setFocus()
        except (RuntimeError, AttributeError):
            pass

    def _show_scope_menu(self) -> None:
        self._popup_below(self.scope_menu, self.btn_scope, dx=-6)

    def _show_opacity_menu(self) -> None:
        self.opacity_menu.adjustSize()
        g = self.btn_opacity.mapToGlobal(QPoint(
            self.btn_opacity.width() - self.opacity_menu.sizeHint().width(),
            self.btn_opacity.height() + 6))
        self.opacity_menu.popup(g)

    # ---- 发送 / 停止 ----
    def _on_send_button(self) -> None:
        if getattr(self, "_send_busy", False) or self.btn_send.text() == "■":
            self.stop_requested.emit()
        else:
            self.send_requested.emit()

    # ---- 附件（图片 / 文档 / 文本文件） ----
    def _pick_attachments(self) -> None:
        # 「创作」模式只需要图片（参考图）；其他模式沿用图片 + 文档
        if getattr(self, "_mode", "") == "create":
            files, _ = QFileDialog.getOpenFileNames(
                self, "选择参考图", "", "图片 (*.png *.jpg *.jpeg *.webp *.gif *.bmp)")
            self.add_attachments(files)
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择文件 / 图片",
            "",
            "图片 / 文档 / 文本 (*.png *.jpg *.jpeg *.webp *.gif *.bmp *.docx *.pdf *.xlsx *.pptx "
            "*.txt *.csv *.json *.md *.xml *.yaml *.yml *.log);;所有文件 (*)",
        )
        self.add_attachments(files)

    def add_attachments(self, paths: Sequence[str]) -> None:
        """加入待发送附件：图片显示缩略图，文档显示「图标 + 文件名 + 类型」卡片；
        文件内容在发送时由面板读取并随消息发给模型（文本 / Word / PDF 可读，其它仅告知文件名）。"""
        valid = [os.path.normpath(p) for p in paths if p and os.path.isfile(p)]
        if paths and not valid:
            self.show_toast("所选文件不存在，已忽略", kind="warn")
            return
        self.add_pending_images(valid)

    def add_pending_images(self, paths: Sequence[str]) -> None:
        if self.attach_strip.add_paths(paths):
            self.input_edit.setFocus()

    def pending_images(self) -> List[str]:
        return self.attach_strip.paths()

    def set_pending_images(self, paths: Sequence[str]) -> None:
        self.attach_strip.set_paths(list(paths))

    def clear_pending_images(self) -> None:
        self.attach_strip.set_paths([])

    def _on_attachments_changed(self) -> None:
        # 不要 adjustSize()：它会把输入卡片收缩到最小建议尺寸，导致整张卡片宽度跳变。
        # 附件条自身横向撑满（Expanding），出现 / 消失只改变高度，交给布局自然处理。
        self.input_card.updateGeometry()

    def _open_attachment(self, path: str) -> None:
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    # ---- 最近会话列表 ----
    def set_recent_sessions(self, titles: Sequence[Tuple[str, str]], current_index: int = -1) -> None:
        """titles: [(title, tooltip)]，index 即会话序号。

        current_index：当前正在显示的会话所在行（-1 表示列表里没有），选中以高亮。"""
        self.recent_list.blockSignals(True)
        self.recent_list.clear()
        for i, (title, tip) in enumerate(titles):
            it = QListWidgetItem(title)
            it.setToolTip(tip or title)
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.recent_list.addItem(it)
        if 0 <= current_index < self.recent_list.count():
            self.recent_list.setCurrentRow(current_index)
        self.recent_list.blockSignals(False)
        self._apply_recent_filter(self.search_edit.text())

    def _apply_recent_filter(self, text: str) -> None:
        q = (text or "").strip().lower()
        for i in range(self.recent_list.count()):
            it = self.recent_list.item(i)
            it.setHidden(bool(q) and q not in it.text().lower())

    # ================= 主题 =================
    def refresh_theme(self) -> None:
        p = agent_palette()
        self.setStyleSheet(build_surface_qss(p, getattr(self, "_bg_alpha", 1.0)))
        pop_qss = (
            build_popup_qss(p)
            + f"QWidget#AgentOpacityWidget {{ background: transparent; }}"
            + f"QWidget#AgentOpacityWidget QLabel {{ color: {p['sub']}; font-size: 12px; background: transparent; }}"
            + f"QLabel#AgentOpacityVal {{ color: {p['txt']}; font-weight: 600; }}"
            + f"QLabel#AgentOpacityHint {{ color: {p['dim']}; font-size: 11px; background: transparent; }}"
            + f"QPushButton#AgentOpacityReset {{ background: transparent; border: none; color: {p['accent_txt']}; font-size: 11.5px; padding: 2px 4px; }}"
        )
        for m in (self.model_menu, self.more_menu, self.plus_menu,
                  self.opacity_menu, self.ratio_menu, self.count_menu, self.duration_menu):
            m.setStyleSheet(pop_qss)
        self.scope_menu.setStyleSheet(build_scope_pop_qss(p))
        for row in getattr(self, "_scope_rows", ()):
            row.retheme()
        for w in self._themed:
            try:
                w.retheme()
            except Exception:
                pass
        # 对话区消息（结果卡 / 脚本分区 / 提示行 / 页脚）的自绘图标也随主题重绘
        chat = getattr(self, "chat", None)
        if chat is not None:
            for row in chat.messages():
                content = getattr(row, "content", None)
                fn = getattr(content, "retheme", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        _set_placeholder_color(self.search_edit, p["dim"])
        _set_placeholder_color(self.input_edit, p["dim"])
        # QSS 可能改变模型名的字号，入口宽度需按新字体重算
        if hasattr(self, "btn_model"):
            self._fit_model_btn()
        self.set_mode(getattr(self, "_mode", "work"))
        if hasattr(self, "btn_scope"):
            self._fit_scope_chip()
