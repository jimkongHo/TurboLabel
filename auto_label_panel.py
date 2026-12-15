# -*- coding: utf-8 -*-
"""AI 自动标注 dock 面板（独立实现）。

顶层只导入 PySide6 与标准库；模型管理器实例由主程序注入。
面板按模型 Meta.widgets 动态显隐控件：
    button_run / conf / iou / output_mode / mask_epsilon / prompt_mode /
    class_filter / preserve / sam_hint
"""

import json
import math
import os
import re

from PySide6.QtCore import (Qt, Signal, Slot, QTimer, QSize, QEvent, QRect, QRectF,
                          QPointF, QPoint, QThread)
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QPainter, QPainterPath,
                         QPen, QPalette, QTransform, QGuiApplication)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QDoubleSpinBox, QCheckBox, QProgressBar, QFrame, QLineEdit, QListWidget,
    QListWidgetItem, QDialog, QRadioButton, QButtonGroup, QPlainTextEdit,
    QFileDialog, QMenu, QScrollArea, QSizePolicy,
    QAbstractItemView, QStyledItemDelegate, QStyleOptionViewItem, QStyle,
    QToolButton, QSpinBox,
)
# 提示弹窗统一走 AppMessageBox（app_dialog），本文件里的 QMessageBox 即它
from app_dialog import AppMessageBox as QMessageBox

_SETTINGS_ORG = "TurboLabel"
_SETTINGS_APP = "TurboLabelReview"


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def confirm_model_license(parent, cfg):
    """权重首次下载前的许可确认（开源合规）。

    配置里带 "license_confirm": true 的模型（YOLO 系列，权重 AGPL-3.0）在
    权重尚未下载时弹出确认，展示 license_note；用户取消则不下载。
    权重已就位（用户此前已同意并下载）不再打扰。
    """
    if not cfg or not cfg.get("license_confirm"):
        return True
    if cfg.get("weights_present"):
        return True
    title = cfg.get("title", cfg.get("id", ""))
    note = cfg.get("license_note", "")
    btn = QMessageBox.question(
        parent, "模型权重许可提示",
        f"即将下载模型「{title}」的权重文件。\n\n{note}\n\n"
        "本工具仅提供下载地址，不分发该权重；是否继续下载？",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No)
    return btn == QMessageBox.StandardButton.Yes


def _theme_dialog_bg(dlg):
    """对话框自身主题背景兜底。

    控件自身样式表优先于祖先容器样式：即使祖先（如 dock 视口）存在
    裸声明 transparent 泄漏，对话框背景仍取当前主题窗口色，浅/深均可读。
    """
    try:
        from app_theme import AppTheme
        bg = AppTheme.safe_color("window", "#ffffff")
    except Exception:
        bg = "#ffffff"
    dlg.setStyleSheet(f"QDialog {{ background-color: {bg}; }}")


class _GearButton(QPushButton):
    """齿轮图标按钮（QPainter 矢量绘制，免字体依赖）。

    透明底、无边框；颜色取当前主题 palette（常态 WindowText、悬浮/按下
    Highlight、禁用 Disabled 灰），深浅主题自动跟随，无需刷新钩子。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "QPushButton { background: transparent; border: none; }")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # 尺寸口径对齐「标签列表」搜索栏右侧 ☰（QToolButton 自然 sizeHint）：
        # 外框取参考按钮高度的正方形（☰ 自然宽含字体回退差异，不可靠），
        # 齿轮图形直径=字体高度，与 ☰ 字形视觉大小同口径
        ref = QToolButton()
        ref.setFont(self.font())
        ref.setText("☰")
        side = ref.sizeHint().height()
        self.setFixedSize(side, side)
        ref.deleteLater()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        if not self.isEnabled():
            col = pal.color(QPalette.ColorGroup.Disabled,
                            QPalette.ColorRole.WindowText)
        elif self.isDown() or self.underMouse():
            col = pal.color(QPalette.ColorRole.Highlight)
        else:
            col = pal.color(QPalette.ColorRole.WindowText)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        # 齿轮图形直径=字体高度，与 ☰ 字形视觉大小同口径
        rt = min(QFontMetrics(self.font()).height() / 2.0,
                 min(self.width(), self.height()) / 2.0 - 1.0)
        rb = rt * 0.66
        rh = rt * 0.30
        tw = rt * 0.42
        path = QPainterPath()
        path.addEllipse(QPointF(cx, cy), rb, rb)
        for i in range(8):
            tr = QTransform()
            tr.translate(cx, cy)
            tr.rotate(i * 45.0)
            tooth = QPainterPath()
            tooth.addRect(-tw / 2.0, -rt, tw, rt - rb + tw * 0.5)
            path = path.united(tr.map(tooth))
        hole = QPainterPath()
        hole.addEllipse(QPointF(cx, cy), rh, rh)
        path = path.subtracted(hole)
        p.fillPath(path, col)
        p.end()


def ai_scroll_viewport_style(obj_name: str = "anno_ai_scroll_viewport") -> str:
    """AI 面板滚动视口样式：与 Agent 面板一致的控件级透明。

    Agent 面板视口用裸声明 `background: transparent;`，按 Qt 样式表
    「祖先链优先于应用级主题」的级联规则，后代按钮/输入框全部透明、
    透出边框框架随「面板不透明度」联动的 rgba 背景。AI 面板若只限定
    视口自身（#id 选择器），后代控件会落回全局主题的不透明底色，
    看起来与 Agent 面板不一致。

    这里对视口自身 + 列举的叶级控件类型声明透明，达到与 Agent 裸声明
    相同的按钮/输入框透明效果；同时不波及 QDialog/QMessageBox 等容器
    背景（它们自带不透明主题底色，保证浅/深主题下文字可读）。
    自带样式表的控件（蓝色模型按钮、下拉弹层及其搜索框/列表）不受影响。

    obj_name：样式作用对象的 objectName（默认交互/自动标注 tab 的滚动视口）；
    跟踪标注 tab 不经滚动区、直接挂在 tab 上，传其面板 objectName 复用同一套透明规则。
    """
    vp = f"#{obj_name}"
    leaves = ", ".join(
        f"{vp} {t}" for t in (
            "QPushButton", "QLineEdit", "QTextEdit", "QPlainTextEdit",
            "QComboBox", "QSpinBox", "QDoubleSpinBox", "QProgressBar",
            "QCheckBox", "QRadioButton",
        ))
    return (f"{vp} {{ background: transparent; }}\n"
            f"{leaves} {{ background: transparent; }}")


def _add_restore_hidden_menu(menu, manager):
    """⚙ 菜单的「恢复已移除的模型」子菜单（列被垃圾桶移出列表的内置模型）。"""
    sub = menu.addMenu("恢复已移除的模型")
    hidden = manager.hidden_models() if manager is not None else []
    if not hidden:
        act = sub.addAction("（没有已移除的模型）")
        act.setEnabled(False)
    else:
        for c in hidden:
            act = sub.addAction(c.get("title", c.get("id")))
            act.setData(c.get("config_file"))
            act.setToolTip(c.get("id", ""))
    return sub


def _is_restore_action(sub, chosen):
    return bool(sub is not None and chosen is not None
                and chosen.data() is not None and chosen in sub.actions())


def _paint_svg_icon(painter, zone, name, color, hover=False):
    """在 zone 内居中绘制统一图标库（ui_icons）的 SVG 图标，悬浮时放大 2px。

    返回 False 表示 QtSvg 不可用（图标库返回空图），调用方回退到自绘矢量图形。"""
    try:
        from ui_icons import icon_pixmap
    except Exception:
        return False
    size = max(10, min(zone.width(), zone.height())) + (2 if hover else 0)
    pm = icon_pixmap(name, color, size)
    if pm.isNull():
        return False
    c = zone.center()
    painter.drawPixmap(round(c.x() - size / 2.0), round(c.y() - size / 2.0), pm)
    return True


class _ModelRowDelegate(QStyledItemDelegate):
    """模型行绘制：名称/角标左对齐，收藏星号 + 垃圾桶统一右对齐成列。

    星号 / 垃圾桶取自统一 SVG 细线图标库（ui_icons：star / star-fill / trash，
    与全局按钮图标同风格）；QtSvg 不可用时回退为 QPainter 矢量图形。
    星号悬浮交互：命中区内手型光标 + 主题底色光环 + 星形放大一号；
    已收藏星号实心且金色（浅 #e8a33d / 深 #f5c04e），未收藏描边空心次级色。
    垃圾桶（星号右侧）：点击从列表移除该模型；悬浮变红 + 浅红光环。
    """

    def __init__(self, dd):
        super().__init__(dd.list)
        self._dd = dd

    def paint(self, painter, option, index):
        dd = self._dd
        item = dd.list.item(index.row())
        if not dd._is_model_item(item):
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        star_zone = dd.star_rect(item)
        trash_zone = dd.trash_rect(item)
        t = dd._theme
        # 整行背景（高亮/悬浮/选中）先铺满含图标列，避免文字预留区造成背景缺口
        bg = None
        if opt.backgroundBrush.style() != Qt.BrushStyle.NoBrush:
            bg = opt.backgroundBrush.color()
        elif opt.state & (QStyle.StateFlag.State_MouseOver
                          | QStyle.StateFlag.State_Selected):
            bg = QColor(t["sel"])
        if bg is not None:
            painter.fillRect(option.rect, bg)
        # 名称文字预留 星号+垃圾桶 两列宽，超长标题省略号截断（不越入图标列）
        opt.rect = opt.rect.adjusted(
            0, 0, -(star_zone.width() + trash_zone.width() + 8), 0)
        fm = QFontMetrics(opt.font)
        opt.text = fm.elidedText(opt.text, Qt.TextElideMode.ElideRight,
                                 opt.rect.width())
        # 全局 QSS 下 QStyleSheetStyle 会在 paint 内留下裁剪区，
        # 必须 save/restore 包裹 super，否则后续星号/光环被裁剪掉
        painter.save()
        super().paint(painter, opt, index)
        painter.restore()
        cfg = next((c for c in dd._configs
                    if c.get("config_file") == item.data(Qt.ItemDataRole.UserRole)),
                   {})
        fid = cfg.get("id", "")
        hover_row = dd._hover_row == index.row()
        hover_star = hover_row and dd._hover_zone == "star"
        hover_trash = hover_row and dd._hover_zone == "trash"
        t = dd._theme
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if hover_trash:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["danger_bg"]))
            painter.drawRoundedRect(trash_zone.adjusted(-3, 0, 3, 0), 4, 4)
        trash_color = QColor(t["danger"]) if hover_trash else QColor(t["sub"])
        if not _paint_svg_icon(painter, trash_zone, "trash", trash_color, hover_trash):
            # 回退：矢量垃圾桶——盖沿 + 提手 + 桶身 + 两条竖线（不依赖字体字形）
            tcx, tcy = trash_zone.center().x(), trash_zone.center().y()
            painter.setPen(QPen(trash_color, 1.2, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            half = 4.5 if not hover_trash else 5.0
            painter.drawLine(QPointF(tcx - half, tcy - 3), QPointF(tcx + half, tcy - 3))
            painter.drawLine(QPointF(tcx - 2, tcy - 3), QPointF(tcx - 2, tcy - 5))
            painter.drawLine(QPointF(tcx - 2, tcy - 5), QPointF(tcx + 2, tcy - 5))
            painter.drawLine(QPointF(tcx + 2, tcy - 5), QPointF(tcx + 2, tcy - 3))
            painter.drawRoundedRect(QRectF(tcx - half + 1.5, tcy - 1, half * 2 - 3, 8), 1.5, 1.5)
            painter.drawLine(QPointF(tcx - 1.5, tcy + 1.5), QPointF(tcx - 1.5, tcy + 5))
            painter.drawLine(QPointF(tcx + 1.5, tcy + 1.5), QPointF(tcx + 1.5, tcy + 5))
        if hover_star:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t["accent_bg"]))
            painter.drawRoundedRect(star_zone.adjusted(-3, 0, 3, 0), 4, 4)
        fav = fid in dd._favorites
        star_color = dd._star_brush(fid, hover_star)
        if not _paint_svg_icon(painter, star_zone, "star-fill" if fav else "star",
                               star_color, hover_star):
            # 回退：矢量五角星（收藏=实心，未收藏=描边空心；悬浮放大一号）
            cx = star_zone.center().x() + 0.5
            cy = star_zone.center().y() + 0.5
            r = (min(star_zone.width(), star_zone.height()) / 2.0 - 2.0) + (
                1.0 if hover_star else 0.0)
            path = QPainterPath()
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = r if k % 2 == 0 else r * 0.45
                px = cx + rad * math.cos(ang)
                py = cy + rad * math.sin(ang)
                if k == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            path.closeSubpath()
            if fav:
                painter.fillPath(path, star_color)
            else:
                painter.setPen(QPen(star_color, 1.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
        painter.restore()


class _ModelDropdown(QFrame):
    """可搜索模型下拉弹层：顶部「加载自定义模型」入口，分组显示，角标标示 已加载✓ / 未下载⬇。

    收藏：每个模型行末尾 ☆/★ 星号，点击星号收藏/取消（不触发加载），
    收藏模型在顶部「收藏模型」分组置顶展示；当前选中模型整行高亮。
    移除：星号右侧的垃圾桶图标，点击发出 removeRequested(config_file)，
    由面板决定是取消登记（自定义模型）还是隐藏（内置模型，可恢复）。
    """
    modelSelected = Signal(str)
    customRequested = Signal()
    favoritesChanged = Signal(list)
    removeRequested = Signal(str)
    _CUSTOM_SENTINEL = "__custom__"
    _FAV_GROUP = "收藏模型"
    _ICON_W = 22      # 星号/垃圾桶单列宽（矢量图形，不依赖字体字形）
    _ICON_GAP = 2     # 两列间距
    _EDGE = 6         # 距视口右缘留白

    def __init__(self, parent=None, allow_types=None, exclude_types=None):
        """allow_types / exclude_types：按 model_type 分流模型列表（类别隔离）。

        交互标注 tab 只允许交互分割（allow_types=SEG_TYPES）；自动标注/跟踪
        tab 排除交互分割（exclude_types=SEG_TYPES）。收藏分组随过滤后的列表
        自然收敛，无需单独维护。None 表示不过滤。
        """
        super().__init__(parent, Qt.WindowType.Popup)
        self._allow_types = set(allow_types) if allow_types else None
        self._exclude_types = set(exclude_types) if exclude_types else None
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索模型…")
        self.search.textChanged.connect(self._apply_filter)
        self.list = QListWidget()
        self.list.setMinimumWidth(320)
        # 初始默认高度（自然 sizeHint × 4/3）；弹层打开时由 popup_below
        # 按半屏自适应重算覆盖
        self.list.setFixedHeight(round(self.list.sizeHint().height() * 4 / 3))
        self.list.itemClicked.connect(self._on_item_clicked)
        self.list.setItemDelegate(_ModelRowDelegate(self))
        self.list.viewport().installEventFilter(self)
        self.list.setMouseTracking(True)
        lay.addWidget(self.search)
        lay.addWidget(self.list)
        self._configs = []
        self._loaded_file = ""
        self._current_file = ""
        self._favorites = []
        self._current_item = None
        self._hover_row = -1
        self._hover_zone = ""     # "" / "star" / "trash"
        self._theme = {}
        self._dark = False

    def _is_model_item(self, item):
        if item is None:
            return False
        data = item.data(Qt.ItemDataRole.UserRole)
        kind = item.data(Qt.ItemDataRole.UserRole + 1)
        return kind is None and bool(data) and data != self._CUSTOM_SENTINEL

    def _icon_zone(self, item, inset):
        """视口右缘右对齐的图标列（含留白）；inset 为距最右列的偏移。

        注意不能锚定 visualItemRect().right()：长标题会使 item 矩形宽于
        视口，图标会被画到视口外看不见。
        """
        rect = self.list.visualItemRect(item)
        right = self.list.viewport().width() - self._EDGE - inset
        zone = QRect(right - self._ICON_W, rect.top() + 2,
                     self._ICON_W, rect.height() - 4)
        zone.setRight(right)   # 右留白（QRect 右边界含端点）
        return zone

    def trash_rect(self, item):
        """垃圾桶列：最右。"""
        return self._icon_zone(item, 0)

    def star_rect(self, item):
        """星号列：垃圾桶左侧。"""
        return self._icon_zone(item, self._ICON_W + self._ICON_GAP)

    def _zone_at(self, item, pos):
        """pos 命中的图标列名；模型行以外或命中空白返回 ""。"""
        if not self._is_model_item(item):
            return ""
        if self.trash_rect(item).contains(pos):
            return "trash"
        if self.star_rect(item).contains(pos):
            return "star"
        return ""

    def _star_brush(self, fid, hover=False):
        t = self._theme or {"sub": "#5f6368", "accent": "#1a56c4"}
        if fid in self._favorites:
            if hover:
                return QColor("#ffcf5e")
            return QColor("#f5c04e" if self._dark else "#e8a33d")
        return QColor(t["accent"] if hover else t["sub"])

    def set_data(self, configs, loaded_file, current_file=None):
        cfgs = list(configs or [])
        if self._allow_types is not None:
            cfgs = [c for c in cfgs
                    if c.get("model_type") in self._allow_types]
        if self._exclude_types:
            cfgs = [c for c in cfgs
                    if c.get("model_type") not in self._exclude_types]
        self._configs = cfgs
        self._loaded_file = loaded_file or ""
        # 高亮对象与「已加载✓」角标分离：启动预览/失败态也高亮当前选择，但不标✓
        self._current_file = current_file or self._loaded_file
        self._rebuild()

    def set_favorites(self, ids):
        self._favorites = [i for i in (ids or []) if isinstance(i, str)]
        self._rebuild()

    def eventFilter(self, obj, ev):
        """图标列交互：命中区点击=收藏切换 / 从列表移除（均不触发加载）；
        悬浮=手型光标+光环重绘。"""
        if obj is self.list.viewport():
            et = ev.type()
            if et == QEvent.Type.MouseButtonPress and \
                    ev.button() == Qt.MouseButton.LeftButton:
                pos = ev.position().toPoint()
                idx = self.list.indexAt(pos)
                item = self.list.item(idx.row()) if idx.isValid() else None
                zone = self._zone_at(item, pos)
                if zone == "star":
                    self._toggle_favorite(item.data(Qt.ItemDataRole.UserRole))
                    return True
                if zone == "trash":
                    self.removeRequested.emit(
                        item.data(Qt.ItemDataRole.UserRole))
                    return True
            elif et == QEvent.Type.MouseMove:
                pos = ev.position().toPoint()
                idx = self.list.indexAt(pos)
                item = self.list.item(idx.row()) if idx.isValid() else None
                row = idx.row() if idx.isValid() else -1
                zone = self._zone_at(item, pos)
                if (row, zone) != (self._hover_row, self._hover_zone):
                    self._hover_row, self._hover_zone = row, zone
                    self.list.viewport().setCursor(
                        Qt.CursorShape.PointingHandCursor if zone
                        else Qt.CursorShape.ArrowCursor)
                    self.list.viewport().update()
            elif et == QEvent.Type.Leave:
                self._reset_hover()
        return super().eventFilter(obj, ev)

    def _reset_hover(self):
        if self._hover_row != -1 or self._hover_zone:
            self._hover_row, self._hover_zone = -1, ""
            self.list.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.list.viewport().update()

    def _toggle_favorite(self, cfg_file):
        cfg = next((c for c in self._configs
                    if c.get("config_file") == cfg_file), None)
        if cfg is None:
            return
        fid = cfg.get("id", "")
        favs = list(self._favorites)
        if fid in favs:
            favs.remove(fid)
        else:
            favs.append(fid)
        self._favorites = favs
        self.favoritesChanged.emit(list(favs))
        self._rebuild()   # 保持弹层打开与搜索词，仅刷新星号/收藏分组

    def _apply_theme(self):
        """按当前深/浅主题取弹层配色（与 app_theme 同一检测口径）。

        弹层是独立 Popup，不继承主窗口样式表的全部规则，故显式指定
        背景/文字/选中色，避免浅色主题下文字发灰看不清。
        """
        try:
            from app_theme import AppTheme
            dark = bool(AppTheme.is_dark_mode())
        except Exception:
            dark = self.list.palette().color(
                self.list.palette().ColorRole.Base).lightness() < 128
        if dark:
            t = {"bg": "#252a31", "fg": "#e6e6e6", "sub": "#9aa0a6",
                 "accent": "#8ab4f8", "accent_bg": "#2b3a55", "sel": "#3a4a63",
                 "danger": "#f28b82", "danger_bg": "#4a2b2b"}
        else:
            t = {"bg": "#ffffff", "fg": "#1f2328", "sub": "#5f6368",
                 "accent": "#1a56c4", "accent_bg": "#e8f0fe", "sel": "#dce8fb",
                 "danger": "#d93025", "danger_bg": "#fdecea"}
        self._theme = t
        self._dark = bool(dark)
        self.setStyleSheet(f"background: {t['bg']};")
        self.search.setStyleSheet(
            f"QLineEdit {{ background: {t['bg']}; color: {t['fg']};"
            f" border: 1px solid {t['sub']}; border-radius: 3px; padding: 4px; }}")
        self.list.setStyleSheet(
            f"QListWidget {{ background: {t['bg']}; color: {t['fg']};"
            f" border: none; outline: none; }}"
            f"QListWidget::item {{ padding: 4px 6px; }}"
            f"QListWidget::item:selected {{ background: {t['sel']}; color: {t['fg']}; }}"
            f"QListWidget::item:hover {{ background: {t['sel']}; }}")

    def _rebuild(self):
        self._apply_theme()
        t = self._theme
        self.list.clear()
        self._reset_hover()
        # 顶部固定入口：加载自定义模型（加粗加大 + 主题色 + 底色条，不参与搜索过滤）
        custom_item = QListWidgetItem("＋ 加载自定义模型…")
        custom_item.setData(Qt.ItemDataRole.UserRole, self._CUSTOM_SENTINEL)
        custom_item.setForeground(QColor(t["accent"]))
        custom_item.setBackground(QColor(t["accent_bg"]))
        cf = QFont(self.list.font())
        if cf.pointSize() > 0:
            cf.setPointSize(cf.pointSize() + 2)
        else:
            cf.setPixelSize((cf.pixelSize() or 12) + 3)
        cf.setBold(True)
        custom_item.setFont(cf)
        custom_item.setSizeHint(QSize(0, 32))
        custom_item.setToolTip("选择自训 ONNX 权重或 model.json 配置")
        self.list.addItem(custom_item)
        groups = {}
        fav_cfgs = []
        for fid in self._favorites:
            c = next((c for c in self._configs if c.get("id") == fid), None)
            if c is not None:
                fav_cfgs.append(c)
        if fav_cfgs:
            groups[self._FAV_GROUP] = fav_cfgs
        for cfg in self._configs:
            groups.setdefault(cfg.get("group", "其他"), []).append(cfg)
        self._current_item = None
        for group, items in groups.items():
            # 每个分组前插一行空行，分隔各部分
            spacer = QListWidgetItem("")
            spacer.setFlags(Qt.ItemFlag.NoItemFlags)
            spacer.setData(Qt.ItemDataRole.UserRole + 1, "spacer")
            spacer.setSizeHint(QSize(0, 8))
            self.list.addItem(spacer)
            header = QListWidgetItem(f"── {group} ──")
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            header.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            header.setForeground(QColor(t["sub"]))
            header.setData(Qt.ItemDataRole.UserRole + 1, "header")
            self.list.addItem(header)
            for cfg in items:
                mark = ""
                if cfg.get("config_file") == self._loaded_file:
                    mark = "  ✓"
                elif not cfg.get("weights_present"):
                    mark = "  ⬇"
                text = f"{cfg.get('title', cfg.get('id'))}{mark}"
                item = QListWidgetItem(text)
                item.setForeground(QColor(t["fg"]))
                item.setData(Qt.ItemDataRole.UserRole, cfg.get("config_file"))
                license_note = cfg.get("license_note", "")
                item.setToolTip(
                    f"{cfg.get('id', '')}\n点击名称加载模型；点击星号收藏/取消收藏；"
                    f"点击垃圾桶从列表移除"
                    + (f"\n\n许可：{license_note}" if license_note else ""))
                if cfg.get("config_file") == self._current_file:
                    # 当前选中模型：整行主题选中色高亮 + 加粗
                    item.setBackground(QColor(t["sel"]))
                    f = QFont(item.font())
                    f.setBold(True)
                    item.setFont(f)
                    self._current_item = item
                self.list.addItem(item)
        self._apply_filter(self.search.text())

    def _apply_filter(self, text):
        text = (text or "").strip().lower()
        for i in range(self.list.count()):
            item = self.list.item(i)
            cfg_file = item.data(Qt.ItemDataRole.UserRole)
            if cfg_file is None:  # 分组头：有可见子项才显示
                continue
            if cfg_file == self._CUSTOM_SENTINEL:  # 自定义入口始终可见
                continue
            cfg = next((c for c in self._configs
                        if c.get("config_file") == cfg_file), {})
            hay = " ".join(str(cfg.get(k, "")) for k in
                           ("title", "id", "group")).lower()
            if cfg.get("id") in self._favorites:
                hay += " " + self._FAV_GROUP.lower()
            item.setHidden(bool(text) and text not in hay)
        # 分组头/空行跟随子项显隐（空行归属于其后的分组头）
        pending = []          # 上一分组的头（+其前空行），待用其子项可见性裁决
        pre_spacer = None     # 下一分组头前的空行
        header_has_visible = False
        for i in range(self.list.count()):
            item = self.list.item(i)
            kind = item.data(Qt.ItemDataRole.UserRole + 1)
            data = item.data(Qt.ItemDataRole.UserRole)
            if kind == "header":
                for h in pending:
                    h.setHidden(not header_has_visible)
                pending = ([pre_spacer] if pre_spacer is not None else []) + [item]
                pre_spacer = None
                header_has_visible = False
            elif kind == "spacer":
                pre_spacer = item
            elif data != self._CUSTOM_SENTINEL and not item.isHidden():
                header_has_visible = True
        for h in pending:
            h.setHidden(not header_has_visible)

    def _on_item_clicked(self, item):
        cfg_file = item.data(Qt.ItemDataRole.UserRole)
        if cfg_file == self._CUSTOM_SENTINEL:
            self.hide()
            self.customRequested.emit()
        elif cfg_file:
            self.modelSelected.emit(cfg_file)
            self.hide()

    def _popup_bounds(self, anchor, avail):
        """弹层可活动的边界：锚点所在主窗口(frameGeometry) 与屏幕可用区域的交集。

        与 ⚙ 菜单（QMenu.exec 自带屏幕内收缩）口径一致：弹层始终收在工具
        界面内，不越过窗口右/下缘被裁掉。窗口过窄放不下弹层最小宽度、
        或窗口不在该屏幕内时，退回整屏可用区域。
        """
        try:
            inter = anchor.window().frameGeometry().intersected(avail)
        except Exception:
            return avail
        need_w = max(self.sizeHint().width(), self.list.minimumWidth() + 12)
        if inter.width() >= need_w and inter.height() >= 200:
            return inter
        return avail

    def popup_below(self, anchor):
        self._rebuild()
        self.search.clear()
        # 半屏自适应：弹层总高≈可用边界高度×1/2（每次打开查询一次几何，
        # 微秒级开销；QListWidget 虚拟化只绘可视行，无推理链路影响）。
        # 优先锚点下方；下方放不下翻转到上方；两侧都不足时取较大侧并 clamp，
        # 列表下限保留旧自然口径 192px。横向按边界左对齐收缩，不再伸出窗口。
        gpos = anchor.mapToGlobal(anchor.rect().bottomLeft())
        scr = QGuiApplication.screenAt(gpos) or QGuiApplication.primaryScreen()
        bounds = self._popup_bounds(anchor, scr.availableGeometry())
        # 装饰高=弹层 sizeHint - 列表当前实际高（setFixedHeight 只改 min/max
        # 不改 sizeHint，故不能用 list.sizeHint() 差值）
        chrome = self.sizeHint().height() - self.list.height()
        target = round(bounds.height() * 0.5)
        below = bounds.bottom() - gpos.y() + 1
        above = anchor.mapToGlobal(anchor.rect().topLeft()).y() - bounds.top()
        if target <= below:
            h, pos = target, gpos
        elif target <= above:
            h = target
            pos = QPoint(gpos.x(), gpos.y() - anchor.height() - target)
        else:
            h = max(below, above, 192 + chrome)
            if below >= above:
                pos = gpos
            else:
                pos = QPoint(gpos.x(), gpos.y() - anchor.height() - h)
        self.list.setFixedHeight(max(192, h - chrome))
        self.adjustSize()
        self.move(pos)
        self.show()
        # 横向/纵向收缩必须在 show() 之后按真实 frameGeometry 计算：平台可能给
        # 弹层附加边框，显示前的 frameGeometry 不含它（离屏差 2px）。同一轮
        # 事件循环内先显示再移动，不会闪烁。弹层比边界还宽（极窄窗口）时压到
        # 边界宽；否则保持自然宽并整体左移到边界内（QMenu 同款收缩），保证
        # 右侧 ✓/⬇ 角标与收藏星号可见。
        fg = self.frameGeometry()
        if fg.width() > bounds.width():
            self.setFixedWidth(max(1, self.width() - (fg.width() - bounds.width())))
            fg = self.frameGeometry()
        pos.setX(min(max(bounds.left(), pos.x()), bounds.right() - fg.width() + 1))
        pos.setY(min(max(bounds.top(), pos.y()), bounds.bottom() - fg.height() + 1))
        self.move(pos)
        self.search.setFocus()
        if self._current_item is not None:
            self.list.scrollToItem(
                self._current_item,
                QAbstractItemView.ScrollHint.PositionAtCenter)


class _ClassFilterDialog(QDialog):
    """类别过滤：勾选放行的类别（全不勾=全放行）。"""

    def __init__(self, labels, enabled, parent=None):
        super().__init__(parent)
        _theme_dialog_bg(self)
        self.setWindowTitle("类别过滤")
        self.resize(300, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("勾选要保留的类别（不勾选任何项 = 全部保留）："))
        self.list = QListWidget()
        for name in labels:
            item = QListWidgetItem(str(name))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked
                               if (not enabled or name in enabled)
                               else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        btn_all = QPushButton("全选")
        btn_none = QPushButton("全不选")
        btn_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        btn_none.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        row.addWidget(btn_all)
        row.addWidget(btn_none)
        row.addStretch()
        lay.addLayout(row)
        btns = QHBoxLayout()
        ok = QPushButton("确定")
        cancel = QPushButton("取消")
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

    def _set_all(self, state):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)

    def enabled_names(self):
        names = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                names.append(item.text())
        labels_total = self.list.count()
        # 全选等价于不过滤
        return [] if len(names) == labels_total else names


class _CustomModelDialog(QDialog):
    """加载自定义模型：选 ONNX（填名称+类别表）、SAM2 模型文件夹或 model.json。"""

    def __init__(self, parent=None, manager=None):
        super().__init__(parent)
        # 类别同源比对需 manager.models_dir 定位已下载内置权重；
        # 显式传入优先，兼容仅传 parent（面板）时从其取 manager
        self.manager = manager if manager is not None else getattr(parent, "manager", None)
        _theme_dialog_bg(self)
        self.setWindowTitle("加载自定义模型")
        self.resize(420, 460)
        self.result_config = None
        self._task_hint = None       # 任务类型自动识别提示（手动改下拉即撤销）
        self._labels_hint = ""       # 类别推断提示
        self._auto_switching = False  # 程序自动切换任务类型时不清提示
        lay = QVBoxLayout(self)
        self.mode_group = QButtonGroup(self)
        rb_onnx = QRadioButton("选择 ONNX 权重文件（自训 YOLO 推荐）")
        rb_json = QRadioButton("选择 model.json 配置文件")
        rb_onnx.setChecked(True)
        self.mode_group.addButton(rb_onnx, 0)
        self.mode_group.addButton(rb_json, 1)
        lay.addWidget(rb_onnx)
        lay.addWidget(rb_json)
        rb_onnx.toggled.connect(self._sync_mode)

        # --- ONNX 模式字段 ---
        self.onnx_fields = QWidget()
        fl = QVBoxLayout(self.onnx_fields)
        fl.setContentsMargins(0, 0, 0, 0)
        self.onnx_main_row = QWidget()
        row = QHBoxLayout(self.onnx_main_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.ed_path = QLineEdit()
        self.ed_path.setPlaceholderText("选择 .onnx 文件…")
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(self._browse_onnx)
        row.addWidget(self.ed_path, 1)
        row.addWidget(btn_browse)
        fl.addWidget(self.onnx_main_row)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("显示名："))
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("例如：缺陷检测 v3")
        row2.addWidget(self.ed_name, 1)
        fl.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("任务类型："))
        self.cmb_task = QComboBox()
        self.cmb_task.addItem("目标检测（矩形）", "yolo_det")
        self.cmb_task.addItem("实例分割（多边形）", "yolo_seg")
        self.cmb_task.addItem("旋转框检测（旋转矩形）", "yolo_obb")
        self.cmb_task.setItemData(
            2, "旋转框 OBB 权重（YOLO26 -obb / -text 等）：输出旋转矩形，可切换为矩形/多边形",
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_task.addItem("前景抠图（RMBG/BiRefNet，多边形）", "matting")
        self.cmb_task.addItem("检测+SAM2 组合分割（多边形）", "yolo_sam2")
        self.cmb_task.setItemData(
            4, "检测框可任选 YOLO ONNX；SAM2 默认复用工具已加载实例，可选双路径覆盖",
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_task.addItem("SAM2 交互分割（F1/F3）", "sam2")
        self.cmb_task.setItemData(
            5, "选择包含 encoder/decoder ONNX 的模型文件夹；加载后供 F1/F3 交互使用",
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_task.currentIndexChanged.connect(self._sync_task)
        row3.addWidget(self.cmb_task, 1)
        self.chk_e2e = QCheckBox("end2end 输出（YOLO26/v10 勾选）")
        row3.addWidget(self.chk_e2e)
        fl.addLayout(row3)
        self.labels_block = QWidget()
        lb = QVBoxLayout(self.labels_block)
        lb.setContentsMargins(0, 0, 0, 0)
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("类别表（每行一个，顺序与训练一致）："))
        self.btn_auto_labels = QPushButton("自动导入类别")
        self.btn_auto_labels.setToolTip(
            "内置同源权重自动带出完整类别表；按输出通道推断 COCO 80 类；"
            "自训模型请手动填写或从 txt 导入")
        self.btn_auto_labels.clicked.connect(lambda: self._auto_labels(force=True))
        row4.addWidget(self.btn_auto_labels)
        btn_txt = QPushButton("从 txt 导入…")
        btn_txt.clicked.connect(self._import_txt)
        row4.addStretch()
        row4.addWidget(btn_txt)
        lb.addLayout(row4)
        self.lbl_labels_hint = QLabel("")
        self.lbl_labels_hint.setWordWrap(True)
        self.lbl_labels_hint.setStyleSheet("color: palette(mid);")
        lb.addWidget(self.lbl_labels_hint)
        self.ed_labels = QPlainTextEdit()
        self.ed_labels.setPlaceholderText("person\ncar\n…")
        lb.addWidget(self.ed_labels, 1)
        fl.addWidget(self.labels_block, 1)

        # --- SAM2 模型文件夹（sam2 任务：整目录加载，自动识别 encoder/decoder） ---
        self.sam2_dir_fields = QWidget()
        sdl = QVBoxLayout(self.sam2_dir_fields)
        sdl.setContentsMargins(0, 0, 0, 0)
        sdl.addWidget(QLabel("SAM2 模型文件夹（需包含 encoder 与 decoder 的 .onnx）："))
        rdir = QHBoxLayout()
        self.ed_sam_dir = QLineEdit()
        self.ed_sam_dir.setPlaceholderText("选择 SAM2 模型文件夹…")
        btn_sam_dir = QPushButton("浏览…")
        btn_sam_dir.clicked.connect(self._browse_sam_dir)
        rdir.addWidget(self.ed_sam_dir, 1)
        rdir.addWidget(btn_sam_dir)
        sdl.addLayout(rdir)
        fl.addWidget(self.sam2_dir_fields)
        self.sam2_dir_fields.setVisible(False)

        # --- SAM2 双路径（仅 yolo_sam2 可选覆盖，留空=共享 SAM2） ---
        self.sam2_fields = QWidget()
        sl = QVBoxLayout(self.sam2_fields)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("SAM2 覆盖权重（可选，留空复用共享 SAM2）："))
        re_row = QHBoxLayout()
        self.ed_enc = QLineEdit()
        self.ed_enc.setPlaceholderText("sam2 *.encoder.onnx…")
        btn_enc = QPushButton("浏览…")
        btn_enc.clicked.connect(self._browse_enc)
        re_row.addWidget(self.ed_enc, 1)
        re_row.addWidget(btn_enc)
        sl.addLayout(re_row)
        rd_row = QHBoxLayout()
        self.ed_dec = QLineEdit()
        self.ed_dec.setPlaceholderText("sam2 *.decoder.onnx…")
        btn_dec = QPushButton("浏览…")
        btn_dec.clicked.connect(self._browse_dec)
        rd_row.addWidget(self.ed_dec, 1)
        rd_row.addWidget(btn_dec)
        sl.addLayout(rd_row)
        fl.addWidget(self.sam2_fields)
        self.sam2_fields.setVisible(False)
        lay.addWidget(self.onnx_fields, 1)

        # --- JSON 模式字段 ---
        self.json_fields = QWidget()
        jl = QHBoxLayout(self.json_fields)
        jl.setContentsMargins(0, 0, 0, 0)
        self.ed_json = QLineEdit()
        self.ed_json.setPlaceholderText("选择 model.json…")
        btn_json = QPushButton("浏览…")
        btn_json.clicked.connect(self._browse_json)
        jl.addWidget(self.ed_json, 1)
        jl.addWidget(btn_json)
        lay.addWidget(self.json_fields)
        self.json_fields.setVisible(False)

        btns = QHBoxLayout()
        ok = QPushButton("加载")
        cancel = QPushButton("取消")
        ok.clicked.connect(self._on_ok)
        cancel.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

    def _sync_mode(self, onnx_on):
        self.onnx_fields.setVisible(onnx_on)
        self.json_fields.setVisible(not onnx_on)

    def _sync_task(self):
        if not self._auto_switching and self._task_hint:
            # 手动改任务类型：撤销自动识别提示（下拉始终可手动改）
            self._task_hint = None
            self._update_hint()
        task = self.cmb_task.currentData()
        self.chk_e2e.setVisible(task not in ("matting", "sam2"))
        self.onnx_main_row.setVisible(task != "sam2")
        self.labels_block.setVisible(task != "sam2")
        self.sam2_dir_fields.setVisible(task == "sam2")
        self.sam2_fields.setVisible(task == "yolo_sam2")
        if task == "matting":
            self.ed_labels.setPlaceholderText("可留空（默认 foreground）")
        else:
            self.ed_labels.setPlaceholderText("person\ncar\n…")
        if task in ("yolo_det", "yolo_seg", "yolo_obb", "yolo_sam2"):
            self._auto_labels()

    def _browse_onnx(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "选择 ONNX 权重", "", "ONNX 模型 (*.onnx)")
        if p:
            self.ed_path.setText(p)
            base = os.path.basename(p).lower()
            decided = False
            # 文件名特征快速通道（免建会话）：RMBG/BiRefNet 抠图、SAM2 encoder
            if re.search(r"rmbg|birefnet|matting", base):
                idx = self.cmb_task.findData("matting")
                if idx >= 0:
                    self.cmb_task.setCurrentIndex(idx)
                decided = True
            elif re.search(r"sam2.*encoder|encoder.*sam2", base):
                idx = self.cmb_task.findData("sam2")
                if idx >= 0:
                    self.cmb_task.setCurrentIndex(idx)
                # SAM2 走文件夹口径：取所选 encoder 的所在目录并自动带出模型名
                self._apply_sam_dir(os.path.dirname(os.path.abspath(p)))
                decided = True
            if not self.ed_name.text().strip():
                self.ed_name.setText(os.path.splitext(os.path.basename(p))[0])
            if not decided:
                # 解析元数据/输出签名自动切换任务类型（仅提示，仍可手动改）
                self._auto_task(p)
            # 选中权重后自动导入类别（仅类别表为空时，不覆盖手动内容）
            self._auto_labels()

    def _update_hint(self):
        """合并任务识别提示与类别推断提示到同一行提示标签。"""
        lbl = getattr(self, "lbl_labels_hint", None)
        if lbl is None:
            return
        parts = [p for p in (self._task_hint, self._labels_hint) if p]
        lbl.setText("\n".join(parts))

    def _probe_onnx(self, path):
        """选权重后一次性解析 ONNX：元数据+输入输出签名 → 任务类型/end2end/类别线索。

        结果按 (路径,大小,mtime) 缓存，任务自动切换、类别推断与确认前探针
        共用，同一文件只建一次推理会话。
        """
        key = (os.path.abspath(path), os.path.getsize(path),
               os.path.getmtime(path))
        if getattr(self, "_probe_cache_key", None) == key:
            return self._probe_cache
        info = {"err": None, "task": None, "task_src": None, "e2e": None,
                "meta_labels": [], "shapes": [], "out_names": [], "nc": None}
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            meta = dict(sess.get_modelmeta().custom_metadata_map or {})
            info["shapes"] = [tuple(o.shape) for o in sess.get_outputs()]
            info["out_names"] = [o.name for o in sess.get_outputs()]
            in_names = [i.name for i in sess.get_inputs()]
            del sess
            from auto_labeling.yolo_onnx import labels_from_metadata
            info["meta_labels"] = labels_from_metadata(meta)
            info["task"], info["task_src"], info["e2e"] = self._infer_task(
                meta, info["shapes"], info["out_names"], in_names)
            # 通道数推断：det 4+nc / seg 4+nc+32 / v5 5+nc；end2end 通道不含类别数
            nc = None
            for sh in info["shapes"]:
                if (len(sh) != 3 or not isinstance(sh[1], int)
                        or not isinstance(sh[2], int)):
                    continue
                if sh[1] <= sh[2]:
                    c = sh[1] - 4          # (F, N)：v8/11 原始布局
                elif sh[2] in (6, 7, 6 + 32) and sh[1] <= 2000:
                    continue               # end2end (N, 6/7/38)；N 大者为 v5 单类/33类
                else:
                    c = sh[2] - 5          # (N, F)：v5 原始布局（含 objectness）
                if c == 80 or c - 32 == 80:
                    nc = 80
                    break
                if nc is None and c > 0:
                    nc = c
            info["nc"] = nc
        except Exception as e:
            msg = str(e).strip()
            info["err"] = msg.splitlines()[0] if msg else repr(e)
        self._probe_cache_key, self._probe_cache = key, info
        return info

    @staticmethod
    def _infer_task(meta, shapes, out_names, in_names):
        """由元数据与输入输出签名推断任务类型；返回 (task, 提示, e2e)。

        task None 表示无法识别（保持当前选择）；e2e None 表示无判断依据。
        元数据 task 优先（ultralytics 导出内嵌），其余按输出形状兜底；
        yolo_sam2 是组合策略，无法从单权重推断，不自动选。
        """
        def _ints(seq):
            return all(isinstance(v, int) for v in seq)

        three = [s for s in shapes if len(s) == 3 and _ints(s[1:])]
        four = [s for s in shapes if len(s) == 4 and _ints(s[1:])]
        # end2end：(1,N,6)=det / (1,N,38)=seg；N 小（≤2000）区别于 v5 原始布局
        e2e_task = None
        for s in three:
            if s[1] <= 2000 and s[2] in (6, 7, 38):
                e2e_task = {6: "yolo_det", 7: "yolo_obb", 38: "yolo_seg"}[s[2]]
                break
        meta_task = str((meta or {}).get("task", "")).strip().lower()
        if meta_task in ("detect", "segment"):
            task = e2e_task or ("yolo_det" if meta_task == "detect" else "yolo_seg")
            name = "目标检测" if task == "yolo_det" else "实例分割"
            return task, f"已自动识别任务类型：{name}（依据模型元数据），可手动改选", bool(e2e_task)
        if meta_task == "obb":
            return "yolo_obb", "已自动识别任务类型：旋转框检测（依据模型元数据），可手动改选", (
                True if e2e_task == "yolo_obb" else (False if three else None))
        if meta_task in ("pose", "classify"):
            return None, f"模型元数据任务为 {meta_task}，当前版本暂不支持，请改用检测/分割模型", None
        # SAM2：decoder 输入签名 / encoder 输出签名
        ins = {str(n).lower() for n in in_names}
        if ins & {"point_coords", "point_labels", "mask_input", "has_mask_input"}:
            return "sam2", "已自动识别任务类型：SAM2 交互分割（decoder 输入签名）", None
        from auto_labeling.yolo_onnx import sam2_encoder_hint
        if sam2_encoder_hint(shapes, out_names):
            return "sam2", "已自动识别任务类型：SAM2 交互分割（encoder 输出签名）", None
        if e2e_task:
            name = "目标检测" if e2e_task == "yolo_det" else "实例分割"
            return e2e_task, f"已自动识别任务类型：{name}（end2end 输出形状），可手动改选", True
        # seg 原始：3 维检测输出 + (1,32,h,h) 掩码原型
        proto = [s for s in four if s[1] == 32 and s[2] == s[3]]
        if three and proto:
            return "yolo_seg", "已自动识别任务类型：实例分割（含 32 通道掩码原型），可手动改选", False
        # det 原始：v8 (1,4+nc,N) / v5 (1,N,5+nc)
        for s in three:
            if 4 < s[1] <= s[2]:
                return "yolo_det", "已自动识别任务类型：目标检测（v8/11 输出布局），可手动改选", False
            if s[1] > 2000 and s[2] > 5:
                return "yolo_det", "已自动识别任务类型：目标检测（v5 输出布局），可手动改选", False
        # matting：全部输出为单通道方形掩码 (1,1,H,W)/(1,H,W)
        masks = []
        for s in shapes:
            if len(s) == 4 and _ints(s[1:]) and s[1] == 1 and s[2] == s[3] >= 64:
                masks.append(s)
            elif len(s) == 3 and _ints(s) and s[0] == 1 and s[1] == s[2] >= 64:
                masks.append(s)
        if shapes and len(masks) == len(shapes):
            return "matting", "已自动识别任务类型：前景抠图（单通道掩码输出），可手动改选", None
        return None, None, None

    def _auto_task(self, path):
        """探测权重并自动切换任务类型（自动切换+提示，下拉仍可手动改）。"""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            probe = self._probe_onnx(path)
        finally:
            QApplication.restoreOverrideCursor()
        if probe["err"]:
            self._task_hint = None
            self._labels_hint = "权重无法解析，类别请手动填写或从 txt 导入"
            self._update_hint()
            return
        self._task_hint = probe["task_src"]
        task = probe["task"]
        if task:
            if task == "sam2":
                # SAM2 走文件夹口径：取所选权重所在目录并自动带出模型名
                self._apply_sam_dir(os.path.dirname(os.path.abspath(path)))
            idx = self.cmb_task.findData(task)
            if idx >= 0 and idx != self.cmb_task.currentIndex():
                self._auto_switching = True
                try:
                    self.cmb_task.setCurrentIndex(idx)
                finally:
                    self._auto_switching = False
            if probe["e2e"] is not None:
                self.chk_e2e.setChecked(bool(probe["e2e"]))
        self._update_hint()

    def _builtin_cfgs(self):
        """内置配置列表（类别表权威来源），懒加载缓存。"""
        if getattr(self, "_builtin_cache", None) is None:
            # 与 manager 同口径的多目录解析：打包后 configs 在 _MEIPASS/_internal，
            # 也允许 exe 同级外挂 auto_labeling/configs
            from auto_labeling.manager import _data_dirs
            out, seen = [], set()
            for cfg_dir in _data_dirs("configs"):
                for fn in sorted(os.listdir(cfg_dir)):
                    if not fn.endswith(".json"):
                        continue
                    try:
                        with open(os.path.join(cfg_dir, fn), encoding="utf-8") as f:
                            cfg = json.load(f)
                    except Exception:
                        continue
                    if cfg.get("id") in seen:
                        continue
                    seen.add(cfg.get("id"))
                    out.append(cfg)
            self._builtin_cache = out
        return self._builtin_cache

    def _suggest_labels(self, path):
        """推断类别表：内置同源 > 元数据 names > 通道数推断 COCO；返回 (labels, 来源说明) 或 None。"""
        import hashlib
        task = self.cmb_task.currentData()
        self._labels_hint = ""
        if task in ("sam2", "matting"):
            return None
        base = os.path.basename(path).lower()
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        ref_labels = None
        for cfg in self._builtin_cfgs():
            labels = cfg.get("labels") or []
            if not labels:
                continue
            if ref_labels is None and len(labels) == 80:
                ref_labels = labels
            rel = (cfg.get("weights") or {}).get("main", "")
            if not rel or os.path.basename(rel).lower() != base:
                continue
            models_dir = getattr(self.manager, "models_dir", None)
            bw = os.path.join(models_dir, cfg.get("id", ""), rel) if models_dir else None
            if bw and os.path.isfile(bw):
                bh = hashlib.sha256()
                with open(bw, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        bh.update(chunk)
                if bh.hexdigest() == digest:
                    return labels, f"识别为内置 {cfg.get('id')} 同源权重，已导入 {len(labels)} 类"
                continue  # 同名但内容不同：视为自训，交给通道推断/手动
            # 内置权重未下载（或无 manager）：同名视为同源 release 权重
            return labels, f"按内置 {cfg.get('id')} 同名权重导入 {len(labels)} 类"
        # 元数据/通道推断复用选文件时的一次性解析（不重复建会话）
        probe = self._probe_onnx(path)
        if probe["err"]:
            self._labels_hint = "权重无法解析，类别请手动填写或从 txt 导入"
            return None
        # 元数据 names 优先：ultralytics 系导出内嵌类别表，自训模型也能自动带出
        ml = probe["meta_labels"]
        if ml:
            return ml, f"已从模型元数据自动读取 {len(ml)} 类（顺序与训练一致）"
        nc = probe["nc"]
        if nc == 80 and ref_labels:
            return ref_labels, "按输出通道推断为 COCO 80 类（自训模型请核对类别名）"
        if nc is not None and nc > 0:
            self._labels_hint = (
                f"检测到 {nc} 类输出，类别名需手动填写或从 txt 导入（顺序与训练一致）")
        else:
            self._labels_hint = (
                "end2end 输出无法由通道推断类别名：请手动填写/从 txt 导入，"
                "或选用内置同源权重后点「自动导入类别」")
        return None

    def _auto_labels(self, force=False):
        path = self.ed_path.text().strip()
        if not path or not os.path.isfile(path):
            return
        if not force and self.ed_labels.toPlainText().strip():
            return
        key = (os.path.abspath(path), os.path.getsize(path),
               os.path.getmtime(path))
        if getattr(self, "_labels_cache_key", None) == key and not force:
            return
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = self._suggest_labels(path)
        finally:
            QApplication.restoreOverrideCursor()
        self._labels_cache_key = key
        if res:
            labels, src = res
            self.ed_labels.setPlainText("\n".join(labels))
            self._labels_hint = src
        self._update_hint()

    def _browse_json(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "选择模型配置", "", "模型配置 (*.json)")
        if p:
            self.ed_json.setText(p)

    def _import_txt(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "导入类别表", "", "文本文件 (*.txt *.names);;所有文件 (*)")
        if not p:
            return
        try:
            with open(p, "r", encoding="utf-8-sig") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            self.ed_labels.setPlainText("\n".join(lines))
        except Exception as e:
            QMessageBox.warning(self, "导入失败", str(e))

    def _browse_enc(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "选择 SAM2 encoder", "", "ONNX 模型 (*.onnx)")
        if p:
            self.ed_enc.setText(p)

    def _browse_dec(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "选择 SAM2 decoder", "", "ONNX 模型 (*.onnx)")
        if p:
            self.ed_dec.setText(p)

    def _browse_sam_dir(self):
        start = self.ed_sam_dir.text().strip()
        if not start or not os.path.isdir(start):
            start = getattr(self.manager, "models_dir", "") or ""
        folder = QFileDialog.getExistingDirectory(
            self, "选择 SAM2 模型文件夹（需包含 encoder 与 decoder 的 .onnx 文件）",
            start)
        if folder:
            self._apply_sam_dir(folder)

    @staticmethod
    def _scan_sam_dir(folder):
        """扫描文件夹内 encoder/decoder .onnx（与主程序 _sam_onnx_present 同口径）。"""
        enc = dec = None
        try:
            entries = sorted(os.listdir(folder))
        except OSError:
            return None, None
        for f in entries:
            fl = f.lower()
            if fl.endswith(".onnx") and "encoder" in fl:
                enc = os.path.join(folder, f)
            elif fl.endswith(".onnx") and "decoder" in fl:
                dec = os.path.join(folder, f)
        return enc, dec

    def _apply_sam_dir(self, folder):
        """填入模型文件夹并自动带出显示名（模型名，如 sam2.1_hiera_tiny）。

        显示名取 encoder 文件名去掉 .encoder.onnx 后缀；文件名不含模型名
        （如 encoder.onnx）时退回文件夹名。手动改过的显示名不覆盖。
        """
        self.ed_sam_dir.setText(os.path.normpath(folder))
        enc, _dec = self._scan_sam_dir(folder)
        if not enc:
            return
        base = os.path.basename(enc)
        name = re.sub(r"[._-]?encoder\.onnx$", "", base, flags=re.IGNORECASE)
        if not name or name == base:
            name = os.path.basename(os.path.normpath(folder))
        cur = self.ed_name.text().strip()
        if not cur or cur == getattr(self, "_last_auto_sam_name", ""):
            self.ed_name.setText(name)
            self._last_auto_sam_name = name

    def _probe_encoder_hint(self, path):
        """确认前探针：识别误选 SAM2 encoder 当 YOLO 权重；解析失败原因留存供校验复用。"""
        self._last_probe_err = None
        try:
            key = (os.path.abspath(path), os.path.getsize(path),
                   os.path.getmtime(path))
        except OSError:
            key = None
        if key is not None and getattr(self, "_probe_cache_key", None) == key:
            # 选文件时已解析过：直接复用，不重复建会话
            probe = self._probe_cache
            if probe["err"]:
                self._last_probe_err = probe["err"]
                return None
            from auto_labeling.yolo_onnx import sam2_encoder_hint
            return sam2_encoder_hint(probe["shapes"], probe["out_names"])
        try:
            import onnxruntime as ort
            from auto_labeling.yolo_onnx import sam2_encoder_hint
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            shapes = [tuple(o.shape) for o in sess.get_outputs()]
            names = [o.name for o in sess.get_outputs()]
            del sess
            return sam2_encoder_hint(shapes, names)
        except Exception as e:
            msg = str(e).strip()
            self._last_probe_err = msg.splitlines()[0] if msg else repr(e)
            return None

    @staticmethod
    def _session_error(path):
        """ONNX 能否真建推理会话；返回错误首行或 None（损坏/下载不全在此暴露）。"""
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            del sess
            return None
        except Exception as e:
            msg = str(e).strip()
            return msg.splitlines()[0] if msg else repr(e)

    def _validate_weights(self, pairs):
        """确认前逐文件建会话校验；坏file按文件名报错，避免登记后加载时才炸。"""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        bad = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for role, p in pairs:
                err = self._session_error(p)
                if err:
                    bad.append(f"{role}：{os.path.basename(p)}\n{err}")
        finally:
            QApplication.restoreOverrideCursor()
        if bad:
            QMessageBox.warning(
                self, "权重文件无法解析",
                "以下文件无法创建 ONNX 推理会话（多为下载不完整或文件损坏），"
                "请重新下载或更换后再登记：\n\n" + "\n\n".join(bad))
            return False
        return True

    def _on_ok(self):
        if self.mode_group.checkedId() == 0:
            name = self.ed_name.text().strip()
            if not name:
                QMessageBox.warning(self, "提示", "请填写显示名")
                return
            task = self.cmb_task.currentData()
            cid = "_custom_" + re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:48]
            runtime = {"device": "cpu", "num_threads": 0}
            if task == "sam2":
                folder = self.ed_sam_dir.text().strip()
                if not folder or not os.path.isdir(folder):
                    QMessageBox.warning(self, "提示", "请选择有效的 SAM2 模型文件夹")
                    return
                enc, dec = self._scan_sam_dir(folder)
                if not (enc and dec):
                    QMessageBox.warning(
                        self, "提示",
                        "所选文件夹未包含 encoder/decoder 的 .onnx 文件")
                    return
                if not self._validate_weights([("encoder", enc), ("decoder", dec)]):
                    return
                self.result_config = {
                    "schema": "turbolabel/model@1",
                    "model_type": "sam2",
                    "id": cid,
                    "title": name,
                    "vendor": "自定义",
                    "weights": {"encoder": os.path.abspath(enc),
                                "decoder": os.path.abspath(dec)},
                    "params": {"mask_epsilon": 0.001},
                    "labels": [],
                    "enabled_labels": [],
                    "runtime": runtime,
                }
                self.accept()
                return
            path = self.ed_path.text().strip()
            labels = [ln.strip() for ln in self.ed_labels.toPlainText().splitlines()
                      if ln.strip()]
            if not path or not os.path.isfile(path):
                QMessageBox.warning(self, "提示", "请选择有效的 .onnx 文件")
                return
            if not labels and task != "matting":
                QMessageBox.warning(self, "提示", "请填写类别表（每行一个）")
                return
            if task == "matting":
                labels = labels or ["foreground"]
            weights = {"main": os.path.abspath(path)}
            if task == "yolo_sam2":
                enc = self.ed_enc.text().strip()
                dec = self.ed_dec.text().strip()
                if enc or dec:
                    if not (enc and os.path.isfile(enc)
                            and dec and os.path.isfile(dec)):
                        QMessageBox.warning(
                            self, "提示",
                            "组合覆盖需同时填写有效 encoder/decoder（或双空复用共享 SAM2）")
                        return
                    weights["sam_encoder"] = os.path.abspath(enc)
                    weights["sam_decoder"] = os.path.abspath(dec)
            elif task in ("yolo_det", "yolo_seg", "yolo_obb"):
                hint = self._probe_encoder_hint(path)
                if hint:
                    QMessageBox.warning(self, "权重类型不符", hint)
                    return
                if self._last_probe_err:
                    QMessageBox.warning(
                        self, "权重文件无法解析",
                        f"主权重：{os.path.basename(path)}\n{self._last_probe_err}\n"
                        "多为下载不完整或文件损坏，请重新下载或更换后再登记。")
                    return
            # 主权重与 SAM2 覆盖双路径会话校验（yolo_det/seg/obb 已探针建过会话，不重复）
            pairs = ([] if task in ("yolo_det", "yolo_seg", "yolo_obb")
                     else [("主权重", path)])
            if task == "yolo_sam2" and "sam_encoder" in weights:
                pairs += [("SAM2 encoder", weights["sam_encoder"]),
                          ("SAM2 decoder", weights["sam_decoder"])]
            if pairs and not self._validate_weights(pairs):
                return
            params = {"input_size": 640, "confidence": 0.25,
                      "nms_iou": 0.45, "mask_epsilon": 0.002,
                      "max_det": 300}
            if task == "matting":
                params.update({
                    "input_size": 1024, "confidence": 0.5,
                    "normalize_mean": [0.485, 0.456, 0.406],
                    "normalize_std": [0.229, 0.224, 0.225],
                })
            if task == "yolo_sam2":
                params["prompt_mode"] = "auto"
            cfg = {
                "schema": "turbolabel/model@1",
                "model_type": task,
                "id": cid,
                "title": name,
                "vendor": "自定义",
                "weights": weights,
                "params": params,
                "labels": labels,
                "enabled_labels": [],
                "runtime": runtime,
            }
            if self.chk_e2e.isChecked() and task not in ("matting",):
                cfg["end2end"] = True
            self.result_config = cfg
        else:
            path = self.ed_json.text().strip()
            if not path or not os.path.isfile(path):
                QMessageBox.warning(self, "提示", "请选择有效的 model.json")
                return
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception as e:
                QMessageBox.warning(self, "提示", f"配置解析失败: {e}")
                return
            if not cfg.get("model_type") or not cfg.get("weights"):
                QMessageBox.warning(self, "提示", "配置缺少 model_type / weights 字段")
                return
            # 导入配置同样做会话校验：坏file在登记前按文件名报错
            role_map = {"main": "主权重", "encoder": "encoder", "decoder": "decoder",
                        "sam_encoder": "SAM2 encoder", "sam_decoder": "SAM2 decoder"}
            pairs = [(role_map.get(k, k), v) for k, v in (cfg.get("weights") or {}).items()
                     if v and os.path.isabs(v) and os.path.isfile(v)]
            if pairs and not self._validate_weights(pairs):
                return
            cfg.setdefault("id", os.path.splitext(os.path.basename(path))[0])
            cfg.setdefault("title", cfg["id"])
            cfg.setdefault("schema", "turbolabel/model@1")
            self.result_config = cfg
        self.accept()


class _BatchDialog(QDialog):
    """批量自动标注：范围 / 追加替换 / 参数 / 进度 / 取消 / 失败日志。"""

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        _theme_dialog_bg(self)
        self.panel = panel
        self.mgr = panel.manager
        self.rw = panel.review_window
        self.setWindowTitle("批量自动标注")
        self.resize(440, 420)
        self._running = False
        lay = QVBoxLayout(self)
        info = panel.current_payload or {}
        lay.addWidget(QLabel(f"模型：{info.get('title', '未加载')}"))

        lay.addWidget(QLabel("范围："))
        self.scope_group = QButtonGroup(self)
        self.rb_all = QRadioButton("全部图片")
        self.rb_unlabeled = QRadioButton("仅未标注（无 JSON 或 shapes 为空）")
        self.rb_tail = QRadioButton("从当前图到末尾")
        self.rb_all.setChecked(True)
        for i, rb in enumerate((self.rb_all, self.rb_unlabeled, self.rb_tail)):
            self.scope_group.addButton(rb, i)
            lay.addWidget(rb)

        lay.addWidget(QLabel("写入方式："))
        self.write_group = QButtonGroup(self)
        self.rb_append = QRadioButton("追加（保留已有标注）")
        self.rb_replace = QRadioButton("替换整图（直接覆盖，不做备份）")
        # 默认跟随面板「已有标注时」策略
        self.rb_append.setChecked(not panel._replace_existing)
        self.rb_replace.setChecked(panel._replace_existing)
        self.write_group.addButton(self.rb_append, 0)
        self.write_group.addButton(self.rb_replace, 1)
        lay.addWidget(self.rb_append)
        lay.addWidget(self.rb_replace)

        row = QHBoxLayout()
        row.addWidget(QLabel("置信度："))
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.01, 0.99)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setValue(panel.sp_conf.value())
        row.addWidget(self.sp_conf)
        row.addWidget(QLabel("IoU："))
        self.sp_iou = QDoubleSpinBox()
        self.sp_iou.setRange(0.05, 0.95)
        self.sp_iou.setSingleStep(0.05)
        self.sp_iou.setValue(panel.sp_iou.value())
        row.addWidget(self.sp_iou)
        row.addStretch()
        lay.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.lbl_progress = QLabel("就绪")
        lay.addWidget(self.lbl_progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setVisible(False)
        lay.addWidget(self.log)

        btns = QHBoxLayout()
        self.btn_start = QPushButton("开始")
        self.btn_cancel = QPushButton("取消")
        self.btn_close = QPushButton("关闭")
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_cancel.setEnabled(False)
        self.btn_close.clicked.connect(self.close)
        btns.addStretch()
        btns.addWidget(self.btn_start)
        btns.addWidget(self.btn_cancel)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)

        self.mgr.batch_progress.connect(self._on_progress)
        self.mgr.batch_finished.connect(self._on_finished)

    def _collect_items(self):
        ctrl = getattr(self.rw, "_label_anno_ctrl", None)
        if ctrl is None or not getattr(ctrl, "image_paths", None):
            return None, None
        paths = list(ctrl.image_paths)
        idx = getattr(ctrl, "image_index", 0)
        scope = self.scope_group.checkedId()
        if scope == 2:
            paths = paths[idx:]
        items = [{"img": p, "json": ctrl._json_path_for_image(p)} for p in paths]
        return items, ctrl

    def _start(self):
        items, ctrl = self._collect_items()
        if not items:
            QMessageBox.warning(self, "提示", "标注模式没有可用的图片列表")
            return
        self._ctrl = ctrl
        self._running = True
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.rb_all.setEnabled(False)
        self.rb_unlabeled.setEnabled(False)
        self.rb_tail.setEnabled(False)
        self.rb_append.setEnabled(False)
        self.rb_replace.setEnabled(False)
        self.sp_conf.setEnabled(False)
        self.sp_iou.setEnabled(False)
        self.log.clear()
        self.log.setVisible(False)
        self.progress.setRange(0, len(items))
        self.progress.setValue(0)
        options = {
            "replace": self.write_group.checkedId() == 1,
            "only_unlabeled": self.scope_group.checkedId() == 1,
            "confidence": self.sp_conf.value(),
            "nms_iou": self.sp_iou.value(),
            "output_mode": self.panel.cmb_output.currentData() or "rectangle",
        }
        self.lbl_progress.setText(f"开始批量推理（共 {len(items)} 张）…")
        self.mgr.run_batch(items, options)

    def _cancel(self):
        self.mgr.cancel_batch()
        self.lbl_progress.setText("正在取消（当前图完成后停止）…")

    def _on_progress(self, done, total, name):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        self.lbl_progress.setText(
            f"{done}/{total}  {name}" if name else f"{done}/{total}")

    def _on_finished(self, summary):
        self._running = False
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.rb_all.setEnabled(True)
        self.rb_unlabeled.setEnabled(True)
        self.rb_tail.setEnabled(True)
        self.rb_append.setEnabled(True)
        self.rb_replace.setEnabled(True)
        self.sp_conf.setEnabled(True)
        self.sp_iou.setEnabled(True)
        tag = "已取消；" if summary.get("cancelled") else ""
        self.lbl_progress.setText(
            f"{tag}成功 {summary.get('ok', 0)} · 失败 {summary.get('fail', 0)}"
            f" · 跳过 {summary.get('skipped', 0)}")
        failures = summary.get("failures", [])
        if failures:
            self.log.setVisible(True)
            self.log.setPlainText("\n".join(
                f"{f['file']}: {f['error']}" for f in failures))
        # 刷新画布与列表（批量可能改到当前图）
        try:
            self.rw._refresh_after_auto_batch()
        except Exception:
            pass
        # 跑完自动关闭进度面板（结果摘要保留在 AI 面板状态栏）
        QTimer.singleShot(800, self._auto_close)

    def _auto_close(self):
        if not self._running:
            self.close()

    def closeEvent(self, event):
        if self._running:
            self.mgr.cancel_batch()
        try:
            self.mgr.batch_progress.disconnect(self._on_progress)
            self.mgr.batch_finished.disconnect(self._on_finished)
        except TypeError:
            pass
        super().closeEvent(event)


class AutoLabelPanel(QWidget):
    """AI 自动标注面板（承载于标注模式左区 dock）。"""

    def __init__(self, review_window, manager, parent=None):
        super().__init__(parent)
        self.review_window = review_window
        self.manager = manager
        self.current_payload = None
        # 管理器在面板创建前已完成首次配置加载（信号先于连接发出），
        # 必须主动取一次初始列表，否则下拉为空
        self._configs = list(getattr(manager, "model_configs", []) or [])
        self._enabled_labels = []
        self._batch_dialog = None
        self._pending_restore = ""          # 上次模型（懒加载：首次运行/批量时才加载）
        self._auto_action_after_load = ""   # 加载完成后自动续跑：run / batch
        self._last_ui_payload = None        # 最近一次应用过的控件布局（加载期/失败后保留）
        self._loading_model = False         # 加载/下载进行中：控件保留但置灰锁定
        self._model_btn_mirrors = []        # 跟踪 tab 等镜像模型按钮（文本/可用态同步）
        self.setMinimumWidth(220)
        self._build_ui()
        self._connect_manager()
        self._restore_params()
        self._update_widget_visibility([])
        # 启动即恢复上次模型的控件布局（不加载权重），面板不再「缺半截」
        self.maybe_restore_last_model()

    # ---------- UI ----------
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        self.btn_model = QPushButton("选择模型…  ▾")
        self.btn_model.setToolTip("点击选择自动标注模型（可搜索）")
        self.btn_model.setCursor(Qt.CursorShape.PointingHandCursor)
        # 蓝色高亮主按钮（深浅主题下均为蓝底白字）
        self.btn_model.setStyleSheet(
            "QPushButton { background-color: #2f6fed; color: #ffffff;"
            " font-weight: bold; border: none; border-radius: 4px;"
            " padding: 7px 10px; text-align: left; }"
            "QPushButton:hover { background-color: #4a83f2; }"
            "QPushButton:pressed { background-color: #2559c4; }"
            "QPushButton:disabled { background-color: #a8bfe6; color: #f2f2f2; }")
        self.btn_model.clicked.connect(self._show_dropdown)
        # 模型行：蓝色高亮模型名 + 右侧齿轮（模型管理）同一行
        row_model = QHBoxLayout()
        row_model.setContentsMargins(0, 0, 0, 0)
        row_model.setSpacing(6)
        row_model.addWidget(self.btn_model, 1)
        self.btn_manage = _GearButton()
        self.btn_manage.setToolTip("模型管理：移除自定义模型 / 删除已下载权重 / 刷新列表")
        self.btn_manage.clicked.connect(self._show_manage_menu)
        row_model.addWidget(self.btn_manage, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(row_model)
        # 自动标注/跟踪标注列表排除「交互分割」类（交互模型归交互标注 tab 独立管理）
        from auto_labeling import SEG_TYPES
        self.dropdown = _ModelDropdown(self, exclude_types=SEG_TYPES)
        self.dropdown.modelSelected.connect(self._on_model_selected)
        self.dropdown.customRequested.connect(self._load_custom)
        self.dropdown.favoritesChanged.connect(self._on_favorites_changed)
        self.dropdown.removeRequested.connect(self._on_remove_requested)
        self._fav_key = "auto_label_favorites"
        try:
            favs = json.loads(
                _settings().value("auto_label_favorites", "", type=str) or "[]")
        except Exception:
            favs = []
        self.dropdown.set_favorites(favs if isinstance(favs, list) else [])

        self.lbl_status = QLabel("未选择模型")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size: 11px;")
        lay.addWidget(self.lbl_status)

        self.download_row = QWidget()
        dl = QHBoxLayout(self.download_row)
        dl.setContentsMargins(0, 0, 0, 0)
        self.download_bar = QProgressBar()
        self.download_bar.setTextVisible(True)
        self.btn_cancel_download = QPushButton("取消")
        self.btn_cancel_download.setFixedWidth(48)
        self.btn_cancel_download.clicked.connect(self.manager.cancel_download)
        dl.addWidget(self.download_bar, 1)
        dl.addWidget(self.btn_cancel_download)
        self.download_row.setVisible(False)
        lay.addWidget(self.download_row)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(line)

        # 参数区
        self.conf_row = QWidget()
        r1 = QHBoxLayout(self.conf_row)
        r1.setContentsMargins(0, 0, 0, 0)
        self.lbl_conf = QLabel("置信度")
        r1.addWidget(self.lbl_conf)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.01, 0.99)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setValue(0.25)
        self.sp_conf.valueChanged.connect(self._on_conf_changed)
        r1.addWidget(self.sp_conf, 1)
        self.lbl_iou = QLabel("IoU")
        r1.addWidget(self.lbl_iou)
        self.sp_iou = QDoubleSpinBox()
        self.sp_iou.setRange(0.05, 0.95)
        self.sp_iou.setSingleStep(0.05)
        self.sp_iou.setValue(0.45)
        self.sp_iou.valueChanged.connect(self._on_iou_changed)
        r1.addWidget(self.sp_iou, 1)
        lay.addWidget(self.conf_row)

        self.output_row = QWidget()
        r2 = QHBoxLayout(self.output_row)
        r2.setContentsMargins(0, 0, 0, 0)
        r2.addWidget(QLabel("输出"))
        self.cmb_output = QComboBox()
        self.cmb_output.currentIndexChanged.connect(self._on_output_changed)
        r2.addWidget(self.cmb_output, 1)
        lay.addWidget(self.output_row)

        self.epsilon_row = QWidget()
        r3 = QHBoxLayout(self.epsilon_row)
        r3.setContentsMargins(0, 0, 0, 0)
        r3.addWidget(QLabel("掩码精细度"))
        self.sp_epsilon = QDoubleSpinBox()
        self.sp_epsilon.setRange(0.0002, 0.02)
        self.sp_epsilon.setDecimals(4)
        self.sp_epsilon.setSingleStep(0.0005)
        self.sp_epsilon.setValue(0.002)
        self.sp_epsilon.setToolTip("越小越精细（顶点越多），越大越平滑")
        self.sp_epsilon.valueChanged.connect(self._on_epsilon_changed)
        r3.addWidget(self.sp_epsilon, 1)
        lay.addWidget(self.epsilon_row)

        self.prompt_row = QWidget()
        r5 = QHBoxLayout(self.prompt_row)
        r5.setContentsMargins(0, 0, 0, 0)
        r5.addWidget(QLabel("提示策略"))
        self.cmb_prompt = QComboBox()
        self.cmb_prompt.addItem("自动选优（框/点候选）", "auto")
        self.cmb_prompt.addItem("纯框 prompt", "box")
        self.cmb_prompt.setToolTip(
            "自动选优：框 / 框中心点 / 框+中心点 三候选按 SAM2 自估分数取最优\n"
            "（真实图对照实验优于纯点/点集并集）；纯框：回退旧行为")
        self.cmb_prompt.currentIndexChanged.connect(self._on_prompt_changed)
        r5.addWidget(self.cmb_prompt, 1)
        lay.addWidget(self.prompt_row)

        self.filter_row = QWidget()
        r4 = QHBoxLayout(self.filter_row)
        r4.setContentsMargins(0, 0, 0, 0)
        self.btn_filter = QPushButton("类别过滤…")
        self.btn_filter.clicked.connect(self._show_class_filter)
        r4.addWidget(self.btn_filter)
        # 「已有标注时」处理策略：下拉按钮（追加 / 覆盖），与类别过滤同样式
        self.btn_existing = QPushButton()
        self.btn_existing.setToolTip("推理结果与已有标注的合并方式")
        self._replace_existing = False
        self._existing_menu = QMenu(self.btn_existing)
        self._act_append = self._existing_menu.addAction("追加到已有标注")
        self._act_append.setCheckable(True)
        self._act_append.setChecked(True)
        self._act_replace = self._existing_menu.addAction("覆盖已有标注")
        self._act_replace.setCheckable(True)
        self._act_append.triggered.connect(lambda: self._set_existing_mode(False))
        self._act_replace.triggered.connect(lambda: self._set_existing_mode(True))
        self.btn_existing.setMenu(self._existing_menu)
        r4.addWidget(self.btn_existing, 1)
        lay.addWidget(self.filter_row)

        self.lbl_sam_hint = QLabel("SAM2 交互：F1 点选分割 · F3 悬停预测\n（点击画布加点，Enter 确认）")
        self.lbl_sam_hint.setWordWrap(True)
        self.lbl_sam_hint.setStyleSheet("font-size: 11px;")
        lay.addWidget(self.lbl_sam_hint)

        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(line2)

        # 运行行：运行当前图 / 批量运行 同一行等宽
        row_run = QHBoxLayout()
        row_run.setContentsMargins(0, 0, 0, 0)
        row_run.setSpacing(6)
        self.btn_run = QPushButton("▶ 运行当前图")
        self.btn_run.setStyleSheet("font-weight: bold;")
        self.btn_run.clicked.connect(self.run_current)
        row_run.addWidget(self.btn_run, 1)
        self.btn_batch = QPushButton("⏩ 批量运行…")
        self.btn_batch.clicked.connect(self.open_batch)
        row_run.addWidget(self.btn_batch, 1)
        lay.addLayout(row_run)

        line3 = QFrame()
        line3.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(line3)

        lay.addStretch()

    def _connect_manager(self):
        m = self.manager
        m.model_configs_changed.connect(self._on_configs_changed)
        m.new_model_status.connect(self._on_status)
        m.model_loading_started.connect(self._on_model_loading_started)
        m.model_loaded.connect(self._on_model_loaded)
        # 两个信号由推理线程发出；lambda 会在发信号的线程里执行（PySide6 实测），只有连到
        # QObject 的方法上才会排队回主线程，否则 _set_tools_enabled 在工作线程里碰控件
        m.prediction_started.connect(self._on_prediction_started)
        m.prediction_finished.connect(self._on_prediction_finished)
        m.download_progress.connect(self._on_download_progress)

    # ---------- 状态恢复 ----------
    def _restore_params(self):
        s = _settings()
        self.sp_conf.setValue(s.value("auto_label_conf", 0.25, type=float))
        self.sp_iou.setValue(s.value("auto_label_iou", 0.45, type=float))
        self.sp_epsilon.setValue(s.value("auto_label_epsilon", 0.002, type=float))
        pm = s.value("auto_label_prompt_mode", "auto", type=str)
        self.cmb_prompt.blockSignals(True)
        idx = self.cmb_prompt.findData("box" if pm == "box" else "auto")
        self.cmb_prompt.setCurrentIndex(max(0, idx))
        self.cmb_prompt.blockSignals(False)
        mode = s.value("auto_label_existing_mode", "append", type=str)
        self._set_existing_mode(mode == "replace")

    def _set_existing_mode(self, replace):
        """「已有标注时」策略：追加（默认）/ 覆盖，跨会话记忆。"""
        self._replace_existing = bool(replace)
        self._act_append.setChecked(not replace)
        self._act_replace.setChecked(replace)
        self.btn_existing.setText(
            "已有标注时：覆盖" if replace else "已有标注时：追加")
        _settings().setValue(
            "auto_label_existing_mode", "replace" if replace else "append")

    def maybe_restore_last_model(self):
        """启动/进入标注模式时调用：只恢复上次模型的按钮文字与控件布局，
        **不加载任何权重**（前景抠图等大模型自动加载会拖慢启动）。

        权重采用懒加载：首次点击「运行/批量」时由 run_current / open_batch
        的兜底分支后台加载（load_model 走 QThread，不阻塞 UI），加载完成后
        自动续跑本次操作；也可随时手动重选模型。
        """
        if self.current_payload:
            return                       # 已加载：无需恢复
        if self.manager.is_busy() or self._loading_model:
            return                       # 正在加载/推理：不打断
        if not self._pending_restore:
            last = _settings().value("auto_label_last_model", "", type=str)
            if not last:
                return
            cfg = self.manager.find_config(last)
            if cfg is None or not cfg.get("weights_present"):
                return
            from auto_labeling import SEG_TYPES
            if cfg.get("model_type") in SEG_TYPES:
                return   # 交互分割模型归交互标注 tab：自动面板不恢复/不加载
            self._pending_restore = last
            self.btn_model.setText(
                f"{cfg.get('title', cfg.get('id'))}  ▾")
            self.btn_model.setToolTip(
                "上次使用的模型（启动不加载权重；首次运行/批量时自动后台加载）")
            # 不加载权重，先按该模型的能力声明恢复控件布局（启动即完整面板）
            from auto_labeling.registry import ui_meta
            meta = ui_meta(cfg)
            preview = {
                "id": cfg.get("id"),
                "title": cfg.get("title", cfg.get("id")),
                "model_type": cfg.get("model_type"),
                "config_file": cfg.get("config_file", ""),
                "widgets": meta["widgets"],
                "output_modes": meta["output_modes"],
                "default_output_mode": meta["default_output_mode"],
                "interactive": meta["interactive"],
                "labels": cfg.get("labels", []) or [],
                "params": cfg.get("params", {}) or {},
            }
            self._apply_model_ui(preview, sync_manager=False)
            self._sync_model_mirrors()

    # ---------- 模型选择 ----------
    def register_model_mirror(self, btn, gear=None):
        """登记镜像模型按钮（跟踪 tab 复用同一模型选择）：文本/提示/可用态
        随本面板主按钮同步；点击行为由镜像侧委托回 _show_dropdown/_show_manage_menu。
        重复登记同一按钮只保留一份；已销毁的镜像在同步时自动剔除。
        """
        if not any(b is btn for b, _g in self._model_btn_mirrors):
            self._model_btn_mirrors.append((btn, gear))
        self._sync_model_mirrors()

    def _sync_model_mirrors(self):
        alive = []
        for btn, gear in self._model_btn_mirrors:
            try:
                btn.setText(self.btn_model.text())
                btn.setToolTip(self.btn_model.toolTip())
                btn.setEnabled(self.btn_model.isEnabled())
                if gear is not None:
                    gear.setEnabled(self.btn_manage.isEnabled())
                alive.append((btn, gear))
            except RuntimeError:
                continue   # 镜像控件 C++ 对象已销毁（面板重建）：剔除
        self._model_btn_mirrors = alive

    def _show_dropdown(self, anchor=None):
        if not self._configs:
            self._configs = list(self.manager.model_configs)
        loaded = (self.current_payload or {}).get("config_file", "")
        cur = (loaded or self._pending_restore
               or (self._last_ui_payload or {}).get("config_file", ""))
        self.dropdown.set_data(self._configs, loaded, cur)
        self.dropdown.popup_below(anchor or self.btn_model)

    def _on_configs_changed(self, configs):
        self._configs = list(configs)

    def _on_favorites_changed(self, ids):
        """收藏列表持久化（QSettings JSON），跨启动保留。"""
        _settings().setValue(
            "auto_label_favorites", json.dumps(list(ids), ensure_ascii=False))

    def _on_remove_requested(self, config_file):
        """下拉列表垃圾桶：自定义模型取消登记；内置模型移出列表（可恢复）。"""
        cfg = next((c for c in self.manager.model_configs
                    if c.get("config_file") == config_file), None)
        if cfg is None:
            return
        title = cfg.get("title", cfg.get("id"))
        if cfg.get("is_custom"):
            if QMessageBox.question(
                    self, "确认",
                    f"从列表移除自定义模型「{title}」？\n"
                    "仅取消登记，不删除权重文件；需要时可通过"
                    "「加载自定义模型」重新添加。") != QMessageBox.StandardButton.Yes:
                return
            if not self.manager.remove_custom_model(config_file):
                return     # 加载/推理进行中：管理器已在状态栏提示
            self._toast(f"已移除自定义模型「{title}」")
        else:
            if not self.manager.set_model_hidden(config_file, True):
                return
            self._toast(f"已从列表移除「{title}」（⚙ 菜单 → 恢复已移除的模型 可找回）")
        self._drop_favorite(cfg.get("id"))
        if self.dropdown.isVisible():
            self._show_dropdown(self.btn_model)

    def _drop_favorite(self, model_id):
        """移出列表的模型同时取消收藏，避免收藏名单残留。"""
        if not model_id:
            return
        try:
            favs = json.loads(
                _settings().value(self._fav_key, "", type=str) or "[]")
        except Exception:
            favs = []
        favs = [i for i in favs if i != model_id]
        _settings().setValue(self._fav_key, json.dumps(favs, ensure_ascii=False))
        self.dropdown.set_favorites(favs)

    def _on_model_selected(self, config_file):
        self._pending_restore = ""
        self.btn_model.setToolTip("")
        self._sync_model_mirrors()
        if not confirm_model_license(
                self, self.manager.find_config(config_file)):
            return          # 用户不同意权重许可：不触发下载/加载
        self.manager.load_model(config_file)

    def select_model(self, config_file):
        self._pending_restore = ""
        self.btn_model.setToolTip("")
        self._sync_model_mirrors()
        if not confirm_model_license(
                self, self.manager.find_config(config_file)):
            return
        self.manager.load_model(config_file)

    # ---------- 管理器信号 ----------
    def _on_status(self, text):
        self.lbl_status.setText(str(text))

    def _on_download_progress(self, done, total):
        self.download_row.setVisible(True)
        if total > 0:
            self.download_bar.setRange(0, total)
            self.download_bar.setValue(done)
            self.download_bar.setFormat(
                f"%p%  ({done / 1048576:.1f}/{total / 1048576:.1f} MB)")
        else:
            self.download_bar.setRange(0, 0)
            self.download_bar.setFormat(f"{done / 1048576:.1f} MB")

    def _on_model_loading_started(self, title):
        """进入加载态：面板锁定但**不塌缩**。

        旧模型在加载线程开始时即被卸载，故参数/运行按钮全部置灰禁用，
        避免误以为旧模型仍可用；但控件布局保留（并预览目标模型布局），
        下载期间面板不会只剩几条分隔线。
        """
        self._loading_model = True
        self.current_payload = None
        self._pending_restore = ""
        self.btn_model.setToolTip("")
        self.btn_model.setText(f"加载中: {title}…")
        # 目标模型的能力预览：下载/初始化期间即显示其参数区（置灰）
        cfg = next((c for c in self._configs
                    if c.get("title") == title), None)
        if cfg is not None:
            from auto_labeling.registry import ui_meta
            meta = ui_meta(cfg)
            self._apply_model_ui({
                "id": cfg.get("id"),
                "title": cfg.get("title", cfg.get("id")),
                "model_type": cfg.get("model_type"),
                "widgets": meta["widgets"],
                "output_modes": meta["output_modes"],
                "default_output_mode": meta["default_output_mode"],
                "interactive": meta["interactive"],
                "labels": cfg.get("labels", []) or [],
                "params": cfg.get("params", {}) or {},
            }, sync_manager=False)
        self._set_params_enabled(False)
        self.btn_run.setEnabled(False)
        self.btn_batch.setEnabled(False)
        self.btn_run.setText("加载中…")
        self.btn_model.setEnabled(False)
        self.btn_manage.setEnabled(False)
        self.download_row.setVisible(False)
        self._sync_model_mirrors()

    def _on_model_loaded(self, payload):
        self._loading_model = False
        self.download_row.setVisible(False)
        self.download_bar.setRange(0, 100)
        # 无论成功/失败/取消，都先解除加载态锁定
        self.btn_model.setEnabled(True)
        self.btn_manage.setEnabled(True)
        self.current_payload = payload or None
        if not payload:
            # 失败/取消：保留最近布局但整体置灰，面板不塌缩、可重新选择
            if self._last_ui_payload:
                self._apply_model_ui(self._last_ui_payload, sync_manager=False)
                self.btn_model.setText(
                    f"{self._last_ui_payload.get('title', '模型')}（未加载）  ▾")
                self.btn_model.setToolTip("加载未完成：点击重新选择模型")
            else:
                self.btn_model.setText("选择模型…  ▾")
                self._update_widget_visibility([])
            self._set_params_enabled(False)
            self.btn_run.setEnabled(False)
            self.btn_batch.setEnabled(False)
            self.btn_run.setText("▶ 运行当前图")
            self._auto_action_after_load = ""
            self._sync_model_mirrors()
            return
        self.btn_model.setText(f"{payload.get('title', '模型')}  ▾")
        self._pending_restore = ""
        self.btn_model.setToolTip("")
        _settings().setValue("auto_label_last_model", payload.get("config_file", ""))
        self._apply_model_ui(payload, sync_manager=True)
        self._set_params_enabled(True)
        self._sync_model_mirrors()
        # 懒加载续跑：首次运行触发的加载完成后自动执行原操作
        action = self._auto_action_after_load
        self._auto_action_after_load = ""
        if action == "run":
            QTimer.singleShot(0, self.run_current)
        elif action == "batch":
            QTimer.singleShot(0, self.open_batch)

    def _apply_model_ui(self, payload, sync_manager):
        """按能力声明显隐控件/恢复参数显示。

        sync_manager=True：模型已加载，把面板参数同步给模型；
        sync_manager=False：启动预览（模型未加载），只恢复 UI 布局。
        """
        widgets = payload.get("widgets", [])
        self._last_ui_payload = dict(payload)
        self._update_widget_visibility(widgets)
        # 抠图模型：conf 滑杆语义为掩码阈值，并采用模型配置的默认阈值
        if payload.get("model_type") == "matting":
            self.lbl_conf.setText("掩码阈值")
            self.sp_conf.setToolTip("前景掩码二值化阈值：越大前景越严格")
            thr = float((payload.get("params") or {}).get("confidence", 0.5))
            self.sp_conf.blockSignals(True)
            self.sp_conf.setValue(thr)
            self.sp_conf.blockSignals(False)
        else:
            self.lbl_conf.setText("置信度")
            self.sp_conf.setToolTip("")
        # 输出格式下拉
        self.cmb_output.blockSignals(True)
        self.cmb_output.clear()
        modes = payload.get("output_modes", {}) or {}
        for key, text in modes.items():
            self.cmb_output.addItem(text, key)
        default = payload.get("default_output_mode", "")
        idx = self.cmb_output.findData(default)
        if idx >= 0:
            self.cmb_output.setCurrentIndex(idx)
        self.cmb_output.blockSignals(False)
        interactive = bool(payload.get("interactive"))
        self.btn_run.setEnabled(not interactive)
        self.btn_batch.setEnabled(not interactive)
        if interactive:
            self.btn_run.setText("▶ 交互模型（用 F1/F3）")
        else:
            self.btn_run.setText("▶ 运行当前图")
        # 类别过滤按模型记忆
        self._enabled_labels = self._load_filter(payload.get("id", ""))
        if sync_manager:
            self.manager.set_filter_classes(self._enabled_labels)
            # 把面板当前参数同步给模型
            self.manager.set_conf(self.sp_conf.value())
            self.manager.set_iou(self.sp_iou.value())
            self.manager.set_mask_epsilon(self.sp_epsilon.value())
            self.manager.set_prompt_mode(self.cmb_prompt.currentData() or "auto")

    def _update_widget_visibility(self, widgets):
        w = set(widgets or [])
        self.conf_row.setVisible("conf" in w or "iou" in w)
        self.lbl_conf.setVisible("conf" in w)
        self.sp_conf.setVisible("conf" in w)
        self.lbl_iou.setVisible("iou" in w)
        self.sp_iou.setVisible("iou" in w)
        self.output_row.setVisible("output_mode" in w)
        self.epsilon_row.setVisible("mask_epsilon" in w)
        self.prompt_row.setVisible("prompt_mode" in w)
        self.filter_row.setVisible("class_filter" in w or "preserve" in w)
        self.btn_filter.setVisible("class_filter" in w)
        self.btn_existing.setVisible("preserve" in w)
        self.lbl_sam_hint.setVisible("sam_hint" in w)
        has_model = bool(widgets)
        self.btn_run.setVisible(has_model)
        self.btn_batch.setVisible(has_model and "sam_hint" not in w)

    def _guard_focus_before_disable(self):
        """批量禁用控件前保护焦点：焦点若停在即将被禁用的面板控件上
        （如刚点击的「运行当前图」），先交还标注画布。否则 Qt 会把焦点抛到
        下拉框等文本类控件，全局 A/D 切图快捷键被「文本输入焦点」守卫吞掉。
        不在禁用清单内的控件（搜索框等）焦点一律不动。"""
        from PySide6.QtWidgets import QApplication
        fw = QApplication.focusWidget()
        if fw is None or not fw.isEnabled():
            return
        targets = tuple(getattr(self, n, None) for n in (
            "btn_model", "btn_run", "btn_batch", "sp_conf", "sp_iou",
            "sp_epsilon", "cmb_output", "cmb_prompt", "btn_filter",
            "btn_existing", "btn_manage"))
        if fw not in targets:
            return
        ctrl = self._current_ctrl()
        view = getattr(ctrl, "view", None) if ctrl is not None else None
        if view is not None:
            view.setFocus()

    def _set_params_enabled(self, on):
        """参数控件整体启停（加载期/失败后置灰，布局保留）。"""
        if not on:
            self._guard_focus_before_disable()
        self.sp_conf.setEnabled(on)
        self.sp_iou.setEnabled(on)
        self.sp_epsilon.setEnabled(on)
        self.cmb_output.setEnabled(on)
        self.cmb_prompt.setEnabled(on)
        self.btn_filter.setEnabled(on)
        self.btn_existing.setEnabled(on)

    @Slot()
    def _on_prediction_started(self):
        self._set_tools_enabled(False)

    @Slot()
    def _on_prediction_finished(self):
        self._set_tools_enabled(True)

    def _set_tools_enabled(self, on):
        if self._loading_model:
            return  # 加载/下载期间保持锁定，推理信号不得解锁
        if not on:
            self._guard_focus_before_disable()
        self.btn_model.setEnabled(on)
        self.btn_run.setEnabled(on and bool(self.current_payload)
                                and not self.current_payload.get("interactive"))
        self.btn_batch.setEnabled(on and bool(self.current_payload)
                                  and not self.current_payload.get("interactive"))
        self.sp_conf.setEnabled(on)
        self.sp_iou.setEnabled(on)
        self.sp_epsilon.setEnabled(on)
        self.cmb_output.setEnabled(on)
        self.cmb_prompt.setEnabled(on)
        self.btn_filter.setEnabled(on)
        self.btn_existing.setEnabled(on)
        self.btn_manage.setEnabled(on)
        self._sync_model_mirrors()

    # ---------- 参数 ----------
    def _on_conf_changed(self, v):
        self.manager.set_conf(v)
        _settings().setValue("auto_label_conf", float(v))

    def _on_iou_changed(self, v):
        self.manager.set_iou(v)
        _settings().setValue("auto_label_iou", float(v))

    def _on_epsilon_changed(self, v):
        self.manager.set_mask_epsilon(v)
        _settings().setValue("auto_label_epsilon", float(v))

    def _on_prompt_changed(self, _idx):
        mode = self.cmb_prompt.currentData() or "auto"
        self.manager.set_prompt_mode(mode)
        _settings().setValue("auto_label_prompt_mode", mode)

    def _on_output_changed(self, _idx):
        mode = self.cmb_output.currentData()
        if mode:
            self.manager.set_output_mode(mode)

    def _filter_key(self, model_id):
        return f"auto_label_filter_{model_id}"

    def _load_filter(self, model_id):
        raw = _settings().value(self._filter_key(model_id), "", type=str)
        try:
            return json.loads(raw) if raw else []
        except Exception:
            return []

    def _show_class_filter(self):
        labels = (self.current_payload or {}).get("labels", [])
        if not labels:
            QMessageBox.information(self, "提示", "当前模型没有类别表")
            return
        dlg = _ClassFilterDialog(labels, self._enabled_labels, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._enabled_labels = dlg.enabled_names()
            self.manager.set_filter_classes(self._enabled_labels)
            _settings().setValue(
                self._filter_key(self.current_payload.get("id", "")),
                json.dumps(self._enabled_labels, ensure_ascii=False))

    # ---------- 运行 ----------
    def _current_ctrl(self):
        rw = self.review_window
        if not getattr(rw, "label_annotation_mode", False):
            return None
        return getattr(rw, "_label_anno_ctrl", None)

    def run_current(self):
        ctrl = self._current_ctrl()
        if ctrl is None:
            self._toast("请先进入标注模式")
            return
        if not self.current_payload:
            if self._pending_restore:
                self._auto_action_after_load = "run"
                self.manager.load_model(self._pending_restore)
                self._toast("正在加载上次模型，完成后自动运行")
                return
            self._toast("请先选择模型")
            return
        img = ctrl._resolve_edit_image_path() or ctrl._current_image_path
        if not img or not os.path.isfile(img):
            self._toast("当前没有可推理的图片")
            return
        self.manager.predict_shapes_threading(
            img, replace=self._replace_existing)

    def open_batch(self):
        if self._current_ctrl() is None:
            self._toast("请先进入标注模式")
            return
        if not self.current_payload:
            if self._pending_restore:
                self._auto_action_after_load = "batch"
                self.manager.load_model(self._pending_restore)
                self._toast("正在加载上次模型，完成后打开批量对话框")
                return
            self._toast("请先选择模型")
            return
        if self._batch_dialog is not None:
            try:
                self._batch_dialog.close()
            except Exception:
                pass
        self._batch_dialog = _BatchDialog(self, self)
        self._batch_dialog.show()

    def _toast(self, text):
        rw = self.review_window
        if rw is not None and hasattr(rw, "show_floating_toast"):
            rw.show_floating_toast(text, center=True)

    # ---------- 自定义模型 / 管理 ----------
    def _load_custom(self):
        dlg = _CustomModelDialog(self, self.manager)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_config:
            return
        try:
            path = self.manager.save_custom_config(dlg.result_config)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", str(e))
            return
        self.manager.load_model(path)

    def _show_manage_menu(self, anchor=None):
        menu = QMenu(self)
        payload = self.current_payload or {}
        act_open = menu.addAction("打开模型所在文件夹")
        act_open.setEnabled(bool(payload))
        menu.addSeparator()
        act_remove = menu.addAction("移除当前自定义模型")
        act_remove.setEnabled(bool(payload.get("is_custom")))
        act_delete = menu.addAction("删除当前模型已下载权重")
        cfg = self.manager.find_config(payload.get("config_file", ""))
        can_delete = False
        if cfg is not None and not cfg.get("is_custom"):
            can_delete = True
        act_delete.setEnabled(can_delete)
        sub_restore = _add_restore_hidden_menu(menu, self.manager)
        menu.addSeparator()
        act_refresh = menu.addAction("刷新模型列表")
        gear = anchor or self.btn_manage
        chosen = menu.exec(gear.mapToGlobal(gear.rect().bottomLeft()))
        if chosen is None:
            return
        if _is_restore_action(sub_restore, chosen):
            self.manager.set_model_hidden(chosen.data(), False)
            self._toast(f"已恢复「{chosen.text()}」")
        elif chosen is act_open:
            self._open_model_folder()
        elif chosen is act_remove:
            self.manager.remove_custom_model(payload.get("config_file", ""))
        elif chosen is act_delete:
            if QMessageBox.question(
                    self, "确认", "删除已下载的权重文件？（下次使用需重新下载）") \
                    == QMessageBox.StandardButton.Yes:
                self.manager.delete_weights(payload.get("config_file", ""))
        elif chosen is act_refresh:
            self.manager.reload_model_configs()

    def _open_model_folder(self):
        """资源管理器打开当前模型权重所在文件夹。

        优先取实际权重文件的目录（自定义模型可能挂在任意位置）；
        其次取模型目录 models/<id>/；都不存在（未下载）时提示。
        """
        payload = self.current_payload or {}
        cfg = self.manager.find_config(payload.get("config_file", ""))
        folder = ""
        if cfg is not None:
            for raw in (cfg.get("weights", {}) or {}).values():
                if raw and os.path.isabs(raw) and os.path.isfile(raw):
                    folder = os.path.dirname(os.path.abspath(raw))
                    break
            if not folder:
                md = cfg.get("model_dir", "")
                if md and os.path.isdir(md):
                    folder = md
        if not folder or not os.path.isdir(folder):
            self._toast("模型文件夹不存在（权重可能尚未下载）")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(folder)  # Windows 资源管理器
            else:
                import subprocess
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            self._toast(f"打开文件夹失败: {e}")


# ===================== 交互标注 tab =====================

def _sam2_weight_paths(cfg):
    """解析交互分割配置的 encoder/decoder 绝对路径与权重目录。

    返回 (enc, dec, norm_dir)；配置缺 weights.encoder/decoder 时返回 None。
    相对路径按 model_dir 拼接（与 manager._ensure_weights 同口径）。
    """
    w = (cfg or {}).get("weights", {}) or {}
    md = (cfg or {}).get("model_dir", "")

    def _resolve(raw):
        if not raw:
            return ""
        if os.path.isabs(raw):
            return os.path.abspath(raw)
        return os.path.join(md, raw) if md else ""

    enc, dec = _resolve(w.get("encoder")), _resolve(w.get("decoder"))
    if not enc or not dec:
        return None
    return enc, dec, os.path.normpath(os.path.dirname(enc))


class _InteractiveLoadWorker(QThread):
    """交互模型加载线程：权重补齐（独立下载通道）→ 建 SAM2 实例 → 预热。

    与自动标注管理器的加载线程完全独立：不卸载/不占用管理器当前模型，
    下载进度/取消走本线程自己的信号与 Event（管理分离）。
    """
    progress = Signal(int, int)
    status = Signal(str)
    finished_ok = Signal(object, str, str)   # model, norm_dir, config_file
    failed = Signal(str)

    _MIN_WEIGHT_BYTES = 1024   # 与 manager 同口径：小于此尺寸视为损坏残file

    def __init__(self, cfg, enc, dec, norm_dir, factory, catalog,
                 cancel_event, parent=None):
        super().__init__(parent)
        self._cfg = cfg
        self._enc, self._dec, self._norm = enc, dec, norm_dir
        self._factory = factory
        self._catalog = catalog or {}
        self._cancel = cancel_event

    def _ensure_weights(self):
        from auto_labeling.downloader import download_file
        entry = self._catalog.get(self._cfg.get("id"), {})
        files = {f.get("name"): f for f in entry.get("files", [])}
        for target in (self._enc, self._dec):
            if os.path.isfile(target):
                if os.path.getsize(target) >= self._MIN_WEIGHT_BYTES:
                    continue
                try:
                    os.remove(target)   # 损坏残file：清掉重下
                except OSError:
                    pass
            raw = os.path.basename(target)
            info = files.get(raw) or {}
            if not info.get("urls"):
                if entry.get("local_export"):
                    raise FileNotFoundError(
                        f"本地导出资产缺失: {raw}。{entry.get('note', '')}")
                raise FileNotFoundError(
                    f"权重缺失且无下载地址: {raw}（请用「加载自定义模型」手动指定）")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            download_file(
                info["urls"], target,
                sha256=info.get("sha256", ""),
                on_progress=lambda d, t: self.progress.emit(d, t),
                cancel_event=self._cancel,
                on_status=lambda s: self.status.emit(s))

    def run(self):
        try:
            self._ensure_weights()
            if self._factory is None:
                raise RuntimeError("SAM2 模型工厂未注入（主程序 set_sam2_factory）")
            self.status.emit("正在初始化交互模型…")
            model = self._factory(self._enc, self._dec)
            try:
                model.warmup()
            except Exception:
                pass   # 预热失败不致命：首次推理仍可用
            self.finished_ok.emit(model, self._norm,
                                  self._cfg.get("config_file", ""))
        except Exception as e:
            from auto_labeling.downloader import DownloadCancelled
            if isinstance(e, DownloadCancelled):
                self.failed.emit("下载已取消")
            else:
                self.failed.emit(str(e))


class InteractivePanel(QWidget):
    """交互标注 tab：独立管理 F1/F3 共享 SAM2 模型（与自动标注/跟踪分离）。

    - 模型列表只含「收藏模型 / 交互分割」两类（allow_types=SEG_TYPES）；
    - 选择模型 → 独立线程补齐权重并建 SAM2InteractiveModel，写入主窗口
      共享实例（rw._shared_sam_model/_dir），**不触碰管理器加载的 YOLO**；
    - 齿轮菜单/收藏/上次模型记忆均为交互 tab 独立口径；
    - 参数区只暴露 F1/F3 落盘管线消费的「轮廓点距」一项；边缘平滑不在面板暴露，
      落盘管线按固定窗口平滑（与涂抹盖印管线一致）。
    """

    def __init__(self, review_window, manager, parent=None):
        super().__init__(parent)
        self.review_window = review_window
        self.manager = manager
        self._current_cfg = None        # 当前选中的交互模型配置
        self._loading = False
        self._load_thread = None
        self._load_worker = None
        self._cancel_download = None    # threading.Event（启动加载时创建）
        self.setMinimumWidth(220)
        self._build_ui()
        self._connect_manager()
        self._restore_params()
        self.maybe_restore_last_model()
        self.sync_external_state()

    # ---------- UI ----------
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        self.btn_model = QPushButton("选择交互模型…  ▾")
        self.btn_model.setToolTip("点击选择交互分割模型（F1/F3 使用，可搜索）")
        self.btn_model.setCursor(Qt.CursorShape.PointingHandCursor)
        # 与自动标注 tab 同款蓝色高亮主按钮
        self.btn_model.setStyleSheet(
            "QPushButton { background-color: #2f6fed; color: #ffffff;"
            " font-weight: bold; border: none; border-radius: 4px;"
            " padding: 7px 10px; text-align: left; }"
            "QPushButton:hover { background-color: #4a83f2; }"
            "QPushButton:pressed { background-color: #2559c4; }"
            "QPushButton:disabled { background-color: #a8bfe6; color: #f2f2f2; }")
        self.btn_model.clicked.connect(self._show_dropdown)
        row_model = QHBoxLayout()
        row_model.setContentsMargins(0, 0, 0, 0)
        row_model.setSpacing(6)
        row_model.addWidget(self.btn_model, 1)
        self.btn_manage = _GearButton()
        self.btn_manage.setToolTip("交互模型管理：移除自定义模型 / 删除已下载权重 / 刷新列表")
        self.btn_manage.clicked.connect(self._show_manage_menu)
        row_model.addWidget(self.btn_manage, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(row_model)

        from auto_labeling import SEG_TYPES
        self.dropdown = _ModelDropdown(self, allow_types=SEG_TYPES)
        self.dropdown.modelSelected.connect(self._on_model_selected)
        self.dropdown.customRequested.connect(self._load_custom)
        self.dropdown.favoritesChanged.connect(self._on_favorites_changed)
        self.dropdown.removeRequested.connect(self._on_remove_requested)
        self._fav_key = "interactive_favorites"
        try:
            favs = json.loads(
                _settings().value("interactive_favorites", "", type=str) or "[]")
        except Exception:
            favs = []
        self.dropdown.set_favorites(favs if isinstance(favs, list) else [])

        self.lbl_status = QLabel("未选择交互模型")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size: 11px;")
        lay.addWidget(self.lbl_status)

        self.download_row = QWidget()
        dl = QHBoxLayout(self.download_row)
        dl.setContentsMargins(0, 0, 0, 0)
        self.download_bar = QProgressBar()
        self.download_bar.setTextVisible(True)
        self.btn_cancel_download = QPushButton("取消")
        self.btn_cancel_download.setFixedWidth(48)
        self.btn_cancel_download.clicked.connect(self._cancel_load)
        dl.addWidget(self.download_bar, 1)
        dl.addWidget(self.btn_cancel_download)
        self.download_row.setVisible(False)
        lay.addWidget(self.download_row)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(line)

        # 参数区：F1/F3 落盘管线消费的「轮廓点距」。
        # 不提供边缘平滑设置：落盘管线按固定窗口平滑，无需用户调节。
        row_sp = QHBoxLayout()
        row_sp.setContentsMargins(0, 0, 0, 0)
        row_sp.addWidget(QLabel("轮廓点距"))
        self.sp_spacing = QDoubleSpinBox()
        self.sp_spacing.setRange(0.5, 2.0)
        self.sp_spacing.setDecimals(1)
        self.sp_spacing.setSingleStep(0.1)
        self.sp_spacing.setValue(1.0)
        self.sp_spacing.setSuffix("×")
        self.sp_spacing.setToolTip(
            "缩放交互/涂抹落盘轮廓的顶点间距：\n"
            "越小顶点越密（更贴合边缘，文件更大），越大越稀疏（更平滑简洁）")
        self.sp_spacing.valueChanged.connect(self._on_spacing_changed)
        row_sp.addWidget(self.sp_spacing, 1)
        lay.addLayout(row_sp)

        self.lbl_hint = QLabel(
            "F1 点选分割 · F3 悬停预测 · 拖拽框选\n"
            "点击画布加提示点，Enter 确认落盘为多边形")
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet("font-size: 11px;")
        lay.addWidget(self.lbl_hint)

        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(line2)
        lay.addStretch()

    def _connect_manager(self):
        # 只监听列表刷新（下载/加载信号走本面板独立通道，管理分离）
        self.manager.model_configs_changed.connect(self._on_configs_changed)

    def _restore_params(self):
        s = _settings()
        scale = s.value("interactive_spacing_scale", 1.0, type=float)
        self.sp_spacing.blockSignals(True)
        self.sp_spacing.setValue(min(2.0, max(0.5, float(scale))))
        self.sp_spacing.blockSignals(False)
        self._apply_params()

    def _apply_params(self):
        rw = self.review_window
        if rw is not None:
            rw._interactive_spacing_scale = float(self.sp_spacing.value())

    def _on_spacing_changed(self, v):
        rw = self.review_window
        if rw is not None:
            rw._interactive_spacing_scale = float(v)
        _settings().setValue("interactive_spacing_scale", float(v))

    # ---------- 列表 / 状态 ----------
    def _interactive_configs(self):
        from auto_labeling import SEG_TYPES
        return [c for c in (getattr(self.manager, "model_configs", []) or [])
                if c.get("model_type") in SEG_TYPES]

    def _on_configs_changed(self, _configs):
        cfgs = self._interactive_configs()
        cur = (self._current_cfg or {}).get("config_file", "")
        if cur and not any(c.get("config_file") == cur for c in cfgs):
            self._current_cfg = None   # 当前模型被移除：回退共享目录推导
        self.refresh_button()

    def refresh_button(self):
        """按主窗口共享 SAM2 目录反推当前模型（兼容 F1/F3 兜底加载等外部换模）。"""
        if self._loading:
            return
        rw = self.review_window
        shared_dir = getattr(rw, "_shared_sam_model_dir", None)
        if shared_dir:
            for c in self._interactive_configs():
                paths = _sam2_weight_paths(c)
                if paths and paths[2] == os.path.normpath(shared_dir):
                    self._current_cfg = c
                    self.btn_model.setText(f"{c.get('title', c.get('id'))}  ▾")
                    self.btn_model.setToolTip("")
                    return
        if self._current_cfg is not None:
            c = self._current_cfg
            self.btn_model.setText(f"{c.get('title', c.get('id'))}  ▾")
        else:
            self.btn_model.setText("选择交互模型…  ▾")

    def sync_external_state(self):
        """外部链路变化（F1/F3 兜底加载 / 管理器卸载换模）后同步面板状态。

        除按钮名外同步刷新模型列表下方提示：共享实例在 → 就绪，不在 → 未选择。
        面板自身加载线程进行中不打断（状态由加载信号驱动）。
        """
        if self._loading:
            return
        self.refresh_button()
        rw = self.review_window
        if getattr(rw, "_shared_sam_model", None) is not None:
            self.lbl_status.setText("交互模型就绪：F1 点选分割 · F3 悬停预测")
        else:
            self.lbl_status.setText("未选择交互模型")

    def maybe_restore_last_model(self):
        """启动预览上次交互模型（不加载权重；F1/F3 仍按 sam_model_dir 兜底）。"""
        last = _settings().value("interactive_last_model", "", type=str)
        if not last:
            return
        cfg = self.manager.find_config(last)
        if cfg is None:
            return
        from auto_labeling import SEG_TYPES
        if cfg.get("model_type") not in SEG_TYPES:
            return
        self._current_cfg = cfg
        self.btn_model.setText(f"{cfg.get('title', cfg.get('id'))}  ▾")
        self.btn_model.setToolTip("上次使用的交互模型（点击重新选择加载）")

    def _show_dropdown(self, anchor=None):
        cfgs = self._interactive_configs()
        loaded = ""
        rw = self.review_window
        shared_dir = getattr(rw, "_shared_sam_model_dir", None)
        if shared_dir and getattr(rw, "_shared_sam_model", None) is not None:
            for c in cfgs:
                paths = _sam2_weight_paths(c)
                if paths and paths[2] == os.path.normpath(shared_dir):
                    loaded = c.get("config_file", "")
                    break
        cur = loaded or (self._current_cfg or {}).get("config_file", "")
        self.dropdown.set_data(cfgs, loaded, cur)
        self.dropdown.popup_below(anchor or self.btn_model)

    def _on_favorites_changed(self, ids):
        _settings().setValue(
            "interactive_favorites", json.dumps(list(ids), ensure_ascii=False))

    def _on_remove_requested(self, config_file):
        """下拉列表垃圾桶：自定义模型取消登记；内置模型移出列表（可恢复）。"""
        cfg = next((c for c in self.manager.model_configs
                    if c.get("config_file") == config_file), None)
        if cfg is None:
            return
        title = cfg.get("title", cfg.get("id"))
        if cfg.get("is_custom"):
            if QMessageBox.question(
                    self, "确认",
                    f"从列表移除自定义模型「{title}」？\n"
                    "仅取消登记，不删除权重文件；需要时可通过"
                    "「加载自定义模型」重新添加。") != QMessageBox.StandardButton.Yes:
                return
            if not self.manager.remove_custom_model(config_file):
                return
            self._toast(f"已移除自定义模型「{title}」")
        else:
            if not self.manager.set_model_hidden(config_file, True):
                return
            self._toast(f"已从列表移除「{title}」（⚙ 菜单 → 恢复已移除的模型 可找回）")
        if self._current_cfg is not None and \
                self._current_cfg.get("config_file") == config_file:
            self._current_cfg = None
            self.refresh_button()
        self._drop_favorite(cfg.get("id"))
        if self.dropdown.isVisible():
            self._show_dropdown(self.btn_model)

    def _drop_favorite(self, model_id):
        """移出列表的模型同时取消收藏，避免收藏名单残留。"""
        if not model_id:
            return
        try:
            favs = json.loads(
                _settings().value(self._fav_key, "", type=str) or "[]")
        except Exception:
            favs = []
        favs = [i for i in favs if i != model_id]
        _settings().setValue(self._fav_key, json.dumps(favs, ensure_ascii=False))
        self.dropdown.set_favorites(favs)

    # ---------- 加载（独立线程，不触碰管理器当前模型） ----------
    def _on_model_selected(self, config_file):
        if self._loading:
            return
        cfg = self.manager.find_config(config_file)
        if cfg is None:
            self._toast("未找到该模型配置，请刷新列表")
            return
        paths = _sam2_weight_paths(cfg)
        if paths is None:
            self._toast("配置缺少 encoder/decoder 权重路径")
            return
        enc, dec, norm = paths
        if (not os.path.isfile(enc) or not os.path.isfile(dec)) \
                and not confirm_model_license(self, cfg):
            return          # 需要下载且用户不同意权重许可
        rw = self.review_window
        # 同目录已加载：直接复用共享实例（不重复建会话）
        if (getattr(rw, "_shared_sam_model", None) is not None
                and getattr(rw, "_shared_sam_model_dir", None) == norm
                and os.path.isfile(enc) and os.path.isfile(dec)):
            self._current_cfg = cfg
            self.btn_model.setText(f"{cfg.get('title', cfg.get('id'))}  ▾")
            self.btn_model.setToolTip("")
            _settings().setValue("interactive_last_model", config_file)
            self.lbl_status.setText("交互模型就绪：F1 点选分割 · F3 悬停预测")
            self._toast("已复用当前交互模型")
            return
        # 管理器若仍持有 SAM2（旧链路/自定义误载）：先卸载，保证交互选择生效
        # （管理器持有 YOLO 时不受影响）
        try:
            m, _d = self.manager.get_loaded_sam2()
            if m is not None:
                self.manager.unload_model()
        except Exception:
            pass
        self._start_load(cfg, enc, dec, norm)

    def _start_load(self, cfg, enc, dec, norm):
        from threading import Event
        self._loading = True
        self._cancel_download = Event()
        self.btn_model.setEnabled(False)
        self.btn_manage.setEnabled(False)
        self.btn_model.setText(f"加载中: {cfg.get('title', cfg.get('id'))}…")
        self.lbl_status.setText("正在准备交互模型…")
        self.download_row.setVisible(False)
        factory = getattr(self.manager, "_sam2_factory", None)
        catalog = getattr(self.manager, "_catalog", {})
        self._load_worker = _InteractiveLoadWorker(
            cfg, enc, dec, norm, factory, catalog, self._cancel_download)
        self._load_thread = self._load_worker
        self._load_worker.progress.connect(self._on_download_progress)
        self._load_worker.status.connect(self._on_status)
        self._load_worker.finished_ok.connect(self._on_load_ok)
        self._load_worker.failed.connect(self._on_load_failed)
        self._load_worker.finished.connect(self._on_thread_finished)
        self._load_worker.start()

    def _cancel_load(self):
        if self._cancel_download is not None:
            self._cancel_download.set()

    def _on_thread_finished(self):
        self._load_thread = None
        self._load_worker = None

    def _on_status(self, text):
        self.lbl_status.setText(str(text))

    def _on_download_progress(self, done, total):
        self.download_row.setVisible(True)
        if total > 0:
            self.download_bar.setRange(0, total)
            self.download_bar.setValue(done)
            self.download_bar.setFormat(
                f"%p%  ({done / 1048576:.1f}/{total / 1048576:.1f} MB)")
        else:
            self.download_bar.setRange(0, 0)
            self.download_bar.setFormat(f"{done / 1048576:.1f} MB")

    def _on_load_ok(self, model, norm_dir, config_file):
        self._loading = False
        self.download_row.setVisible(False)
        self.btn_model.setEnabled(True)
        self.btn_manage.setEnabled(True)
        rw = self.review_window
        old = getattr(rw, "_shared_sam_model", None)
        # 清画布旧模型/embedding 缓存、退出进行中的 F1/F3（与菜单换模同序列）
        if hasattr(rw, "_on_ai_seg_model_changed"):
            try:
                rw._on_ai_seg_model_changed()
            except Exception:
                pass
        # 释放旧共享实例的文件句柄（管理器持有的实例归管理器，不在此关闭）
        mgr_owned = None
        try:
            mgr_owned, _d = self.manager.get_loaded_sam2()
        except Exception:
            pass
        if old is not None and old is not model and old is not mgr_owned:
            try:
                old.close()
            except Exception:
                pass
        if rw is not None:
            rw._shared_sam_model = model
            rw._shared_sam_model_dir = norm_dir
        cfg = self.manager.find_config(config_file)
        self._current_cfg = cfg
        title = (cfg or {}).get("title") or (cfg or {}).get("id") or "交互模型"
        self.btn_model.setText(f"{title}  ▾")
        self.btn_model.setToolTip("")
        self.lbl_status.setText("交互模型就绪：F1 点选分割 · F3 悬停预测")
        _settings().setValue("sam_model_dir", norm_dir)
        _settings().setValue("interactive_last_model", config_file)
        # 若正处于交互模式：用新模型重新编码当前图
        ctrl = getattr(rw, "_label_anno_ctrl", None)
        if ctrl is not None and getattr(ctrl, "_interactive_mode", False):
            try:
                ctrl._interactive_ensure_crop(0, 0)
            except Exception:
                pass
        # 下载可能改变权重就位状态：刷新列表角标（两 tab 同步）
        try:
            self.manager.reload_model_configs()
        except Exception:
            pass
        self._toast("交互模型已加载")

    def _on_load_failed(self, msg):
        self._loading = False
        self.download_row.setVisible(False)
        self.download_bar.setRange(0, 100)
        self.btn_model.setEnabled(True)
        self.btn_manage.setEnabled(True)
        self.lbl_status.setText(f"交互模型加载失败: {msg}")
        self.refresh_button()
        self._toast(f"交互模型加载失败: {msg}")

    # ---------- 自定义模型 / 管理 ----------
    def _load_custom(self):
        dlg = _CustomModelDialog(self, self.manager)
        idx = dlg.cmb_task.findData("sam2")
        if idx >= 0:
            dlg.cmb_task.setCurrentIndex(idx)   # 交互 tab 默认 SAM2 任务类型
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_config:
            return
        try:
            path = self.manager.save_custom_config(dlg.result_config)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", str(e))
            return
        from auto_labeling import SEG_TYPES
        if dlg.result_config.get("model_type") in SEG_TYPES:
            self._on_model_selected(path)
        else:
            self.manager.reload_model_configs()
            self._toast("该模型非交互分割类型：已登记，可在自动标注 tab 使用")

    def _show_manage_menu(self, anchor=None):
        menu = QMenu(self)
        cfg = self._current_cfg
        act_open = menu.addAction("打开模型所在文件夹")
        act_open.setEnabled(cfg is not None)
        menu.addSeparator()
        act_remove = menu.addAction("移除当前自定义模型")
        act_remove.setEnabled(bool(cfg and cfg.get("is_custom")))
        act_delete = menu.addAction("删除当前模型已下载权重")
        act_delete.setEnabled(bool(cfg and not cfg.get("is_custom")))
        sub_restore = _add_restore_hidden_menu(menu, self.manager)
        menu.addSeparator()
        act_refresh = menu.addAction("刷新模型列表")
        gear = anchor or self.btn_manage
        chosen = menu.exec(gear.mapToGlobal(gear.rect().bottomLeft()))
        if chosen is None:
            return
        if _is_restore_action(sub_restore, chosen):
            self.manager.set_model_hidden(chosen.data(), False)
            self._toast(f"已恢复「{chosen.text()}」")
        elif chosen is act_open:
            self._open_model_folder()
        elif chosen is act_remove:
            self.manager.remove_custom_model(cfg.get("config_file", ""))
            self._current_cfg = None
            self.refresh_button()
        elif chosen is act_delete:
            if QMessageBox.question(
                    self, "确认", "删除已下载的权重文件？（下次使用需重新下载）") \
                    == QMessageBox.StandardButton.Yes:
                self.manager.delete_weights(cfg.get("config_file", ""))
        elif chosen is act_refresh:
            self.manager.reload_model_configs()

    def _open_model_folder(self):
        cfg = self._current_cfg
        folder = ""
        if cfg is not None:
            paths = _sam2_weight_paths(cfg)
            if paths:
                for p in (paths[0], paths[1]):
                    if os.path.isfile(p):
                        folder = os.path.dirname(os.path.abspath(p))
                        break
                if not folder:
                    folder = paths[2]
        if not folder or not os.path.isdir(folder):
            self._toast("模型文件夹不存在（权重可能尚未下载）")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(folder)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            self._toast(f"打开文件夹失败: {e}")

    def _toast(self, text):
        rw = self.review_window
        if rw is not None and hasattr(rw, "show_floating_toast"):
            rw.show_floating_toast(text, center=True)