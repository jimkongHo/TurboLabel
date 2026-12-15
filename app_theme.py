# -*- coding: utf-8 -*-
"""应用主题：
Fusion 风格 + QPalette 配色 + 一段全局 QSS，自动适配系统深/浅色。

说明：
- 深/浅色自动检测：优先环境变量 DARK_MODE（"1"=深色），其次 darkdetect，
  缺失时回退 Windows 注册表，最后默认浅色。
- 扩展配色方案（护眼纸色/豆沙绿/深蓝夜色/高对比）：Fusion 底座不变，
  在 LIGHT/DARK 基础上派生颜色字典（SCHEMES 注册表），按深/浅归属映射
  DARK_MODE，全应用 is_dark_mode() 二分逻辑自动跟随。
- Agent 面板（label_agent_panel.py 的 LabelAgentPanel）为可停靠 QDockWidget 的内容，
  背景由主窗口提供，内部控件走本主题的全局 QSS。
"""

import os

from PySide6.QtGui import QColor, QPalette

try:
    import darkdetect
except Exception:
    darkdetect = None


def _windows_dark_mode():
    """Windows 注册表读取系统深色模式（darkdetect 缺失时的回退）。"""
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        )
        value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        winreg.CloseKey(key)
        return value == 0
    except Exception:
        return None


_CHECKMARK_CACHE = {}
_GLYPH_CACHE = {}


def _glyph_path(kind: str, color_hex: str) -> str:
    """绘制 SpinBox 增减箭头 / 单选选中圆点的小图标并存临时 PNG，返回正斜杠路径。

    QSS 接管 ::up-arrow/::down-arrow 后不提供 image 箭头会整体不可见；
    单选 indicator 同理需要显式圆点图。结果按 (kind, 颜色) 缓存；失败返回空串。"""
    key = (kind, (color_hex or "").upper())
    if key in _GLYPH_CACHE:
        return _GLYPH_CACHE[key]
    path = ""
    try:
        from PySide6.QtCore import Qt, QPointF
        from PySide6.QtGui import QColor, QPainter, QPixmap, QPolygonF
        import tempfile

        if kind == "radio_dot":
            pixmap = QPixmap(14, 14)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color_hex))
            painter.drawEllipse(QPointF(7, 7), 3.5, 3.5)
            painter.end()
        else:
            pixmap = QPixmap(10, 10)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color_hex))
            if kind == "up":
                poly = QPolygonF([QPointF(2, 6.5), QPointF(8, 6.5),
                                  QPointF(5, 3.0)])
            else:
                poly = QPolygonF([QPointF(2, 3.5), QPointF(8, 3.5),
                                  QPointF(5, 7.0)])
            painter.drawPolygon(poly)
            painter.end()
        fd, tmp = tempfile.mkstemp(suffix=".png", prefix=f"glyph_{kind}_")
        os.close(fd)
        pixmap.save(tmp)
        path = tmp.replace("\\", "/")
        _GLYPH_CACHE[key] = path
    except Exception:
        path = ""
    return path


def _checkmark_path(color_hex: str) -> str:
    """绘制 √ 勾选图形并保存为临时 PNG 文件，返回正斜杠路径；失败返回空字符串。

    图形四周保留约 1px 透明边距，避免被 indicator 边框裁剪；结果按颜色缓存。"""
    key = (color_hex or "").upper()
    if key in _CHECKMARK_CACHE:
        return _CHECKMARK_CACHE[key]
    path = ""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
        import tempfile

        pixmap = QPixmap(14, 14)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color_hex), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(4, 7, 6, 10)
        painter.drawLine(6, 10, 11, 4)
        painter.end()
        fd, tmp = tempfile.mkstemp(suffix=".png", prefix="checkmark_")
        os.close(fd)
        pixmap.save(tmp)
        path = tmp.replace("\\", "/")
        _CHECKMARK_CACHE[key] = path
    except Exception:
        path = ""
    return path


class AppTheme:
    # 现代配色：主色蓝 + 琥珀强调
    PRIMARY_LIGHT = "#2196F3"
    PRIMARY_DARK = "#1976D2"
    ACCENT_LIGHT = "#FFA000"
    ACCENT_DARK = "#FF8F00"

    LIGHT = {
        "window": "#FFFFFF",
        "window_text": "#212121",
        # 浅色主题：面板表面同样压到与主窗口同色（#FFFFFF），去掉 #F5F5F5/#E0E0E0
        # 那层灰底；层次改由描边/边框承担。Dock 标题抬头仍保留 #E0E0E0。
        "base": "#FFFFFF",
        "alternate_base": "#F0F0F0",
        "text": "#212121",
        "button": "#FAFAFA",
        "button_text": "#212121",
        "bright_text": "#000000",
        "highlight": PRIMARY_LIGHT,
        "highlighted_text": "#FFFFFF",
        "link": PRIMARY_LIGHT,
        "dark": "#455A64",
        "mid": "#9E9E9E",
        "midlight": "#E6E6E6",
        "light": "#F0F0F0",
        "border": "#D6D6D6",
        "toolbar_bg": "#FFFFFF",
        "dock_title_bg": "#F0F0F0",
        "canvas_bg": "#F5F5F5",
        "dock_title_text": "#444444",
        "success": "#4CAF50",
        "warning": "#FFC107",
        "error": "#F44336",
        "panel_bg": "#FFFFFF",
        "selection": "#BBDEFB",
        "tooltip_bg": "#FFFFFF",
        "tooltip_text": "#212121",
        "warning_text": "#B45309",
        "success_text": "#15803D",
        "bubble_local_bg": "#DCEDFF",
        "bubble_local_text": "#005FB8",
        "bubble_other_bg": "#F0F0F0",
        "bubble_other_text": "#404040",
    }

    DARK = {
        "window": "#212121",
        "window_text": "#EEEEEE",
        # 深色主题：面板表面统一压到与主窗口同色（#212121），不再比窗口亮 15–30 级，
        # 避免「有些 dock 面板发灰、有些偏黑」的不一致观感；层次改由描边/边框承担。
        "base": "#212121",
        "alternate_base": "#2E2E2E",
        "text": "#EEEEEE",
        "button": "#2A2A2A",
        "button_text": "#EEEEEE",
        "bright_text": "#FFFFFF",
        "highlight": PRIMARY_DARK,
        "highlighted_text": "#FFFFFF",
        "link": PRIMARY_LIGHT,
        "dark": "#1A1A1A",
        "mid": "#616161",
        "midlight": "#383838",
        "light": "#2C2C2C",
        # 边框统一压到低对比（#3A3A3A）：控件/面板不再被一圈亮描边框住，
        # 整片深色 + 细弱分隔的专业观感；聚焦/悬停仍用强调色提示
        "border": "#3A3A3A",
        "toolbar_bg": "#212121",
        # Dock 面板头：压暗的 #303030 顶部条（比 body 略亮一档、不突兀），
        # 文字 #E6E6E6 保持可读；与 body 无缝相接，边框与标题共用 mid 描边连成一体
        "dock_title_bg": "#303030",
        "canvas_bg": "#262626",
        "dock_title_text": "#E6E6E6",
        "success": "#4CAF50",
        "warning": "#FFC107",
        "error": "#F44336",
        "panel_bg": "#212121",
        "selection": "#2196f3",
        "tooltip_bg": "#424242",
        "tooltip_text": "#EEEEEE",
        "warning_text": "#FBBF24",
        "success_text": "#4ADE80",
        "bubble_local_bg": "#2A4A73",
        "bubble_local_text": "#8FC7FF",
        "bubble_other_bg": "#3C3C3C",
        "bubble_other_text": "#C9C9C9",
    }

    # ---- 扩展配色方案：在 LIGHT/DARK 基础上派生（dict 覆盖部分键），
    # 键集合与基础方案保持同步；Fusion 底座不变，只换调色板/QSS 颜色 ----

    # 护眼纸色：米黄纸底 + 暖棕文字（电子书阅读纸感）
    SEPIA = dict(LIGHT, **{
        "window": "#F7F1E3",
        "window_text": "#3B3226",
        "base": "#F7F1E3",
        "alternate_base": "#EFE6D0",
        "text": "#3B3226",
        "button": "#F1E9D6",
        "button_text": "#3B3226",
        "dark": "#6B5F49",
        "mid": "#A79B7F",
        "midlight": "#EAE0C9",
        "light": "#EFE7D3",
        "border": "#D8CDB4",
        "toolbar_bg": "#F7F1E3",
        "dock_title_bg": "#EDE4CE",
        "dock_title_text": "#5A4F3A",
        "canvas_bg": "#EFE8D5",
        "panel_bg": "#F7F1E3",
        "selection": "#E9DDBE",
        "tooltip_bg": "#FBF7EC",
        "tooltip_text": "#3B3226",
        "bubble_other_bg": "#EFE7D3",
        "bubble_other_text": "#4A4234",
    })

    # 豆沙绿：经典护眼绿底 + 深绿文字
    GREEN = dict(LIGHT, **{
        "window": "#C7EDCC",
        "window_text": "#1F3527",
        "base": "#C7EDCC",
        "alternate_base": "#B9E2BF",
        "text": "#1F3527",
        "button": "#BFE6C5",
        "button_text": "#1F3527",
        "dark": "#4C6B52",
        "mid": "#7BA883",
        "midlight": "#B2DDB9",
        "light": "#BEE4C4",
        "border": "#A3CFAA",
        "toolbar_bg": "#C7EDCC",
        "dock_title_bg": "#B9E2BF",
        "dock_title_text": "#2F4A36",
        "canvas_bg": "#BCE0C2",
        "panel_bg": "#C7EDCC",
        "selection": "#ABDBB3",
        "tooltip_bg": "#D4F2D8",
        "tooltip_text": "#1F3527",
        "bubble_other_bg": "#B9E2BF",
        "bubble_other_text": "#33473A",
    })

    # 深蓝夜色：Nord 极光冷蓝（Polar Night 底 + Snow Storm 字 + Frost 强调）
    NORD = dict(DARK, **{
        "window": "#2E3440",
        "window_text": "#ECEFF4",
        "base": "#2E3440",
        "alternate_base": "#3B4252",
        "text": "#ECEFF4",
        "button": "#353C4A",
        "button_text": "#ECEFF4",
        "highlight": "#5E81AC",
        "highlighted_text": "#ECEFF4",
        "link": "#88C0D0",
        "dark": "#242933",
        "mid": "#7B88A1",
        "midlight": "#3B4252",
        "light": "#373E4C",
        "border": "#434C5E",
        "toolbar_bg": "#2E3440",
        "dock_title_bg": "#3B4252",
        "dock_title_text": "#E5E9F0",
        "canvas_bg": "#333A47",
        "panel_bg": "#2E3440",
        "selection": "#4C566A",
        "tooltip_bg": "#3B4252",
        "tooltip_text": "#ECEFF4",
        "success": "#A3BE8C",
        "warning": "#EBCB8B",
        "error": "#BF616A",
        "warning_text": "#EBCB8B",
        "success_text": "#A3BE8C",
        "bubble_local_bg": "#3D4C63",
        "bubble_local_text": "#88C0D0",
        "bubble_other_bg": "#3B4252",
        "bubble_other_text": "#D8DEE9",
    })

    # 高对比：纯黑底白字 + 亮黄选中（黑字压黄底），标注看图时轮廓最醒目
    CONTRAST = dict(DARK, **{
        "window": "#000000",
        "window_text": "#FFFFFF",
        "base": "#000000",
        "alternate_base": "#1A1A1A",
        "text": "#FFFFFF",
        "button": "#111111",
        "button_text": "#FFFFFF",
        "highlight": "#FFD600",
        "highlighted_text": "#000000",
        "link": "#4FC3F7",
        "dark": "#0A0A0A",
        "mid": "#8C8C8C",
        "midlight": "#2A2A2A",
        "light": "#161616",
        "border": "#BFBFBF",
        "toolbar_bg": "#000000",
        "dock_title_bg": "#1A1A1A",
        "dock_title_text": "#FFFFFF",
        "canvas_bg": "#000000",
        "panel_bg": "#000000",
        "selection": "#4A4A4A",
        "tooltip_bg": "#1A1A1A",
        "tooltip_text": "#FFFFFF",
        "success": "#00E676",
        "warning": "#FFEA00",
        "error": "#FF5252",
        "warning_text": "#FFD600",
        "success_text": "#00E676",
        "bubble_local_bg": "#123B66",
        "bubble_local_text": "#8FC7FF",
        "bubble_other_bg": "#1E1E1E",
        "bubble_other_text": "#E0E0E0",
    })

    # 方案注册表：名称 → (菜单显示名, 颜色字典, 是否深色系)。
    # 深色系标记用于 DARK_MODE 映射：全应用 is_dark_mode() 的二分逻辑
    # （画布提示、气泡、图标置灰等）随新方案的深/浅归属自动适配，无需逐处修改。
    SCHEMES = {
        "light": ("浅色", LIGHT, False),
        "dark": ("深色", DARK, True),
        "sepia": ("护眼纸色", SEPIA, False),
        "green": ("豆沙绿", GREEN, False),
        "nord": ("深蓝夜色", NORD, True),
        "contrast": ("高对比", CONTRAST, True),
    }

    # saved_theme 的进程内缓存：get_color/alpha 是热路径，避免每次读 QSettings；
    # set_saved_theme 同步更新（本应用的主题只经它写入）。
    _SAVED_THEME_CACHE = None

    @staticmethod
    def is_dark_mode():
        """检测是否使用深色主题：环境变量 > darkdetect > Windows 注册表 > 默认浅色。"""
        if "DARK_MODE" in os.environ:
            return os.environ["DARK_MODE"] == "1"
        if darkdetect is not None:
            try:
                return bool(darkdetect.isDark())
            except Exception:
                pass
        reg = _windows_dark_mode()
        if reg is not None:
            return reg
        return False

    @staticmethod
    def current_colors():
        """当前生效方案的颜色字典：具名方案取自身字典，'system' 按 is_dark_mode 解析为 LIGHT/DARK。"""
        entry = AppTheme.SCHEMES.get(AppTheme.saved_theme())
        if entry is not None:
            return entry[1]
        return AppTheme.DARK if AppTheme.is_dark_mode() else AppTheme.LIGHT

    @staticmethod
    def get_color(color_name):
        """获取当前主题下的颜色值。"""
        colors = AppTheme.current_colors()
        return colors.get(color_name, "#FFFFFF" if not AppTheme.is_dark_mode() else "#212121")

    @staticmethod
    def safe_color(color_name, fallback=None):
        """取当前主题颜色，主题模块异常时回退到 fallback。"""
        try:
            return AppTheme.get_color(color_name)
        except Exception:
            return fallback if fallback else "#000000"

    @staticmethod
    def alpha(color_name, alpha):
        """取当前主题颜色并叠加 alpha，返回 rgba(r,g,b,alpha) 字符串。
        alpha 为 0-255 整数或 0-1 浮点均可，直接拼入 QSS。"""
        c = AppTheme.safe_color(color_name, "#808080")
        try:
            r = int(c[1:3], 16)
            g = int(c[3:5], 16)
            b = int(c[5:7], 16)
        except Exception:
            r, g, b = 128, 128, 128
        return f"rgba({r},{g},{b},{alpha})"

    @staticmethod
    def saved_theme():
        """读取用户保存的主题选择（'system'/'light'/'dark'/'sepia'/'green'/'nord'/'contrast'，
        默认 'system'）。首次读取后进程内缓存，set_saved_theme 同步更新。"""
        if AppTheme._SAVED_THEME_CACHE is not None:
            return AppTheme._SAVED_THEME_CACHE
        try:
            from PySide6.QtCore import QSettings
            theme = QSettings("TurboLabel", "TurboLabelReview").value(
                "app_theme", "system", type=str) or "system"
        except Exception:
            theme = "system"
        AppTheme._SAVED_THEME_CACHE = theme
        return theme

    @staticmethod
    def set_saved_theme(theme):
        """持久化用户主题选择（取值见 saved_theme），并同步进程内缓存。"""
        AppTheme._SAVED_THEME_CACHE = theme
        try:
            from PySide6.QtCore import QSettings
            QSettings("TurboLabel", "TurboLabelReview").setValue("app_theme", theme)
        except Exception:
            pass

    @staticmethod
    def apply_env_from_theme(theme):
        """根据主题选择设置 DARK_MODE 环境变量（'system' 时清除覆盖，恢复自动检测）。
        扩展方案按深/浅归属映射 0/1，全应用 is_dark_mode() 二分逻辑自动跟随。"""
        entry = AppTheme.SCHEMES.get(theme)
        if entry is not None:
            os.environ["DARK_MODE"] = "1" if entry[2] else "0"
        else:
            os.environ.pop("DARK_MODE", None)

    @staticmethod
    def apply_theme(app):
        """将主题应用到整个应用（Fusion + 调色板 + 全局 QSS）。"""
        colors = AppTheme.current_colors()

        app.setStyle("Fusion")

        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(colors["window"]))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(colors["window_text"]))
        palette.setColor(QPalette.ColorRole.Base, QColor(colors["base"]))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(colors["alternate_base"]))
        palette.setColor(QPalette.ColorRole.Text, QColor(colors["text"]))
        palette.setColor(QPalette.ColorRole.Button, QColor(colors["button"]))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors["button_text"]))
        palette.setColor(QPalette.ColorRole.BrightText, QColor(colors["bright_text"]))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(colors["highlight"]))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(colors["highlighted_text"]))
        palette.setColor(QPalette.ColorRole.Link, QColor(colors["link"]))
        palette.setColor(QPalette.ColorRole.Dark, QColor(colors["dark"]))
        palette.setColor(QPalette.ColorRole.Mid, QColor(colors["mid"]))
        palette.setColor(QPalette.ColorRole.Midlight, QColor(colors["midlight"]))
        palette.setColor(QPalette.ColorRole.Light, QColor(colors["light"]))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(colors["tooltip_bg"]))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(colors["tooltip_text"]))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(colors["mid"]))
        # 禁用态配色
        disabled = QColor(colors["mid"])
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled)
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled)
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled)
        palette.setColor(
            QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight,
            QColor(colors["mid"]))
        app.setPalette(palette)

        app.setStyleSheet(AppTheme.get_stylesheet())

    @staticmethod
    def get_stylesheet():
        """生成当前主题的全局 QSS。"""
        colors = AppTheme.current_colors()
        w = colors["window"]
        wt = colors["window_text"]
        b = colors["base"]
        ab = colors["alternate_base"]
        t = colors["text"]
        btn = colors["button"]
        bt = colors["button_text"]
        hi = colors["highlight"]
        hit = colors["highlighted_text"]
        bo = colors["border"]
        tb = colors["toolbar_bg"]
        dkb = colors["dock_title_bg"]
        dkt = colors["dock_title_text"]
        cvs = colors["canvas_bg"]
        md = colors["mid"]
        ml = colors["midlight"]
        sel = colors["selection"]
        # √ 勾选图形：高亮底 + highlighted_text 色勾（浅/深/ Nord 为白勾，
        # 高对比方案黄底配黑勾）；禁用态灰色勾
        chk_img = _checkmark_path(hit)
        chk_disabled_img = _checkmark_path("#C0C0C0")
        # SpinBox 增减箭头（文字色；禁用态灰色）与单选选中圆点（同勾色）
        up_img = _glyph_path("up", t)
        down_img = _glyph_path("down", t)
        up_dis_img = _glyph_path("up", md)
        down_dis_img = _glyph_path("down", md)
        radio_dot_img = _glyph_path("radio_dot", hit)
        radio_dot_dis_img = _glyph_path("radio_dot", "#C0C0C0")

        return f"""
        /* ===== 主窗口 ===== */
        QMainWindow {{
            background-color: {w};
            color: {wt};
        }}

        /* ===== 画布（图片区域）=====
           比面板底色亮一档，让图像区与两侧面板有区分；开启壁纸时由
           _set_background_translucency 覆盖为同一层 rgba */
        QGraphicsView {{
            background-color: {cvs};
        }}

        /* ===== 菜单栏 / 菜单 ===== */
        QMenuBar {{
            background-color: {w};
            color: {wt};
            border-bottom: 1px solid {bo};
        }}
        QMenuBar::item {{
            background-color: transparent;
            padding: 4px 10px;
        }}
        QMenuBar::item:selected {{
            background-color: {hi};
            color: {hit};
        }}
        QMenu {{
            background-color: {b};
            color: {t};
            border: 1px solid {bo};
        }}
        QMenu::item {{
            padding: 5px 24px;
        }}
        QMenu::item:selected {{
            background-color: {hi};
            color: {hit};
        }}
        QMenu::item:disabled {{
            color: {md};
        }}
        QMenu::separator {{
            height: 1px;
            background-color: {bo};
            margin: 4px 8px;
        }}
        QMenu::icon {{
            padding-left: 8px;
        }}

        /* ===== 停靠面板：边框与标题连成单一圆角容器 =====
           标题（::title）提供顶+侧 mid 描边与顶部圆角、压暗底色 + 高对比文字便于定位；
           内容容器提供侧+底 mid 描边与底部圆角、顶部不画线；两者零间隙相接，
           标题底边即分隔线，拼成一个完整圆角外框（边框亮度统一为 mid）。
           「描述/标签/列表」标题长在面板上的观感 */
        QDockWidget {{
            background-color: {b};
            color: {t};
        }}
        /* 标题 = 容器顶盖：自带顶+侧 mid 描边与顶部圆角，底边即与 body 的分隔线；
           margin 0 保证与下方内容容器零间隙，侧描边与容器侧描边对齐连成一体 */
        QDockWidget::title {{
            text-align: center;
            background-color: {dkb};
            color: {dkt};
            /* 垂直 padding 2px：标题栏高度约为原先的 2/3（降低 1/3），更紧凑 */
            padding: 2px 6px;
            margin: 0px;
            border: 1px solid {md};
            border-bottom: 1px solid {md};
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }}
        /* dock 内容容器：侧+底 mid 描边、仅底部圆角、顶部不画线（标题底边即分隔线），
           与标题拼成单一圆角容器；边框亮度统一为 mid（对标参考面板描边） */
        #anno_left_container, #anno_left2_container, #anno_right_container,
        #anno_diff_container {{
            border: 1px solid {md};
            border-top: none;
            border-radius: 0px 0px 6px 6px;
        }}
        /* 容器内部列表/页签/表格不再自画外框，避免「盒中盒」的零碎感 */
        #anno_left_container QListWidget, #anno_left2_container QListWidget,
        #anno_right_container QListWidget, #anno_right_container QTreeWidget,
        #anno_ai_container QListWidget, #anno_diff_container QTableWidget,
        #anno_diff_container QListWidget, #anno_diff_container QTreeWidget {{
            border: none;
            border-radius: 0px;
        }}
        #anno_right_container QTabWidget::pane {{
            border: none;
        }}

        /* ===== 工具栏 ===== */
        QToolBar {{
            background-color: {tb};
            padding: 4px;
            border: none;
            border-bottom: 1px solid {bo};
            spacing: 4px;
        }}
        QToolButton {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 5px;
            margin: 1px;
        }}
        QToolButton:hover {{
            background-color: {ab};
            border: 1px solid {bo};
        }}
        QToolButton:pressed {{
            background-color: {ml};
        }}
        QToolButton:checked {{
            background-color: {hi};
            color: {hit};
        }}
        QToolButton:disabled {{
            color: {md};
        }}

        /* ===== 通用按钮 ===== */
        QPushButton {{
            background-color: {btn};
            color: {bt};
            border: 1px solid {bo};
            border-radius: 6px;
            padding: 5px 12px;
        }}
        QPushButton:hover {{
            background-color: {ab};
            border-color: {hi};
        }}
        QPushButton:pressed {{
            background-color: {ml};
        }}
        QPushButton:checked {{
            background-color: {hi};
            color: {hit};
        }}
        QPushButton:disabled {{
            color: {md};
            background-color: {b};
            border-color: {bo};
        }}

        /* AI 面板底部「预测标签」公共条：不铺底色（与 AI 面板内容一同透出壁纸），
           只保留一条上边线；
           无壁纸时面板就是窗口色，观感不变 */
        QPushButton#ai_predict_bar {{
            background-color: transparent;
            color: {t};
            border: none;
            border-top: 1px solid {bo};
            padding: 6px 10px;
            text-align: center;
            font-weight: bold;
        }}
        QPushButton#ai_predict_bar:hover {{
            background-color: {ab};
        }}

        /* ===== 列表 ===== */
        QListWidget, QTreeWidget, QTableWidget {{
            background-color: {b};
            color: {t};
            border: 1px solid {bo};
            border-radius: 6px;
        }}
        QListWidget::item, QTreeWidget::item {{
            padding: 3px 6px;
        }}
        QListWidget::item:selected, QTreeWidget::item:selected {{
            background-color: {hi};
            color: {hit};
        }}
        QListWidget::item:hover:!selected, QTreeWidget::item:hover:!selected {{
            background-color: {sel};
        }}
        QTreeView::branch {{
            background-color: transparent;
        }}

        /* ===== 滚动区域 / 滚动条 ===== */
        QScrollArea {{
            background-color: {w};
            border: none;
        }}
        QScrollBar:vertical {{
            background-color: {b};
            width: 12px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background-color: {md};
            min-height: 20px;
            border-radius: 6px;
        }}
        QScrollBar::handle:vertical:hover {{
            background-color: {hi};
        }}
        QScrollBar:horizontal {{
            background-color: {b};
            height: 12px;
            margin: 0px;
        }}
        QScrollBar::handle:horizontal {{
            background-color: {md};
            min-width: 20px;
            border-radius: 6px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background-color: {hi};
        }}
        QScrollBar::add-line, QScrollBar::sub-line {{
            width: 0px;
            height: 0px;
        }}
        QScrollBar::add-page, QScrollBar::sub-page {{
            background: none;
        }}

        /* ===== 输入控件 ===== */
        QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
            background-color: {b};
            color: {t};
            border: 1px solid {bo};
            border-radius: 6px;
            padding: 4px 8px;
            selection-background-color: {hi};
            selection-color: {hit};
        }}
        QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
        QSpinBox:focus, QDoubleSpinBox:focus {{
            border-color: {hi};
        }}
        QLineEdit:disabled, QTextEdit:disabled, QSpinBox:disabled {{
            color: {md};
            background-color: {b};
        }}
        QSpinBox::up-button, QSpinBox::down-button,
        QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
            background-color: transparent;
            border: none;
            border-left: 1px solid {bo};
            width: 16px;
        }}
        QSpinBox::up-button:hover, QSpinBox::down-button:hover,
        QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
            background-color: {ab};
        }}
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
            image: url("{up_img}");
            width: 10px;
            height: 10px;
        }}
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
            image: url("{down_img}");
            width: 10px;
            height: 10px;
        }}
        QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
            image: url("{up_dis_img}");
        }}
        QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
            image: url("{down_dis_img}");
        }}

        /* ===== 下拉框 ===== */
        QComboBox {{
            background-color: {b};
            color: {t};
            border: 1px solid {bo};
            border-radius: 6px;
            padding: 4px 8px;
        }}
        QComboBox:hover {{
            border-color: {hi};
        }}
        QComboBox::drop-down {{
            border: none;
            width: 20px;
        }}
        QComboBox QAbstractItemView {{
            background-color: {b};
            color: {t};
            selection-background-color: {hi};
            selection-color: {hit};
            border: 1px solid {bo};
            outline: 0;
        }}

        /* ===== 分组框 ===== */
        QGroupBox {{
            color: {t};
            border: 1px solid {bo};
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 6px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
        }}

        /* ===== 复选框 / 单选 ===== */
        QCheckBox, QRadioButton {{
            color: {t};
            spacing: 6px;
        }}
        QCheckBox:disabled, QRadioButton:disabled {{
            color: {md};
        }}
        QCheckBox::indicator, QListWidget::indicator,
        QTreeWidget::indicator, QTableWidget::indicator {{
            width: 14px;
            height: 14px;
            border: 1px solid {bo};
            border-radius: 3px;
            background-color: {b};
        }}
        QCheckBox::indicator:hover, QListWidget::indicator:hover,
        QTreeWidget::indicator:hover, QTableWidget::indicator:hover {{
            border-color: {hi};
        }}
        QCheckBox::indicator:unchecked, QListWidget::indicator:unchecked,
        QTreeWidget::indicator:unchecked, QTableWidget::indicator:unchecked {{
            background-color: {b};
        }}
        QCheckBox::indicator:checked, QListWidget::indicator:checked,
        QTreeWidget::indicator:checked, QTableWidget::indicator:checked {{
            background-color: {hi};
            border-color: {hi};
            image: url("{chk_img}");
            image-position: center;
        }}
        QCheckBox::indicator:unchecked:disabled, QListWidget::indicator:unchecked:disabled,
        QTreeWidget::indicator:unchecked:disabled, QTableWidget::indicator:unchecked:disabled {{
            background-color: {ab};
            border-color: {md};
        }}
        QCheckBox::indicator:checked:disabled, QListWidget::indicator:checked:disabled,
        QTreeWidget::indicator:checked:disabled, QTableWidget::indicator:checked:disabled {{
            background-color: {md};
            border-color: {md};
            image: url("{chk_disabled_img}");
            image-position: center;
        }}
        /* 单选圆形 indicator：显式描边/底色/选中圆点，避免透明级联下轮廓不可见 */
        QRadioButton::indicator {{
            width: 14px;
            height: 14px;
            border: 1px solid {bo};
            border-radius: 7px;
            background-color: {b};
        }}
        QRadioButton::indicator:hover {{
            border-color: {hi};
        }}
        QRadioButton::indicator:unchecked {{
            background-color: {b};
        }}
        QRadioButton::indicator:checked {{
            background-color: {hi};
            border-color: {hi};
            image: url("{radio_dot_img}");
            image-position: center;
        }}
        QRadioButton::indicator:unchecked:disabled {{
            background-color: {ab};
            border-color: {md};
        }}
        QRadioButton::indicator:checked:disabled {{
            background-color: {md};
            border-color: {md};
            image: url("{radio_dot_dis_img}");
            image-position: center;
        }}

        /* ===== 滑块 ===== */
        QSlider::groove:horizontal {{
            height: 4px;
            background-color: {bo};
            border-radius: 2px;
        }}
        QSlider::handle:horizontal {{
            width: 12px;
            margin: -4px 0;
            border-radius: 6px;
            background-color: {hi};
        }}
        QSlider::groove:vertical {{
            width: 4px;
            background-color: {bo};
            border-radius: 2px;
        }}
        QSlider::handle:vertical {{
            height: 12px;
            margin: 0 -4px;
            border-radius: 6px;
            background-color: {hi};
        }}

        /* ===== 分割条 ===== */
        QSplitter::handle {{
            background-color: transparent;
        }}
        QSplitter::handle:horizontal {{
            width: 4px;
        }}
        QSplitter::handle:vertical {{
            height: 4px;
        }}

        /* ===== Tab ===== */
        QTabWidget::pane {{
            border: 1px solid {bo};
            border-radius: 6px;
            top: -1px;
        }}
        /* Tab 标题底色 = 面板色（base）；AI 面板的 tab 条在面板内单独置透明 */
        QTabBar::tab {{
            background-color: {b};
            color: {t};
            border: 1px solid {bo};
            border-bottom-color: {bo};
            border-top-left-radius: 4px;
            border-top-right-radius: 4px;
            padding: 6px 12px;
            min-width: 80px;
            min-height: 20px;
        }}
        QTabBar::tab:selected {{
            background-color: {b};
            border-bottom-color: {w};
        }}
        QTabBar::tab:!selected {{
            margin-top: 2px;
        }}

        /* ===== 进度条 ===== */
        QProgressBar {{
            background-color: {b};
            color: {hit};
            border: 1px solid {bo};
            border-radius: 6px;
            text-align: center;
        }}
        QProgressBar::chunk {{
            background-color: {hi};
            width: 10px;
            margin: 0.5px;
        }}

        /* ===== 状态栏 ===== */
        QStatusBar {{
            background-color: {w};
            color: {wt};
            border-top: 1px solid {bo};
        }}
        QStatusBar::item {{
            border: none;
        }}

        /* ===== 工具提示 ===== */
        QToolTip {{
            background-color: {colors["tooltip_bg"]};
            color: {colors["tooltip_text"]};
            border: 1px solid {bo};
            padding: 4px;
        }}

        /* ===== 对话框 ===== */
        QDialog, QMessageBox, QInputDialog {{
            background-color: {w};
            color: {wt};
        }}
        """