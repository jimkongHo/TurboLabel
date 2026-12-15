"""统一 SVG 细线图标库（24×24 网格、1.6 描边、圆头圆角，单色 currentColor）。

用法：
    from ui_icons import icon_pixmap
    pm = icon_pixmap("trash", "#C8C8C8", 26)      # 自动 2× 渲染，按 (name,color,size) 缓存
    pm = icon_pixmap("eye", palette.color(QPalette.ColorRole.WindowText), 26)

颜色由调用方按主题传入（通常取调色板文字色），同一图标在深/浅主题下自然得到不同描边色；
图标本身不写死任何颜色。QtSvg 不可用时回退为空 QPixmap，调用方自行降级（如 emoji）。

新增图标：在 ICONS 里加一行 path 片段即可（不要在片段里写 stroke 颜色）。
"""
import threading

_STROKE_W = 1.6

# name → SVG 内部片段（坐标系 0~24）
ICONS = {
    # ---- 文件 / 导航 ----
    "folder": (
        '<path d="M3.5 17.5V6a1.5 1.5 0 0 1 1.5-1.5h4.2l2 2.5H19a1 1 0 0 1 1 1v1.6"/>'
        '<path d="M3.6 17.2l2.2-6.6A1.5 1.5 0 0 1 7.2 9.6h13.6a1 1 0 0 1 .95 1.32'
        'l-1.7 5.4a1.5 1.5 0 0 1-1.43 1.03H3.5z"/>'
    ),
    "file": (
        '<path d="M6 3.5h7l5 5V19.5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-15a1 1 0 0 1 1-1z"/>'
        '<path d="M13 3.5v5h5"/>'
    ),
    "prev": '<path d="M6.5 5.5v13"/><path d="M18 7.5l-5.5 4.5L18 16.5"/>',
    "next": '<path d="M17.5 5.5v13"/><path d="M6 7.5l5.5 4.5L6 16.5"/>',
    "arrow-left": '<path d="M19 12H5"/><path d="M11 6l-6 6 6 6"/>',
    "arrow-right": '<path d="M5 12h14"/><path d="M13 6l6 6-6 6"/>',
    # 上箭头（发送）：箭头头部用曲线收圆角，配合圆头描边，整体更圆润
    "arrow-up": (
        '<path d="M12 19V6"/><path d="M6.5 11.5Q9.5 9 12 5.5Q14.5 9 17.5 11.5"/>'
    ),
    # 停止：圆角实心方块（生成中 / 停止按钮）
    "stop": '<rect x="7.5" y="7.5" width="9" height="9" rx="2.2" fill="currentColor" stroke="none"/>',
    "menu": '<path d="M4 7h16"/><path d="M4 12h16"/><path d="M4 17h16"/>',
    # ---- 模式 / 角色 ----
    "eye": (
        '<path d="M2.5 12c3-5.6 16-5.6 19 0-3 5.6-16 5.6-19 0z"/>'
        '<circle cx="12" cy="12" r="2.6"/>'
    ),
    "pencil": (
        '<path d="M4 20l1-4.5L16.5 4a1.5 1.5 0 0 1 2.1 0l1.4 1.4a1.5 1.5 0 0 1 0 2.1L8.5 19 4 20z"/>'
        '<path d="M14.5 6l3.5 3.5"/>'
    ),
    "user": '<circle cx="12" cy="8" r="3.6"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/>',
    "bot": (
        '<rect x="5" y="8.5" width="14" height="10" rx="2.5"/>'
        '<path d="M12 5.5v3"/><circle cx="12" cy="4.3" r="1.1"/>'
        '<path d="M9.2 13v1.6"/><path d="M14.8 13v1.6"/>'
        '<path d="M2.5 12.5v2.5"/><path d="M21.5 12.5v2.5"/>'
    ),
    "feedback": (
        '<path d="M4.5 4.5h15a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H10.5l-4 3.5v-3.5h-2a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1z"/>'
        '<circle cx="11" cy="10" r="2.6"/><path d="M13 12l1.8 1.8"/>'
    ),
    "x-circle": '<circle cx="12" cy="12" r="8.5"/><path d="M9 9l6 6"/><path d="M15 9l-6 6"/>',
    "stop-circle": '<circle cx="12" cy="12" r="8.5"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
    "ban": '<circle cx="12" cy="12" r="8.5"/><path d="M6 6l12 12"/>',
    "lock": (
        '<rect x="5" y="10.5" width="14" height="9.5" rx="2"/>'
        '<path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>'
    ),
    "unlock": (
        '<rect x="5" y="10.5" width="14" height="9.5" rx="2"/>'
        '<path d="M8 10.5V7.5a4 4 0 0 1 7.5-2"/>'
    ),
    # 实心挂锁（仿 🔒）：只配合 icon_pixmap(fill=…) 使用——锁体/锁梁用填充色实心、
    # 描边固定为黑色，锁梁是有厚度的拱形带（先粗黑描边、再盖一层填充色细描边），
    # 并带钥匙孔；{fill} 会在 icon_svg 里替换成填充色。细线的 "lock" 用于按钮/菜单。
    "lock-solid": (
        '<path d="M8.6 12.5V7.2a3.4 3.4 0 0 1 6.8 0v5.3" fill="none" '
        'stroke="currentColor" stroke-width="5.2"/>'
        '<path d="M8.6 12.5V7.2a3.4 3.4 0 0 1 6.8 0v5.3" fill="none" stroke="{fill}" '
        'stroke-width="2.2"/>'
        '<rect x="5" y="11" width="14" height="10" rx="2.5" stroke-width="1.8"/>'
        '<circle cx="12" cy="14.8" r="1.5" fill="currentColor" stroke="none"/>'
        '<path d="M12 16v2.6" fill="none" stroke-width="1.7"/>'
    ),
    # ---- 显示 / 渲染 ----
    "palette": (
        '<path d="M12 3.5a8.5 8.5 0 1 0 0 17c1.2 0 1.9-.8 1.9-1.8 0-1.5-1.3-1.9-1.3-3'
        ' 0-.9.7-1.6 1.7-1.6h3.2a4 4 0 0 0 4-4c0-3.7-4-6.6-9.5-6.6z"/>'
        '<circle cx="7.6" cy="11.2" r="0.9"/><circle cx="10" cy="7.6" r="0.9"/><circle cx="14.3" cy="7.2" r="0.9"/>'
    ),
    "square": '<rect x="5" y="5" width="14" height="14" rx="1.5"/>',
    "square-fill": (
        '<rect x="5" y="5" width="14" height="14" rx="1.5"/>'
        '<rect x="8.6" y="8.6" width="6.8" height="6.8" rx="1" fill="currentColor" stroke="none"/>'
    ),
    # ---- 标注形状 ----
    "polygon": '<path d="M12 3.5l8.2 5.9-3.1 9.3H6.9l-3.1-9.3L12 3.5z"/>',
    "rectangle": '<rect x="4.5" y="6" width="15" height="12" rx="1"/>',
    "rectangle4": (
        '<rect x="4.5" y="6" width="15" height="12" rx="1"/>'
        '<circle cx="4.5" cy="6" r="1.4" fill="currentColor" stroke="none"/>'
        '<circle cx="19.5" cy="6" r="1.4" fill="currentColor" stroke="none"/>'
        '<circle cx="4.5" cy="18" r="1.4" fill="currentColor" stroke="none"/>'
        '<circle cx="19.5" cy="18" r="1.4" fill="currentColor" stroke="none"/>'
    ),
    "rotaterect": '<path d="M11.9 3.4l8.2 5.7-8 11.5-8.2-5.7 8-11.5z"/>',
    "circle": '<circle cx="12" cy="12" r="8"/>',
    "line": '<path d="M6 18L18 6"/><circle cx="6" cy="18" r="1.3" fill="currentColor" stroke="none"/>'
            '<circle cx="18" cy="6" r="1.3" fill="currentColor" stroke="none"/>',
    "linestrip": '<path d="M4 18l5-6.5 4 3L20 5.5"/>',
    "point": '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="1.6" fill="currentColor" stroke="none"/>',
    # ---- 操作 ----
    "trash": (
        '<path d="M4.5 7h15"/><path d="M9.5 7V4.5h5V7"/>'
        '<path d="M6.5 7l1 13.5h9l1-13.5"/>'
        '<path d="M10.5 10.5v7"/><path d="M13.5 10.5v7"/>'
    ),
    "save": (
        '<path d="M5 4.5h11l3.5 3.5v11a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-13.5a1 1 0 0 1 1-1z"/>'
        '<path d="M8 4.5v5h7v-5"/><path d="M8 20v-6h8v6"/>'
    ),
    "upload": (
        '<path d="M12 15V4"/><path d="M7.5 8.5L12 4l4.5 4.5"/>'
        '<path d="M4.5 15v4a1 1 0 0 0 1 1h13a1 1 0 0 0 1-1v-4"/>'
    ),
    "eraser": (
        '<path d="M4 16l9-9a1.5 1.5 0 0 1 2.1 0l3.9 3.9a1.5 1.5 0 0 1 0 2.1L12 20H8l-4-4z"/>'
        '<path d="M9 11l5.5 5.5"/><path d="M12.5 20H20"/>'
    ),
    "text": (
        '<path d="M6 3.5h8l5 5V20.5H6z"/><path d="M14 3.5v5h5"/>'
        '<path d="M9 13h6"/><path d="M9 16.5h6"/>'
    ),
    "plus": '<path d="M12 5v14"/><path d="M5 12h14"/>',
    # 收藏星号：star 细线空心（未收藏），star-fill 同形实心（已收藏，填充色 = 调用方传入的颜色）
    "star": (
        '<path d="M12 3.6l2.29 5.64 5.7.56-4.28 3.81 1.23 5.59L12 16.3l-4.94 2.9'
        ' 1.23-5.59L4.01 9.8l5.7-.56z"/>'
    ),
    "star-fill": (
        '<path d="M12 3.6l2.29 5.64 5.7.56-4.28 3.81 1.23 5.59L12 16.3l-4.94 2.9'
        ' 1.23-5.59L4.01 9.8l5.7-.56z" fill="currentColor" stroke="none"/>'
    ),
    "copy": (
        '<rect x="8.5" y="8.5" width="11.5" height="11.5" rx="1.5"/>'
        '<path d="M15.5 5.5v-1H4v11.5h1"/>'
    ),
    "cursor": '<path d="M5.5 4l14 6.6-6.2 1.8-3.4 6z"/>',
    "clipboard-plus": (
        '<rect x="5" y="4.5" width="14" height="16.5" rx="2"/>'
        '<path d="M9 4.5V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v.5"/>'
        '<path d="M12 10.5v6"/><path d="M9 13.5h6"/>'
    ),
    "merge": (
        '<circle cx="6" cy="6" r="2.2"/><circle cx="6" cy="18" r="2.2"/>'
        '<path d="M8.2 6H12a3 3 0 0 1 3 3v6a3 3 0 0 0 3 3h-.5"/>'
        '<path d="M8.2 18H12a3 3 0 0 0 3-3v-6a3 3 0 0 1 3-3h-.5"/>'
    ),
    "ring-cut": (
        '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="3.5"/>'
    ),
    "brush": (
        '<path d="M20 4l-9.5 9.5"/><path d="M10.5 13.5c-2.2 0-4 1.8-4 4 0 1.1-.9 2-2 2 1.3 1 2.9 1.5 4.5 1.5 2.5 0 4.5-2 4.5-4.5"/>'
    ),
    "comment": (
        '<path d="M4.5 4.5h15a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H10.5l-4 3.5v-3.5h-2a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1z"/>'
    ),
    "warning": (
        '<path d="M12 4l9 15.5H3L12 4z"/>'
        '<path d="M12 10v4.5"/><circle cx="12" cy="17" r="0.9" fill="currentColor" stroke="none"/>'
    ),
    # 提示弹窗的徽标图标（app_dialog）：信息 / 询问 / 完成
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "info-circle": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5"/><circle cx="12" cy="8" r="0.9" fill="currentColor" stroke="none"/>',
    "help-circle": (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M9.6 9.4a2.5 2.5 0 0 1 4.9.6c0 1.7-2.5 2-2.5 3.5"/>'
        '<circle cx="12" cy="16.6" r="0.9" fill="currentColor" stroke="none"/>'
    ),
    "check-circle": '<circle cx="12" cy="12" r="8.5"/><path d="M8.2 12.3l2.6 2.6 5-5.2"/>',
    "ruler": (
        '<rect x="2.5" y="9" width="19" height="6" rx="1.2"/>'
        '<path d="M7 9v3"/><path d="M11 9v2.2"/><path d="M15 9v3"/><path d="M19 9v2.2"/>'
    ),
    "sort": (
        '<path d="M8 5v14"/><path d="M5 8l3-3 3 3"/>'
        '<path d="M16 19V5"/><path d="M13 16l3 3 3-3"/>'
    ),
    "shuffle": (
        '<path d="M4 7h5"/><path d="M9 7l6 10"/><path d="M15 17h5"/>'
        '<path d="M4 17h5"/><path d="M9 17L15 7"/><path d="M15 7h5"/>'
        '<path d="M17.5 4.8L20 7"/><path d="M17.5 9.2L20 7"/>'
        '<path d="M17.5 14.8L20 17"/><path d="M17.5 19.2L20 17"/>'
    ),
    "camera": (
        '<path d="M4 8.5h3.2l1.6-2.5h6.4l1.6 2.5H20a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1z"/>'
        '<circle cx="12" cy="13.5" r="3.2"/>'
    ),
    # ---- 顶部菜单栏专用（文件 / 视图 / 主题 / 工具 / 面板）----
    "folder-plus": (
        '<path d="M3.5 17.5V6a1.5 1.5 0 0 1 1.5-1.5h4.2l2 2.5H19a1 1 0 0 1 1 1v1.6"/>'
        '<path d="M3.6 17.2l2.2-6.6A1.5 1.5 0 0 1 7.2 9.6h13.6a1 1 0 0 1 .95 1.32l-.75 2.3"/>'
        '<path d="M17.5 13.5v6"/><path d="M14.5 16.5h6"/>'
    ),
    "layers": (
        '<path d="M12 3.5l8.5 4.5-8.5 4.5L3.5 8z"/>'
        '<path d="M4.5 12.5L12 16.5l7.5-4"/>'
        '<path d="M4.5 16.5L12 20.5l7.5-4"/>'
    ),
    "file-code": (
        '<path d="M6 3.5h7l5 5V19.5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-15a1 1 0 0 1 1-1z"/>'
        '<path d="M13 3.5v5h5"/>'
        '<path d="M9.5 13l-2 2 2 2"/><path d="M14.5 13l2 2-2 2"/>'
    ),
    "video": (
        '<rect x="3.5" y="6" width="12.5" height="12" rx="2"/>'
        '<path d="M16 10.5l4.5-2.5v8L16 13.5"/>'
    ),
    "image": (
        '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/>'
        '<circle cx="8.5" cy="9.5" r="1.5"/>'
        '<path d="M3.5 16.5l5-5 4 4 3-3 5 5"/>'
    ),
    "gallery": (
        '<rect x="3.5" y="7" width="13" height="13" rx="2"/>'
        '<path d="M8 4h10a2 2 0 0 1 2 2v10"/>'
    ),
    "tag": (
        '<path d="M3.5 12V4.5a1 1 0 0 1 1-1H12l8 8-7.5 7.5z"/>'
        '<circle cx="8" cy="8" r="1.3"/>'
    ),
    "compare": (
        '<rect x="3.5" y="4.5" width="7" height="15" rx="1.5"/>'
        '<rect x="13.5" y="4.5" width="7" height="15" rx="1.5"/>'
    ),
    "wrench": (
        '<path d="M14.5 6.5a3.5 3.5 0 0 0-4.6 4.3L4 16.7a1.8 1.8 0 0 0 2.5 2.5l5.9-5.9a3.5 3.5 0 0 0 4.3-4.6l-2.4 2.4-2.2-2.2z"/>'
    ),
    "sparkles": (
        '<path d="M12 4l1.6 4.4L18 10l-4.4 1.6L12 16l-1.6-4.4L6 10l4.4-1.6z"/>'
        '<path d="M18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z"/>'
    ),
    "monitor": (
        '<rect x="3.5" y="4.5" width="17" height="12" rx="2"/>'
        '<path d="M9 20.5h6"/><path d="M12 16.5v4"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="3.8"/>'
        '<path d="M12 3v2.2M12 18.8V21M3 12h2.2M18.8 12H21M5.6 5.6l1.6 1.6M16.8 16.8l1.6 1.6M18.4 5.6l-1.6 1.6M7.2 16.8l-1.6 1.6"/>'
    ),
    "moon": '<path d="M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10z"/>',
    # ---- 扩展配色方案（主题菜单：护眼纸色 / 豆沙绿 / 深蓝夜色 / 高对比）----
    "book": (
        '<path d="M12 6.3C10.3 4.9 7.8 4.4 4.5 4.6v13.6c3.3-.2 5.8.3 7.5 1.7'
        ' 1.7-1.4 4.2-1.9 7.5-1.7V4.6c-3.3-.2-5.8.3-7.5 1.7z"/>'
        '<path d="M12 6.3v13.6"/>'
    ),
    "leaf": (
        '<path d="M19.5 4.5c-9.5 0-14.5 5-14.5 11 0 1.9.5 3.2 1 4'
        ' 4.5 0 13.5-1.5 13.5-15z"/>'
        '<path d="M6.5 19C9 13.5 12.5 9.5 16.5 7.5"/>'
    ),
    "snowflake": (
        '<path d="M12 3.5v17"/><path d="M4.6 7.75l14.8 8.5"/>'
        '<path d="M19.4 7.75L4.6 16.25"/>'
        '<path d="M9.8 5.2L12 7.4l2.2-2.2"/><path d="M9.8 18.8L12 16.6l2.2 2.2"/>'
    ),
    "contrast": (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor" stroke="none"/>'
    ),
    "settings": (
        '<path d="M4 7h10M18 7h2"/><circle cx="16" cy="7" r="2"/>'
        '<path d="M4 12h4M12 12h8"/><circle cx="10" cy="12" r="2"/>'
        '<path d="M4 17h10M18 17h2"/><circle cx="16" cy="17" r="2"/>'
    ),
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M15.8 15.8L20.5 20.5"/>',
    "search-plus": (
        '<circle cx="11" cy="11" r="6.5"/><path d="M15.8 15.8L20.5 20.5"/>'
        '<path d="M8.5 11h5"/><path d="M11 8.5v5"/>'
    ),
    "expand": (
        '<path d="M4 9V4h5"/><path d="M15 4h5v5"/>'
        '<path d="M20 15v5h-5"/><path d="M9 20H4v-5"/>'
    ),
    "move": (
        '<path d="M12 3v18M3 12h18"/>'
        '<path d="M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/>'
    ),
    "rotate-cw": (
        '<path d="M20 5v5h-5"/>'
        '<path d="M19.4 10a8 8 0 1 0 .6 4"/>'
    ),
    "download": (
        '<path d="M12 4v11"/><path d="M7 11l5 5 5-5"/><path d="M4.5 19.5h15"/>'
    ),
    "crop": (
        '<path d="M7 3v14a1 1 0 0 0 1 1h13"/>'
        '<path d="M3 7h14a1 1 0 0 1 1 1v13"/>'
    ),
    "table": (
        '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/>'
        '<path d="M3.5 9.5h17M3.5 14.5h17M9.5 4.5v15"/>'
    ),
    "protractor": (
        '<path d="M3.5 17.5a8.5 8.5 0 0 1 17 0z"/>'
        '<path d="M8 17.5a4 4 0 0 1 8 0"/>'
    ),
    "angle": (
        '<path d="M4.5 19h15"/><path d="M4.5 19L17 6.5"/>'
        '<path d="M10.5 19a6 6 0 0 0-1.75-4.25"/>'
    ),
    "grid": (
        '<rect x="4" y="4" width="16" height="16" rx="1.5"/>'
        '<path d="M4 9.3h16M4 14.7h16M9.3 4v16M14.7 4v16"/>'
    ),
    "refresh": (
        '<path d="M20 5v5h-5"/>'
        '<path d="M19.5 10a8 8 0 1 0 .5 3"/>'
    ),
}

_SVG_TMPL = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{fill}" '
    'stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
)

_lock = threading.Lock()
_cache = {}


def icon_names():
    return sorted(ICONS)


def _color_hex(color):
    """颜色统一为 #rrggbb：接受 QColor 或 #rgb/#rrggbb 字符串。"""
    try:
        if isinstance(color, str):
            c = color.strip()
            if len(c) == 4:
                c = "#" + "".join(ch * 2 for ch in c[1:])
            if len(c) == 7 and c.startswith("#"):
                return c.lower()
            return ""
        name = color.name()          # QColor
        return name.lower() if name else ""
    except Exception:
        return ""


def icon_svg(name, color, fill=None, stroke_w=None):
    """返回替换好描边色的 SVG 文本（color 为 QColor 或 #rrggbb）。

    fill：可选填充色（#rrggbb），传入时图形内部按该色实心填充（描边仍为 color），
    用于画在图片上的高辨识度徽标（如画布锁定标签的「黄色填充＋黑色描边」锁）；
    缺省保持细线风格（none）。stroke_w：可选描边宽度（24 网格单位），缺省 _STROKE_W。"""
    body = ICONS.get(name)
    hexc = _color_hex(color)
    fillc = _color_hex(fill) if fill else ""
    if not body or not hexc:
        return ""
    try:
        w = float(stroke_w) if stroke_w else _STROKE_W
    except Exception:
        w = _STROKE_W
    return _SVG_TMPL.format(
        color=hexc, fill=fillc or "none", w=w,
        body=body.replace("{fill}", fillc or hexc).replace("currentColor", hexc))


def icon_pixmap(name, color, size=24, dpr=2.0, fill=None, stroke_w=None):
    """渲染为 QPixmap（物理像素 = size×dpr，逻辑尺寸 size）。失败返回空 QPixmap。

    fill / stroke_w 的含义见 icon_svg。"""
    from PySide6.QtGui import QPixmap
    hexc = _color_hex(color)
    fillc = _color_hex(fill) if fill else ""
    w = stroke_w
    key = (name, hexc, int(size), float(dpr), fillc, None if w is None else float(w))
    if name not in ICONS or not hexc:
        return QPixmap()
    with _lock:
        pm = _cache.get(key)
        if pm is not None:
            return pm
    try:
        from PySide6.QtCore import QByteArray, QRectF, Qt
        from PySide6.QtGui import QPainter
        from PySide6.QtSvg import QSvgRenderer
        renderer = QSvgRenderer(QByteArray(
            icon_svg(name, color, fill, w).encode("utf-8")))
        if not renderer.isValid():
            return QPixmap()
        pm = QPixmap(int(size * dpr), int(size * dpr))
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(dpr)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        renderer.render(p, QRectF(0, 0, size, size))
        p.end()
    except Exception:
        return QPixmap()
    with _lock:
        _cache[key] = pm
    return pm
