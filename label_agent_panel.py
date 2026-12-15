"""
Label Agent 面板：调用 LLM 生成 JSON 修改脚本并安全执行（含备份/回退）。

界面已改为「画布底部胶囊按钮展开的悬浮窗」（UI 壳见 label_agent_window.py），
本文件承载对话框、LLM Worker 以及 LabelAgentPanel 控制器（业务逻辑）。
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


from PySide6.QtCore import (
    QObject,
    Qt,
    QThread,
    QTimer,
    QRectF,
    Signal,
    Slot,
    QEvent,
    QEventLoop,
    QPropertyAnimation,
    QSettings,
    QSize,
    QRect,
    QModelIndex,
    QPoint,
    QPointF,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPixmap,
    QTextBlockUserData,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QFileDialog,
    QGridLayout,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTextBrowser,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
# 提示弹窗统一走 AppMessageBox（app_dialog），本文件里的 QMessageBox 即它
from app_dialog import AppConfirmDialog
from app_dialog import AppMessageBox as QMessageBox
from app_dialog import _DANGER_WORDS, notify

from agent_credential_store import (
    PRESET_PROVIDERS,
    PROTOCOLS,
    active_credentials,
    base_url_from_chat_url,
    delete_provider_key,
    ensure_providers,
    find_provider,
    is_valid_provider_id,
    is_profile_configured,
    KIND_CHAT,
    KIND_IMAGE,
    KIND_VIDEO,
    KINDS,
    load_active,
    load_credentials,
    load_media_active,
    load_provider_key,
    load_providers,
    make_provider_id,
    media_credentials,
    model_kind,
    models_of,
    provider_key_exists,
    save_active,
    save_media_active,
    save_provider_key,
    save_providers,
)
from skill_script_editor import SkillScriptEditor
from agent_skill_store import (
    adapt_skill_script_for_agent,
    clear_uncategorized_skills,
    create_category,
    copy_skills_to_category,
    DEFAULT_UNCATEGORIZED_NAME,
    delete_category,
    delete_skill,
    diagnose_agent_script_issues,
    export_skills_to_file,
    find_category_by_name,
    find_skill_by_name,
    find_skill_by_script,
    get_child_categories,
    group_skills_by_category,
    import_skills_into_store,
    load_categories,
    load_skill_folder_expanded_state,
    load_skills,
    move_skills_to_category,
    normalize_script,
    parse_import_file,
    rename_category,
    save_skill,
    save_skill_folder_expanded_state,
    load_skill_last_selected,
    save_skill_last_selected,
    skill_name_highlight_ranges,
    skill_name_matches,
    suggest_export_filename,
    UNCATEGORIZED_CATEGORY_ID,
)
from label_agent_executor import (
    AGENT_IMAGE_EXTENSIONS,
    AGENT_SYSTEM_PROMPT,
    build_directory_context_summary,
    build_rollback_session,
    clear_agent_backup_files,
    execution_touched_files,
    extract_python_code,
    find_agent_backup_files,
    format_backup_session_summary,
    load_directory_json_files,
    prune_rollback_history,
    rollback_agent_session,
    rollback_session_missing_backups,
    run_script_on_files,
    session_has_rollback_data,
    write_files,
)
from llm_agent_client import (
    ChatCancelledError,
    chat_completion,
    chat_completion_stream,
    build_user_content,
    expand_history_messages,
    is_image_path,
    list_models,
    test_api_connection,
)

_CHECKMARK_PIXMAP_PATH = None

CHAT_SYSTEM_PROMPT = (
    "你是一个通用 AI 助手。用户可以和你自由聊天，"
    "包括写脚本、查资料、回答问题等。"
    "请用中文回复。\n"
    "当用户消息末尾附带【工具手册参考】块时，说明用户在询问 TurboLabel 标注工具的功能位置、"
    "按键作用或操作方法：请依据其中的内容作答，像熟悉这款软件的同事一样直接告诉用户"
    "功能在哪个面板 / 菜单、按哪个键、怎么操作；"
    "回答中不要出现「根据工具手册」「根据您提供的条目」「参考 TurboLabel 工具手册」之类说明来源的话；"
    "Dock 面板可以由用户拖动到任意位置，不要说某个面板「位于左侧 / 右侧」，"
    "用「视图菜单 → 面板名」或面板标题指代；"
    "工具手册内容没有覆盖到的要点明不确定，不要编造不存在的功能。"
    "用户的问题本身与 TurboLabel 无关时，忽略工具手册块正常回答。"
)

# 回复中的 ``` 围栏代码块（首个反引号行内允许语言标记）
_FENCED_CODE_RE = re.compile(r"```[^\n`]*\n(.*?)\n?```", re.S)


def _strip_code_from_reply(text: str, code: Optional[str]) -> str:
    """把回复中与 code 对应的代码块移出展示文本，只留自然语言说明。

    Work 模式面板不再铺开模型输出的代码，说明文字仍然保留（用户需要
    上下文），代码本体通过「查看脚本」查看。
    """
    if not text:
        return ""
    stripped = (code or "").strip()
    if not stripped:
        return text.strip()

    def _drop_block(match: "re.Match") -> str:
        body = match.group(1).strip()
        if not body:
            return ""
        if body == stripped or body in stripped or stripped in body:
            return ""
        return match.group(0)

    text = _FENCED_CODE_RE.sub(_drop_block, text)
    if stripped in text:
        text = text.replace(stripped, "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _visible_reply_text(text: str, code: Optional[str]) -> str:
    """Work 模式面板保留的说明文字。

    - 有脚本：剥掉脚本对应的代码块；
    - 无脚本但围栏都已闭合（如普通回复里用围栏包着的路径、文件名）：去掉围栏
      标记、保留内容，避免把用户真正需要的信息截掉；
    - 围栏未闭合（流式被截断）：仍从第一个围栏处截止，不露出标记。
    """
    if code:
        return _strip_code_from_reply(text, code)
    body = text or ""
    if body.count("```") >= 2 and body.count("```") % 2 == 0:
        body = _FENCED_CODE_RE.sub(lambda m: m.group(1).strip(), body)
    elif "```" in body:
        body = body.split("```", 1)[0]
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


# 打招呼 / 寒暄 / 感谢类消息：整句只有这些词（可带标点）
_CASUAL_RE = re.compile(
    r"^(?:你好|您好|hi|hello|hey|嗨|哈喽|在吗|在么|谢谢|感谢|多谢|再见|拜拜|ok|okay|好的|嗯|test|测试)"
    r"(?:[!！。.?？~～\s]|[,，]\s*(?:你好|您好|hi|hello|谢谢))*$",
    re.I,
)
# 询问助理能力的短问题，模型常会回一段「示例脚本」
_CAPABILITY_Q_RE = re.compile(
    r"你能做什么|你会什么|你能干嘛|能做什么|你是谁|介绍一下自己|介绍下自己|介绍一下你自己|介绍下你自己|有什么功能|有哪些功能"
    r"|怎么使用|怎么用|使用说明|使用方法|帮助",
    re.I,
)
# 明确的操作意图：带这些词的消息即使很短也不算闲聊
_ACTION_RE = re.compile(
    r"删除|删掉|移除|修改|改成|改为|替换|转换|批量|重命名|压缩|复制|移动|统计|检查|生成|执行|处理|清理|合并|拆分|导出",
    re.I,
)


def _is_casual_message(text: str) -> bool:
    """判断用户消息是否只是闲聊 / 询问能力（没有要修改标注的意图）。

    Work 模式下这类消息得到的脚本多半是模型的「示例」，不应直接执行。
    """
    t = (text or "").strip()
    if not t or len(t) > 40:
        return False
    if _ACTION_RE.search(t):
        return False
    if _CASUAL_RE.match(t):
        return True
    return len(t) <= 30 and bool(_CAPABILITY_Q_RE.search(t))


def _get_checkmark_pixmap_path() -> str:
    global _CHECKMARK_PIXMAP_PATH
    if _CHECKMARK_PIXMAP_PATH is not None:
        return _CHECKMARK_PIXMAP_PATH
    try:
        pixmap = QPixmap(13, 13)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(255, 255, 255))
        painter.drawLine(2, 6, 5, 10)
        painter.drawLine(5, 10, 11, 3)
        painter.end()
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".png", prefix="checkmark_")
        os.close(fd)
        pixmap.save(path)
        _CHECKMARK_PIXMAP_PATH = path
    except Exception:
        _CHECKMARK_PIXMAP_PATH = ""
    return _CHECKMARK_PIXMAP_PATH


def _get_theme_dialog_style() -> str:
    """生成 Agent 弹窗 QSS：颜色取自当前主题（全局 app_theme），与主界面统一。"""
    from app_theme import AppTheme

    w = AppTheme.safe_color("window", "#ffffff")
    wt = AppTheme.safe_color("window_text", "#000000")
    t = AppTheme.safe_color("text", "#000000")
    b = AppTheme.safe_color("base", "#ffffff")
    ab = AppTheme.safe_color("alternate_base", "#e0e0e0")
    btn = AppTheme.safe_color("button", "#f0f0f0")
    bt = AppTheme.safe_color("button_text", "#000000")
    hi = AppTheme.safe_color("highlight", "#1976d2")
    hit = AppTheme.safe_color("highlighted_text", "#ffffff")
    bo = AppTheme.safe_color("border", "#cccccc")
    md = AppTheme.safe_color("mid", "#888888")
    checkmark_path = _get_checkmark_pixmap_path().replace("\\", "/")
    return f"""
    QDialog, QMessageBox {{
        background-color: {w};
        color: {wt};
    }}
    QLabel {{
        color: {t};
        background-color: transparent;
    }}
    QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QListWidget, QTreeWidget {{
        color: {t};
        background-color: {b};
        border: 1px solid {bo};
        border-radius: 4px;
        padding: 4px;
    }}
    QComboBox QAbstractItemView {{
        color: {t};
        background-color: {b};
        selection-background-color: {hi};
        selection-color: {hit};
        outline: none;
    }}
    QCheckBox {{
        color: {t};
        spacing: 6px;
    }}
    QCheckBox::indicator, QListWidget::indicator {{
        width: 13px;
        height: 13px;
        border: 1px solid {bo};
        border-radius: 3px;
        background-color: {b};
    }}
    QCheckBox::indicator:hover, QListWidget::indicator:hover {{
        border: 1px solid {hi};
    }}
    QCheckBox::indicator:checked, QListWidget::indicator:checked {{
        background-color: {hi};
        border: 2px solid {hi};
        image: url("{checkmark_path}");
    }}
    QCheckBox::indicator:unchecked, QListWidget::indicator:unchecked {{
        background-color: {b};
    }}
    QListWidget::item {{
        padding: 4px 2px;
    }}
    QTreeWidget::item {{
        padding: 2px 0;
    }}
    QPushButton, QDialogButtonBox QPushButton, QMessageBox QPushButton {{
        color: {bt};
        background-color: {btn};
        border: 1px solid {bo};
        border-radius: 4px;
        padding: 5px 10px;
        min-width: 72px;
    }}
    QPushButton:hover, QDialogButtonBox QPushButton:hover, QMessageBox QPushButton:hover {{
        background-color: {ab};
    }}
    QPushButton:disabled {{
        color: {md};
        background-color: {b};
        border-color: {bo};
    }}
    """


def _apply_theme_dialog_theme(widget, extra_qss: str = "") -> None:
    """为 Agent 家族弹窗应用当前主题的 QSS 与调色板，与主界面风格统一。

    extra_qss：叠加在通用弹窗样式之后的专用样式（如 API 设置对话框的卡片）。
    """
    from app_theme import AppTheme

    widget.setStyleSheet(_get_theme_dialog_style() + (extra_qss or ""))
    pal = widget.palette()
    pal.setColor(QPalette.ColorRole.Window, QColor(AppTheme.safe_color("window", "#FFFFFF")))
    pal.setColor(QPalette.ColorRole.Base, QColor(AppTheme.safe_color("base", "#FFFFFF")))
    pal.setColor(QPalette.ColorRole.Text, QColor(AppTheme.safe_color("text", "#000000")))
    pal.setColor(
        QPalette.ColorRole.WindowText,
        QColor(AppTheme.safe_color("window_text", "#000000")),
    )
    pal.setColor(QPalette.ColorRole.Button, QColor(AppTheme.safe_color("button", "#F0F0F0")))
    pal.setColor(
        QPalette.ColorRole.ButtonText,
        QColor(AppTheme.safe_color("button_text", "#000000")),
    )
    widget.setPalette(pal)
    widget.setAutoFillBackground(True)


def _show_message_box(parent, icon, title: str, text: str) -> int:
    # 纯通知改为轻提示，不遮挡操作；其余（询问 / 警告 / 出错）仍弹窗
    if icon == QMessageBox.Icon.Information and notify(parent, title, text):
        return QMessageBox.StandardButton.Ok
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    _apply_theme_dialog_theme(box)
    return box.exec()


class _ConfirmDialog(AppConfirmDialog):
    """确认对话框：与 AppMessageBox 同一套卡片外观；detail 区域固定高度，超出内容滚动。"""

    DETAIL_HEIGHT = 520

    def __init__(
        self,
        parent,
        title: str,
        message: str,
        detail: Optional[str] = None,
        detail_label: str = "脚本预览:",
    ):
        # 标题里出现「删除 / 清除 / 覆盖」等词时主按钮走危险色，与消息框的判定一致
        danger = any(w in (title or "") for w in _DANGER_WORDS)
        super().__init__(
            parent,
            title,
            message,
            detail=detail,
            detail_label=detail_label,
            detail_height=self.DETAIL_HEIGHT,
            danger=danger,
        )


class _ApiKeyInputDialog(QDialog):
    """重新输入 API Key（不回显已保存内容）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("修改 API Key")
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("请输入新的 API Key（保存后不可查看，仅可再次修改）："))
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("粘贴 API Key")
        layout.addWidget(self.key_edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _apply_theme_dialog_theme(self)

    def get_key(self) -> str:
        return self.key_edit.text().strip()


class _MainThreadRelay(QObject):
    """把工作线程发出的信号转回主线程再执行回调。

    PySide6 里把信号直接连到 lambda / partial 时，槽在**发信号的线程**里执行（显式指定
    QueuedConnection 也一样，6.12 实测），回调一碰控件 Qt 就报
    "QObject::setParent: Cannot set parent, new parent is in a different thread" /
    "QObject::killTimer: Timers cannot be stopped from another thread"。
    只有连到一个住在主线程的 QObject 的方法上才会真正排队到主线程。
    """

    def __init__(self, callback, parent=None):
        super().__init__(parent)
        self._cb = callback

    @Slot(object)
    def _on1(self, a):
        self._cb(a)

    @Slot(object, object)
    def _on2(self, a, b):
        self._cb(a, b)

    @Slot()
    def _on0(self):
        self._cb()


def _connect_to_main(signal, callback, parent, argc: int = 1):
    """signal → 主线程回调（parent 为主线程对象，负责保活 relay）。"""
    relay = _MainThreadRelay(callback, parent)
    signal.connect(relay._on0 if argc == 0 else (relay._on2 if argc == 2 else relay._on1))
    return relay


class _ApiTestWorker(QObject):
    """后台测试 API 连通性；api_key 仅用于本次请求，不做任何持久化。"""

    finished = Signal(bool, str)

    def __init__(self, api_key: str, model: str, api_url: str):
        super().__init__()
        self._api_key = api_key
        self._model = model
        self._api_url = api_url

    def run(self):
        try:
            ok, msg = test_api_connection(
                api_key=self._api_key,
                model=self._model,
                api_url=self._api_url,
            )
            self.finished.emit(ok, msg)
        except Exception as e:
            self.finished.emit(False, str(e))
        finally:
            self._api_key = ""


_SKILL_DESC_SYSTEM = (
    "你是 TurboLabel Agent 脚本文档助手。"
    "根据 Python 脚本用中文撰写脚本名称与简洁说明。"
    "必须严格按用户指定的格式输出：第一行以「【名称】」开头并紧跟名称，其后换行输出简介；"
    "不要使用 Markdown 加粗、标题、代码块，不要输出除名称与简介以外的任何内容。"
)


def _build_skill_desc_prompt(script: str) -> str:
    return (
        "请根据以下 Agent 脚本生成脚本名称与说明，严格使用如下格式：\n"
        "第一行：【名称】+ 不超过 30 个字的中文名称（概括脚本核心功能，末尾不加标点）\n"
        "第二行起：直接输出简介正文（3～5 句话：脚本做什么、适用场景、注意事项），"
        "不要以「脚本说明」等标题开头\n"
        # "另外，检查脚本中是否有需要用户在使用前自定义修改的配置变量"
        # "（如筛选标签列表、阈值参数、模式开关等顶层可配置项，路径相关变量除外），"
        # "如果有，请在简介底部另起一行以「可能需修改变量：」开头列出变量名和说明。\n"
        f"```python\n{script}\n```"
    )


_SKILL_NAME_MAX = 30


def _clamp_skill_name(name: str) -> str:
    """脚本名称统一清洗：压缩空白、去包裹引号、限 30 字。"""
    text = re.sub(r"\s+", " ", (name or "").strip()).strip()
    if len(text) >= 2 and text[0] in "\"'“”‘’「」『』" and text[-1] in "\"'“”‘’「」『』":
        text = text[1:-1].strip()
    return text[:_SKILL_NAME_MAX]


def _heuristic_skill_name(script: str) -> str:
    """未配置 API / 生成失败时的兜底名称：只从脚本本身取
    （模块 docstring 首行 → 首条独立注释 → 首个函数名），不参考聊天消息。"""
    text = (script or "").strip()
    if not text:
        return ""
    m = re.match(r'^[ruRU]*(?:"""|\'\'\')\s*([^\n]+)', text)
    if m:
        cand = _clamp_skill_name(m.group(1).strip().strip('"\''))
        if cand:
            return cand
    first_def = ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#") and not s.startswith("#!"):
            cand = _clamp_skill_name(s.lstrip("#"))
            if cand and "coding" not in cand[:16]:
                return cand
        elif not first_def and s.startswith("def "):
            first_def = _clamp_skill_name(s[4:].split("(")[0].strip().replace("_", " "))
    return first_def


_NAME_LINE_RE = re.compile(
    # 兼容模型的常见变体：**【名称】**、【脚本名称】:、名称：、脚本名称:、# 名称 等
    r"^\s*[*#_`>\s]*(?:【\s*(?:脚本)?名称\s*】|\b(?:脚本)?名称\b)\s*[*_`]*\s*[:：]?\s*[*_`\s]*(.*)$",
    re.S,
)


_TITLE_LINE_RE = re.compile(r"^(?:【([^】]{1,30})】|#{1,3}\s*(.{1,30})|\*\*(.{1,30})\*\*)$")
# 单独成行的「【xxx】」多数是模型给脚本起的标题，但这些是简介的小节标签，不能当名称
_TITLE_STOPWORDS = {
    "名称", "脚本名称", "简介", "脚本简介", "说明", "脚本说明", "功能", "功能说明", "功能简介",
    "描述", "脚本描述", "概述", "用途", "使用场景", "适用场景", "注意事项", "使用方法", "示例",
}


def _title_as_name(first: str) -> str:
    """首行没有「名称」字样时，判断它是否是模型用标题形式给出的脚本名：
    只含「【标题】」/「# 标题」/「**标题**」本身、标题短、不带句读且不是简介小节标签。"""
    m = _TITLE_LINE_RE.match(first.strip())
    if not m:
        return ""
    title = next((g for g in m.groups() if g), "").strip()
    if not title or title in _TITLE_STOPWORDS or re.search(r"[。；，,;：:！？!?]", title):
        return ""
    return title


def _split_skill_name_desc(text: str) -> Tuple[str, str]:
    """解析模型返回：首行「【名称】xxx」（兼容「【脚本名称】」「名称：」及 Markdown 加粗等变体），
    其余为简介；首行是单独的「【标题】」/「# 标题」/「**标题**」时把标题当名称。
    首行不是名称行时名称返回空、全文作为简介。简介若带「脚本说明：」「【简介】」标题前缀则去掉。"""
    body = (text or "").strip()
    if not body:
        return "", ""
    # 跳过模型偶尔加的代码块围栏 / 空行，取第一行有效文本
    lines = body.splitlines()
    idx = 0
    while idx < len(lines) and (not lines[idx].strip() or lines[idx].strip().startswith("```")):
        idx += 1
    if idx >= len(lines):
        return "", ""
    first = lines[idx].strip()
    rest = "\n".join(lines[idx + 1:]).strip()
    desc = re.sub(r"\n?```\s*$", "", rest)
    m = _NAME_LINE_RE.match(first)
    if m:
        return _clamp_skill_name(m.group(1)), _strip_desc_header(desc)
    title = _title_as_name(first)
    if title:
        return _clamp_skill_name(title), _strip_desc_header(desc)
    return "", _strip_desc_header(body)


def _strip_desc_header(desc: str) -> str:
    text = (desc or "").strip()
    text = re.sub(r"^(?:技能|脚本)说明\s*[:：]\s*", "", text)
    text = re.sub(r"^\**【简介】\**\s*[:：]?\s*", "", text)
    return text.strip()


_SKILL_ADAPT_SYSTEM = (
    "你是 TurboLabel Agent 脚本适配助手。"
    "任务：把用户在 PyCharm/单机环境写的 Python 脚本改写为可在 TurboLabel Agent 沙箱中正确运行的版本，"
    "功能与算法逻辑必须保持不变，只改数据访问与路径写法。"
    "运行环境要点："
    "1) 已注入 files（每项为 {'path': str, 'data': dict}），改标注必须 for item in files: 修改 item['data']，"
    "禁止 open+json.load/json.dump 读写 LabelMe JSON（否则会被 write_files 覆盖）；"
    "2) 已注入 root_folder（打开目录绝对路径），目录操作用 os.walk(root_folder) 等；"
    "3) 枚举 JSON/图片用 list_all_json_paths()、list_all_image_paths()，勿硬编码路径；"
    "4) 已注入 json, os, shutil, glob, math, re, copy 及 numpy/cv2/shapely（若本机已装）；"
    "5) 禁止 import labelme；勿写 if __name__ == '__main__'；勿用 input()；"
    "6) 保留原有函数结构与业务逻辑，能内联到 files 循环的尽量内联；"
    "7) 输出唯一一个 ```python ... ``` 代码块，不要解释文字。"
)


def _build_skill_adapt_prompt(script: str, issues: List[str]) -> str:
    issue_block = "\n".join(f"- {x}" for x in issues) if issues else "（无）"
    return (
        "请将以下脚本适配为 TurboLabel Agent 可正确执行的写法。"
        "保持原有功能不变，只修正与 Agent 运行环境的冲突。\n\n"
        f"已检测到的问题：\n{issue_block}\n\n"
        f"原脚本：\n```python\n{script}\n```"
    )


_DESC_GENERATING_TEXT = "正在调用模型生成简介，请稍候…"
_ADAPT_GENERATING_TEXT = "正在检查并适配脚本，请稍候…"
_SKILL_EXT_PREFIX = "* "
_SKILL_EXT_SUFFIX = "（外部脚本）"


def _external_skill_display_name(name: str, imported_from_py: bool = False) -> str:
    base = name or "未命名脚本"
    if not imported_from_py:
        return base
    return f"{_SKILL_EXT_PREFIX}{base}{_SKILL_EXT_SUFFIX}"


def _split_external_skill_display_text(text: str) -> Tuple[str, str, str]:
    """解析列表展示文本，返回 (前缀标识, 主名称, 尾部标识)。"""
    suffix = ""
    prefix = ""
    main_text = text or ""
    if main_text.endswith(_SKILL_EXT_SUFFIX):
        main_text = main_text[: -len(_SKILL_EXT_SUFFIX)]
        suffix = _SKILL_EXT_SUFFIX
    if suffix and main_text.startswith(_SKILL_EXT_PREFIX):
        main_text = main_text[len(_SKILL_EXT_PREFIX) :]
        prefix = _SKILL_EXT_PREFIX
    return prefix, main_text, suffix


def _is_desc_generating(text: str) -> bool:
    return (text or "").strip() == _DESC_GENERATING_TEXT


def _is_desc_thread_running(thread: Optional[QThread]) -> bool:
    return thread is not None and thread.isRunning()


class _SkillDescWorker(QObject):
    """后台调用模型生成脚本简介。"""

    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, api_key: str, model: str, api_url: str, script: str):
        super().__init__()
        self._api_key = api_key
        self._model = model
        self._api_url = api_url
        self._script = script

    def run(self):
        try:
            reply = chat_completion(
                api_key=self._api_key,
                model=self._model,
                api_url=self._api_url,
                messages=[
                    {"role": "system", "content": _SKILL_DESC_SYSTEM},
                    {"role": "user", "content": _build_skill_desc_prompt(self._script)},
                ],
                temperature=0.3,
            )
            self.finished.emit((reply or "").strip())
        except Exception as e:
            self.failed.emit(str(e))
        finally:
            self._api_key = ""


class _SkillAdaptWorker(QObject):
    """后台调用模型将外部脚本适配为 Agent 可执行写法。"""

    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        api_key: str,
        model: str,
        api_url: str,
        script: str,
        issues: List[str],
    ):
        super().__init__()
        self._api_key = api_key
        self._model = model
        self._api_url = api_url
        self._script = script
        self._issues = issues

    def run(self):
        try:
            reply = chat_completion(
                api_key=self._api_key,
                model=self._model,
                api_url=self._api_url,
                messages=[
                    {"role": "system", "content": _SKILL_ADAPT_SYSTEM},
                    {
                        "role": "user",
                        "content": _build_skill_adapt_prompt(self._script, self._issues),
                    },
                ],
                temperature=0.2,
            )
            self.finished.emit((reply or "").strip())
        except Exception as e:
            self.failed.emit(str(e))
        finally:
            self._api_key = ""


class _SaveSkillDialog(QDialog):
    """保存 Agent 脚本：名称（≤30 字，默认预填对应脚本那轮的用户消息作兜底，模型生成成功后
    覆盖为模型名称；连接失败/未配置 API 时保留预填消息）、模型生成的简介（可编辑）、可编辑脚本。"""

    DESC_HEIGHT = 150
    SCRIPT_HEIGHT = 400

    def __init__(self, parent, settings: dict, script: str, suggested_name: str = ""):
        super().__init__(parent)
        self.setWindowTitle("保存脚本")
        self.setMinimumWidth(560)
        self._settings = settings
        self._desc_thread: Optional[QThread] = None
        self._desc_worker: Optional[_SkillDescWorker] = None
        self._saved_entry: Optional[dict] = None
        self._desc_generating = False
        # 名称是否仍为「自动生成」：用户手动改过后，重新生成简介不再覆盖名称
        self._name_auto = True

        layout = QVBoxLayout(self)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("脚本名称"))
        # 预填对应轮次的用户消息作兜底：模型连接失败/未配置时仍可用它作名称；
        # 模型生成成功后由模型名称覆盖（用户手动改过则不覆盖）
        self.name_edit = QLineEdit(suggested_name or _heuristic_skill_name(script))
        self.name_edit.setMaxLength(_SKILL_NAME_MAX)
        self.name_edit.setPlaceholderText("例如：二级目录文件提升到根目录")
        self.name_edit.textEdited.connect(self._on_name_edited)
        name_row.addWidget(self.name_edit, 1)
        layout.addLayout(name_row)

        desc_header = QHBoxLayout()
        desc_header.addWidget(QLabel("脚本简介（可编辑）"))
        desc_header.addStretch()
        self.btn_regen_desc = QPushButton("重新生成")
        self.btn_regen_desc.clicked.connect(self._start_desc_generation)
        desc_header.addWidget(self.btn_regen_desc)
        layout.addLayout(desc_header)

        self.desc_edit = QTextEdit()
        self.desc_edit.setPlaceholderText(_DESC_GENERATING_TEXT)
        self.desc_edit.setFixedHeight(self.DESC_HEIGHT)
        layout.addWidget(self.desc_edit)

        layout.addWidget(QLabel("脚本（可编辑）"))
        self.script_edit = QTextEdit()
        self.script_edit.setPlainText(script)
        self.script_edit.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.script_edit.setFixedHeight(self.SCRIPT_HEIGHT)
        layout.addWidget(self.script_edit)

        self._button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self._save_btn = self._button_box.button(QDialogButtonBox.StandardButton.Save)
        self._cancel_btn = self._button_box.button(QDialogButtonBox.StandardButton.Cancel)
        if self._save_btn is not None:
            self._save_btn.setText("保存")
        self._button_box.accepted.connect(self._on_save)
        self._button_box.rejected.connect(self._on_cancel)
        layout.addWidget(self._button_box)
        _apply_theme_dialog_theme(self)

        self._start_desc_generation()

    def _set_desc_generation_busy(self, busy: bool) -> None:
        self._desc_generating = busy
        if self._save_btn is not None:
            self._save_btn.setEnabled(not busy)
        if self._cancel_btn is not None:
            self._cancel_btn.setEnabled(not busy)

    def _on_cancel(self) -> None:
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        self.reject()

    def reject(self) -> None:
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        super().reject()

    def accept(self) -> None:
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        super().accept()

    def _on_name_edited(self, _text: str) -> None:
        self._name_auto = False

    def _fallback_name_if_empty(self) -> None:
        if self._name_auto and not self.name_edit.text().strip():
            self.name_edit.setText(
                _heuristic_skill_name(self.script_edit.toPlainText()))

    def _start_desc_generation(self):
        if self._desc_thread and self._desc_thread.isRunning():
            return
        api_key = self._settings.get("api_key") or ""
        model = self._settings.get("model") or ""
        api_url = self._settings.get("api_url") or ""
        if not api_key or not model or not api_url:
            self.desc_edit.setPlainText(
                "【简介】\n（请先在 Agent 设置中配置 API 后重新生成）\n\n"
                "【使用场景】\n（可手动填写）"
            )
            self._fallback_name_if_empty()
            return

        self._set_desc_generation_busy(True)
        self.btn_regen_desc.setEnabled(False)
        self.btn_regen_desc.setText("生成中…")
        self.desc_edit.setPlainText(_DESC_GENERATING_TEXT)

        script = self.script_edit.toPlainText().strip()
        worker = _SkillDescWorker(api_key, model, api_url, script)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(worker.finished, lambda text: self._on_desc_ready(text, thread, worker), self)
        _connect_to_main(worker.failed, lambda err: self._on_desc_failed(err, thread, worker), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._desc_thread = thread
        self._desc_worker = worker
        thread.start()

    def _on_desc_ready(self, text: str, thread: QThread, worker: QObject):
        self._set_desc_generation_busy(False)
        self.btn_regen_desc.setEnabled(True)
        self.btn_regen_desc.setText("重新生成")
        name, desc = _split_skill_name_desc(text)
        self.desc_edit.setPlainText(desc or "【简介】\n\n【使用场景】\n")
        if name and self._name_auto:
            self.name_edit.setText(name)
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None

    def _on_desc_failed(self, err: str, thread: QThread, worker: QObject):
        self._set_desc_generation_busy(False)
        self.btn_regen_desc.setEnabled(True)
        self.btn_regen_desc.setText("重新生成")
        self.desc_edit.setPlainText(
            f"简介生成失败: {err}\n\n【简介】\n（请手动填写）\n\n【使用场景】\n"
        )
        self._fallback_name_if_empty()
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None

    def _on_save(self):
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        name = self.name_edit.text().strip()
        script = self.script_edit.toPlainText().strip()
        description = self.desc_edit.toPlainText().strip()
        if _is_desc_generating(description):
            QMessageBox.warning(self, "提示", "简介仍在生成中，请稍候")
            return
        if not name:
            QMessageBox.warning(self, "提示", "请填写脚本名称")
            return
        if not script:
            QMessageBox.warning(self, "提示", "脚本不能为空")
            return
        existing_script = find_skill_by_script(script)
        if existing_script:
            QMessageBox.information(
                self,
                "提示",
                f"该脚本已保存在脚本库中（「{existing_script.get('name', '未命名')}」），无需重复保存",
            )
            return
        existing_name = find_skill_by_name(name)
        if existing_name:
            QMessageBox.warning(
                self,
                "提示",
                f"已存在同名脚本「{existing_name.get('name', name)}」，请更换脚本名称",
            )
            return
        try:
            self._saved_entry = save_skill(
                name=name,
                description=description,
                script=script,
            )
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))
            return
        self.accept()

    def get_saved_entry(self) -> Optional[dict]:
        return self._saved_entry

    def closeEvent(self, event):
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            event.ignore()
            return
        if self._desc_thread and self._desc_thread.isRunning():
            self._desc_thread.quit()
            self._desc_thread.wait(2000)
        super().closeEvent(event)


class _SaveSkillAsCopyNameDialog(QDialog):
    """另存脚本：输入名称（宽度见 DIALOG_WIDTH）。"""

    DIALOG_WIDTH = 420

    def __init__(self, parent, default_name: str = ""):
        super().__init__(parent)
        self.setWindowTitle("另存脚本")
        self.setMinimumWidth(self.DIALOG_WIDTH)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("脚本名称："))
        self.name_edit = QLineEdit(default_name)
        layout.addWidget(self.name_edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _apply_theme_dialog_theme(self)
        self.name_edit.selectAll()
        self.name_edit.setFocus()

    def _on_accept(self):
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "提示", "脚本名称不能为空")
            return
        self.accept()

    def get_name(self) -> str:
        return self.name_edit.text().strip()


class _ExportSkillsDialog(QDialog):
    """按分类树状结构选择要导出的脚本（可多选 / 全选）。"""

    def __init__(self, parent, skills: List[dict], current_skill: Optional[dict] = None):
        super().__init__(parent)
        self.setWindowTitle("导出脚本")
        self.setMinimumWidth(520)
        self.setMinimumHeight(420)
        self._skills = skills
        self._skill_by_id = {s.get("id"): s for s in skills if s.get("id")}
        self._block_all_toggle = False
        self._current_skill_id = (current_skill or {}).get("id")
        self._skill_checkboxes: Dict[str, QCheckBox] = {}
        self._folder_checkboxes: Dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("选择要导出到同一文件中的脚本："))

        self.chk_all = QCheckBox("全选")
        self.chk_all.toggled.connect(self._on_select_all)
        layout.addWidget(self.chk_all)

        self.skill_tree = _SkillTreeWidget()
        self.skill_tree.setHeaderHidden(True)
        self.skill_tree.setRootIsDecorated(True)
        self.skill_tree.setIndentation(18)
        self.skill_tree.setStyleSheet(
            "QTreeWidget::item { padding: 4px 0; min-height: 26px; }"
        )
        self.skill_tree.viewport().installEventFilter(self)
        layout.addWidget(self.skill_tree, 1)
        self._build_export_tree()

        self.chk_keep_category = QCheckBox("保持分类结构导出")
        layout.addWidget(self.chk_keep_category)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("导出")
        buttons.accepted.connect(self._on_export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _apply_theme_dialog_theme(self)
        self._sync_select_all_checkbox()

    def _make_folder_item(self, parent: QTreeWidget, name: str, category_id: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent)
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_FOLDER)
        item.setData(0, _SKILL_TREE_ID_ROLE, category_id)
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 4, 0, 4)
        row_layout.setSpacing(6)
        checkbox = QCheckBox()
        checkbox.toggled.connect(
            lambda checked, cid=category_id: self._on_folder_check_changed(cid, checked)
        )
        row_layout.addWidget(checkbox)
        label = QLabel(name)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        label.setStyleSheet("background: transparent;")
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row_layout.addWidget(label, 1)

        self.skill_tree.setItemWidget(item, 0, row)
        row_layout.activate()
        row.adjustSize()
        row_hint = row.sizeHint()
        row_height = max(row_hint.height(), checkbox.sizeHint().height() + 8, 32)
        item.setSizeHint(0, QSize(row_hint.width(), row_height))

        if category_id is not None:
            self._folder_checkboxes[category_id] = checkbox
        return item

    def _make_skill_item(self, folder: QTreeWidgetItem, skill: dict) -> QTreeWidgetItem:
        skill_id = skill.get("id") or ""
        name = skill.get("name") or "未命名脚本"
        item = QTreeWidgetItem(folder)
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_SKILL)
        item.setData(0, _SKILL_TREE_ID_ROLE, skill_id)
        item.setToolTip(0, skill.get("description") or "")
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 4, 0, 4)
        row_layout.setSpacing(6)
        checkbox = QCheckBox()
        precheck = bool(self._current_skill_id and skill_id == self._current_skill_id)
        checkbox.setChecked(precheck)
        checkbox.stateChanged.connect(self._on_skill_check_changed)
        row_layout.addWidget(checkbox)
        label = QLabel(name)
        label.setStyleSheet("background: transparent;")
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row_layout.addWidget(label, 1)

        self.skill_tree.setItemWidget(item, 0, row)
        row_layout.activate()
        row.adjustSize()
        row_hint = row.sizeHint()
        row_height = max(row_hint.height(), checkbox.sizeHint().height() + 8, 32)
        item.setSizeHint(0, QSize(row_hint.width(), row_height))
        if skill_id:
            self._skill_checkboxes[skill_id] = checkbox
        return item

    def _add_category_subtree_export(self, category: dict, parent_item, grouped: dict):
        cid = category.get("id", "")
        cat_skills = grouped.get(cid, [])
        folder = self._make_folder_item(
            parent_item,
            f"{category.get('name') or '未命名分类'}（{len(cat_skills)}）",
            cid,
        )
        for skill in cat_skills:
            self._make_skill_item(folder, skill)
        for child_cat in get_child_categories(cid):
            self._add_category_subtree_export(child_cat, folder, grouped)

    def _build_export_tree(self) -> None:
        self._skill_checkboxes.clear()
        self.skill_tree.clear()
        grouped = group_skills_by_category(self._skills)
        categories = load_categories()
        root_cats = [c for c in categories if not (c.get("parent_id") or "")]
        for category in root_cats:
            self._add_category_subtree_export(category, self.skill_tree, grouped)

        unc_skills = grouped.get(UNCATEGORIZED_CATEGORY_ID, [])
        if unc_skills:
            folder = self._make_folder_item(
                self.skill_tree,
                f"{DEFAULT_UNCATEGORIZED_NAME}（{len(unc_skills)}）",
                UNCATEGORIZED_CATEGORY_ID,
            )
            for skill in unc_skills:
                self._make_skill_item(folder, skill)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.skill_tree.viewport() and event.type() == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            pos = event.position().toPoint()
            item = self.skill_tree.itemAt(pos)
            if item is None:
                return False
            if item.data(0, _SKILL_TREE_KIND_ROLE) != _SKILL_TREE_KIND_FOLDER:
                return False
            rect = self.skill_tree.visualItemRect(item)
            depth = 0
            parent = item.parent()
            while parent is not None:
                depth += 1
                parent = parent.parent()
            branch_right = rect.x() + self.skill_tree.indentation() * (depth + 1) + 4
            if pos.x() >= branch_right:
                item.setExpanded(not item.isExpanded())
        return super().eventFilter(obj, event)

    def _on_skill_check_changed(self, _state: int) -> None:
        if self._block_all_toggle:
            return
        self._sync_select_all_checkbox()
        self._sync_folder_checkboxes()

    def _set_folder_children_checked(self, folder_item: QTreeWidgetItem, checked: bool):
        for j in range(folder_item.childCount()):
            child = folder_item.child(j)
            if child is None:
                continue
            if child.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_SKILL:
                skill_id = child.data(0, _SKILL_TREE_ID_ROLE)
                skill_cb = self._skill_checkboxes.get(skill_id)
                if skill_cb:
                    skill_cb.blockSignals(True)
                    skill_cb.setChecked(checked)
                    skill_cb.blockSignals(False)
            else:
                self._set_folder_children_checked(child, checked)

    def _find_folder_item_by_id(self, parent_item, category_id: str):
        for i in range(parent_item.childCount() if hasattr(parent_item, 'childCount') else 0):
            child = parent_item.child(i)
            if child is None:
                continue
            if child.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_FOLDER:
                if child.data(0, _SKILL_TREE_ID_ROLE) == category_id:
                    return child
                result = self._find_folder_item_by_id(child, category_id)
                if result is not None:
                    return result
        return None

    def _on_folder_check_changed(self, category_id: str, checked: bool) -> None:
        if self._block_all_toggle:
            return
        self._block_all_toggle = True
        for i in range(self.skill_tree.topLevelItemCount()):
            folder_item = self.skill_tree.topLevelItem(i)
            cid = folder_item.data(0, _SKILL_TREE_ID_ROLE)
            if cid == category_id:
                self._set_folder_children_checked(folder_item, checked)
                break
            found = self._find_folder_item_by_id(folder_item, category_id)
            if found is not None:
                self._set_folder_children_checked(found, checked)
                break
        self._block_all_toggle = False
        self._sync_select_all_checkbox()

    def _sync_folder_checkboxes(self) -> None:
        def sync_item(item: QTreeWidgetItem):
            if item.data(0, _SKILL_TREE_KIND_ROLE) != _SKILL_TREE_KIND_FOLDER:
                return
            for j in range(item.childCount()):
                child = item.child(j)
                if child is not None and child.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_FOLDER:
                    sync_item(child)
            cid = item.data(0, _SKILL_TREE_ID_ROLE)
            folder_cb = self._folder_checkboxes.get(cid)
            if folder_cb is None:
                return
            skill_count = 0
            checked_count = 0
            for j in range(item.childCount()):
                child = item.child(j)
                if child is None:
                    continue
                if child.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_SKILL:
                    skill_count += 1
                    skill_id = child.data(0, _SKILL_TREE_ID_ROLE)
                    skill_cb = self._skill_checkboxes.get(skill_id)
                    if skill_cb and skill_cb.isChecked():
                        checked_count += 1
            if skill_count > 0:
                folder_cb.blockSignals(True)
                folder_cb.setChecked(checked_count == skill_count)
                folder_cb.blockSignals(False)
        for i in range(self.skill_tree.topLevelItemCount()):
            top = self.skill_tree.topLevelItem(i)
            if top is not None:
                sync_item(top)

    def _on_select_all(self, checked: bool) -> None:
        self._block_all_toggle = True
        for checkbox in self._skill_checkboxes.values():
            checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(False)
        self._block_all_toggle = False
        self._sync_folder_checkboxes()

    def _sync_select_all_checkbox(self, _item=None) -> None:
        if self._block_all_toggle:
            return
        total = len(self._skill_checkboxes)
        if total == 0:
            self.chk_all.setChecked(False)
            return
        checked_n = sum(1 for cb in self._skill_checkboxes.values() if cb.isChecked())
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(checked_n == total)
        self.chk_all.blockSignals(False)

    def _on_export(self) -> None:
        if not self.get_selected_skills():
            QMessageBox.warning(self, "提示", "请至少选择一个脚本")
            return
        self.accept()

    def get_selected_skills(self) -> List[dict]:
        selected: List[dict] = []
        for skill_id, checkbox in self._skill_checkboxes.items():
            if not checkbox.isChecked():
                continue
            skill = self._skill_by_id.get(skill_id)
            if skill:
                selected.append(skill)
        return selected

    def is_category_structure_checked(self) -> bool:
        return self.chk_keep_category.isChecked()


class _SkillTreeWidget(QTreeWidget):
    """脚本分类树：缩进引导竖线（跳过最左外侧一列）。"""

    def drawBranches(self, painter: QPainter, rect: QRect, index: QModelIndex) -> None:
        from app_theme import AppTheme

        painter.save()
        pen = painter.pen()
        pen.setColor(QColor(AppTheme.safe_color("mid", "#C8C8C8")))
        pen.setWidth(1)
        pen.setStyle(Qt.PenStyle.DotLine)
        painter.setPen(pen)

        super().drawBranches(painter, rect, index)
        if not index.isValid():
            painter.restore()
            return

        depth = self._index_depth(index)
        if depth <= 0:
            painter.restore()
            return

        indent = self.indentation()
        top = rect.top()
        bottom = rect.bottom()
        mid_y = (top + bottom) // 2

        for level in range(1, depth + 1):
            ancestor = index
            for _ in range(depth - level):
                ancestor = ancestor.parent()
                if not ancestor.isValid():
                    break
            if not ancestor.isValid():
                continue

            x = rect.left() + level * indent - indent // 2
            if level < depth:
                if self._has_next_sibling(ancestor):
                    painter.drawLine(x, top, x, bottom)
            elif self._has_next_sibling(ancestor):
                painter.drawLine(x, top, x, bottom)
            else:
                painter.drawLine(x, top, x, mid_y)

        painter.restore()

    @staticmethod
    def _index_depth(index: QModelIndex) -> int:
        depth = 0
        parent = index.parent()
        while parent.isValid():
            depth += 1
            parent = parent.parent()
        return depth

    @staticmethod
    def _has_next_sibling(index: QModelIndex) -> bool:
        model = index.model()
        if model is None:
            return False
        parent = index.parent()
        next_row = index.row() + 1
        if parent.isValid():
            return next_row < model.rowCount(parent)
        return next_row < model.rowCount(QModelIndex())


class _SkillListNameDelegate(QStyledItemDelegate):
    """脚本列表项：黄色高亮搜索关键字。选中项深蓝背景 + 白色加粗。"""

    HIGHLIGHT_BG = QColor(255, 235, 59)
    SELECTED_BG = QColor(25, 118, 210)
    SELECTED_TEXT = QColor(255, 255, 255)

    def __init__(self, query_provider: Callable[[], str], parent=None):
        super().__init__(parent)
        self._query_provider = query_provider

    def _draw_ext_marker(
        self, painter: QPainter, x: int, baseline: int, marker: str, font: QFont, is_selected: bool
    ) -> int:
        marker_font = QFont(font)
        marker_font.setPointSize(max(6, font.pointSize() - 1))
        painter.setFont(marker_font)
        painter.setPen(self.SELECTED_TEXT if is_selected else QColor(128, 128, 128))
        painter.drawText(x, baseline, marker)
        return x + painter.fontMetrics().horizontalAdvance(marker)

    def paint(self, painter, option, index):
        text = index.data(Qt.ItemDataRole.DisplayRole) or ""
        prefix, main_text, suffix = _split_external_skill_display_text(text)

        query = self._query_provider()
        ranges = skill_name_highlight_ranges(main_text, query) if query.strip() else []
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)

        painter.save()

        if is_selected:
            painter.fillRect(option.rect, self.SELECTED_BG)

        font = QFont(option.font)
        item_font = index.data(Qt.ItemDataRole.FontRole)
        if isinstance(item_font, QFont) and item_font.bold():
            font.setBold(True)
        if is_selected:
            font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()

        text_rect = option.rect.adjusted(6, 0, -4, 0)
        baseline = text_rect.y() + (text_rect.height() + fm.ascent() - fm.descent()) // 2

        # 分类文件夹（folder）左侧绘制展开状态符号：未展开 ">"，已展开 "V"
        marker = ""
        if index.data(_SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_FOLDER:
            expanded = False
            tree = self.parent()
            if isinstance(tree, QTreeWidget):
                tree_item = tree.itemFromIndex(index)
                if tree_item is not None:
                    expanded = tree_item.isExpanded()
            marker = "V" if expanded else ">"

        marker_col_w = fm.horizontalAdvance("V") + 8
        if marker:
            painter.setPen(QColor(120, 120, 120))
            painter.drawText(text_rect.x(), baseline, marker)
        x = text_rect.x() + marker_col_w

        if prefix:
            x = self._draw_ext_marker(painter, x, baseline, prefix, font, is_selected)

        if not ranges:
            painter.setPen(self.SELECTED_TEXT if is_selected else option.palette.text().color())
            painter.drawText(x, baseline, main_text)
            x += fm.horizontalAdvance(main_text)
        else:
            normal_pen = self.SELECTED_TEXT if is_selected else option.palette.text().color()
            pos = 0

            for start, end in ranges:
                if start > pos:
                    segment = main_text[pos:start]
                    painter.setPen(normal_pen)
                    painter.drawText(x, baseline, segment)
                    x += fm.horizontalAdvance(segment)
                segment = main_text[start:end]
                seg_w = fm.horizontalAdvance(segment)
                painter.fillRect(
                    x,
                    text_rect.y() + 2,
                    seg_w,
                    max(1, text_rect.height() - 4),
                    self.HIGHLIGHT_BG,
                )
                painter.setPen(QColor(0, 0, 0))
                painter.drawText(x, baseline, segment)
                x += seg_w
                pos = end

            if pos < len(main_text):
                segment = main_text[pos:]
                painter.setPen(normal_pen)
                painter.drawText(x, baseline, segment)
                x += fm.horizontalAdvance(segment)

        if suffix:
            self._draw_ext_marker(painter, x, baseline, suffix, font, is_selected)

        painter.restore()


class _SkillSearchBox(QWidget):
    """脚本搜索框 + 右侧圆形清除按钮。"""

    _CLEAR_BTN_STYLE = (
        "QPushButton#SkillSearchClearBtn {"
        "  background: #c0c0c0; color: #ffffff; border: none;"
        "  border-radius: 9px; min-width: 18px; max-width: 18px;"
        "  min-height: 18px; max-height: 18px; padding: 0; font-size: 13px; font-weight: 700;"
        "}"
        "QPushButton#SkillSearchClearBtn:hover { background: #999999; }"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索脚本名称，多个关键字用空格分隔")
        self.search_edit.setStyleSheet("padding-right: 28px;")
        layout.addWidget(self.search_edit, 0, 0)

        btn_wrap = QWidget(self)
        btn_row = QHBoxLayout(btn_wrap)
        btn_row.setContentsMargins(0, 0, 6, 0)
        btn_row.setSpacing(0)

        self.btn_clear = QPushButton("×")
        self.btn_clear.setObjectName("SkillSearchClearBtn")
        self.btn_clear.setToolTip("清除搜索")
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        # 浅色主题下弹窗底是白色，#c0c0c0 的灰圈几乎看不见，按主题取色（深色沿用原色）
        try:
            from app_theme import AppTheme
            _is_dark = bool(AppTheme.is_dark_mode())
        except Exception:
            _is_dark = True
        bg, bg_hover = ("#c0c0c0", "#999999") if _is_dark else ("#8a919c", "#6b7280")
        self.btn_clear.setStyleSheet(
            self._CLEAR_BTN_STYLE.replace("#c0c0c0", bg).replace("#999999", bg_hover)
        )
        self.btn_clear.clicked.connect(self.search_edit.clear)
        self.btn_clear.setVisible(False)
        btn_row.addWidget(self.btn_clear)

        layout.addWidget(
            btn_wrap,
            0,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.search_edit.textChanged.connect(self._update_clear_visible)

    def _update_clear_visible(self, text: str) -> None:
        self.btn_clear.setVisible(bool(text))


_SCRIPT_SEARCH_PLACEHOLDER = "搜索脚本内容"

def _script_search_nav_btn_style() -> str:
    from app_theme import AppTheme

    t = AppTheme.safe_color("text", "#333333")
    btn = AppTheme.safe_color("button", "#ECECEC")
    bo = AppTheme.safe_color("border", "#CCCCCC")
    ab = AppTheme.safe_color("alternate_base", "#DEDEDE")
    b = AppTheme.safe_color("base", "#F5F5F5")
    md = AppTheme.safe_color("mid", "#AAAAAA")
    return (
        "QPushButton#ScriptSearchNavBtn {"
        f"  color: {t}; background: {btn}; border: 1px solid {bo};"
        "  border-radius: 3px; padding: 0; min-width: 22px; max-width: 22px;"
        "  min-height: 22px; max-height: 22px;"
        "}"
        f"QPushButton#ScriptSearchNavBtn:hover {{ background: {ab}; }}"
        "QPushButton#ScriptSearchNavBtn:disabled {"
        f"  color: {md}; background: {b}; border-color: {bo};"
        "}"
    )


def _script_search_replace_btn_style() -> str:
    from app_theme import AppTheme

    t = AppTheme.safe_color("text", "#333333")
    btn = AppTheme.safe_color("button", "#ECECEC")
    bo = AppTheme.safe_color("border", "#CCCCCC")
    ab = AppTheme.safe_color("alternate_base", "#DEDEDE")
    b = AppTheme.safe_color("base", "#F5F5F5")
    md = AppTheme.safe_color("mid", "#AAAAAA")
    return (
        "QPushButton#ScriptSearchReplaceBtn {"
        f"  color: {t}; background: {btn}; border: 1px solid {bo};"
        "  border-radius: 3px; padding: 0 8px; min-height: 22px; max-height: 22px;"
        "}"
        f"QPushButton#ScriptSearchReplaceBtn:hover {{ background: {ab}; }}"
        "QPushButton#ScriptSearchReplaceBtn:disabled {"
        f"  color: {md}; background: {b}; border-color: {bo};"
        "}"
    )


class _ScriptSearchReplaceDialog(QDialog):
    """脚本搜索结果替换：显示当前匹配，输入新内容后替换当前或全部。"""

    DIALOG_WIDTH = 460

    def __init__(self, parent, current_text: str):
        super().__init__(parent)
        self.setWindowTitle("替换")
        self.setMinimumWidth(self.DIALOG_WIDTH)
        self._replace_all = False

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("当前结果："))
        self.current_edit = QLineEdit(current_text)
        self.current_edit.setReadOnly(True)
        layout.addWidget(self.current_edit)

        layout.addWidget(QLabel("替换为："))
        self.replace_edit = QLineEdit()
        layout.addWidget(self.replace_edit)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_replace_current = QPushButton("替换当前")
        self.btn_replace_current.clicked.connect(self._accept_replace_current)
        btn_row.addWidget(self.btn_replace_current)
        self.btn_replace_all = QPushButton("替换所有")
        self.btn_replace_all.clicked.connect(self._accept_replace_all)
        btn_row.addWidget(self.btn_replace_all)
        layout.addLayout(btn_row)

        _apply_theme_dialog_theme(self)
        self.replace_edit.setFocus()

    def _accept_replace_current(self) -> None:
        self._replace_all = False
        self.accept()

    def _accept_replace_all(self) -> None:
        self._replace_all = True
        self.accept()

    def get_replacement(self) -> str:
        return self.replace_edit.text()

    def should_replace_all(self) -> bool:
        return self._replace_all


class _ScriptPreviewSearchRow(QWidget):
    """脚本预览脚本搜索：搜索框 + 结果计数 + 上/下跳转。"""

    def __init__(self, editor: SkillScriptEditor, parent=None):
        super().__init__(parent)
        self._editor = editor

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.search_box = _SkillSearchBox()
        self.search_box.search_edit.setPlaceholderText(_SCRIPT_SEARCH_PLACEHOLDER)
        self.search_box.search_edit.setToolTip("可使用 ↑↓ 键在上/下一个匹配间跳转")
        self.search_box.search_edit.textChanged.connect(self._on_search_changed)
        self.search_box.search_edit.installEventFilter(self)
        layout.addWidget(self.search_box, 1)

        self.lbl_count = QLabel("")
        from app_theme import AppTheme

        self.lbl_count.setStyleSheet(
            f"color: {AppTheme.safe_color('mid', '#666666')}; padding: 0 2px;"
        )
        self.lbl_count.setMinimumWidth(36)
        self.lbl_count.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(self.lbl_count)

        self.btn_prev = QPushButton("↑")
        self.btn_prev.setObjectName("ScriptSearchNavBtn")
        self.btn_prev.setToolTip("上一个匹配")
        self.btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_prev.setStyleSheet(_script_search_nav_btn_style())
        self.btn_prev.clicked.connect(self._go_prev)
        layout.addWidget(self.btn_prev)

        self.btn_next = QPushButton("↓")
        self.btn_next.setObjectName("ScriptSearchNavBtn")
        self.btn_next.setToolTip("下一个匹配")
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.setStyleSheet(_script_search_nav_btn_style())
        self.btn_next.clicked.connect(self._go_next)
        layout.addWidget(self.btn_next)

        self.btn_replace = QPushButton("替换")
        self.btn_replace.setObjectName("ScriptSearchReplaceBtn")
        self.btn_replace.setToolTip("替换当前或全部搜索结果")
        self.btn_replace.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_replace.setStyleSheet(_script_search_replace_btn_style())
        self.btn_replace.clicked.connect(self._open_replace_dialog)
        layout.addWidget(self.btn_replace)

        self._editor.textChanged.connect(self._update_count_ui)
        self._update_count_ui()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.search_box.search_edit and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Down and self.btn_next.isEnabled():
                self._go_next()
                return True
            if key == Qt.Key.Key_Up and self.btn_prev.isEnabled():
                self._go_prev()
                return True
        return super().eventFilter(obj, event)

    def _on_search_changed(self, _text: str = "") -> None:
        self._editor.apply_search_highlight(
            self.search_box.search_edit.text(), reset_index=True
        )
        self._update_count_ui()

    def _go_prev(self) -> None:
        self._editor.goto_prev_search_match()
        self._update_count_ui()

    def _go_next(self) -> None:
        self._editor.goto_next_search_match()
        self._update_count_ui()

    def _open_replace_dialog(self) -> None:
        if self._editor.search_match_count() <= 0:
            QMessageBox.information(self, "替换", "当前没有可替换的搜索结果")
            return
        dlg = _ScriptSearchReplaceDialog(
            self,
            self._editor.current_search_match_text(),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        replacement = dlg.get_replacement()
        if dlg.should_replace_all():
            count = self._editor.replace_all_search_matches(replacement)
            if count <= 0:
                QMessageBox.information(self, "替换", "没有替换任何内容")
        else:
            if not self._editor.replace_current_search_match(replacement):
                QMessageBox.information(self, "替换", "没有替换任何内容")
        self._update_count_ui()

    def _update_count_ui(self) -> None:
        total = self._editor.search_match_count()
        if total <= 0:
            self.lbl_count.setText("")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            self.btn_replace.setEnabled(False)
            return
        current = self._editor.search_current_number()
        self.lbl_count.setText(f"{current}/{total}")
        self.btn_prev.setEnabled(True)
        self.btn_next.setEnabled(True)
        self.btn_replace.setEnabled(True)


def _skill_io_btn_style() -> str:
    """导入/导出/脚本管理等轻量按钮样式，跟随主题。"""
    from app_theme import AppTheme

    t = AppTheme.safe_color("text", "#333333")
    btn = AppTheme.safe_color("button", "#ECECEC")
    bo = AppTheme.safe_color("border", "#CCCCCC")
    ab = AppTheme.safe_color("alternate_base", "#DEDEDE")
    return (
        "QPushButton#SkillIoBtn {"
        f"  color: {t}; background: {btn}; border: 1px solid {bo};"
        "  border-radius: 4px; padding: 4px 10px; min-width: 48px;"
        "}"
        f"QPushButton#SkillIoBtn:hover {{ background: {ab}; }}"
    )

_SKILL_TREE_KIND_ROLE = Qt.ItemDataRole.UserRole
_SKILL_TREE_ID_ROLE = Qt.ItemDataRole.UserRole + 1
_SKILL_TREE_KIND_FOLDER = "folder"
_SKILL_TREE_KIND_SKILL = "skill"
_SOURCE_FILTER_ALL = "__all__"


def _gather_category_skills_recursive(category_id: str) -> List[dict]:
    """收集某分类及其所有子孙分类下的脚本（含子分类）。"""
    all_cats = {category_id}
    stack = [category_id]
    while stack:
        cur = stack.pop()
        for child in get_child_categories(cur):
            cid = child.get("id", "")
            if cid and cid not in all_cats:
                all_cats.add(cid)
                stack.append(cid)
    skills = load_skills()
    return [
        s for s in skills
        if (s.get("category_id") or "").strip() in all_cats
    ]


def _export_skill_tree_item(parent: QWidget, item: Optional[QTreeWidgetItem]) -> None:
    """从脚本树右键导出：文件夹=导出该分类（含子孙分类，保留分类名称）；脚本=仅导出该脚本。"""
    if item is None:
        return
    kind = item.data(0, _SKILL_TREE_KIND_ROLE)
    if kind == _SKILL_TREE_KIND_FOLDER:
        category_id = item.data(0, _SKILL_TREE_ID_ROLE) or UNCATEGORIZED_CATEGORY_ID
        skills = _gather_category_skills_recursive(category_id)
        if not skills:
            QMessageBox.information(parent, "导出脚本", "该分类下没有可导出的脚本")
            return
        default_name = suggest_export_filename(skills)
        path, _ = QFileDialog.getSaveFileName(parent, "导出分类脚本", default_name, "*.json")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            count = export_skills_to_file(path, skills, group_by_category=True)
            QMessageBox.information(
                parent, "导出完成", f"已将 {count} 个脚本（含分类名称）导出到：\n{path}"
            )
        except Exception as e:
            QMessageBox.critical(parent, "导出失败", str(e))
    elif kind == _SKILL_TREE_KIND_SKILL:
        skill_id = item.data(0, _SKILL_TREE_ID_ROLE)
        skill = next((s for s in load_skills() if s.get("id") == skill_id), None)
        if skill is None:
            QMessageBox.information(parent, "导出脚本", "未找到该脚本")
            return
        default_name = suggest_export_filename([skill])
        path, _ = QFileDialog.getSaveFileName(parent, "导出脚本", default_name, "*.json")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            count = export_skills_to_file(path, [skill], group_by_category=False)
            QMessageBox.information(parent, "导出完成", f"已将该脚本导出到：\n{path}")
        except Exception as e:
            QMessageBox.critical(parent, "导出失败", str(e))


class _SkillCategoryNameDialog(QDialog):
    """输入或修改脚本分类名称。"""

    DIALOG_WIDTH = 420

    def __init__(
        self,
        parent,
        *,
        title: str = "分类名称",
        label: str = "分类名称",
        default_name: str = "",
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(self.DIALOG_WIDTH)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(label))
        self.name_edit = QLineEdit(default_name)
        self.name_edit.setPlaceholderText("例如：数据处理")
        layout.addWidget(self.name_edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _apply_theme_dialog_theme(self)
        self.name_edit.selectAll()
        self.name_edit.setFocus()

    def _on_accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "提示", "分类名称不能为空")
            return
        self.accept()

    def get_name(self) -> str:
        return self.name_edit.text().strip()


class _SkillBatchManageDialog(QDialog):
    """脚本管理：新建分类、移动脚本。"""

    def __init__(self, parent, skills: List[dict], settings: Optional[dict] = None):
        super().__init__(parent)
        self.setWindowTitle("脚本管理")
        self.setMinimumWidth(1400)
        self.setMinimumHeight(850)
        self._settings = settings or {}
        self._skills = skills
        self._skill_by_id = {s.get("id"): s for s in skills if s.get("id")}
        self._categories: List[dict] = []
        self._block_all_toggle = False
        self._selected_category_id = UNCATEGORIZED_CATEGORY_ID
        self._selected_skill_id: Optional[str] = None
        self._source_filter_id = _SOURCE_FILTER_ALL
        self._search_keyword: str = ""
        self._saved_script_content: str = ""
        self._script_modified: bool = False
        self._updating_preview: bool = False
        self._desc_thread: Optional[QThread] = None
        self._desc_worker: Optional[_SkillDescWorker] = None
        self._desc_generating: bool = False
        self._adapt_thread: Optional[QThread] = None
        self._adapt_worker: Optional[_SkillAdaptWorker] = None
        self._adapt_generating: bool = False
        # 「新建脚本」草稿：尚未写入脚本库（id 为 None），保存后才成为正式条目
        self._draft_new_skill: bool = False
        self._draft_name: str = ""
        self._draft_desc: str = ""

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "左侧点击脚本分类可展开查看其中脚本，并作为移动目标；"
                "右侧仅显示尚未归入该分类的脚本，移动后自动从列表移除。"
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        cat_header = QHBoxLayout()
        cat_header.addWidget(QLabel("脚本分类"))
        cat_header.addStretch()
        self.btn_import = QPushButton("导入")
        self.btn_import.setObjectName("SkillIoBtn")
        self.btn_import.setToolTip("导入 .json 脚本包或 .py 脚本（默认归入未分类）")
        self.btn_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import.setStyleSheet(_skill_io_btn_style())
        self.btn_import.clicked.connect(self._import_skills)
        cat_header.addWidget(self.btn_import)
        self.btn_import_folder = QPushButton("导入文件夹")
        self.btn_import_folder.setObjectName("SkillIoBtn")
        self.btn_import_folder.setToolTip("选择文件夹，递归导入其中所有 .py 脚本，以文件夹名称创建分类")
        self.btn_import_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import_folder.setStyleSheet(_skill_io_btn_style())
        self.btn_import_folder.clicked.connect(self._import_skills_from_folder)
        cat_header.addWidget(self.btn_import_folder)
        self.btn_export = QPushButton("导出")
        self.btn_export.setObjectName("SkillIoBtn")
        self.btn_export.setToolTip("按分类树状结构选择脚本，导出到单个 .json 文件")
        self.btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export.setStyleSheet(_skill_io_btn_style())
        self.btn_export.clicked.connect(self._export_skills)
        cat_header.addWidget(self.btn_export)
        left_layout.addLayout(cat_header)
        self._cat_search_box = _SkillSearchBox()
        self._cat_search_box.search_edit.setPlaceholderText("搜索脚本名称，多个关键字用空格分隔")
        self._cat_search_box.search_edit.textChanged.connect(self._apply_category_filter)
        left_layout.addWidget(self._cat_search_box)
        self.category_tree = _SkillTreeWidget()
        self.category_tree.setHeaderHidden(True)
        self.category_tree.setRootIsDecorated(True)
        self.category_tree.setItemDelegate(
            _SkillListNameDelegate(lambda: "", self.category_tree)
        )
        self.category_tree.itemSelectionChanged.connect(self._on_category_tree_changed)
        self.category_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.category_tree.customContextMenuRequested.connect(self._on_category_tree_context_menu)
        left_layout.addWidget(self.category_tree, 1)

        cat_btn_row = QHBoxLayout()
        self.btn_new_skill = QPushButton("新建脚本")
        self.btn_new_skill.setToolTip(
            "新建一个空白脚本（默认归入未分类）：粘贴脚本内容后点击「重新生成」得到名称与简介，再「保存脚本」"
        )
        self.btn_new_skill.clicked.connect(self._create_blank_skill)
        self.btn_new_category = QPushButton("新建分类")
        self.btn_new_category.clicked.connect(self._create_category)
        self.btn_rename_category = QPushButton("重命名分类")
        self.btn_rename_category.clicked.connect(self._rename_category)
        self.btn_delete_category = QPushButton("删除分类")
        self.btn_delete_category.clicked.connect(self._delete_category)
        cat_btn_row.addWidget(self.btn_new_skill)
        cat_btn_row.addWidget(self.btn_new_category)
        cat_btn_row.addWidget(self.btn_rename_category)
        cat_btn_row.addWidget(self.btn_delete_category)
        cat_btn_row.addStretch()
        left_layout.addLayout(cat_btn_row)

        skill_btn_row = QHBoxLayout()
        self.btn_rename_skill = QPushButton("重命名脚本")
        self.btn_rename_skill.clicked.connect(self._rename_skill)
        self.btn_move_skill_out = QPushButton("移入未分类")
        self.btn_move_skill_out.clicked.connect(self._move_skill_out_of_category)
        self.btn_delete_skill = QPushButton("删除脚本")
        self.btn_delete_skill.clicked.connect(self._delete_skill)
        skill_btn_row.addWidget(self.btn_rename_skill)
        skill_btn_row.addWidget(self.btn_move_skill_out)
        skill_btn_row.addWidget(self.btn_delete_skill)
        self.btn_clear_uncategorized = QPushButton("清空未分类")
        self.btn_clear_uncategorized.clicked.connect(self._clear_uncategorized)
        skill_btn_row.addWidget(self.btn_clear_uncategorized)
        skill_btn_row.addStretch()
        left_layout.addLayout(skill_btn_row)
        splitter.addWidget(left_panel)

        middle_panel = QWidget()
        middle_layout = QVBoxLayout(middle_panel)
        middle_layout.setContentsMargins(4, 4, 4, 4)

        # 当前选中脚本名称（显示在脚本简介上方）
        self._skill_name_label = QLabel("（未选择脚本）")
        _name_font = self._skill_name_label.font()
        _name_font.setBold(True)
        self._skill_name_label.setFont(_name_font)
        self._skill_name_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        middle_layout.addWidget(self._skill_name_label)

        desc_header = QHBoxLayout()
        desc_header.addWidget(QLabel("脚本简介"))
        desc_header.addStretch()
        self._btn_regen_desc = QPushButton("重新生成")
        self._btn_regen_desc.setToolTip("根据当前脚本预览调用模型重新生成简介")
        self._btn_regen_desc.clicked.connect(self._start_desc_generation)
        desc_header.addWidget(self._btn_regen_desc)
        middle_layout.addLayout(desc_header)
        self._preview_edit = QTextEdit()
        self._preview_edit.setReadOnly(True)
        self._preview_edit.setMinimumHeight(40)
        middle_layout.addWidget(self._preview_edit, 1)

        script_header = QHBoxLayout()
        self._script_header_label = QLabel("脚本预览（可编辑）")
        script_header.addWidget(self._script_header_label)
        script_header.addStretch()
        self._btn_check_adapt = QPushButton("检查适配")
        self._btn_check_adapt.setToolTip(
            "按 TurboLabel Agent 运行逻辑检查并改写脚本（路径、files 写回等），功能保持不变"
        )
        self._btn_check_adapt.clicked.connect(self._start_script_adaptation)
        script_header.addWidget(self._btn_check_adapt)
        self._btn_save_script = QPushButton("保存脚本")
        self._btn_save_script.clicked.connect(self._save_script)
        script_header.addWidget(self._btn_save_script)
        middle_layout.addLayout(script_header)

        self._script_edit = SkillScriptEditor()
        self._script_edit.setMinimumHeight(120)
        self._script_edit.textChanged.connect(self._on_script_text_changed)
        self._script_search_row = _ScriptPreviewSearchRow(self._script_edit)
        middle_layout.addWidget(self._script_search_row)
        middle_layout.addWidget(self._script_edit, 4)

        splitter.addWidget(middle_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("待移动脚本（不在左侧所选分类中）"))
        filter_row = QHBoxLayout()
        self.chk_all = QCheckBox("全选")
        self.chk_all.toggled.connect(self._on_select_all)
        filter_row.addWidget(self.chk_all)
        filter_row.addStretch()
        filter_row.addWidget(QLabel("筛选："))
        self.source_filter_combo = QComboBox()
        self.source_filter_combo.setMinimumWidth(160)
        self.source_filter_combo.currentIndexChanged.connect(self._on_source_filter_changed)
        filter_row.addWidget(self.source_filter_combo)
        right_layout.addLayout(filter_row)
        self.search_box = _SkillSearchBox()
        self.search_box.search_edit.setPlaceholderText("搜索脚本名称，多个关键字用空格分隔")
        self.search_box.search_edit.textChanged.connect(self._apply_skill_name_filter)
        right_layout.addWidget(self.search_box)
        self.skill_list = QListWidget()
        self.skill_list.setStyleSheet("QListWidget::item { padding: 1px 2px; }")
        self.skill_list.itemChanged.connect(self._sync_select_all_checkbox)
        right_layout.addWidget(self.skill_list, 1)
        action_row = QHBoxLayout()
        self.btn_copy = QPushButton("复制到左侧所选分类")
        self.btn_copy.setToolTip("以副本形式添加到左侧所选分类，原脚本保留不变")
        self.btn_copy.clicked.connect(self._copy_checked_skills)
        self.btn_move = QPushButton("移动到左侧所选分类")
        self.btn_move.clicked.connect(self._move_checked_skills)
        action_row.addWidget(self.btn_copy)
        action_row.addWidget(self.btn_move)
        right_layout.addLayout(action_row)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 6)
        splitter.setStretchFactor(2, 5)
        layout.addWidget(splitter, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_btn is not None:
            close_btn.setText("完成")
        buttons.rejected.connect(self._on_close_clicked)
        layout.addWidget(buttons)
        _apply_theme_dialog_theme(self)
        self._reload_category_tree(reload_skills=True)

    def _make_folder_item(self, name: str, category_id: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem([name])
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_FOLDER)
        item.setData(0, _SKILL_TREE_ID_ROLE, category_id)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        return item

    def _make_skill_item(self, skill: dict) -> QTreeWidgetItem:
        name = _external_skill_display_name(
            skill.get("name") or "未命名脚本", bool(skill.get("imported_from_py"))
        )
        item = QTreeWidgetItem([name])
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_SKILL)
        item.setData(0, _SKILL_TREE_ID_ROLE, skill.get("id"))
        item.setToolTip(0, skill.get("description") or "")
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        return item

    def _category_depth(self, category_id: str) -> int:
        depth = 0
        current_id = category_id
        visited = set()
        for _ in range(100):
            if not current_id or current_id in visited:
                break
            visited.add(current_id)
            found = None
            for cat in self._categories:
                if cat.get("id") == current_id:
                    found = cat
                    break
            if found is None:
                break
            parent = found.get("parent_id") or ""
            if parent:
                depth += 1
                current_id = parent
            else:
                break
        return depth

    def _category_name_for_skill(self, skill: dict) -> str:
        cid = (skill.get("category_id") or "").strip()
        if not cid:
            return DEFAULT_UNCATEGORIZED_NAME
        for category in self._categories:
            if category.get("id") == cid:
                return category.get("name") or DEFAULT_UNCATEGORIZED_NAME
        return DEFAULT_UNCATEGORIZED_NAME

    def _add_category_subtree(
        self, category: dict, parent_item, grouped: dict
    ) -> Optional[QTreeWidgetItem]:
        cid = category.get("id", "")
        cat_skills = grouped.get(cid, [])
        folder = self._make_folder_item(
            f"{category.get('name') or '未命名分类'}（{len(cat_skills)}）", cid
        )
        if isinstance(parent_item, QTreeWidget):
            parent_item.addTopLevelItem(folder)
        else:
            parent_item.addChild(folder)
        for skill in cat_skills:
            folder.addChild(self._make_skill_item(skill))
        for child_cat in get_child_categories(cid):
            self._add_category_subtree(child_cat, folder, grouped)
        return folder

    def _find_folder_item_by_cid(
        self, item: QTreeWidgetItem, category_id: str
    ) -> Optional[QTreeWidgetItem]:
        if item.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_FOLDER:
            if item.data(0, _SKILL_TREE_ID_ROLE) == category_id:
                return item
            for j in range(item.childCount()):
                child = item.child(j)
                if child is not None:
                    result = self._find_folder_item_by_cid(child, category_id)
                    if result is not None:
                        return result
        return None

    def _reload_category_tree(self, *, reload_skills: bool = False) -> None:
        self._categories = load_categories()
        self._skills = load_skills()
        self._skill_by_id = {s.get("id"): s for s in self._skills if s.get("id")}
        prev_id = self._selected_category_id
        self._selected_skill_id = None
        self.category_tree.blockSignals(True)
        self.category_tree.clear()
        grouped = group_skills_by_category(self._skills)
        selected_folder: Optional[QTreeWidgetItem] = None

        root_cats = [c for c in self._categories if not (c.get("parent_id") or "")]
        for category in root_cats:
            cid = category.get("id", "")
            folder = self._add_category_subtree(category, self.category_tree, grouped)
            if cid == prev_id:
                selected_folder = folder
            elif prev_id and selected_folder is None:
                found = self._find_folder_item_by_cid(folder, prev_id)
                if found is not None:
                    selected_folder = found

        unc_folder = self._make_folder_item(
            f"{DEFAULT_UNCATEGORIZED_NAME}（{len(grouped.get(UNCATEGORIZED_CATEGORY_ID, []))}）",
            UNCATEGORIZED_CATEGORY_ID,
        )
        self.category_tree.addTopLevelItem(unc_folder)
        for skill in grouped.get(UNCATEGORIZED_CATEGORY_ID, []):
            unc_folder.addChild(self._make_skill_item(skill))
        if prev_id == UNCATEGORIZED_CATEGORY_ID:
            selected_folder = unc_folder

        if selected_folder is None:
            selected_folder = unc_folder
            self._selected_category_id = UNCATEGORIZED_CATEGORY_ID

        selected_folder.setExpanded(True)
        self.category_tree.setCurrentItem(selected_folder)
        self.category_tree.blockSignals(False)
        self._update_category_buttons()
        if reload_skills:
            self._reload_source_filter_combo()
            self._reload_skill_list()
        self._update_skill_preview()
        self._apply_category_filter()

    def _reload_source_filter_combo(self) -> None:
        prev_filter = self._source_filter_id
        self.source_filter_combo.blockSignals(True)
        self.source_filter_combo.clear()

        grouped = group_skills_by_category(self._skills)

        target_id = (self._selected_category_id or "").strip()
        available = 0
        if target_id != UNCATEGORIZED_CATEGORY_ID:
            if len(grouped.get(UNCATEGORIZED_CATEGORY_ID, [])) > 0:
                available += 1
        for category in self._categories:
            cid = (category.get("id") or "").strip()
            if cid and cid != target_id:
                if len(grouped.get(cid, [])) > 0:
                    available += 1

        self.source_filter_combo.addItem(
            f"可用分类（{available}）", _SOURCE_FILTER_ALL
        )

        if target_id != UNCATEGORIZED_CATEGORY_ID:
            unc_count = len(grouped.get(UNCATEGORIZED_CATEGORY_ID, []))
            if unc_count > 0:
                self.source_filter_combo.addItem(
                    f"{DEFAULT_UNCATEGORIZED_NAME}（{unc_count}）",
                    UNCATEGORIZED_CATEGORY_ID,
                )

        for category in self._categories:
            cid = (category.get("id") or "").strip()
            if cid and cid != target_id:
                cat_count = len(grouped.get(cid, []))
                if cat_count > 0:
                    depth = self._category_depth(cid)
                    indent = "  " * depth
                    self.source_filter_combo.addItem(
                        f"{indent}{category.get('name') or '未命名分类'}（{cat_count}）",
                        cid,
                    )

        idx = self.source_filter_combo.findData(prev_filter)
        if idx < 0:
            idx = 0
            self._source_filter_id = _SOURCE_FILTER_ALL
        else:
            self._source_filter_id = prev_filter
        self.source_filter_combo.setCurrentIndex(idx)
        self.source_filter_combo.blockSignals(False)

    def _on_source_filter_changed(self, _index: int) -> None:
        data = self.source_filter_combo.currentData()
        self._source_filter_id = data if data is not None else _SOURCE_FILTER_ALL
        self._reload_skill_list()

    def _apply_skill_name_filter(self, text: str) -> None:
        self._search_keyword = text.strip()
        self._reload_skill_list()

    def _reload_skill_list(self) -> None:
        self._skills = load_skills()
        self._skill_by_id = {s.get("id"): s for s in self._skills if s.get("id")}
        target_id = (self._selected_category_id or "").strip()
        self._block_all_toggle = True
        self.skill_list.clear()
        candidates = [
            skill
            for skill in self._skills
            if (skill.get("category_id") or "").strip() != target_id
        ]
        if self._source_filter_id != _SOURCE_FILTER_ALL:
            candidates = [
                skill
                for skill in candidates
                if (skill.get("category_id") or "").strip() == self._source_filter_id
            ]
        if self._search_keyword:
            candidates = [
                skill
                for skill in candidates
                if skill_name_matches(
                    _external_skill_display_name(
                        skill.get("name") or "", bool(skill.get("imported_from_py"))
                    ),
                    self._search_keyword,
                )
            ]
        candidates.sort(key=lambda s: ((s.get("name") or "").casefold(), s.get("id") or ""))
        for skill in candidates:
            sid = skill.get("id")
            if not sid:
                continue
            name = _external_skill_display_name(
                skill.get("name") or "未命名脚本", bool(skill.get("imported_from_py"))
            )
            category_name = self._category_name_for_skill(skill)
            item = QListWidgetItem(f"{name}  [{category_name}]")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, sid)
            item.setToolTip(skill.get("description") or "")
            self.skill_list.addItem(item)
        self._block_all_toggle = False
        self._sync_select_all_checkbox()
        has_candidates = bool(candidates)
        self.btn_move.setEnabled(has_candidates)
        self.btn_copy.setEnabled(has_candidates)

    def _target_category_name(self) -> str:
        if self._selected_category_id == UNCATEGORIZED_CATEGORY_ID:
            return DEFAULT_UNCATEGORIZED_NAME
        for category in self._categories:
            if category.get("id") == self._selected_category_id:
                return category.get("name") or DEFAULT_UNCATEGORIZED_NAME
        return DEFAULT_UNCATEGORIZED_NAME

    def _apply_category_filter(self) -> None:
        keyword = self._cat_search_box.search_edit.text().strip()
        for i in range(self.category_tree.topLevelItemCount()):
            item = self.category_tree.topLevelItem(i)
            if item is None:
                continue
            self._apply_filter_recursive(item, keyword)

    def _apply_filter_recursive(self, item: QTreeWidgetItem, keyword: str) -> int:
        kind = item.data(0, _SKILL_TREE_KIND_ROLE)
        if kind == _SKILL_TREE_KIND_SKILL:
            if not keyword or skill_name_matches(item.text(0) or "", keyword):
                item.setHidden(False)
                return 1
            item.setHidden(True)
            return 0
        if kind == _SKILL_TREE_KIND_FOLDER:
            direct_visible = 0
            sub_visible = 0
            for j in range(item.childCount()):
                child = item.child(j)
                if child is None:
                    continue
                if child.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_SKILL:
                    if not keyword:
                        child.setHidden(False)
                        direct_visible += 1
                    elif skill_name_matches(child.text(0) or "", keyword):
                        child.setHidden(False)
                        direct_visible += 1
                    else:
                        child.setHidden(True)
                else:
                    sub_visible += self._apply_filter_recursive(child, keyword)
            base = item.text(0).rsplit("（", 1)[0] if "（" in item.text(0) else item.text(0)
            if not keyword:
                item.setText(0, f"{base}（{direct_visible}）")
                item.setHidden(False)
                return direct_visible
            total = direct_visible + sub_visible
            if total > 0:
                item.setHidden(False)
                item.setText(0, f"{base}（{total}）")
            else:
                item.setHidden(True)
            return total
        return 0

    def _on_category_tree_changed(self) -> None:
        item = self.category_tree.currentItem()
        if item is None:
            return
        kind = item.data(0, _SKILL_TREE_KIND_ROLE)
        if kind == _SKILL_TREE_KIND_SKILL:
            parent = item.parent()
            if parent is not None:
                category_id = parent.data(0, _SKILL_TREE_ID_ROLE)
            else:
                category_id = UNCATEGORIZED_CATEGORY_ID
            target_skill_id = item.data(0, _SKILL_TREE_ID_ROLE)
        else:
            category_id = item.data(0, _SKILL_TREE_ID_ROLE) or UNCATEGORIZED_CATEGORY_ID
            target_skill_id = None
        if category_id is None:
            category_id = UNCATEGORIZED_CATEGORY_ID
        if self._draft_new_skill:
            # 新建草稿没有树节点：切走前询问；保存成功后 _save_script 会异步重载并选中新条目
            if self._script_modified:
                btn = QMessageBox.question(
                    self,
                    "新建脚本未保存",
                    "新建的脚本尚未保存，是否保存？",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if btn == QMessageBox.StandardButton.Yes:
                    if not self._save_script(silent=True):
                        self.category_tree.setCurrentItem(None)
                    return
                if btn == QMessageBox.StandardButton.Cancel:
                    self.category_tree.setCurrentItem(None)
                    return
            self._draft_new_skill = False
            self._draft_name = ""
            self._draft_desc = ""
        if self._script_modified and self._selected_skill_id is not None:
            btn = QMessageBox.question(
                self,
                "脚本已修改",
                "当前脚本已修改但未保存，是否保存？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if btn == QMessageBox.StandardButton.Yes:
                if not self._save_script(silent=True):
                    self._reselect_skill(self._selected_skill_id)
                    return
            elif btn == QMessageBox.StandardButton.Cancel:
                self._reselect_skill(self._selected_skill_id)
                return
        self._selected_skill_id = target_skill_id
        if category_id != self._selected_category_id:
            self._selected_category_id = category_id
            self._source_filter_id = _SOURCE_FILTER_ALL
            self._reload_source_filter_combo()
            self._reload_skill_list()
        if kind == _SKILL_TREE_KIND_FOLDER:
            item.setExpanded(not item.isExpanded())
        self._update_category_buttons()
        self._update_skill_preview()

    def _on_category_tree_context_menu(self, pos: QPoint) -> None:
        item = self.category_tree.itemAt(pos)
        if item is None:
            return
        kind = item.data(0, _SKILL_TREE_KIND_ROLE)
        if kind not in (_SKILL_TREE_KIND_FOLDER, _SKILL_TREE_KIND_SKILL):
            return
        menu = QMenu(self)
        if kind == _SKILL_TREE_KIND_FOLDER:
            action = menu.addAction("导出该分类（含子分类）")
        else:
            action = menu.addAction("导出该脚本")
        action.triggered.connect(lambda _checked=False: _export_skill_tree_item(self, item))
        menu.exec(self.category_tree.viewport().mapToGlobal(pos))

    def _update_category_buttons(self) -> None:
        is_uncategorized = self._selected_category_id == UNCATEGORIZED_CATEGORY_ID
        self.btn_rename_category.setEnabled(not is_uncategorized)
        self.btn_delete_category.setEnabled(not is_uncategorized)

        has_skill = self._selected_skill_id is not None or self._draft_new_skill
        is_draft = self._draft_new_skill
        self.btn_rename_skill.setEnabled(has_skill and not is_draft)
        self.btn_move_skill_out.setEnabled(has_skill and not is_uncategorized and not is_draft)
        self.btn_delete_skill.setEnabled(has_skill and not is_draft)
        self._btn_regen_desc.setEnabled(has_skill and not self._desc_generating)

    def _create_blank_skill(self) -> None:
        """「新建脚本」：在当前窗口里建一个空白草稿（不落盘），粘贴脚本后「重新生成」名称 / 简介，
        「保存脚本」时才写入脚本库（默认未分类）。"""
        if self._draft_new_skill and self._script_modified:
            btn = QMessageBox.question(
                self,
                "新建脚本未保存",
                "上一个新建脚本尚未保存，是否先保存？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if btn == QMessageBox.StandardButton.Yes:
                if not self._save_script(silent=True):
                    return
            elif btn != QMessageBox.StandardButton.No:
                return
        self._draft_new_skill = True
        self._draft_name = ""
        self._draft_desc = ""
        self._selected_skill_id = None
        self.category_tree.blockSignals(True)
        self.category_tree.setCurrentItem(None)
        self.category_tree.blockSignals(False)
        self._update_category_buttons()
        self._update_skill_preview()
        self._script_edit.setFocus()

    def _draft_display_name(self) -> str:
        return self._draft_name or _heuristic_skill_name(self._script_edit.toPlainText()) or ""

    def _update_skill_preview(self) -> None:
        self._updating_preview = True
        skill = self._skill_by_id.get(self._selected_skill_id) if self._selected_skill_id else None
        if self._draft_new_skill and not skill:
            name = self._draft_display_name()
            self._skill_name_label.setText(name or "（新建脚本：粘贴脚本后点击「重新生成」得到名称）")
            self._skill_name_label.setToolTip(name)
            self._preview_edit.setPlainText(self._draft_desc or "（无简介）")
            self._script_edit.clear()
            self._saved_script_content = ""
        elif skill:
            skill_name = _external_skill_display_name(
                (skill.get("name") or "").strip() or "未命名脚本",
                bool(skill.get("imported_from_py")),
            )
            self._skill_name_label.setText(f"{skill_name}")
            self._skill_name_label.setToolTip(skill_name)
            self._preview_edit.setPlainText(skill.get("description") or "（无简介）")
            self._script_edit.setPlainText(skill.get("script") or "")
            self._saved_script_content = skill.get("script") or ""
        else:
            self._skill_name_label.setText("（未选择脚本）")
            self._skill_name_label.setToolTip("")
            self._preview_edit.clear()
            self._script_edit.clear()
            self._saved_script_content = ""
        self._script_modified = False
        self._script_header_label.setText("脚本预览（可编辑）")
        self._updating_preview = False

    def _reselect_skill(self, skill_id: str) -> None:
        def walk(item: QTreeWidgetItem) -> bool:
            if (
                item.data(0, _SKILL_TREE_KIND_ROLE) == _SKILL_TREE_KIND_SKILL
                and item.data(0, _SKILL_TREE_ID_ROLE) == skill_id
            ):
                parent = item.parent()
                if parent is not None:
                    parent.setExpanded(True)
                self._draft_new_skill = False
                self._selected_skill_id = skill_id
                self.category_tree.setCurrentItem(item)
                self._update_category_buttons()
                self._update_skill_preview()
                return True
            for i in range(item.childCount()):
                if walk(item.child(i)):
                    return True
            return False

        for i in range(self.category_tree.topLevelItemCount()):
            top = self.category_tree.topLevelItem(i)
            if top is not None and walk(top):
                return

    def _on_script_text_changed(self) -> None:
        if self._updating_preview:
            return
        modified = self._script_edit.toPlainText() != self._saved_script_content
        if modified != self._script_modified:
            self._script_modified = modified
            self._script_header_label.setText(
                "脚本预览（可编辑）*" if modified else "脚本预览（可编辑）"
            )

    def _save_script(self, silent: bool = False) -> bool:
        script = self._script_edit.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "提示", "脚本不能为空")
            return False
        if self._draft_new_skill:
            # 新建草稿首次保存：写入脚本库（默认未分类），名称取「重新生成」结果，其次从脚本推断
            name = self._draft_display_name()
            if not name:
                QMessageBox.warning(
                    self, "提示", "请先点击「重新生成」生成脚本名称，或直接输入脚本后再试"
                )
                return False
            try:
                entry = save_skill(
                    name=name,
                    description=self._draft_desc or "",
                    script=script,
                    skill_id=None,
                    category_id=UNCATEGORIZED_CATEGORY_ID,
                )
            except Exception as e:
                QMessageBox.critical(self, "保存失败", str(e))
                return False
            new_id = entry.get("id")
            self._draft_new_skill = False
            self._draft_name = ""
            self._draft_desc = ""
            self._script_modified = False
            self._script_header_label.setText("脚本预览（可编辑）")
            if not silent:
                QMessageBox.information(self, "提示", f"脚本已保存到「{DEFAULT_UNCATEGORIZED_NAME}」")
            # 重载树并选中新条目：延后执行，避免在树的选择变化槽内嵌套重载
            QTimer.singleShot(0, lambda: self._reload_and_select(new_id))
            return True
        skill_id = self._selected_skill_id
        if not skill_id:
            return False
        skill = self._skill_by_id.get(skill_id)
        if not skill:
            return False
        try:
            save_skill(
                name=skill.get("name", ""),
                description=skill.get("description", ""),
                script=script,
                skill_id=skill_id,
                category_id=skill.get("category_id"),
            )
            self._skill_by_id[skill_id] = {**skill, "script": script}
            self._saved_script_content = script
            self._script_modified = False
            self._script_header_label.setText("脚本预览（可编辑）")
            if not silent:
                QMessageBox.information(self, "提示", "脚本已保存")
            return True
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))
            return False

    def _reload_and_select(self, skill_id: Optional[str]) -> None:
        """脚本库发生变化（新建草稿保存）后重载分类树 / 列表并选中该条目。"""
        self._reload_category_tree(reload_skills=True)
        if skill_id:
            self._reselect_skill(skill_id)

    def _on_close_clicked(self) -> None:
        """完成按钮点击处理：如有未保存修改则提示。"""
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            return
        if self._script_modified:
            btn = QMessageBox.question(
                self,
                "脚本已修改",
                "脚本已被修改，是否保存？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if btn == QMessageBox.StandardButton.Yes:
                if self._save_script(silent=True):
                    self.accept()
            elif btn == QMessageBox.StandardButton.No:
                self.accept()
        else:
            self.accept()

    def closeEvent(self, event):
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            event.ignore()
            return
        if self._script_modified:
            btn = QMessageBox.question(
                self,
                "脚本已修改",
                "脚本已被修改，是否保存？",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if btn == QMessageBox.StandardButton.Yes:
                if self._save_script(silent=True):
                    event.accept()
                else:
                    event.ignore()
            elif btn == QMessageBox.StandardButton.No:
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

    def _set_desc_generation_busy(self, busy: bool) -> None:
        self._desc_generating = busy
        has_skill = self._selected_skill_id is not None or self._draft_new_skill
        self._btn_regen_desc.setEnabled(not busy and has_skill)
        self._btn_regen_desc.setText("生成中…" if busy else "重新生成")

    def _start_desc_generation(self) -> None:
        skill = self._skill_by_id.get(self._selected_skill_id) if self._selected_skill_id else None
        if not skill and not self._draft_new_skill:
            return
        if self._desc_thread and self._desc_thread.isRunning():
            return

        api_key = self._settings.get("api_key") or ""
        model = self._settings.get("model") or ""
        api_url = self._settings.get("api_url") or ""
        if not api_key or not model or not api_url:
            QMessageBox.warning(
                self, "提示", "请先在 Agent 设置中配置 API 后再重新生成简介"
            )
            return

        script = self._script_edit.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "提示", "当前脚本为空，无法生成简介")
            return

        self._set_desc_generation_busy(True)
        self._preview_edit.setPlainText(_DESC_GENERATING_TEXT)

        worker = _SkillDescWorker(api_key, model, api_url, script)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(
            worker.finished,
            lambda text, s=skill: self._on_desc_ready(text, s, thread, worker), self,
        )
        _connect_to_main(worker.failed, lambda err: self._on_desc_failed(err, thread, worker), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._desc_thread = thread
        self._desc_worker = worker
        thread.start()

    def _on_desc_ready(self, text: str, skill: Optional[dict], thread: QThread, worker: QObject):
        # 模型按「【名称】xxx + 简介正文」返回：名称行从简介里剥离
        gen_name, gen_desc = _split_skill_name_desc(text)
        if self._draft_new_skill and not skill:
            self._draft_name = gen_name or self._draft_display_name()
            self._draft_desc = gen_desc
            self._skill_name_label.setText(self._draft_display_name() or "（未命名脚本）")
            self._skill_name_label.setToolTip(self._skill_name_label.text())
            self._preview_edit.setPlainText(gen_desc or "（无简介）")
            thread.quit()
            self._desc_thread = None
            self._desc_worker = None
            self._set_desc_generation_busy(False)
            return
        if not skill:
            thread.quit()
            self._desc_thread = None
            self._desc_worker = None
            self._set_desc_generation_busy(False)
            return
        description = gen_desc or "（无简介）"
        self._preview_edit.setPlainText(description)
        try:
            save_skill(
                name=skill.get("name") or gen_name or "未命名脚本",
                description=description if description != "（无简介）" else "",
                script=self._script_edit.toPlainText().strip() or skill.get("script", ""),
                skill_id=skill.get("id"),
            )
            sid = skill.get("id")
            self._skills = load_skills()
            self._skill_by_id = {s.get("id"): s for s in self._skills if s.get("id")}
        except Exception as e:
            QMessageBox.warning(self, "保存简介失败", str(e))
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None
        self._set_desc_generation_busy(False)

    def _on_desc_failed(self, err: str, thread: QThread, worker: QObject):
        skill = self._skill_by_id.get(self._selected_skill_id) if self._selected_skill_id else None
        fallback = skill.get("description") if skill else ""
        self._preview_edit.setPlainText(
            (fallback or "（无简介）") + f"\n\n简介生成失败: {err}"
        )
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None
        self._set_desc_generation_busy(False)

    def _set_adapt_generation_busy(self, busy: bool) -> None:
        self._adapt_generating = busy
        self._btn_check_adapt.setText("适配中…" if busy else "检查适配")

    def _start_script_adaptation(self) -> None:
        if self._adapt_thread and self._adapt_thread.isRunning():
            return
        if self._desc_thread and self._desc_thread.isRunning():
            return

        script = self._script_edit.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "提示", "当前脚本为空，无法检查适配")
            return

        adapted, rule_notes = adapt_skill_script_for_agent(script)
        remaining = diagnose_agent_script_issues(adapted)

        if normalize_script(adapted) != normalize_script(script):
            self._script_edit.setPlainText(adapted)

        api_key = self._settings.get("api_key") or ""
        model = self._settings.get("model") or ""
        api_url = self._settings.get("api_url") or ""
        if not api_key or not model or not api_url:
            if remaining:
                lines = [
                    "规则层已处理部分问题，但仍有需语义改写的内容。",
                    "请先在 Agent 设置中配置 API，再点击「检查适配」由模型完成改写。",
                    "",
                    "待处理问题：",
                ]
                lines.extend(f"• {x}" for x in remaining)
                notes_label = "规则层已处理："
            else:
                lines = ["规则检查完成，脚本已符合 Agent 运行习惯。"]
                notes_label = "已自动调整："
            if rule_notes:
                lines.extend(["", notes_label])
                lines.extend(f"• {n}" for n in rule_notes)
            QMessageBox.warning(self, "检查适配", "\n".join(lines))
            return

        self._set_adapt_generation_busy(True)
        worker = _SkillAdaptWorker(api_key, model, api_url, adapted, remaining)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(
            worker.finished,
            lambda text, notes=rule_notes: self._on_adapt_ready(text, notes, thread, worker), self,
        )
        _connect_to_main(
            worker.failed,
            lambda err, notes=rule_notes: self._on_adapt_failed(err, adapted, notes, thread, worker), self,
        )
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._adapt_thread = thread
        self._adapt_worker = worker
        thread.start()

    def _finalize_adapted_script(self, raw_reply: str, rule_notes: List[str]) -> Tuple[str, List[str]]:
        extracted = extract_python_code(raw_reply) or raw_reply.strip()
        if not extracted:
            raise ValueError("模型未返回有效 Python 代码")
        adapted, post_notes = adapt_skill_script_for_agent(extracted)
        all_notes = list(dict.fromkeys(rule_notes + post_notes))
        still = diagnose_agent_script_issues(adapted)
        for issue in still:
            if issue not in all_notes:
                all_notes.append(issue)
        return adapted, all_notes

    def _on_adapt_ready(
        self, reply: str, rule_notes: List[str], thread: QThread, worker: QObject
    ) -> None:
        try:
            adapted, notes = self._finalize_adapted_script(reply, rule_notes)
            self._script_edit.setPlainText(adapted)
            still = diagnose_agent_script_issues(adapted)
            lines = ["脚本已按 Agent 运行逻辑改写，请预览确认后再调用。"]
            if notes:
                lines.extend(["", "适配说明："])
                lines.extend(f"• {n}" for n in notes[:10])
            if still:
                lines.extend(["", "仍建议人工确认："])
                lines.extend(f"• {x}" for x in still[:5])
            QMessageBox.information(self, "检查适配", "\n".join(lines))

            # 适配完成后清除外部脚本标识
            skill_id = self._selected_skill_id
            if skill_id:
                skill = self._skill_by_id.get(skill_id)
                if skill and skill.get("imported_from_py"):
                    try:
                        save_skill(
                            name=skill.get("name", ""),
                            description=skill.get("description", ""),
                            script=adapted,
                            skill_id=skill_id,
                            category_id=skill.get("category_id"),
                            imported_from_py=False,
                        )
                    except Exception as e:
                        QMessageBox.warning(self, "保存失败", str(e))
                    self._skills = load_skills()
                    self._skill_by_id = {s.get("id"): s for s in self._skills if s.get("id")}
                    prev_id = self._selected_skill_id
                    self._reload_category_tree(reload_skills=True)
                    if prev_id:
                        self._reselect_skill(prev_id)

        except Exception as e:
            QMessageBox.critical(self, "检查适配失败", str(e))
        thread.quit()
        self._adapt_thread = None
        self._adapt_worker = None
        self._set_adapt_generation_busy(False)

    def _on_adapt_failed(
        self,
        err: str,
        rule_adapted: str,
        rule_notes: List[str],
        thread: QThread,
        worker: QObject,
    ) -> None:
        if normalize_script(rule_adapted) != normalize_script(self._script_edit.toPlainText()):
            self._script_edit.setPlainText(rule_adapted)
        lines = [f"模型适配失败: {err}", "", "已保留规则层改写结果，请手动调整后重试。"]
        if rule_notes:
            lines.extend(["", "规则层已处理："])
            lines.extend(f"• {n}" for n in rule_notes)
        QMessageBox.warning(self, "检查适配", "\n".join(lines))
        thread.quit()
        self._adapt_thread = None
        self._adapt_worker = None
        self._set_adapt_generation_busy(False)

    def _create_category(self) -> None:
        dlg = _SkillCategoryNameDialog(self, title="新建分类", label="请输入新分类名称")
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name = dlg.get_name()
        try:
            parent_id = ""
            item = self.category_tree.currentItem()
            if item:
                kind = item.data(0, _SKILL_TREE_KIND_ROLE)
                if kind == _SKILL_TREE_KIND_FOLDER:
                    cid = item.data(0, _SKILL_TREE_ID_ROLE)
                    if cid != UNCATEGORIZED_CATEGORY_ID:
                        parent_id = cid
            entry = create_category(name, parent_id=parent_id)
            self._selected_category_id = entry.get("id", "")
            self._reload_category_tree(reload_skills=True)
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
        except Exception as e:
            QMessageBox.critical(self, "新建失败", str(e))

    def _rename_category(self) -> None:
        if self._selected_category_id == UNCATEGORIZED_CATEGORY_ID:
            return
        current_name = ""
        for category in self._categories:
            if category.get("id") == self._selected_category_id:
                current_name = category.get("name") or ""
                break
        dlg = _SkillCategoryNameDialog(
            self,
            title="重命名分类",
            label="新的分类名称",
            default_name=current_name,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            rename_category(self._selected_category_id, dlg.get_name())
            self._reload_category_tree(reload_skills=True)
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
        except Exception as e:
            QMessageBox.critical(self, "重命名失败", str(e))

    def _rename_skill(self) -> None:
        if self._selected_skill_id is None:
            return
        skill = self._skill_by_id.get(self._selected_skill_id)
        if skill is None:
            return
        current_name = skill.get("name") or ""
        dlg = _SkillCategoryNameDialog(
            self,
            title="重命名脚本",
            label="新的脚本名称",
            default_name=current_name,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_name = dlg.get_name()
        if new_name == current_name:
            return
        try:
            existing = find_skill_by_name(new_name, exclude_id=self._selected_skill_id)
            if existing:
                QMessageBox.warning(self, "提示", f"已存在同名脚本「{new_name}」")
                return
            save_skill(
                name=new_name,
                description=skill.get("description", ""),
                script=skill.get("script", ""),
                skill_id=self._selected_skill_id,
            )
            self._reload_category_tree(reload_skills=True)
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
        except Exception as e:
            QMessageBox.critical(self, "重命名失败", str(e))

    def _move_skill_out_of_category(self) -> None:
        if self._selected_skill_id is None:
            return
        if self._selected_category_id == UNCATEGORIZED_CATEGORY_ID:
            return
        try:
            move_skills_to_category([self._selected_skill_id], UNCATEGORIZED_CATEGORY_ID)
            self._selected_skill_id = None
            self._reload_category_tree(reload_skills=True)
        except Exception as e:
            QMessageBox.critical(self, "移出失败", str(e))

    def _delete_skill(self) -> None:
        if self._selected_skill_id is None:
            return
        skill = self._skill_by_id.get(self._selected_skill_id)
        name = skill.get("name") or "未命名脚本" if skill else "未命名脚本"
        if (
            QMessageBox.question(
                self,
                "删除脚本",
                f"确定删除脚本「{name}」？",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            delete_skill(self._selected_skill_id)
            self._selected_skill_id = None
            self._reload_category_tree(reload_skills=True)
        except Exception as e:
            QMessageBox.critical(self, "删除失败", str(e))

    def _clear_uncategorized(self) -> None:
        count = len([s for s in self._skills if not (s.get("category_id") or "").strip()])
        if count == 0:
            QMessageBox.information(self, "清空未分类", "未分类中没有任何脚本")
            return
        if (
            QMessageBox.question(
                self,
                "清空未分类",
                f"确定删除未分类下的全部 {count} 个脚本？\n此操作不可撤销。",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            deleted = clear_uncategorized_skills()
            self._reload_category_tree(reload_skills=True)
            QMessageBox.information(self, "清空完成", f"已删除 {deleted} 个脚本")
        except Exception as e:
            QMessageBox.critical(self, "清空失败", str(e))

    def _delete_category(self) -> None:
        if self._selected_category_id == UNCATEGORIZED_CATEGORY_ID:
            return
        name = DEFAULT_UNCATEGORIZED_NAME
        for category in self._categories:
            if category.get("id") == self._selected_category_id:
                name = category.get("name") or name
                break
        from agent_skill_store import _get_all_descendant_ids
        sub_ids = _get_all_descendant_ids(self._selected_category_id)
        sub_hint = ""
        if sub_ids:
            sub_hint = f"\n（含 {len(sub_ids)} 个子分类，将一并删除）"
        if (
            QMessageBox.question(
                self,
                "删除分类",
                f"确定删除分类「{name}」？{sub_hint}\n该分类及其子分类下的脚本将移到上级。",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            delete_category(self._selected_category_id)
            self._selected_category_id = UNCATEGORIZED_CATEGORY_ID
            self._reload_category_tree(reload_skills=True)
        except Exception as e:
            QMessageBox.critical(self, "删除失败", str(e))

    def _on_select_all(self, checked: bool) -> None:
        self._block_all_toggle = True
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.skill_list.count()):
            item = self.skill_list.item(i)
            if item is not None:
                item.setCheckState(state)
        self._block_all_toggle = False

    def _sync_select_all_checkbox(self, _item=None) -> None:
        if self._block_all_toggle:
            return
        total = self.skill_list.count()
        if total == 0:
            self.chk_all.setChecked(False)
            return
        checked_n = sum(
            1
            for i in range(total)
            if (it := self.skill_list.item(i))
            and it.checkState() == Qt.CheckState.Checked
        )
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(checked_n == total)
        self.chk_all.blockSignals(False)

    def _checked_skill_ids(self) -> List[str]:
        ids: List[str] = []
        for i in range(self.skill_list.count()):
            item = self.skill_list.item(i)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            sid = item.data(Qt.ItemDataRole.UserRole)
            if sid:
                ids.append(sid)
        return ids

    def _move_checked_skills(self) -> None:
        skill_ids = self._checked_skill_ids()
        if not skill_ids:
            QMessageBox.warning(self, "提示", "请至少选择一个脚本")
            return
        target_name = self._target_category_name()
        try:
            moved = move_skills_to_category(skill_ids, self._selected_category_id)
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "移动失败", str(e))
            return
        if moved == 0:
            QMessageBox.information(
                self,
                "提示",
                f"所选脚本已在「{target_name}」中",
            )
            return
        self._reload_category_tree(reload_skills=True)
        QMessageBox.information(
            self,
            "移动完成",
            f"已将 {moved} 个脚本移动到「{target_name}」",
        )

    def _copy_checked_skills(self) -> None:
        skill_ids = self._checked_skill_ids()
        if not skill_ids:
            QMessageBox.warning(self, "提示", "请至少选择一个脚本")
            return
        target_name = self._target_category_name()
        try:
            copied = copy_skills_to_category(skill_ids, self._selected_category_id)
        except ValueError as e:
            QMessageBox.warning(self, "提示", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "复制失败", str(e))
            return
        if copied == 0:
            QMessageBox.information(self, "提示", "没有可复制的脚本")
            return
        self._reload_category_tree(reload_skills=True)
        QMessageBox.information(
            self,
            "复制完成",
            f"已将 {copied} 个脚本以副本形式添加到「{target_name}」",
        )

    def _import_skills(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "导入脚本",
            "",
            "*.json *.py",
        )
        if not path:
            return
        try:
            items, adapt_notes = parse_import_file(path)
            added, skipped, notes = import_skills_into_store(items)
            if added > 0:
                self._selected_category_id = UNCATEGORIZED_CATEGORY_ID
            self._reload_category_tree(reload_skills=True)
            lines = [f"成功导入 {added} 个脚本"]
            if skipped:
                lines.append(f"跳过 {skipped} 个脚本（脚本已存在或名称重复）")
            for note in dict.fromkeys(adapt_notes + notes):
                lines.append(note)
            if added == 0 and skipped == 0 and not adapt_notes and not notes:
                lines = ["没有新增脚本"]
            QMessageBox.information(self, "导入完成", "\n".join(lines[:12]))
        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))

    def _import_skills_from_folder(self) -> None:
        folder_path = QFileDialog.getExistingDirectory(self, "选择要导入的文件夹")
        if not folder_path:
            return
        folder_name = os.path.basename(folder_path.rstrip("/\\"))
        if not folder_name:
            QMessageBox.warning(self, "提示", "无法获取文件夹名称")
            return

        folder_py_map: Dict[str, List[str]] = {}
        for root, _dirs, files in os.walk(folder_path):
            py_files = [os.path.join(root, f) for f in files if f.lower().endswith(".py")]
            if py_files:
                folder_py_map[root] = py_files

        if not folder_py_map:
            QMessageBox.information(self, "导入文件夹", "所选文件夹中未找到 .py 脚本")
            return
        try:
            path_to_cat_id: Dict[str, str] = {}
            if folder_name == DEFAULT_UNCATEGORIZED_NAME:
                path_to_cat_id[folder_path] = UNCATEGORIZED_CATEGORY_ID
            else:
                existing = find_category_by_name(folder_name)
                if existing:
                    path_to_cat_id[folder_path] = existing.get("id", "")
                else:
                    entry = create_category(folder_name)
                    path_to_cat_id[folder_path] = entry.get("id", "")

            sub_folders = sorted(
                [p for p in folder_py_map if p != folder_path],
                key=lambda p: len(p.split(os.sep))
            )
            for sub in sub_folders:
                parent_path = os.path.dirname(sub)
                parent_id = path_to_cat_id.get(parent_path, path_to_cat_id.get(folder_path, ""))
                if not parent_id:
                    continue
                sub_name = os.path.basename(sub) or "未命名"
                existing = find_category_by_name(sub_name, parent_id=parent_id)
                if existing:
                    path_to_cat_id[sub] = existing.get("id", "")
                else:
                    entry = create_category(sub_name, parent_id=parent_id)
                    path_to_cat_id[sub] = entry.get("id", "")

            total_added = 0
            total_skipped = 0
            all_notes: List[str] = []
            failed_files: List[str] = []

            for folder, py_files in folder_py_map.items():
                cat_id = path_to_cat_id.get(folder, path_to_cat_id.get(folder_path, ""))
                all_items: List[Dict[str, str]] = []
                for fpath in py_files:
                    try:
                        items, notes = parse_import_file(fpath)
                        all_items.extend(items)
                        all_notes.extend(notes)
                    except Exception:
                        failed_files.append(os.path.basename(fpath))
                if all_items:
                    added, skipped, notes = import_skills_into_store(all_items, category_id=cat_id)
                    total_added += added
                    total_skipped += skipped
                    all_notes.extend(notes)

            self._reload_category_tree(reload_skills=True)
            lines: List[str] = [f"成功导入 {total_added} 个脚本"]
            if total_skipped:
                lines.append(f"跳过 {total_skipped} 个（脚本已存在或名称重复）")
            if total_added > 0:
                cat_count = len(folder_py_map)
                lines.append(f"已按 {cat_count} 个文件夹的层级结构创建分类")
            for note in dict.fromkeys(all_notes):
                lines.append(note)
            if failed_files:
                lines.append(f"以下文件解析失败，已跳过：{'、'.join(failed_files[:5])}")
                if len(failed_files) > 5:
                    lines.append(f"...及其他 {len(failed_files) - 5} 个文件")
            if total_added == 0 and not failed_files:
                lines = ["没有新增脚本"]
            QMessageBox.information(self, "导入完成", "\n".join(lines[:15]))
        except Exception as e:
            QMessageBox.critical(self, "导入文件夹失败", str(e))

    def _export_skills(self) -> None:
        self._skills = load_skills()
        self._skill_by_id = {s.get("id"): s for s in self._skills if s.get("id")}
        if not self._skills:
            QMessageBox.information(self, "导出脚本", "当前没有可导出的脚本")
            return
        dlg = _ExportSkillsDialog(self, self._skills)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        selected = dlg.get_selected_skills()
        if not selected:
            return
        default_name = suggest_export_filename(selected)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出脚本",
            default_name,
            "*.json",
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            count = export_skills_to_file(path, selected, group_by_category=dlg.is_category_structure_checked())
            QMessageBox.information(
                self,
                "导出完成",
                f"已将 {count} 个脚本导出到单个文件：\n{path}",
            )
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))


class _InvokeSkillDialog(QDialog):
    """选择并调用已保存的脚本。"""

    PREVIEW_HEIGHT = 120

    def __init__(self, parent=None, settings: Optional[dict] = None):
        super().__init__(parent)
        self.setWindowTitle("调用脚本")
        self.setMinimumWidth(1100)
        self.setMinimumHeight(750)
        self._settings = settings or {}
        self._selected: Optional[dict] = None
        self._all_skills: List[dict] = []
        self._original_script = ""
        self._desc_thread: Optional[QThread] = None
        self._folder_expanded_state: Dict[str, bool] = load_skill_folder_expanded_state()
        self._last_skill_id: str = load_skill_last_selected()
        self._desc_worker: Optional[_SkillDescWorker] = None
        self._desc_generating = False
        self._adapt_thread: Optional[QThread] = None
        self._adapt_worker: Optional[_SkillAdaptWorker] = None
        self._adapt_generating = False

        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- 左面板：搜索栏 + 脚本树 ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_box = _SkillSearchBox()
        self.search_edit = self.search_box.search_edit
        self.search_edit.textChanged.connect(self._apply_skill_filter)
        search_row.addWidget(self.search_box, 1)

        self.btn_batch_manage = QPushButton("脚本管理")
        self.btn_batch_manage.setObjectName("SkillIoBtn")
        self.btn_batch_manage.setToolTip(
            "管理脚本分类、导入/导出脚本、批量移动脚本"
        )
        self.btn_batch_manage.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_batch_manage.setStyleSheet(_skill_io_btn_style())
        self.btn_batch_manage.clicked.connect(self._batch_manage_skills)
        search_row.addWidget(self.btn_batch_manage)
        left_layout.addLayout(search_row)

        self.skill_tree = _SkillTreeWidget()
        self.skill_tree.setHeaderHidden(True)
        self.skill_tree.setRootIsDecorated(True)
        self._name_delegate = _SkillListNameDelegate(
            lambda: self.search_edit.text(), self.skill_tree
        )
        self.skill_tree.setItemDelegate(self._name_delegate)
        self.skill_tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.skill_tree.itemDoubleClicked.connect(self._on_tree_double_clicked)
        self.skill_tree.itemExpanded.connect(self._on_folder_expansion_changed)
        self.skill_tree.itemCollapsed.connect(self._on_folder_expansion_changed)
        self.skill_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.skill_tree.customContextMenuRequested.connect(self._on_skill_tree_context_menu)
        left_layout.addWidget(self.skill_tree, 1)
        self.skill_tree.viewport().installEventFilter(self)

        # --- 右面板：脚本简介 + 脚本预览 + 底部按钮 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 当前选中脚本名称（显示在脚本简介上方）
        self.skill_name_label = QLabel("（未选择脚本）")
        _name_font = self.skill_name_label.font()
        _name_font.setBold(True)
        self.skill_name_label.setFont(_name_font)
        self.skill_name_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        right_layout.addWidget(self.skill_name_label)

        desc_header = QHBoxLayout()
        desc_header.addWidget(QLabel("脚本简介"))
        desc_header.addStretch()
        self.btn_regen_desc = QPushButton("重新生成")
        self.btn_regen_desc.setToolTip("根据当前脚本预览调用模型重新生成简介")
        self.btn_regen_desc.clicked.connect(self._start_desc_generation)
        self.btn_regen_desc.setEnabled(False)
        desc_header.addWidget(self.btn_regen_desc)
        right_layout.addLayout(desc_header)

        self.preview_edit = QTextEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setFixedHeight(self.PREVIEW_HEIGHT)
        right_layout.addWidget(self.preview_edit)

        script_header = QHBoxLayout()
        script_header.addWidget(QLabel("脚本预览（可编辑）"))
        script_header.addStretch()
        self.btn_check_adapt = QPushButton("检查适配")
        self.btn_check_adapt.setToolTip(
            "按 TurboLabel Agent 运行逻辑检查并改写脚本（路径、files 写回等），功能保持不变"
        )
        self.btn_check_adapt.clicked.connect(self._start_script_adaptation)
        script_header.addWidget(self.btn_check_adapt)
        right_layout.addLayout(script_header)

        self.script_edit = SkillScriptEditor()
        self.script_search_row = _ScriptPreviewSearchRow(self.script_edit)
        right_layout.addWidget(self.script_search_row)
        right_layout.addWidget(self.script_edit, 1)

        btn_row = QHBoxLayout()
        self.btn_invoke = QPushButton("调用")
        self.btn_invoke.clicked.connect(self._on_invoke)
        self.btn_delete = QPushButton("删除")
        self.btn_delete.clicked.connect(self._on_delete)
        btn_row.addWidget(self.btn_invoke)
        btn_row.addWidget(self.btn_delete)
        btn_row.addStretch()
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self._on_close)
        btn_row.addWidget(self.btn_close)
        right_layout.addLayout(btn_row)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        layout.addWidget(splitter, 1)

        _apply_theme_dialog_theme(self)
        self._reload_skills()

    def _tree_item_kind(self, item: Optional[QTreeWidgetItem]) -> str:
        if item is None:
            return ""
        return item.data(0, _SKILL_TREE_KIND_ROLE) or ""

    def _tree_item_id(self, item: Optional[QTreeWidgetItem]) -> str:
        if item is None:
            return ""
        return item.data(0, _SKILL_TREE_ID_ROLE) or ""

    def _make_folder_item(self, name: str, category_id: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem([name])
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_FOLDER)
        item.setData(0, _SKILL_TREE_ID_ROLE, category_id)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )
        return item

    def _make_skill_item(self, skill: dict) -> QTreeWidgetItem:
        name = _external_skill_display_name(
            skill.get("name") or "未命名脚本", bool(skill.get("imported_from_py"))
        )
        item = QTreeWidgetItem([name])
        item.setData(0, _SKILL_TREE_KIND_ROLE, _SKILL_TREE_KIND_SKILL)
        item.setData(0, _SKILL_TREE_ID_ROLE, skill.get("id"))
        item.setToolTip(0, skill.get("description") or "")
        return item

    def _capture_folder_expanded_state_from_tree(self) -> None:
        def walk(item: QTreeWidgetItem):
            if self._tree_item_kind(item) == _SKILL_TREE_KIND_FOLDER:
                cid = self._tree_item_id(item)
                self._folder_expanded_state[cid] = item.isExpanded()
                for i in range(item.childCount()):
                    child = item.child(i)
                    if child is not None:
                        walk(child)
        for i in range(self.skill_tree.topLevelItemCount()):
            item = self.skill_tree.topLevelItem(i)
            if item is not None:
                walk(item)

    def _persist_folder_expanded_state(self) -> None:
        self._capture_folder_expanded_state_from_tree()
        save_skill_folder_expanded_state(self._folder_expanded_state)
        self._save_last_selected_skill_id()

    def _save_last_selected_skill_id(self) -> None:
        skill = self._current_skill()
        save_skill_last_selected(skill.get("id", "") if skill else "")

    def _on_folder_expansion_changed(self, item: QTreeWidgetItem) -> None:
        if self._tree_item_kind(item) != _SKILL_TREE_KIND_FOLDER:
            return
        cid = self._tree_item_id(item)
        self._folder_expanded_state[cid] = item.isExpanded()
        save_skill_folder_expanded_state(self._folder_expanded_state)

    def _first_skill_in_first_expanded_folder(
        self, folder_items: List[QTreeWidgetItem]
    ) -> Optional[QTreeWidgetItem]:
        """按树顺序，取第一个已展开且含脚本的文件夹下的第一个脚本。"""
        def walk(item: QTreeWidgetItem) -> Optional[QTreeWidgetItem]:
            for i in range(item.childCount()):
                child = item.child(i)
                if child is None:
                    continue
                if self._tree_item_kind(child) == _SKILL_TREE_KIND_SKILL:
                    return child
                if self._tree_item_kind(child) == _SKILL_TREE_KIND_FOLDER and child.isExpanded():
                    result = walk(child)
                    if result is not None:
                        return result
            return None
        for folder in folder_items:
            if not folder.isExpanded():
                continue
            result = walk(folder)
            if result is not None:
                return result
        return None

    def _add_category_subtree_invoke(
        self, category: dict, parent_item, grouped: dict
    ) -> QTreeWidgetItem:
        cid = category.get("id", "")
        cat_skills = grouped.get(cid, [])
        folder = self._make_folder_item(
            f"{category.get('name') or '未命名分类'}（{len(cat_skills)}）", cid
        )
        if isinstance(parent_item, QTreeWidget):
            parent_item.addTopLevelItem(folder)
        else:
            parent_item.addChild(folder)
        for skill in cat_skills:
            folder.addChild(self._make_skill_item(skill))
        for child_cat in get_child_categories(cid):
            self._add_category_subtree_invoke(child_cat, folder, grouped)
        folder.setExpanded(self._folder_expanded_state.get(cid, False))
        return folder

    def _hide_empty_folders(self, item: QTreeWidgetItem, keyword: str) -> int:
        kind = item.data(0, _SKILL_TREE_KIND_ROLE)
        if kind == _SKILL_TREE_KIND_SKILL:
            return 1
        if kind == _SKILL_TREE_KIND_FOLDER:
            visible = 0
            for j in range(item.childCount()):
                child = item.child(j)
                if child is not None:
                    visible += self._hide_empty_folders(child, keyword)
            if keyword and visible == 0:
                item.setHidden(True)
            else:
                item.setHidden(False)
            return visible
        return 0

    def _build_skill_tree(self, skills: List[dict], keyword: str = "") -> None:
        self._capture_folder_expanded_state_from_tree()
        self.skill_tree.clear()
        keyword = (keyword or "").strip()
        if keyword:
            skills = [
                s
                for s in skills
                if skill_name_matches(
                    _external_skill_display_name(
                        s.get("name") or "", bool(s.get("imported_from_py"))
                    ),
                    keyword,
                )
            ]
        grouped = group_skills_by_category(skills)
        categories = load_categories()
        folder_items: List[QTreeWidgetItem] = []

        root_cats = [c for c in categories if not (c.get("parent_id") or "")]
        for category in root_cats:
            folder = self._add_category_subtree_invoke(category, self.skill_tree, grouped)
            folder_items.append(folder)

        unc_skills = grouped.get(UNCATEGORIZED_CATEGORY_ID, [])
        if unc_skills or not keyword:
            folder = self._make_folder_item(
                f"{DEFAULT_UNCATEGORIZED_NAME}（{len(unc_skills)}）", UNCATEGORIZED_CATEGORY_ID
            )
            self.skill_tree.addTopLevelItem(folder)
            for skill in unc_skills:
                child = self._make_skill_item(skill)
                folder.addChild(child)
            folder.setExpanded(
                self._folder_expanded_state.get(UNCATEGORIZED_CATEGORY_ID, False)
            )
            folder_items.append(folder)

        if keyword:
            for folder in folder_items:
                self._hide_empty_folders(folder, keyword)

        select_item = None
        if self._last_skill_id:
            def _find_skill_by_id(parent):
                nonlocal select_item
                if select_item is not None:
                    return
                for i in range(parent.childCount()):
                    child = parent.child(i)
                    if select_item is not None:
                        return
                    if (
                        self._tree_item_kind(child) == _SKILL_TREE_KIND_SKILL
                        and self._tree_item_id(child) == self._last_skill_id
                    ):
                        select_item = child
                        return
                    if self._tree_item_kind(child) == _SKILL_TREE_KIND_FOLDER:
                        _find_skill_by_id(child)
            _find_skill_by_id(self.skill_tree.invisibleRootItem())
        if select_item is None:
            select_item = self._first_skill_in_first_expanded_folder(folder_items)
        if select_item is not None:
            self.skill_tree.setCurrentItem(select_item)
            self.skill_tree.scrollToItem(select_item)
            # 展开所有祖先文件夹，确保选中项可见
            parent = select_item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
        else:
            self.skill_tree.clearSelection()
            self.skill_name_label.setText("（未选择脚本）")
            self.skill_name_label.setToolTip("")
            self.preview_edit.clear()
            self.script_edit.clear()
            self._original_script = ""
            self._update_buttons()

    def _apply_skill_filter(self, _text: str = "") -> None:
        self._build_skill_tree(self._all_skills, self.search_edit.text())
        self._update_buttons()

    def _reload_skills(self):
        self._all_skills = load_skills()
        self._apply_skill_filter()

    def _batch_manage_skills(self) -> None:
        dlg = _SkillBatchManageDialog(self, self._all_skills, settings=self._settings)
        dlg.exec()
        self._reload_skills()

    def _on_tree_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        if self._tree_item_kind(item) == _SKILL_TREE_KIND_SKILL:
            self._on_invoke()

    def _on_skill_tree_context_menu(self, pos: QPoint) -> None:
        item = self.skill_tree.itemAt(pos)
        if item is None:
            return
        kind = self._tree_item_kind(item)
        if kind not in (_SKILL_TREE_KIND_FOLDER, _SKILL_TREE_KIND_SKILL):
            return
        menu = QMenu(self)
        if kind == _SKILL_TREE_KIND_FOLDER:
            action = menu.addAction("导出该分类（含子分类）")
        else:
            action = menu.addAction("导出该脚本")
        action.triggered.connect(lambda _checked=False: _export_skill_tree_item(self, item))
        menu.exec(self.skill_tree.viewport().mapToGlobal(pos))

    def _current_skill(self) -> Optional[dict]:
        item = self.skill_tree.currentItem()
        if self._tree_item_kind(item) != _SKILL_TREE_KIND_SKILL:
            return None
        skill_id = self._tree_item_id(item)
        if not skill_id:
            return None
        for skill in self._all_skills:
            if skill.get("id") == skill_id:
                return skill
        return None

    def _on_selection_changed(self):
        skill = self._current_skill()
        if skill:
            skill_name = _external_skill_display_name(
                (skill.get("name") or "").strip() or "未命名脚本",
                bool(skill.get("imported_from_py")),
            )
            self.skill_name_label.setText(skill_name)
            self.skill_name_label.setToolTip(skill_name)
            self.preview_edit.setPlainText(skill.get("description") or "（无简介）")
            script = skill.get("script") or ""
            self._original_script = script
            self.script_edit.setPlainText(script)
        else:
            self.skill_name_label.setText("（未选择脚本）")
            self.skill_name_label.setToolTip("")
            item = self.skill_tree.currentItem()
            if item and self._tree_item_kind(item) == _SKILL_TREE_KIND_FOLDER:
                self.preview_edit.clear()
                self.script_edit.clear()
                self._original_script = ""
            else:
                self.preview_edit.clear()
                self.script_edit.clear()
                self._original_script = ""
        self._update_buttons()

    def _update_buttons(self):
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            return
        has_skill = self._current_skill() is not None
        has_script = bool(self.script_edit.toPlainText().strip())
        self.btn_invoke.setEnabled(has_skill)
        self.btn_delete.setEnabled(has_skill)
        self.btn_regen_desc.setEnabled(has_skill)
        self.btn_check_adapt.setEnabled(True)
        skill = self._current_skill()

    def _set_desc_generation_busy(self, busy: bool) -> None:
        self._desc_generating = busy
        self._set_skill_dialog_busy(busy or self._adapt_generating)

    def _set_adapt_generation_busy(self, busy: bool) -> None:
        self._adapt_generating = busy
        if busy:
            self.btn_check_adapt.setText("适配中…")
        else:
            self.btn_check_adapt.setText("检查适配")
        self._set_skill_dialog_busy(busy or self._desc_generating)

    def _set_skill_dialog_busy(self, busy: bool) -> None:
        self.btn_close.setEnabled(not busy)
        self.btn_batch_manage.setEnabled(not busy)
        self.search_edit.setEnabled(not busy)
        self.skill_tree.setEnabled(not busy)
        if busy:
            self.btn_invoke.setEnabled(False)
            self.btn_delete.setEnabled(False)
            self.btn_regen_desc.setEnabled(False)
            self.btn_check_adapt.setEnabled(False)
        else:
            self._update_buttons()

    def _on_close(self) -> None:
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            return
        self.reject()

    def reject(self) -> None:
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            return
        self._persist_folder_expanded_state()
        super().reject()

    def accept(self) -> None:
        if (
            self._desc_generating
            or self._adapt_generating
            or _is_desc_thread_running(self._desc_thread)
            or _is_desc_thread_running(self._adapt_thread)
        ):
            return
        self._persist_folder_expanded_state()
        super().accept()

    def _start_desc_generation(self) -> None:
        skill = self._current_skill()
        if not skill:
            return
        if self._desc_thread and self._desc_thread.isRunning():
            return

        api_key = self._settings.get("api_key") or ""
        model = self._settings.get("model") or ""
        api_url = self._settings.get("api_url") or ""
        if not api_key or not model or not api_url:
            QMessageBox.warning(
                self, "提示", "请先在 Agent 设置中配置 API 后再重新生成简介"
            )
            return

        script = self.script_edit.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "提示", "当前脚本为空，无法生成简介")
            return

        self._set_desc_generation_busy(True)
        self.btn_regen_desc.setText("生成中…")
        self.preview_edit.setPlainText(_DESC_GENERATING_TEXT)

        worker = _SkillDescWorker(api_key, model, api_url, script)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(
            worker.finished,
            lambda text, s=skill: self._on_desc_ready(text, s, thread, worker), self,
        )
        _connect_to_main(worker.failed, lambda err: self._on_desc_failed(err, thread, worker), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._desc_thread = thread
        self._desc_worker = worker
        thread.start()

    def _on_desc_ready(self, text: str, skill: dict, thread: QThread, worker: QObject):
        description = (text or "").strip() or "（无简介）"
        self.preview_edit.setPlainText(description)
        try:
            save_skill(
                name=skill.get("name") or "未命名脚本",
                description=description if description != "（无简介）" else "",
                script=self.script_edit.toPlainText().strip() or skill.get("script", ""),
                skill_id=skill.get("id"),
            )
            skill_id = skill.get("id")
            self._all_skills = load_skills()
            self._reselect_skill(skill_id)
        except Exception as e:
            QMessageBox.warning(self, "保存简介失败", str(e))
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None
        self._set_desc_generation_busy(False)
        self.btn_regen_desc.setText("重新生成")

    def _on_desc_failed(self, err: str, thread: QThread, worker: QObject):
        skill = self._current_skill()
        fallback = skill.get("description") if skill else ""
        self.preview_edit.setPlainText(
            (fallback or "（无简介）") + f"\n\n简介生成失败: {err}"
        )
        thread.quit()
        self._desc_thread = None
        self._desc_worker = None
        self._set_desc_generation_busy(False)
        self.btn_regen_desc.setText("重新生成")

    def _start_script_adaptation(self) -> None:
        if self._adapt_thread and self._adapt_thread.isRunning():
            return
        if self._desc_thread and self._desc_thread.isRunning():
            return

        script = self.script_edit.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "提示", "当前脚本为空，无法检查适配")
            return

        adapted, rule_notes = adapt_skill_script_for_agent(script)
        remaining = diagnose_agent_script_issues(adapted)

        if normalize_script(adapted) != normalize_script(script):
            self.script_edit.setPlainText(adapted)

        api_key = self._settings.get("api_key") or ""
        model = self._settings.get("model") or ""
        api_url = self._settings.get("api_url") or ""
        if not api_key or not model or not api_url:
            if remaining:
                lines = [
                    "规则层已处理部分问题，但仍有需语义改写的内容。",
                    "请先在 Agent 设置中配置 API，再点击「检查适配」由模型完成改写。",
                    "",
                    "待处理问题：",
                ]
                lines.extend(f"• {x}" for x in remaining)
                notes_label = "规则层已处理："
            else:
                lines = ["规则检查完成，脚本已符合 Agent 运行习惯。"]
                notes_label = "已自动调整："
            if rule_notes:
                lines.extend(["", notes_label])
                lines.extend(f"• {n}" for n in rule_notes)
            QMessageBox.warning(self, "检查适配", "\n".join(lines))
            return

        self._set_adapt_generation_busy(True)
        worker = _SkillAdaptWorker(api_key, model, api_url, adapted, remaining)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(
            worker.finished,
            lambda text, notes=rule_notes: self._on_adapt_ready(text, notes, thread, worker), self,
        )
        _connect_to_main(
            worker.failed,
            lambda err, notes=rule_notes: self._on_adapt_failed(err, adapted, notes, thread, worker), self,
        )
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._adapt_thread = thread
        self._adapt_worker = worker
        thread.start()

    def _finalize_adapted_script(self, raw_reply: str, rule_notes: List[str]) -> Tuple[str, List[str]]:
        extracted = extract_python_code(raw_reply) or raw_reply.strip()
        if not extracted:
            raise ValueError("模型未返回有效 Python 代码")
        adapted, post_notes = adapt_skill_script_for_agent(extracted)
        all_notes = list(dict.fromkeys(rule_notes + post_notes))
        still = diagnose_agent_script_issues(adapted)
        for issue in still:
            if issue not in all_notes:
                all_notes.append(issue)
        return adapted, all_notes

    def _on_adapt_ready(
        self, reply: str, rule_notes: List[str], thread: QThread, worker: QObject
    ) -> None:
        try:
            adapted, notes = self._finalize_adapted_script(reply, rule_notes)
            self.script_edit.setPlainText(adapted)
            still = diagnose_agent_script_issues(adapted)
            lines = ["脚本已按 Agent 运行逻辑改写，请预览确认后再调用。"]
            if notes:
                lines.extend(["", "适配说明："])
                lines.extend(f"• {n}" for n in notes[:10])
            if still:
                lines.extend(["", "仍建议人工确认："])
                lines.extend(f"• {x}" for x in still[:5])
            QMessageBox.information(self, "检查适配", "\n".join(lines))

            # 适配完成后清除外部脚本标识
            skill = self._current_skill()
            if skill and skill.get("imported_from_py"):
                try:
                    save_skill(
                        name=skill.get("name", ""),
                        description=skill.get("description", ""),
                        script=adapted,
                        skill_id=skill.get("id"),
                        category_id=skill.get("category_id"),
                        imported_from_py=False,
                    )
                except Exception as e:
                    QMessageBox.warning(self, "保存失败", str(e))
                self._all_skills = load_skills()
                prev_id = skill.get("id")
                self._apply_skill_filter()
                if prev_id:
                    self._reselect_skill(prev_id)
                self._update_buttons()
        except Exception as e:
            QMessageBox.critical(self, "检查适配失败", str(e))
        thread.quit()
        self._adapt_thread = None
        self._adapt_worker = None
        self._set_adapt_generation_busy(False)

    def _on_adapt_failed(
        self,
        err: str,
        rule_adapted: str,
        rule_notes: List[str],
        thread: QThread,
        worker: QObject,
    ) -> None:
        if normalize_script(rule_adapted) != normalize_script(self.script_edit.toPlainText()):
            self.script_edit.setPlainText(rule_adapted)
        lines = [f"模型适配失败: {err}", "", "已保留规则层改写结果，请手动调整后重试。"]
        if rule_notes:
            lines.extend(["", "规则层已处理："])
            lines.extend(f"• {n}" for n in rule_notes)
        QMessageBox.warning(self, "检查适配", "\n".join(lines))
        thread.quit()
        self._adapt_thread = None
        self._adapt_worker = None
        self._set_adapt_generation_busy(False)

    def _reselect_skill(self, skill_id: Optional[str]) -> None:
        if not skill_id:
            return

        def walk(item: QTreeWidgetItem) -> bool:
            if (
                self._tree_item_kind(item) == _SKILL_TREE_KIND_SKILL
                and self._tree_item_id(item) == skill_id
            ):
                parent = item.parent()
                if parent is not None:
                    parent.setExpanded(True)
                    if self._tree_item_kind(parent) == _SKILL_TREE_KIND_FOLDER:
                        cid = self._tree_item_id(parent)
                        self._folder_expanded_state[cid] = True
                        save_skill_folder_expanded_state(self._folder_expanded_state)
                self.skill_tree.setCurrentItem(item)
                return True
            for i in range(item.childCount()):
                if walk(item.child(i)):
                    return True
            return False

        for i in range(self.skill_tree.topLevelItemCount()):
            top = self.skill_tree.topLevelItem(i)
            if top is not None and walk(top):
                return

    def _script_modified(self) -> bool:
        edited = self.script_edit.toPlainText()
        return normalize_script(edited) != normalize_script(self._original_script)

    def _save_skill_as_copy(self, base_skill: dict, edited_script: str) -> bool:
        """另存修改后的脚本；同名时提示覆盖或重新命名。"""
        default_name = f"{base_skill.get('name') or '脚本'}-副本"
        name = default_name
        while True:
            dlg = _SaveSkillAsCopyNameDialog(self, default_name=name)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            name = dlg.get_name()
            if not name:
                continue

            existing = find_skill_by_name(name)
            if existing:
                box = QMessageBox(self)
                _apply_theme_dialog_theme(box)
                box.setIcon(QMessageBox.Icon.Question)
                box.setWindowTitle("同名脚本")
                box.setText(
                    f"已存在同名脚本「{name}」。\n"
                    "选择「覆盖」将更新该脚本；选择「重新命名」可输入其它名称。"
                )
                btn_overwrite = box.addButton("覆盖", QMessageBox.ButtonRole.AcceptRole)
                btn_rename = box.addButton("重新命名", QMessageBox.ButtonRole.ActionRole)
                box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
                box.exec()
                clicked = box.clickedButton()
                if clicked == btn_overwrite:
                    try:
                        save_skill(
                            name=name,
                            description=existing.get("description")
                            or base_skill.get("description")
                            or "",
                            script=edited_script,
                            skill_id=existing.get("id"),
                        )
                        self._reload_skills()
                        return True
                    except Exception as e:
                        QMessageBox.critical(self, "保存失败", str(e))
                        return False
                if clicked == btn_rename:
                    continue
                return False

            dup = find_skill_by_script(edited_script)
            if dup and dup.get("id") != base_skill.get("id"):
                QMessageBox.information(
                    self,
                    "提示",
                    f"该脚本已保存在脚本库中（「{dup.get('name', '未命名')}」），请修改脚本或更换名称",
                )
                continue

            try:
                save_skill(
                    name=name,
                    description=base_skill.get("description") or "",
                    script=edited_script,
                )
                self._reload_skills()
                return True
            except Exception as e:
                QMessageBox.critical(self, "保存失败", str(e))
                return False

    def _overwrite_current_skill(self, skill: dict, edited_script: str) -> bool:
        """用预览中的脚本直接覆盖当前脚本。"""
        try:
            save_skill(
                name=skill.get("name") or "未命名脚本",
                description=skill.get("description") or "",
                script=edited_script,
                skill_id=skill.get("id"),
            )
            skill_id = skill.get("id")
            self._original_script = edited_script
            self._reload_skills()
            self._reselect_skill(skill_id)
            return True
        except Exception as e:
            QMessageBox.critical(self, "覆盖失败", str(e))
            return False

    def _confirm_modified_before_invoke(self, skill: dict, edited_script: str) -> bool:
        box = QMessageBox(self)
        _apply_theme_dialog_theme(box)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("脚本已修改")
        box.setText("当前脚本已修改，是否另存？")
        btn_save = box.addButton("另存", QMessageBox.ButtonRole.AcceptRole)
        btn_overwrite = box.addButton("直接覆盖", QMessageBox.ButtonRole.ActionRole)
        btn_invoke = box.addButton("直接调用", QMessageBox.ButtonRole.ActionRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_save:
            return self._save_skill_as_copy(skill, edited_script)
        if clicked == btn_overwrite:
            return self._overwrite_current_skill(skill, edited_script)
        if clicked == btn_invoke:
            return True
        return False

    def _on_invoke(self):
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        skill = self._current_skill()
        if not skill:
            return
        edited_script = self.script_edit.toPlainText().strip()
        if not edited_script:
            QMessageBox.warning(self, "提示", "脚本不能为空")
            return
        if self._script_modified():
            if not self._confirm_modified_before_invoke(skill, edited_script):
                return
        self._selected = {**skill, "script": edited_script}
        self.accept()

    def _on_delete(self):
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            return
        skill = self._current_skill()
        if not skill:
            return
        name = skill.get("name") or "未命名"
        if (
            QMessageBox.question(
                self,
                "删除脚本",
                f"确定删除脚本「{name}」？",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        delete_skill(skill.get("id", ""))
        self._reload_skills()

    def closeEvent(self, event):
        if self._desc_generating or _is_desc_thread_running(self._desc_thread):
            event.ignore()
            return
        if self._desc_thread and self._desc_thread.isRunning():
            self._desc_thread.quit()
            self._desc_thread.wait(2000)
        self._persist_folder_expanded_state()
        super().closeEvent(event)

    def get_selected_skill(self) -> Optional[dict]:
        return self._selected

    def eventFilter(self, obj, event) -> bool:
        if obj is self.skill_tree.viewport() and event.type() == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            pos = event.position().toPoint()
            item = self.skill_tree.itemAt(pos)
            if item is None:
                return False
            if item.data(0, _SKILL_TREE_KIND_ROLE) != _SKILL_TREE_KIND_FOLDER:
                return False
            rect = self.skill_tree.visualItemRect(item)
            depth = 0
            parent = item.parent()
            while parent is not None:
                depth += 1
                parent = parent.parent()
            branch_right = rect.x() + self.skill_tree.indentation() * (depth + 1) + 4
            if pos.x() >= branch_right:
                item.setExpanded(not item.isExpanded())
        return super().eventFilter(obj, event)


class _ProviderCard(QFrame):
    """提供商卡片：名称 + 类型标签 + 配置状态点，右侧 编辑 / 删除（内置不可删）。"""

    edit_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, provider: dict, has_key: bool, parent=None):
        super().__init__(parent)
        self.setObjectName("ProviderCard")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 12, 10)
        lay.setSpacing(8)
        lay.addWidget(make_provider_logo(
            provider.get("id", ""), provider.get("name") or provider.get("id", ""), 20,
            provider.get("base_url", "")))
        name = QLabel(provider.get("name") or provider.get("id", ""))
        name.setObjectName("ProviderName")
        lay.addWidget(name)
        tag_text = "第三方" if provider.get("preset") else "自定义"
        tag = QLabel(tag_text)
        tag.setObjectName("ProviderTag")
        lay.addWidget(tag)
        models = provider.get("models") or []
        counts: List[str] = []
        for k, label in KINDS:
            n = len([m for m in models if model_kind(m) == k])
            if n:
                counts.append(f"{n} {label}")
        kinds = QLabel(" · ".join(counts) if counts else "无模型")
        kinds.setObjectName("ProviderTag")
        lay.addWidget(kinds)
        dot = QLabel("●")
        dot.setObjectName("ProviderDot")
        dot.setProperty("state", "ok" if has_key else "bad")
        dot.setToolTip("已配置 API 密钥" if has_key else "未填写 API 密钥")
        lay.addWidget(dot)
        lay.addStretch(1)
        b_edit = QPushButton("编辑")
        b_edit.clicked.connect(lambda: self.edit_requested.emit(provider.get("id", "")))
        lay.addWidget(b_edit)
        b_del = QPushButton("删除")
        b_del.clicked.connect(lambda: self.delete_requested.emit(provider.get("id", "")))
        lay.addWidget(b_del)
        models = provider.get("models") or []
        self.setToolTip(f"{provider.get('base_url', '')}\n{len(models)} 个模型")


def _row_test_btn_style(state: str) -> str:
    """模型行「测试」按钮样式（紧凑版）：idle/testing 跟随主题，ok/fail 固定状态色。"""
    from app_theme import AppTheme

    t = AppTheme.safe_color("text", "#000000")
    btn = AppTheme.safe_color("button", "#f0f0f0")
    bo = AppTheme.safe_color("border", "#cccccc")
    ab = AppTheme.safe_color("alternate_base", "#e6e6e6")
    md = AppTheme.safe_color("mid", "#888888")
    base = "QPushButton#ModelTestBtn { color: %s; background-color: %s; border: 1px solid %s; border-radius: 4px; padding: 2px 8px; }"
    hover = "QPushButton#ModelTestBtn:hover { background-color: %s; }"
    if state == "testing":
        return base % (md, btn, bo)
    if state == "ok":
        return base % ("#ffffff", "#43a047", "#388e3c") + hover % "#4caf50"
    if state == "fail":
        return base % ("#ffffff", "#e53935", "#c62828") + hover % "#ef5350"
    return base % (t, btn, bo) + hover % ab


class _KindItemDelegate(QStyledItemDelegate):
    """类型下拉弹出层的行高：紧贴文字（字高 + 4px），三个选项之间不留多余间距。"""

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setHeight(max(option.fontMetrics.height() + 4, 20))
        return size


class _KindComboBox(QComboBox):
    """类型下拉框：弹出层高度固定为全部选项的完整高度。

    Qt 默认按屏幕剩余空间和样式估算弹出层高度，第三项「视频」曾被底部裁掉。
    注意：弹出容器（QComboBoxPrivateContainer）的布局是 SetFixedSize，直接对
    容器 setFixedHeight 会被布局按自身 sizeHint 重新覆盖（旧写法因此失效）；
    正确做法是固定「视图」的高度 = 实际行高之和 + 视图边框/内边距，
    容器的 SetFixedSize 布局会随视图自动撑到完整高度。
    """

    def showPopup(self) -> None:
        super().showPopup()
        view = self.view()
        rows = max(1, self.count())
        body = sum(view.sizeHintForRow(i) for i in range(rows))
        vm = view.viewportMargins()
        extra = view.frameWidth() * 2 + vm.top() + vm.bottom()
        view.setFixedHeight(body + extra)


class _ModelRow(QWidget):
    """模型目录行：类型 ｜ 模型 ID ｜ 显示名称 ｜ 测试（仅对话模型）｜ 删除。

    类型决定模型出现在哪里：对话 → Work / Chat 的模型菜单；图像 / 视频 → 「创作」模式的模型菜单。
    """

    changed = Signal()
    test_clicked = Signal(object)

    def __init__(self, model_id: str = "", name: str = "", kind: str = KIND_CHAT, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.cmb_kind = _KindComboBox()
        self.cmb_kind.setObjectName("ModelKindCombo")
        # 类型只有「对话 / 图像 / 视频」两个字的选项：框体压窄，省下的宽度给模型 ID；
        # 弹出层行高紧贴文字、不留多余间距，且高度固定为三行完整高度（QSS 的
        # QAbstractItemView::item min-height 对下拉弹出层不生效，曾被裁掉半行）
        self.cmb_kind.setFixedWidth(56)
        self.cmb_kind.setMaxVisibleItems(len(KINDS))
        self.cmb_kind.setItemDelegate(_KindItemDelegate(self.cmb_kind))
        self.cmb_kind.setToolTip("对话模型用于 Work / Chat；图像 / 视频模型用于 Create 模式")
        for k, label in KINDS:
            self.cmb_kind.addItem(label, k)
        idx = self.cmb_kind.findData(model_kind({"kind": kind}))
        self.cmb_kind.setCurrentIndex(max(0, idx))
        self.ed_id = QLineEdit(model_id)
        self.ed_id.setPlaceholderText("模型 ID")
        self.ed_name = QLineEdit(name)
        self.ed_name.setPlaceholderText("显示名称（可选）")
        self.btn_test = QPushButton("测试")
        self.btn_test.setObjectName("ModelTestBtn")
        self.btn_test.setFixedWidth(64)
        self.btn_test.clicked.connect(lambda: self.test_clicked.emit(self))
        self.btn_del = QPushButton("✕")
        self.btn_del.setObjectName("ModelDelBtn")
        self.btn_del.setToolTip("删除此模型")
        self.btn_del.setFixedWidth(32)
        for w in (self.ed_id, self.ed_name):
            w.textChanged.connect(self.changed)
            w.textChanged.connect(lambda _t: self.set_test_state("idle"))
        self.cmb_kind.currentIndexChanged.connect(self.changed)
        self.cmb_kind.currentIndexChanged.connect(lambda _i: self._on_kind_changed())
        lay.addWidget(self.cmb_kind)
        lay.addWidget(self.ed_id, 1)
        lay.addWidget(self.ed_name, 1)
        lay.addWidget(self.btn_test)
        lay.addWidget(self.btn_del)
        self.set_test_state("idle")
        self._apply_kind()

    def kind(self) -> str:
        return self.cmb_kind.currentData() or KIND_CHAT

    def _on_kind_changed(self) -> None:
        self.set_test_state("idle")
        self._apply_kind()

    def _apply_kind(self) -> None:
        # 连通性测试走的是对话接口，只对对话模型有意义；测试进行中保持禁用
        is_chat = self.kind() == KIND_CHAT
        self.btn_test.setEnabled(is_chat and getattr(self, "_test_state", "idle") != "testing")
        self.btn_test.setToolTip(
            "测试此模型的连通性" if is_chat else "图像 / 视频模型不支持连通性测试，保存后到 Create 模式直接生成即可")

    def set_test_state(self, state: str, message: str = "") -> None:
        text = {"testing": "测试中…", "ok": "成功", "fail": "失败"}.get(state, "测试")
        self._test_state = state
        self.btn_test.setText(text)
        self.btn_test.setStyleSheet(_row_test_btn_style(state))
        self._apply_kind()
        if state == "fail" and message:
            self.btn_test.setToolTip(message)
        elif state == "ok":
            self.btn_test.setToolTip("连接成功（再次点击可重测）")
        else:
            self.btn_test.setToolTip("测试此模型的连通性")

    def values(self) -> tuple:
        return self.ed_id.text().strip(), self.ed_name.text().strip()


class _Segmented(QFrame):
    """分段切换（第三方模型提供商 / 自定义模型 API）：严格二选一。"""

    changed = Signal(int)

    def __init__(self, labels: Sequence[str], parent=None):
        super().__init__(parent)
        self.setObjectName("ProviderSeg")
        self._current = 0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self._btns: List[QPushButton] = []
        for i, text in enumerate(labels):
            b = QPushButton(text)
            b.setObjectName("ProviderSegBtn")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda _=False, idx=i: self.set_current(idx))
            lay.addWidget(b)
            self._btns.append(b)
        self._btns[0].setChecked(True)

    def set_current(self, idx: int) -> None:
        """点击任一段都强制只保留该段选中（点击已选中段无变化，不触发 changed）。"""
        idx = max(0, min(idx, len(self._btns) - 1))
        for i, b in enumerate(self._btns):
            b.setChecked(i == idx)
        if idx == self._current:
            return
        self._current = idx
        self.changed.emit(idx)

    def current(self) -> int:
        return self._current


def _provider_dialog_qss() -> str:
    """API 设置对话框专用样式（叠加在通用弹窗 QSS 之上，颜色取自当前主题）。"""
    from app_theme import AppTheme

    t = AppTheme.safe_color("text", "#000000")
    w = AppTheme.safe_color("window", "#ffffff")
    b = AppTheme.safe_color("base", "#ffffff")
    bo = AppTheme.safe_color("border", "#cccccc")
    md = AppTheme.safe_color("mid", "#888888")
    hi = AppTheme.safe_color("highlight", "#1976d2")
    hit = AppTheme.safe_color("highlighted_text", "#ffffff")
    ab = AppTheme.safe_color("alternate_base", "#e0e0e0")
    return f"""
    QLabel#SettingsTitle {{ color: {t}; font-size: 16px; font-weight: 600; }}
    QLabel#SettingsSub {{ color: {md}; }}
    QLabel#SettingsNote {{ color: {md}; }}
    QLabel#SectionTitle {{ color: {t}; font-weight: 600; }}
    QLabel#CatalogNote {{ color: {md}; }}
    QLabel#KeyHint {{ color: {md}; }}
    QLabel#KeyHint[state="warn"] {{ color: #e08a00; }}
    QLabel#EmptyHint {{ color: {md}; padding: 24px 8px; }}
    QFrame#ProviderCard {{ background-color: {b}; border: 1px solid {md}; border-radius: 10px; }}
    QFrame#ProviderCard:hover {{ border-color: {hi}; }}
    QLabel#ProviderName {{ color: {t}; font-size: 14px; font-weight: 600; }}
    QLabel#ProviderTag {{ color: {md}; border: 1px solid {bo}; border-radius: 4px; padding: 0 6px; font-size: 11px; }}
    QLabel#ProviderDot {{ font-size: 12px; }}
    QLabel#ProviderDot[state="ok"] {{ color: #43a047; }}
    QLabel#ProviderDot[state="bad"] {{ color: #e53935; }}
    QPushButton#ProviderAddBtn {{
        color: {t}; background: transparent; border: 1px dashed {md}; border-radius: 10px;
        padding: 12px; min-width: 0;
    }}
    QPushButton#ProviderAddBtn:hover {{ background-color: {ab}; }}
    QPushButton#ProviderLinkBtn {{ color: {hi}; background: transparent; border: none; padding: 2px 6px; min-width: 0; }}
    QPushButton#ProviderLinkBtn:hover {{ color: {md}; }}
    QPushButton#ProviderToggleBtn {{ color: {t}; background: transparent; border: none; padding: 4px 0; min-width: 0; text-align: left; }}
    QPushButton#ProviderToggleBtn:hover {{ color: {hi}; }}
    QPushButton#ProviderPrimaryBtn {{ color: {hit}; background-color: {hi}; border: 1px solid {hi}; }}
    QPushButton#ProviderPrimaryBtn:hover {{ background-color: {hi}; }}
    QPushButton#ProviderPrimaryBtn:disabled {{ color: {md}; background-color: {b}; border-color: {bo}; }}
    QPushButton#ModelDelBtn {{ min-width: 0; padding: 3px 6px; }}
    QPushButton#ModelAddBtn {{ min-width: 0; }}
    QFrame#ProviderSeg {{ background-color: {ab}; border: 1px solid {bo}; border-radius: 9px; }}
    QFrame#ProviderSeg QPushButton#ProviderSegBtn {{
        color: {md}; background: transparent; border: none; border-radius: 7px; padding: 5px 16px; min-width: 0;
    }}
    QFrame#ProviderSeg QPushButton#ProviderSegBtn:checked {{ background-color: {b}; color: {t}; }}
    QComboBox#ProviderPresetCombo {{ padding: 6px; }}
    QComboBox#ModelKindCombo {{ padding: 2px 4px 2px 6px; }}
    QScrollArea#ProviderScrollArea, QScrollArea#ProviderScrollArea > QWidget > QWidget,
    QWidget#ProviderScrollHost {{ background: transparent; }}
    QFrame#ProviderDivider {{ color: {bo}; }}
    """


class AgentSettingsDialog(QDialog):
    """API 设置（多提供商）：列表页（已配置的提供商卡片）⇄ 添加 / 编辑页。

    添加页按来源分两段：「第三方模型提供商」= 从内置目录（PRESET_PROVIDERS）选一个，
    只需填 API 密钥，其余（名称 / 地址 / 模型目录）已按目录预填并折叠在「自定义设置」里；
    「自定义模型 API」= 手填标识 / 名称 / 地址 / 协议 / 模型目录。编辑已有提供商走后者。

    纯编辑态：所有修改只落在内存副本，点「完成」(accept) 后由面板统一持久化。
    「测试连接」「获取可用模型」是异步请求，通过信号交给面板的后台线程执行，
    结果经 set_test_state / set_fetch_result 回填。
    """

    test_requested = Signal(str, str, str, str)   # (api_url, model, api_key, provider_id)
    fetch_models_requested = Signal(str, str, str)   # (api_url, api_key, provider_id)

    def __init__(self, parent=None, providers=None, key_state_fn=None, current=None):
        super().__init__(parent)
        self.setWindowTitle("API 设置")
        self.setMinimumSize(660, 620)
        self._providers: List[dict] = []
        for p in providers or []:
            q = dict(p)
            q["models"] = [dict(m) for m in (p.get("models") or [])]
            self._providers.append(q)
        self._key_state_fn = key_state_fn or (lambda _pid: False)
        self._current_pid, self._current_mid = current or ("", "")
        self._keys: Dict[str, str] = {}          # 本次输入的新 Key（明文仅在内存）
        self._removed: List[str] = []            # 本次删除的提供商 id
        # 本次改了标识的提供商 {新 id: 旧 id}：已保存的 Key 需跟随迁移
        self._key_migrate: Dict[str, str] = {}
        self._editing: Optional[str] = None      # 编辑页对应的提供商 id（None=新建）
        self._tab = 0                            # 添加页：0=第三方 1=自定义
        self._custom_expanded = False            # 第三方页「自定义设置」是否展开
        self._id_manual = False
        self._rows: List[_ModelRow] = []
        self._test_thread: Optional[QThread] = None
        self._test_worker: Optional[QObject] = None
        self._fetch_thread: Optional[QThread] = None
        self._testing_row: Optional[_ModelRow] = None  # 正在测试的模型行
        self._fetch_worker: Optional[QObject] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        root.addWidget(self.stack)
        self.stack.addWidget(self._build_list_page())   # index 0
        self.stack.addWidget(self._build_edit_page())   # index 1
        self._rebuild_cards()
        _apply_theme_dialog_theme(self, _provider_dialog_qss())
        # 对话框 QSS 会改变模型行行高，构建期量到的偏小，这里按最终样式再量一次
        self._update_rows_view_h()

    # ================= 列表页 =================
    @staticmethod
    def _make_scroll(spacing: int = 8) -> tuple:
        """透明滚动区：视口与内容容器都不自绘底色，跟随对话框背景。"""
        area = QScrollArea()
        area.setObjectName("ProviderScrollArea")
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.viewport().setAutoFillBackground(False)
        host = QWidget()
        host.setObjectName("ProviderScrollHost")
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(spacing)
        lay.addStretch(1)
        area.setWidget(host)
        return area, lay

    def _build_list_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        title = QLabel("模型")
        title.setObjectName("SettingsTitle")
        lay.addWidget(title)
        sub = QLabel("填入各提供商的 API 密钥即可使用其模型。")
        sub.setObjectName("SettingsSub")
        lay.addWidget(sub)
        self.cards_area, self.cards_lay = self._make_scroll()
        self.cards_host = self.cards_area.widget()
        self.lbl_empty = QLabel("尚未配置模型提供商，点击下方「添加模型提供商」开始。")
        self.lbl_empty.setObjectName("EmptyHint")
        self.lbl_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cards_lay.insertWidget(0, self.lbl_empty)
        lay.addWidget(self.cards_area, 1)
        self.btn_add_provider = QPushButton("＋  添加模型提供商")
        self.btn_add_provider.setObjectName("ProviderAddBtn")
        self.btn_add_provider.clicked.connect(self._start_create)
        lay.addWidget(self.btn_add_provider)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        b_done = QPushButton("完成")
        b_done.setObjectName("ProviderPrimaryBtn")
        b_done.clicked.connect(self.accept)
        bottom.addWidget(b_done)
        lay.addLayout(bottom)
        return page

    def _configured(self) -> List[dict]:
        """列表页只展示已配置（已保存密钥）的提供商。"""
        return [p for p in self._providers if self._has_key(p["id"])]

    def _rebuild_cards(self) -> None:
        for i in reversed(range(self.cards_lay.count())):
            w = self.cards_lay.itemAt(i).widget()
            if w is not None and w is not self.lbl_empty:
                self.cards_lay.removeWidget(w)
                w.deleteLater()
        for p in self._configured():
            card = _ProviderCard(p, True)
            card.edit_requested.connect(self._start_edit)
            card.delete_requested.connect(self._delete_provider)
            self.cards_lay.insertWidget(self.cards_lay.count() - 1, card)
        self.lbl_empty.setVisible(not self._configured())

    def _has_key(self, pid: str) -> bool:
        if self._keys.get(pid) or self._key_state_fn(pid):
            return True
        # 本次改过标识的提供商：沿改名映射 {新 id: 旧 id} 回溯到已保存 Key 的原 id
        seen = {pid}
        cur = self._key_migrate.get(pid)
        while cur and cur not in seen:
            if self._keys.get(cur) or self._key_state_fn(cur):
                return True
            seen.add(cur)
            cur = self._key_migrate.get(cur)
        return False

    def _delete_provider(self, pid: str) -> None:
        p = find_provider(self._providers, pid)
        if p is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("删除提供商")
        box.setText(f"确定删除提供商「{p.get('name', pid)}」？")
        box.setInformativeText("该提供商的 API 密钥与模型目录将一并删除。")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.button(QMessageBox.StandardButton.Yes).setText("删除")
        box.button(QMessageBox.StandardButton.No).setText("取消")
        _apply_theme_dialog_theme(box, _provider_dialog_qss())
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        self._providers = [c for c in self._providers if c.get("id") != pid]
        self._keys.pop(pid, None)
        if pid not in self._removed:
            self._removed.append(pid)
        self._rebuild_cards()

    # ================= 添加 / 编辑页 =================
    def _build_edit_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(8)
        self.lbl_edit_title = QLabel("添加模型提供商")
        self.lbl_edit_title.setObjectName("SettingsTitle")
        lay.addWidget(self.lbl_edit_title)
        self.seg = _Segmented(("第三方模型提供商", "自定义模型 API"))
        self.seg.changed.connect(self._on_tab_changed)
        lay.addWidget(self.seg)
        self.lbl_tab_note = QLabel()
        self.lbl_tab_note.setObjectName("SettingsNote")
        self.lbl_tab_note.setWordWrap(True)
        lay.addWidget(self.lbl_tab_note)

        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.form = form

        # --- 第三方：提供商目录下拉 ---
        self.cmb_preset = QComboBox()
        self.cmb_preset.setObjectName("ProviderPresetCombo")
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("提供商", self.cmb_preset)

        # --- 自定义：标识 / 协议 ---
        self.ed_pid = QLineEdit()
        self.ed_pid.setPlaceholderText("provider_id")
        form.addRow("标识", self.ed_pid)
        self.cmb_protocol = QComboBox()
        for key, label in PROTOCOLS:
            self.cmb_protocol.addItem(label, key)
        form.addRow("API 协议", self.cmb_protocol)

        # --- 共用：密钥（第三方页紧跟提供商；自定义页在最后） ---
        self.ed_key = QLineEdit()
        self.ed_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_key.setPlaceholderText("输入 API 密钥")
        self.ed_key.textChanged.connect(self._refresh_key_hint)
        key_col = QVBoxLayout()
        key_col.setContentsMargins(0, 0, 0, 0)
        key_col.setSpacing(3)
        key_col.addWidget(self.ed_key)
        self.lbl_key_hint = QLabel()
        self.lbl_key_hint.setObjectName("KeyHint")
        key_col.addWidget(self.lbl_key_hint)
        self.key_widget = QWidget()
        self.key_widget.setLayout(key_col)
        form.addRow("API 密钥", self.key_widget)

        # --- 第三方：可折叠「自定义设置」 ---
        self.btn_toggle = QPushButton("›  自定义设置")
        self.btn_toggle.setObjectName("ProviderToggleBtn")
        self.btn_toggle.clicked.connect(self._toggle_custom)
        form.addRow(self.btn_toggle)

        # --- 共用：名称 / 地址 / 模型目录 ---
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("显示名称")
        self.ed_name.textChanged.connect(self._on_name_changed)
        self.ed_pid.textEdited.connect(lambda _t: setattr(self, "_id_manual", True))
        form.addRow("显示名称", self.ed_name)
        self.ed_url = QLineEdit()
        self.ed_url.setPlaceholderText("https://api.example.com/v1")
        self.ed_url.setToolTip(
            "提供商基础地址（如 https://api.deepseek.com/v1），请求时自动补全为 /chat/completions；\n"
            "直接填写完整的 …/chat/completions 地址也可以。")
        form.addRow("API 地址", self.ed_url)

        self.catalog_head = QWidget()
        head = QHBoxLayout(self.catalog_head)
        head.setContentsMargins(0, 4, 0, 0)
        sec = QLabel("模型目录")
        sec.setObjectName("SectionTitle")
        head.addWidget(sec)
        head.addStretch(1)
        self.catalog_note = QLabel("")
        self.catalog_note.setObjectName("CatalogNote")
        head.addWidget(self.catalog_note)
        self.btn_fetch = QPushButton("获取可用模型")
        self.btn_fetch.setObjectName("ProviderLinkBtn")
        self.btn_fetch.setToolTip("从提供商拉取可用模型列表（GET /models），追加到目录")
        self.btn_fetch.clicked.connect(self._fetch_models)
        head.addWidget(self.btn_fetch)
        form.addRow(self.catalog_head)

        self.rows_area, self.rows_lay = self._make_scroll(spacing=6)
        self._ROW_SPACING = 6
        # 视口至少容纳 12 行模型；对话框 QSS 应用后还会再量一次（见 __init__ 末尾）
        self._update_rows_view_h()
        form.addRow(self.rows_area)
        self.btn_add_model = QPushButton("＋ 添加模型")
        self.btn_add_model.setObjectName("ModelAddBtn")
        self.btn_add_model.clicked.connect(self._on_add_model_clicked)
        add_row = QWidget()
        add_lay = QHBoxLayout(add_row)
        add_lay.setContentsMargins(0, 2, 0, 0)
        add_lay.addWidget(self.btn_add_model)
        add_lay.addStretch(1)
        # 按钮放在滚动区内容里、紧跟最后一行模型（模型行始终插在它前面），不再固定在目录区下方
        self.rows_lay.insertWidget(self.rows_lay.count() - 1, add_row)
        self._add_row_widget = add_row
        lay.addLayout(form)
        lay.addStretch(1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        b_cancel = QPushButton("取消")
        b_cancel.clicked.connect(self._cancel_edit)
        bottom.addWidget(b_cancel)
        self.btn_save = QPushButton("保存")
        self.btn_save.setObjectName("ProviderPrimaryBtn")
        self.btn_save.clicked.connect(self._save_edit)
        bottom.addWidget(self.btn_save)
        lay.addLayout(bottom)
        return page

    # ---- 页内模式 ----
    def _is_third_party(self) -> bool:
        return self._editing is None and self._tab == 0

    def _set_row_visible(self, widget: QWidget, visible: bool) -> None:
        # 只有直接作为 form 一行的控件才走 setRowVisible；self._add_row_widget 等挂在
        # rows_lay 里，不是 form 的行，setRowVisible 会报 "QFormLayout::setRowVisible: Invalid widget"
        # （且起不到隐藏作用）
        in_form = False
        try:
            for row in range(self.form.rowCount()):
                if self.form.itemAt(row, QFormLayout.ItemRole.FieldRole) is not None \
                        and self.form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget() is widget:
                    in_form = True
                    break
        except Exception:
            in_form = False
        if in_form:
            self.form.setRowVisible(widget, visible)
            return
        try:
            label = self.form.labelForField(widget)
            if label is not None:
                label.setVisible(visible)
        except Exception:
            pass
        widget.setVisible(visible)

    def _apply_mode(self) -> None:
        third = self._is_third_party()
        self._set_row_visible(self.cmb_preset, third)
        self._set_row_visible(self.ed_pid, not third)
        self._set_row_visible(self.cmb_protocol, not third)
        self._set_row_visible(self.btn_toggle, third)
        expanded = (not third) or self._custom_expanded
        for w in (self.ed_name, self.ed_url, self.catalog_head, self.rows_area, self._add_row_widget):
            self._set_row_visible(w, expanded)
        self.btn_toggle.setText(("⌄  自定义设置" if self._custom_expanded else "›  自定义设置")
                                if third else "")
        if self._editing is not None:
            self.lbl_tab_note.setText("修改提供商的地址、协议、API 密钥或模型目录。")
        elif third:
            self.lbl_tab_note.setText(
                "从内置目录中选择 DeepSeek、通义千问、智谱等提供商，填入其 API 密钥即可使用。")
        else:
            self.lbl_tab_note.setText(
                "以小写字母开头的标识，在请求中唯一标识该提供商，并用于派生凭据名。")
        self._ensure_fits()

    def _update_rows_view_h(self) -> None:
        """目录视口至少容纳 12 行模型（按真实行高 + 行距计算），超出才出现滚动条。

        探针行挂在对话框下，继承当前 QSS；对话框样式应用后需再调一次，
        否则构建期量到的行高偏小、视口装不满 12 行。
        """
        probe = _ModelRow(parent=self)
        probe.ensurePolished()
        row_h = max(probe.sizeHint().height(), 30)
        # 立即隐藏：deleteLater 要等回到调用它的事件循环层才清理，模态 exec() 的
        # 嵌套循环里不会处理，探针行会一直停在对话框 (0,0) 处与标题文字重叠
        probe.hide()
        probe.deleteLater()
        self._rows_view_h = row_h * 12 + self._ROW_SPACING * 11 + 2
        # 小屏幕保护：表单其余部分约占 400px，目录区至少保留 3 行
        avail = QApplication.primaryScreen().availableGeometry().height()
        self._rows_view_h = max(row_h * 3 + 12, min(self._rows_view_h, avail - 400))
        self.rows_area.setMinimumHeight(self._rows_view_h)

    def _ensure_fits(self) -> None:
        """目录区变高后表单的最小高度会超过对话框原高度（620）：只增高不缩小，且不超过屏幕。"""
        try:
            # 显示前布局尚未激活，先强制算一遍，否则 minimumSizeHint 仍是旧值
            for lay in (self.layout(),
                        self.stack.currentWidget().layout() if self.stack.currentWidget() else None):
                if lay is not None:
                    lay.activate()
            need = self.minimumSizeHint().height()
            if self.height() >= need:
                return
            avail = QApplication.primaryScreen().availableGeometry().height() - 40
            self.resize(self.width(), min(need, avail))
        except (RuntimeError, AttributeError):
            pass

    def _toggle_custom(self) -> None:
        self._custom_expanded = not self._custom_expanded
        self._apply_mode()

    def _on_tab_changed(self, idx: int) -> None:
        if self._editing is not None:
            return
        self._tab = idx
        if idx == 0:
            self._fill_from_preset()
        else:
            # 切到自定义：清掉第三方的预填，标识重新跟随显示名称派生
            self._id_manual = False
            self.ed_pid.clear()
            self.ed_name.clear()
            self.ed_url.clear()
            self._clear_rows()
            self._add_model_row()
            self.catalog_note.setText("")
        self._apply_mode()

    def _available_presets(self) -> List[dict]:
        """内置目录里的全部预置提供商（含已配置的，如下拉中带「（已配置）」后缀）。

        选中已配置的预置项时表单带入其当前保存值，保存即原地更新该提供商。
        """
        return list(PRESET_PROVIDERS)

    def _fill_from_preset(self) -> None:
        if self.cmb_preset.count() and self.cmb_preset.currentIndex() < 0:
            self.cmb_preset.setCurrentIndex(0)
        preset = self.cmb_preset.currentData()
        tpl = next((p for p in PRESET_PROVIDERS if p["id"] == preset), None)
        if tpl is None:
            # 目录为空：清空表单，保存时提示「请选择提供商」
            self.ed_pid.clear()
            self.ed_name.clear()
            self.ed_url.clear()
            self._clear_rows()
            self._add_model_row()
            return
        # 已配置过的预置项：带入用户当前保存的名称 / 地址 / 模型目录，而不是模板默认值
        existing = find_provider(self._providers, tpl["id"])
        src = existing if existing is not None else tpl
        self.ed_key.setPlaceholderText(
            "已保存（留空保持不变）" if existing is not None and self._has_key(tpl["id"])
            else "输入 API 密钥")
        self._id_manual = True
        self.ed_pid.setText(tpl["id"])
        self.ed_name.setText(src.get("name") or tpl["name"])
        self.ed_url.setText(src.get("base_url") or tpl["base_url"])
        self._clear_rows()
        for m in (src.get("models") or tpl["models"]):
            self._add_model_row(m["id"], m.get("name", ""), model_kind(m))
        self.catalog_note.setText("")

    def _on_preset_changed(self, _idx: int) -> None:
        if self._is_third_party():
            self._fill_from_preset()
            self._refresh_key_hint(self.ed_key.text())

    def _refresh_key_hint(self, text: str) -> None:
        # 已配置的预置项（添加页下拉选中）与编辑态一样允许留空保持已保存的 Key
        saved_pid = self._editing
        if not saved_pid and self._is_third_party():
            pid = self.cmb_preset.currentData() or ""
            if pid and self._has_key(pid):
                saved_pid = pid
        if text.strip():
            self.lbl_key_hint.setProperty("state", "ok")
            self.lbl_key_hint.setText("已填写，保存后不可查看。")
        elif saved_pid and self._has_key(saved_pid):
            self.lbl_key_hint.setProperty("state", "ok")
            self.lbl_key_hint.setText("已保存（留空保持不变，输入新值则替换）。")
        else:
            self.lbl_key_hint.setProperty("state", "warn")
            self.lbl_key_hint.setText("尚未填写 API 密钥，保存前需要填写。")
        self.lbl_key_hint.style().unpolish(self.lbl_key_hint)
        self.lbl_key_hint.style().polish(self.lbl_key_hint)

    def _on_name_changed(self, text: str) -> None:
        if self._id_manual or self._is_third_party():
            return
        others = [p["id"] for p in self._providers if p["id"] != self._editing]
        self.ed_pid.setText(make_provider_id(text, others))

    def _start_create(self) -> None:
        self._editing = None
        self._tab = 0
        self._custom_expanded = False
        self.seg.setVisible(True)
        self.seg.set_current(0)
        self.lbl_edit_title.setText("添加模型提供商")
        self.btn_save.setText("保存")
        self.cmb_preset.blockSignals(True)
        self.cmb_preset.clear()
        self.cmb_preset.setIconSize(QSize(16, 16))
        for p in self._available_presets():
            text = p["name"] + ("（已配置）" if self._has_key(p["id"]) else "")
            self.cmb_preset.addItem(QIcon(provider_logo_pixmap(p["id"], p["name"], 16, p["base_url"])),
                                    text, p["id"])
        self.cmb_preset.blockSignals(False)
        self.ed_key.clear()
        self.ed_key.setPlaceholderText("输入 API 密钥")
        self._fill_from_preset()
        self._apply_mode()
        self._refresh_key_hint("")
        self.ed_key.setFocus()
        self.stack.setCurrentIndex(1)

    def _start_edit(self, pid: str) -> None:
        p = find_provider(self._providers, pid)
        if p is None:
            return
        self._editing = pid
        self._id_manual = True
        self.seg.setVisible(False)
        self.lbl_edit_title.setText(f"编辑提供商 · {p.get('name', pid)}")
        self.btn_save.setText("保存更改")
        self.ed_pid.setText(p.get("id", ""))
        self.ed_name.setText(p.get("name", ""))
        self.ed_url.setText(p.get("base_url", ""))
        idx = self.cmb_protocol.findData(p.get("protocol", PROTOCOLS[0][0]))
        self.cmb_protocol.setCurrentIndex(max(0, idx))
        self.ed_key.clear()
        self.ed_key.setPlaceholderText(
            "已保存（留空保持不变）" if self._has_key(pid) else "输入 API 密钥")
        self._clear_rows()
        for m in (p.get("models") or []):
            self._add_model_row(m.get("id", ""), m.get("name", ""), model_kind(m))
        if not self._rows:
            self._add_model_row()
        self.catalog_note.setText("")
        self._apply_mode()
        self._refresh_key_hint("")
        self.stack.setCurrentIndex(1)

    def _cancel_edit(self) -> None:
        self.stack.setCurrentIndex(0)

    def _clear_rows(self) -> None:
        for r in self._rows:
            self.rows_lay.removeWidget(r)
            r.deleteLater()
        self._rows = []
        self._testing_row = None

    def _row_insert_index(self) -> int:
        """模型行的插入位置：「＋ 添加模型」按钮所在下标（行始终排在按钮前面，按钮紧跟最后一行）。"""
        return max(0, self.rows_lay.indexOf(self._add_row_widget))

    def _add_model_row(self, model_id: str = "", name: str = "") -> None:
        row = _ModelRow(model_id, name)
        row.btn_del.clicked.connect(lambda _=False, r=row: self._remove_row(r))
        row.test_clicked.connect(self._test_connection)
        self.rows_lay.insertWidget(self._row_insert_index(), row)
        self._rows.append(row)

    def _on_add_model_clicked(self) -> None:
        row = self._add_model_row()
        row.ed_id.setFocus()
        # 新行加入后布局分步更新，滚动条 maximum 会连续变大：监听 rangeChanged 持续拉到底，
        # 下一轮事件循环结束（布局稳定）后解除，保证新行紧贴视口底部
        sb = self.rows_area.verticalScrollBar()

        def _to_bottom(*_args):
            sb.setValue(sb.maximum())

        sb.rangeChanged.connect(_to_bottom)
        sb.setValue(sb.maximum())

        def _release():
            sb.setValue(sb.maximum())
            try:
                sb.rangeChanged.disconnect(_to_bottom)
            except (RuntimeError, TypeError):
                pass

        QTimer.singleShot(50, _release)

    def _add_model_row(self, model_id: str = "", name: str = "", kind: str = KIND_CHAT) -> "_ModelRow":
        row = _ModelRow(model_id, name, kind)
        row.btn_del.clicked.connect(lambda _=False, r=row: self._remove_row(r))
        row.test_clicked.connect(self._test_connection)
        self.rows_lay.insertWidget(self._row_insert_index(), row)
        self._rows.append(row)
        return row

    def _remove_row(self, row: _ModelRow) -> None:
        if row is self._testing_row:
            self._testing_row = None
        if row in self._rows:
            self._rows.remove(row)
        self.rows_lay.removeWidget(row)
        row.deleteLater()

    def _current_models(self) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for r in self._rows:
            mid, name = r.values()
            if mid and all(m["id"] != mid for m in out):
                out.append({"id": mid, "name": name, "kind": r.kind()})
        return out

    def _edit_url(self) -> str:
        return self.ed_url.text().strip()

    def _save_edit(self) -> None:
        third = self._is_third_party()
        url = self._edit_url()
        models = self._current_models()
        key_text = self.ed_key.text().strip()
        if third:
            preset_id = self.cmb_preset.currentData() or ""
            tpl = next((p for p in PRESET_PROVIDERS if p["id"] == preset_id), None)
            if tpl is None:
                QMessageBox.warning(self, "提示", "请选择提供商")
                return
            if not key_text and not self._has_key(tpl["id"]):
                QMessageBox.warning(self, "提示", "请填写该提供商的 API 密钥")
                return
            pid = tpl["id"]
            name = self.ed_name.text().strip() or tpl["name"]
            protocol = tpl.get("protocol", PROTOCOLS[0][0])
            if not url:
                url = tpl["base_url"]
            if not models:
                models = [dict(m) for m in tpl["models"]]
        else:
            pid = self.ed_pid.text().strip()
            name = self.ed_name.text().strip()
            protocol = self.cmb_protocol.currentData() or PROTOCOLS[0][0]
            if not is_valid_provider_id(pid):
                QMessageBox.warning(self, "提示", "标识需以小写字母开头，仅含小写字母、数字和下划线")
                return
            if any(p["id"] == pid for p in self._providers if p["id"] != self._editing):
                QMessageBox.warning(self, "提示", f"标识「{pid}」已被其他提供商使用")
                return
            if not name:
                QMessageBox.warning(self, "提示", "请填写显示名称")
                return
            if not key_text and not (self._editing and self._has_key(self._editing)):
                QMessageBox.warning(self, "提示", "请填写 API 密钥")
                return
        if not url or not re.match(r"^https?://", url):
            QMessageBox.warning(self, "提示", "请填写以 http:// 或 https:// 开头的 API 地址")
            return
        if not models:
            QMessageBox.warning(self, "提示", "请至少添加一个模型（填写模型 ID）")
            return
        # 只保存基础地址：末尾若带了接口路径（/chat/completions、/images/generations …）在这里去掉
        record = {
            "id": pid, "name": name, "base_url": base_url_from_chat_url(url),
            "protocol": protocol, "models": models,
            "preset": bool(third),
        }
        old = find_provider(self._providers, self._editing) if self._editing else \
            find_provider(self._providers, pid)
        if old is not None:
            record["builtin"] = bool(old.get("builtin"))
            record["preset"] = bool(old.get("preset")) or bool(third)
            self._providers = [record if c["id"] == old["id"] else c for c in self._providers]
            if old["id"] != pid:
                # 标识变更：本次输入的 / 已保存的 Key 都跟随迁移
                if old["id"] in self._keys:
                    self._keys[pid] = self._keys.pop(old["id"])
                elif self._key_state_fn(old["id"]):
                    self._key_migrate[pid] = old["id"]
        else:
            self._providers.append(record)
        if key_text:
            self._keys[pid] = key_text
        self._rebuild_cards()
        self.stack.setCurrentIndex(0)

    # ================= 测试连接 / 获取可用模型 =================
    def _resolve_edit_key(self) -> Optional[str]:
        """编辑页的 Key：本次输入的优先，其次已保存的（返回空串表示用已保存的）。"""
        text = self.ed_key.text().strip()
        if text:
            return text
        if self._editing and self._has_key(self._editing):
            return ""
        QMessageBox.warning(self, "提示", "请先填写 API 密钥")
        return None

    def _test_connection(self, row: _ModelRow) -> None:
        """只测该行填写的模型 ID；同一时间只允许一个测试在跑。"""
        if self._testing_row is not None or (
                self._test_thread and self._test_thread.isRunning()):
            QMessageBox.information(self, "提示", "已有模型正在测试，请稍候")
            return
        url = self._edit_url()
        if not url:
            QMessageBox.warning(self, "提示", "请填写 API 地址")
            return
        mid = row.values()[0]
        if not mid:
            QMessageBox.warning(self, "提示", "请先在模型目录中填写模型 ID")
            return
        key = self._resolve_edit_key()
        if key is None:
            return
        self._testing_row = row
        row.set_test_state("testing")
        self.test_requested.emit(url, mid, key, self._editing or "")

    def _fetch_models(self) -> None:
        if self._fetch_thread and self._fetch_thread.isRunning():
            return
        url = self._edit_url()
        if not url:
            QMessageBox.warning(self, "提示", "请填写 API 地址")
            return
        key = self._resolve_edit_key()
        if key is None:
            return
        self.btn_fetch.setEnabled(False)
        self.catalog_note.setText("正在获取…")
        self.fetch_models_requested.emit(url, key, self._editing or "")

    def attach_workers(self, test_thread: QThread, test_worker: QObject,
                       fetch_thread: Optional[QThread] = None,
                       fetch_worker: Optional[QObject] = None) -> None:
        """面板把后台线程挂到对话框上，由对话框负责关闭时回收。"""
        self._test_thread, self._test_worker = test_thread, test_worker
        self._fetch_thread, self._fetch_worker = fetch_thread, fetch_worker

    def set_test_state(self, state: str, message: str = "") -> None:
        """面板回填测试结果：只更新发起测试的那一行。"""
        row = self._testing_row
        self._testing_row = None
        self._test_thread = None
        self._test_worker = None
        if row is None:
            return
        try:
            row.set_test_state(state, message)
        except RuntimeError:  # 行已被删除/对话框已销毁
            pass

    def set_fetch_result(self, ids: Optional[List[str]], error: str = "") -> None:
        self.btn_fetch.setEnabled(True)
        self._fetch_thread = None
        self._fetch_worker = None
        if ids is None:
            self.catalog_note.setText("获取失败")
            QMessageBox.warning(self, "获取可用模型失败", error or "未知错误")
            return
        # 空白占位行直接填第一个模型，避免留下空行
        if len(self._rows) == 1 and not self._rows[0].values()[0]:
            self._remove_row(self._rows[0])
        existing = {m["id"] for m in self._current_models()}
        added = 0
        for mid in ids:
            if mid not in existing:
                self._add_model_row(mid, "")
                existing.add(mid)
                added += 1
        self.catalog_note.setText(f"已获取 {len(ids)} 个模型，新增 {added} 个")

    def closeEvent(self, event):
        for th in (self._test_thread, self._fetch_thread):
            if th is not None and th.isRunning():
                th.quit()
                th.wait(2000)
        super().closeEvent(event)

    # ================= 结果 =================
    def providers(self) -> List[dict]:
        return [dict(p) for p in self._providers]

    def key_changes(self) -> Dict[str, str]:
        return dict(self._keys)

    def removed_ids(self) -> List[str]:
        return list(self._removed)

    def key_migrations(self) -> Dict[str, str]:
        """标识变更时需要迁移 Key 的映射 {新 id: 旧 id}。"""
        return dict(self._key_migrate)


class _ListModelsWorker(QObject):
    """后台拉取提供商可用模型列表；api_key 仅用于本次请求。"""

    # (模型 id 列表或 None, 错误信息)。类型必须是 object：失败时第一项为 None，
    # 声明成 list 会让 Qt 在线程里抛 TypeError 并直接中止进程（获取模型列表遇到 4xx/5xx 就闪退）。
    finished = Signal(object, str)

    def __init__(self, api_key: str, api_url: str):
        super().__init__()
        self._api_key = api_key
        self._api_url = api_url

    def run(self):
        try:
            self.finished.emit(list_models(api_key=self._api_key, api_url=self._api_url), "")
        except Exception as e:
            self.finished.emit(None, str(e))


class _AgentInputEdit(QTextEdit):
    """需求输入框：Ctrl+Enter 发送，单独 Enter 换行；无滚动条，滚轮可滚动。"""

    submit_requested = Signal()
    # 为 Windows 中文输入法候选窗预留的底部空隙（像素）
    _IME_BOTTOM_GAP = 20

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(4)
        self._ime_composing = False

    def inputMethodQuery(self, query):
        """将 IME 锚点矩形向下扩展，避免候选窗紧贴并遮挡已输入文字。"""
        result = super().inputMethodQuery(query)
        if query in (
            Qt.InputMethodQuery.ImCursorRectangle,
            Qt.InputMethodQuery.ImAnchorRectangle,
        ) and result is not None:
            rect = QRectF(result) if not isinstance(result, QRectF) else QRectF(result)
            return QRectF(
                rect.x(),
                rect.y(),
                rect.width(),
                rect.height() + self._IME_BOTTOM_GAP,
            )
        return result

    def inputMethodEvent(self, event):
        was_composing = self._ime_composing
        self._ime_composing = bool(event.preeditString())
        super().inputMethodEvent(event)
        if self._ime_composing or was_composing:
            self._ensure_ime_space()

    def _ensure_ime_space(self):
        """组合输入时滚动，使光标下方留出候选窗空间。"""
        cursor = self.textCursor()
        rect = self.cursorRect(cursor)
        viewport_h = self.viewport().height()
        gap = self._IME_BOTTOM_GAP + 6
        overflow = rect.bottom() + gap - viewport_h
        if overflow > 0:
            sb = self.verticalScrollBar()
            sb.setValue(sb.value() + int(overflow))
        self.ensureCursorVisible()

    def keyPressEvent(self, event):
        if (
            event.modifiers() & Qt.KeyboardModifier.ControlModifier
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self.submit_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _AgentInputBox(QWidget):
    """输入框 + 右下角发送/停止合一按钮（输入时发送，生成时停止）。"""

    def _action_btn_style(self) -> str:
        """发送/停止按钮样式：使用主题高亮色，与全局配色一致。"""
        from app_theme import AppTheme
        hi = AppTheme.get_color("highlight")
        hit = AppTheme.get_color("highlighted_text")
        return (
            "QPushButton#AgentActionBtn {"
            f"  background-color: {hi}; color: {hit}; border: none;"
            "  border-radius: 11px; min-width: 22px; max-width: 22px;"
            "  min-height: 22px; max-height: 22px; padding: 0; font-size: 13px; font-weight: 700;"
            "}"
            "QPushButton#AgentActionBtn:hover { background-color: #1565C0; }"
        )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._action_btn_style = self._action_btn_style()
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.input_edit = _AgentInputEdit()
        self.input_edit.setPlaceholderText("输入需求… (Ctrl+Enter 发送)")
        self.input_edit.setMinimumHeight(40) # 增加的最小高度
        self.input_edit.setMaximumHeight(80)
        layout.addWidget(self.input_edit, 0, 0)

        btn_wrap = QWidget(self)
        btn_row = QHBoxLayout(btn_wrap)
        btn_row.setContentsMargins(0, 0, 6, 6)
        btn_row.setSpacing(0)

        self.btn_action = QPushButton("↑")
        self.btn_action.setObjectName("AgentActionBtn")
        self.btn_action.setToolTip("发送 (Ctrl+Enter)")
        self.btn_action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_action.setStyleSheet(self._action_btn_style)
        btn_row.addWidget(self.btn_action)

        layout.addWidget(
            btn_wrap,
            0,
            0,
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_busy(self, busy: bool):
        """生成中：原地切换为停止图标；空闲：显示发送图标。"""
        self._busy = busy
        if busy:
            self.btn_action.setText("■")
            self.btn_action.setToolTip("停止生成")
        else:
            self.btn_action.setText("↑")
            self.btn_action.setToolTip("发送 (Ctrl+Enter)")
        self.btn_action.setStyleSheet(self._action_btn_style)

    def is_busy(self) -> bool:
        return self._busy


class _ThinkingIndicator(QWidget):
    """等待期浮在对话区里的一行（Chat / Work 两种模式共用，跟正文同一个左边距）。

    发送消息后、模型还没回字时，「你: …」下面只出现这一行
    「Agent: Thinking...」；Chat 模式一旦收到首个流式分片、Work 模式一旦开始
    铺说明文字，这行立刻收掉。角色前缀与其它对话行同色，一道白色流光把
    词和点当作一个整体从左扫到右。
    """

    _LABEL = "Agent:"
    _TEXT = "Thinking..."   # 文字与点同属一串，共用一道流光
    _ROW_H = 20
    _SWEEP_SECONDS = 2.0       # 流光从左扫到右一遍的秒数
    _TICK_MS = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(self._ROW_H)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._active = False
        self._elapsed = 0.0
        self._font = QFont(self.font())
        pt = self._font.pointSizeF()
        self._font.setPointSizeF(max(8.0, pt - 0.5) if pt > 0 else 9.0)
        self._font.setWeight(QFont.Weight.DemiBold)
        self._font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        # 角色前缀不加字距，和正文里的「Agent:」保持一致
        self._label_font = QFont(self._font)
        self._label_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.0)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(self._TICK_MS)
        self._timer.timeout.connect(self._on_tick)
        self.hide()

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        if active:
            self._elapsed = 0.0
            self.show()
            self._timer.start()
        else:
            self._timer.stop()
            self.hide()
        self.update()

    def is_active(self) -> bool:
        return self._active

    def _on_tick(self) -> None:
        self._elapsed = (self._elapsed + self._TICK_MS / 1000.0) % self._SWEEP_SECONDS
        self.update()

    def paintEvent(self, _event) -> None:
        if not self._active:
            return
        from app_theme import AppTheme

        is_dark = AppTheme.is_dark_mode()
        text_col = QColor(AppTheme.get_color("text"))
        role_col = QColor(AppTheme.get_color("success"))
        # 深色主题用纯白流光；浅色主题白光等于把字擦掉，退回主题蓝
        core = QColor("#FFFFFF") if is_dark else QColor(AppTheme.get_color("highlight"))

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        fm = QFontMetrics(self._font)
        label_fm = QFontMetrics(self._label_font)
        x = 1.0
        baseline = (self.height() + fm.ascent() - fm.descent()) / 2.0

        # 角色前缀「Agent:」：与正文里的 Agent 行同色同重，不参与流光
        p.setFont(self._label_font)
        p.setPen(role_col)
        p.drawText(QPointF(x, baseline), self._LABEL)
        text = self._TEXT
        tx = x + float(label_fm.horizontalAdvance(self._LABEL)) + 4.0

        # 底字：低对比度，作为流光的载体（整串一起）
        p.setFont(self._font)
        tw = float(fm.horizontalAdvance(text))
        dim = QColor(text_col)
        dim.setAlpha(80 if is_dark else 130)
        p.setPen(dim)
        p.drawText(QPointF(tx, baseline), text)

        # 流光：一道横跨整串（文字＋点）的渐变，随相位左→右循环
        path = QPainterPath()
        path.addText(tx, baseline, self._font, text)
        band = max(26.0, tw * 0.55)
        progress = self._elapsed / self._SWEEP_SECONDS
        center = tx - band / 2.0 + progress * (tw + band)
        grad = QLinearGradient(center - band / 2.0, 0.0, center + band / 2.0, 0.0)
        edge = QColor(core)
        edge.setAlpha(0)
        mid = QColor(core)
        mid.setAlpha(250)
        grad.setColorAt(0.0, edge)
        grad.setColorAt(0.5, mid)
        grad.setColorAt(1.0, edge)
        p.fillPath(path, QBrush(grad))


class _ChatBlockTag(QTextBlockUserData):
    """给对话区的代码块打标记，用于「展开/收起」时精确删除。"""

    def __init__(self, key: str):
        super().__init__()
        self.key = key


class _ScriptPreviewDialog(QDialog):
    """只读查看本轮生成的脚本（Work 模式面板不直接铺开代码）。"""

    def __init__(self, parent, script: str, title: str = "查看脚本",
                 on_save_skill=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 520)
        self._script = script
        # 与面板上的「保存脚本」按钮同一套逻辑，由面板把保存回调传进来
        self._on_save_skill = on_save_skill

        layout = QVBoxLayout(self)
        self.view = QTextEdit()
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSizeF(9.5)
        self.view.setFont(font)
        self.view.setPlainText(script)
        layout.addWidget(self.view, 1)

        btn_row = QHBoxLayout()
        line_count = len([ln for ln in script.splitlines() if ln.strip()])
        btn_row.addWidget(QLabel(f"{line_count} 行"))
        btn_row.addStretch()
        self.btn_save = None
        if self._on_save_skill is not None:
            self.btn_save = QPushButton("保存脚本")
            self.btn_save.setToolTip("将当前查看的脚本保存为可复用脚本")
            self.btn_save.clicked.connect(self._save_skill)
            btn_row.addWidget(self.btn_save)
        self.btn_copy = QPushButton("复制")
        self.btn_copy.clicked.connect(self._copy)
        btn_row.addWidget(self.btn_copy)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)
        _apply_theme_dialog_theme(self)

    def _copy(self) -> None:
        QApplication.clipboard().setText(self._script)
        self.btn_copy.setText("已复制")
        QTimer.singleShot(1200, lambda: self.btn_copy.setText("复制"))

    def _save_skill(self) -> None:
        if self._on_save_skill is None:
            return
        try:
            saved = bool(self._on_save_skill())
        except Exception:
            saved = False
        if saved and self.btn_save is not None:
            self.btn_save.setText("已保存")
            self.btn_save.setEnabled(False)


class _AgentChatWorker(QObject):
    chunk_received = Signal(str)
    finished = Signal(str)
    stopped = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        api_key,
        model,
        api_url,
        user_content: str,
        history: List[Dict[str, str]],
        system_prompt: str = "",
        images: Optional[List[str]] = None,
    ):
        super().__init__()
        self._api_key = api_key
        self._model = model
        self._api_url = api_url
        self._user_content = user_content
        self._history = list(history)
        self._system_prompt = system_prompt or AGENT_SYSTEM_PROMPT
        self._images = list(images or [])   # 本轮附带的图片路径（多模态 content）
        self._cancelled = False
        self._partial_reply = ""

    def request_cancel(self):
        self._cancelled = True

    def _should_stop(self) -> bool:
        return self._cancelled

    def _build_messages(self) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
        ]
        # 历史里带 images 的 user 消息展开为多模态 content；本轮图片同样处理
        messages.extend(expand_history_messages(self._history))
        messages.append({
            "role": "user",
            "content": build_user_content(self._user_content, self._images),
        })
        return messages

    def run(self):
        try:
            self._cancelled = False
            self._partial_reply = ""
            messages = self._build_messages()

            def on_chunk(text: str) -> None:
                self._partial_reply += text
                self.chunk_received.emit(text)

            reply = ""
            try:
                reply = chat_completion_stream(
                    api_key=self._api_key,
                    model=self._model,
                    messages=messages,
                    api_url=self._api_url,
                    on_chunk=on_chunk,
                    should_stop=self._should_stop,
                )
            except ChatCancelledError:
                self.stopped.emit(self._partial_reply)
                return
            except Exception:
                if self._cancelled:
                    self.stopped.emit(self._partial_reply)
                    return
                # 流式不可用时回退为非流式
                reply = chat_completion(
                    api_key=self._api_key,
                    model=self._model,
                    messages=messages,
                    api_url=self._api_url,
                )
                if self._cancelled:
                    self.stopped.emit(reply or self._partial_reply)
                    return
                if reply:
                    self._partial_reply = reply
                    self.chunk_received.emit(reply)
            if self._cancelled:
                self.stopped.emit(self._partial_reply)
                return
            self.finished.emit(reply or self._partial_reply)
        except Exception as e:
            if self._cancelled:
                self.stopped.emit(self._partial_reply)
                return
            self.failed.emit(str(e))


class _MediaJobWorker(QObject):
    """「创作」模式的后台任务：按 spec["kind"]（image / video）调用生成接口并下载保存（线程里运行）。

    图像是同步请求：取消只能在两次网络请求之间生效，线程会在当前请求返回时退出。
    视频是异步任务（创建 → 轮询 → 下载）：等待期间每秒检查一次取消，取消时尽力终止服务端任务。
    """

    progress = Signal(str)
    notice = Signal(str)     # 参考图被忽略 / 跳过等提示
    finished = Signal(list)
    stopped = Signal()
    failed = Signal(str)

    def __init__(self, api_key: str, base_url: str, model: str, spec: dict):
        super().__init__()
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._spec = dict(spec or {})
        self._cancelled = False

    def request_cancel(self):
        self._cancelled = True

    def _should_stop(self) -> bool:
        if self._cancelled:
            return True
        th = QThread.currentThread()
        return bool(th is not None and th.isInterruptionRequested())

    def run(self):
        try:
            from media_agent_client import generate_image, generate_video, save_images, save_videos
            spec = self._spec
            if spec.get("kind") == "video":
                blobs = generate_video(
                    api_key=self._api_key, base_url=self._base_url, model=self._model,
                    prompt=spec.get("prompt", ""), ratio=spec.get("ratio", "1:1"),
                    duration=spec.get("duration", 5), ref_paths=spec.get("refs"),
                    on_progress=self.progress.emit, should_stop=self._should_stop,
                    on_notice=self.notice.emit,
                )
                saver = save_videos
            else:
                blobs = generate_image(
                    api_key=self._api_key, base_url=self._base_url, model=self._model,
                    prompt=spec.get("prompt", ""), ratio=spec.get("ratio", "1:1"),
                    count=spec.get("count", 1), ref_paths=spec.get("refs"),
                    on_progress=self.progress.emit, should_stop=self._should_stop,
                    on_notice=self.notice.emit,
                )
                saver = save_images
            if self._cancelled:
                self.stopped.emit()
                return
            paths = saver(blobs)
            if self._cancelled:
                self.stopped.emit()
                return
            self.finished.emit(paths)
        except Exception as e:
            if self._cancelled:
                self.stopped.emit()
            else:
                self.failed.emit(str(e) or e.__class__.__name__)


# ---------------------------------------------------------------------------
# Agent 悬浮窗控制器
# ---------------------------------------------------------------------------

from label_agent_window import (  # noqa: E402
    AiActions,
    AiMessage,
    AgentFloatWindow,
    AgentOverlayHost,
    AgentPillButton,
    ScriptCard,
    SystemNote,
    ThinkingRow,
    UserBubble,
    UserMessage,
    _Row,
    make_provider_logo,
    provider_logo_pixmap,
    split_code_parts,
)
from media_result_card import MediaResultCard  # noqa: E402  「创作」模式的结果卡（纯 UI）
import media_agent_client as mac  # noqa: E402  图像生成接口适配

# 三种模式：Work（脚本）/ Chat（对话）/ Create（创作：图像 / 视频生成）。各处硬编码的顺序以此为准
_MODES = ("work", "chat", "create")
# 模式名统一英文（Work / Chat / Create）；「创作」只出现在注释与文档里
_MODE_LABELS = {"work": "Work", "chat": "Chat", "create": "Create"}
# 空状态文案按模式区分（用户要求：Chat 不沿用 Work 的说法，不出现脚本 / 备份 / 回退等 Work 专属信息）
_EMPTY_TEXTS = {
    "work": ("有标注问题，尽管问",
             "我可以批量修改 LabelMe JSON、调用脚本，执行前自动备份、支持一键回退。"),
    "chat": ("想聊点什么？",
             "这里是纯对话：不执行脚本、不改文件。回复里的代码块会单独成卡，方便查看和复制。"),
    "create": ("想生成点什么？",
               "描述画面即可生成图片或视频，可带参考图（图生图 / 图生视频首帧）；"
               "图像 / 视频模型在底部模型菜单切换。"),
}

_SCOPE_OPTIONS = (
    ("current", "当前", "当前样本 JSON"),
    ("all", "目录全部", "root_folder"),
    ("external", "外部目录…", "自选目录"),
)


class LabelAgentPanel(AgentFloatWindow):
    """Agent 悬浮窗：UI 壳由 label_agent_window 提供，这里承载 LLM 调用、
    脚本执行 / 备份 / 回退、脚本与设置等业务逻辑。

    由画布底部居中的胶囊按钮（AgentPillButton）展开 / 收起；悬浮窗是主窗口内的
    子控件层（AgentOverlayHost），几何跟随 canvas_stack 居中，样式随全局主题。
    """

    # 会话内保留的最大轮次（user+assistant 各算一条）；超出时丢弃最早轮次
    _MAX_CHAT_HISTORY_MESSAGES = 40
    _QSETTINGS = ("TurboLabel", "TurboLabelReview")
    _KEY_OPACITY = "agent_float_opacity"
    # 作用范围记忆：上次选择的范围（current / all / external）与外部目录路径
    _KEY_SCOPE = "agent_scope"
    _KEY_AUTO_ATTACH = "agent_auto_attach_current"
    _KEY_EXTERNAL_DIR = "agent_external_dir"
    _SCOPE_KEYS = ("current", "all", "external")
    # Work 模式：生成的脚本是否立即执行（输入框左下角 ＋ 菜单可切换）
    _KEY_AUTO_EXECUTE = "agent_auto_execute"
    # 窗口显示方式：True=抽屉式（停靠画布右侧、图片自适应），False=悬浮式
    _KEY_DOCK_MODE = "agent_dock_mode"
    # 「创作」模式：画面比例与一次生成的张数
    _KEY_MEDIA_RATIO = "agent_media_ratio"
    _KEY_MEDIA_COUNT = "agent_media_count"
    _KEY_MEDIA_DURATION = "agent_media_duration"
    # 回答时是否参考工具手册（docs/知识库）；默认开启，用户在 AI 助理直接提问即可
    _KEY_KB_LOOKUP = "agent_kb_lookup"

    opened_changed = Signal(bool)
    busy_changed = Signal(bool)

    def __init__(
        self,
        parent,
        get_files_fn: Callable[[str], list],
        on_files_changed: Callable[[List[str], List[str], bool], None],
    ):
        self._parent_window = parent
        self._get_files = get_files_fn
        self._on_files_changed = on_files_changed
        # 多提供商：首次运行初始化空提供商列表，再取当前生效的一套
        ensure_providers()
        api_url, model, api_key = load_credentials()
        self._settings = {"api_url": api_url, "api_key": api_key, "model": model}
        self._qsettings = QSettings(*self._QSETTINGS)

        # ---- 业务状态（沿用原面板）----
        self._last_reply = ""
        self._last_script: Optional[str] = None
        # 自动修复：已尝试修复过的脚本文本（防循环修复）；修复后是否允许自动重跑
        self._repair_guard_script: Optional[str] = None
        self._repair_auto_execute = False
        # 每次执行压入一组备份 {json, images, deleted, created}，回退时从栈顶弹出
        self._backup_history: List[dict] = []
        self._chat_thread: Optional[QThread] = None
        self._chat_worker: Optional[_AgentChatWorker] = None
        self._streaming_active = False
        self._stream_buffer = ""
        # Work 模式流式铺字：只在模型输出「纯说明」时启用，出现代码围栏即停
        self._work_stream_active = False
        self._last_sent_prompt = ""
        self._last_sent_images: List[str] = []       # 发送失败回填输入框时连同图片一起恢复
        self._pending_turn_images: List[str] = []    # 本轮请求附带的图片，收尾时写入历史
        # API 多轮对话历史（应用未关闭前持续保留，Work / Chat 各一份；创作不经过对话模型，留空）
        self._chat_history_work: List[Dict[str, str]] = []
        self._chat_history_chat: List[Dict[str, str]] = []
        self._chat_history_create: List[Dict[str, str]] = []
        self._active_conv_mode: Optional[str] = None
        self._pending_user_message = ""
        self._external_root_folder: Optional[str] = None
        self._agent_mode = "work"

        # ---- 悬浮窗状态 ----
        self.host = AgentOverlayHost(parent)
        super().__init__(self.host)
        self.host.set_surface(self)
        self.pill = AgentPillButton(parent)
        self.pill.clicked.connect(self.toggle_window)
        # 流式刷新合并：token 到达只累加缓冲，由 40ms 定时器统一铺到界面，
        # 避免每个 chunk 都重排富文本 + 回滚滚动条造成闪烁（需在 super().__init__ 之后创建）
        self._stream_flush_timer = QTimer(self)
        self._stream_flush_timer.setSingleShot(True)
        self._stream_flush_timer.setInterval(40)
        self._stream_flush_timer.timeout.connect(self._flush_stream)

        # 作用范围记忆上次选择（外部目录仅在目录仍存在时恢复）
        self._scope = self._restore_scope()
        self._convs: Dict[str, List[QWidget]] = {m: [] for m in _MODES}
        # 「创作」参数记忆：画面比例 / 一次生成的张数 / 视频时长
        self._media_ratio = str(self._qsettings.value(self._KEY_MEDIA_RATIO, "") or "") or "1:1"
        self._media_count = max(1, min(4, self._read_int_setting(self._KEY_MEDIA_COUNT, 1)))
        self._media_duration = 10 if self._read_int_setting(self._KEY_MEDIA_DURATION, 5) >= 8 else 5
        # 「重新生成」待插入位置 (mode, index)；由 _start_ai_message 消费
        self._regenerate_insert: Optional[tuple] = None
        # 当前轮的页脚行（AiActions 所在的 _Row）：本轮的执行记录都插到它前面
        self._turn_footer_row: Optional[QWidget] = None
        # 最近一次写入历史的 (user, assistant)，供收尾时补挂到回复消息
        self._committed_turn: tuple = (None, None)
        self._sessions: List[dict] = []          # 「最近」归档会话
        self._current_ai: Optional[AiMessage] = None
        self._media_card: Optional[MediaResultCard] = None   # 创作模式：正在生成的结果卡
        self._thinking_row: Optional[ThinkingRow] = None
        self._running = 0
        self._open = False
        self._canvas: Optional[QWidget] = None
        self._canvas_rect = QRect()
        self._fade_anim: Optional[QPropertyAnimation] = None
        try:
            self._user_opacity = float(self._qsettings.value(self._KEY_OPACITY, 1.0))
        except Exception:
            self._user_opacity = 1.0
        self._user_opacity = max(0.3, min(1.0, self._user_opacity))
        self._auto_execute = self._read_auto_execute()
        self._auto_attach = self._read_bool_setting(self._KEY_AUTO_ATTACH, True)
        self._kb_lookup = self._read_bool_setting(self._KEY_KB_LOOKUP, True)
        self._last_auto_images: List[str] = []   # 上一轮自动附带的当前图片（不写入历史）
        self._dock_mode = self._read_bool_setting(self._KEY_DOCK_MODE, False)

        self._wire_signals()
        self.set_auto_execute(self._auto_execute)
        self.set_auto_attach(self._auto_attach)
        self.set_kb_lookup(self._kb_lookup)
        self.set_dock_mode(self._dock_mode)
        self._apply_scope_ui()
        self.set_mode(self._agent_mode)
        self.set_ratio(self._media_ratio)
        self.set_media_count(self._media_count)
        self.set_duration(self._media_duration)
        self._apply_empty_texts(self._agent_mode)
        self.set_model_name(self._settings.get("model") or "")
        self._refresh_model_menu()
        self._refresh_skill_count()
        self._update_execute_button()
        self._update_rollback_button()
        self.set_opacity_value(self._user_opacity)
        self.set_background_alpha(self._user_opacity)
        self.chat.show_empty(True)
        self.refresh_theme()

    # ================= 信号接线 =================
    def _wire_signals(self) -> None:
        self.send_requested.connect(self._send_message)
        self.stop_requested.connect(self._stop_message)
        self.execute_requested.connect(self.execute_script)
        self.rollback_requested.connect(self._rollback)
        self.invoke_skill_requested.connect(self._invoke_skill)
        self.save_skill_requested.connect(lambda: self._save_skill())
        self.clear_backup_requested.connect(self._clear_backup_files)
        self.api_settings_requested.connect(self._open_settings)
        self.about_requested.connect(self._show_about)
        self.auto_execute_changed.connect(self._on_auto_execute_changed)
        # 输入框「@」选择标注模型：候选目录来自主窗口的 list_models()
        self.set_model_catalog_provider(self._mention_model_catalog)
        self.auto_attach_changed.connect(self._on_auto_attach_changed)
        self.kb_lookup_changed.connect(self._on_kb_lookup_changed)
        self.dock_mode_changed.connect(self._on_dock_mode_changed)
        self.scope_change_requested.connect(self._request_scope)
        self.mode_change_requested.connect(self._switch_agent_mode)
        self.new_session_requested.connect(self._new_session)
        self.recent_selected.connect(self._open_recent)
        self.model_select_requested.connect(self._select_model)
        self.opacity_changed.connect(self._on_opacity_changed)
        self.maximize_changed.connect(lambda _on: self._apply_window_geometry())
        self.minimize_requested.connect(self.close_window)
        self.btn_folder.clicked.connect(lambda: self._pick_external_folder())
        self.ratio_change_requested.connect(self._on_ratio_changed)
        self.count_change_requested.connect(self._on_count_changed)
        self.duration_change_requested.connect(self._on_duration_changed)

    def _read_int_setting(self, key: str, default: int) -> int:
        try:
            return int(self._qsettings.value(key, default))
        except (TypeError, ValueError):
            return default

    def _on_ratio_changed(self, ratio: str) -> None:
        self._media_ratio = ratio
        self._qsettings.setValue(self._KEY_MEDIA_RATIO, ratio)

    def _on_count_changed(self, n: int) -> None:
        self._media_count = max(1, min(4, int(n)))
        self._qsettings.setValue(self._KEY_MEDIA_COUNT, self._media_count)

    def _on_duration_changed(self, seconds: int) -> None:
        self._media_duration = 10 if int(seconds) >= 8 else 5
        self._qsettings.setValue(self._KEY_MEDIA_DURATION, self._media_duration)

    # ================= 悬浮窗几何 / 开合 =================
    def attach_canvas(self, canvas: QWidget) -> None:
        """绑定画布容器：胶囊按钮与悬浮窗都相对它居中定位。"""
        self._canvas = canvas
        canvas.installEventFilter(self)

    def eventFilter(self, obj, event):
        # 构造期间（attach_canvas 之前）子控件事件也会经过这里，_canvas 可能还不存在
        if obj is getattr(self, "_canvas", None) and event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            QTimer.singleShot(0, self._relayout_from_canvas)
        return super().eventFilter(obj, event)

    def canvas_rect(self) -> QRect:
        """画布容器在主窗口坐标系中的矩形。"""
        if self._canvas is None or self._parent_window is None:
            return QRect()
        return QRect(self._canvas.mapTo(self._parent_window, QPoint(0, 0)), self._canvas.size())

    def _relayout_from_canvas(self) -> None:
        self.relayout(self.canvas_rect())
        # 拖动 dock 分隔条时主窗口尺寸不变、不会走 resizeEvent，这里顺带保证宿主盖在 dock 之上
        self.raise_overlay()

    def relayout(self, canvas_rect: QRect) -> None:
        """按画布矩形摆放胶囊按钮（底部居中）与悬浮窗（居中 / 放大铺满）。"""
        if canvas_rect is None or canvas_rect.isNull():
            return
        self._canvas_rect = QRect(canvas_rect)
        pill = self.pill
        x = canvas_rect.x() + max(0, (canvas_rect.width() - pill.width()) // 2)
        y = canvas_rect.y() + canvas_rect.height() - 18 - pill.height() + 1
        pill.move(x, max(canvas_rect.y(), y))
        # 主窗口已显示时新建的子控件需显式 show（启动前创建则随主窗口一起显示）
        if self._parent_window is not None and self._parent_window.isVisible():
            pill.show()
        self._apply_window_geometry()

    def raise_overlay(self) -> None:
        self.host.raise_()
        self.pill.raise_()

    def _apply_window_geometry(self) -> None:
        """按当前模式直接摆放窗口本体（悬浮式 ↔ 抽屉式切换不再做位置过渡动画，
        改为与胶囊开合同款的整窗淡出 → 换位 → 淡入，见 _on_dock_mode_changed）。"""
        if not getattr(self, "_open", False) or self._canvas_rect.isNull():
            self._apply_drawer_reserve(0)
            return
        cw, ch = self._canvas_rect.width(), self._canvas_rect.height()
        reserve = 0
        right_margin = None
        if self.maximized:
            # 放大与显示模式无关：悬浮式 / 抽屉式放大后都铺到画布居中（四周留 22px）。
            # 抽屉式放大期间画布不再让位（整窗压在画布上，与悬浮式放大一致）；
            # 还原后回到当前模式的常规位置（悬浮窗 / 右侧抽屉），画布让位随之恢复
            w, h = cw - 44, ch - 44
            x = self._canvas_rect.x() + (cw - w) // 2
            y = self._canvas_rect.y() + (ch - h) // 2
        elif self._dock_mode:
            # 抽屉式：停靠画布右侧、上下贴边；画布始终为它让出等宽区域，图片在剩余区域自适应
            # （与悬浮式的区别就在这里：抽屉永远盖住画布，不压在图片上，也不受不透明度影响）
            # 侧栏在抽屉式下自动收起（见 AgentFloatWindow.set_dock_mode），会话区可用宽度 = 抽屉宽
            w = max(440, min(680, int(cw * 0.42)))
            w = min(w, max(320, cw - 320))   # 至少给图片留 320px
            # 顶部下移量：标注模式下画布容器顶部是新建工具条，抽屉从图片视口顶部开始，
            # 高度不超过画布、也不盖住 / 挤压工具条（工具条保持整行宽）
            top = self._drawer_top_inset()
            h = max(1, ch - top)
            x = self._canvas_rect.x() + cw - w
            y = self._canvas_rect.y() + top
            reserve = w
            right_margin = 0                 # 右边缘紧贴 dock，留白不再压住 dock 分隔条
        else:
            w, h = min(920, int(cw * 0.94)), min(640, ch - 96)
            w, h = max(480, w), max(320, h)
            # 水平居中、垂直偏下：窗底停在胶囊按钮上方 14px，不超出画布顶部
            x = self._canvas_rect.x() + (cw - w) // 2
            bottom = self._canvas_rect.y() + ch - 18 - self.pill.height() - 14
            y = max(self._canvas_rect.y() + 4, bottom - h)
        target = QRect(x, y, w, h)
        self._apply_drawer_reserve(reserve)
        self.host.set_window_rect(target, right_margin)
        if self.toast.isVisible():
            self.toast.move(max(8, (self.width() - self.toast.width()) // 2), 14)

    def _drawer_top_inset(self) -> int:
        """抽屉式窗口顶部相对画布容器的下移量（由主窗口按当前画布页给出，默认 0）。"""
        fn = getattr(self._parent_window, "_agent_drawer_top_inset", None)
        if not callable(fn):
            return 0
        try:
            return max(0, int(fn()))
        except Exception:
            return 0

    def _apply_drawer_reserve(self, width: int) -> None:
        """抽屉模式下让主窗口画布为浮窗让出 width 像素（0 = 恢复）；只在宽度变化时触发。"""
        width = max(0, int(width))
        if getattr(self, "_drawer_reserve", -1) == width:
            return
        self._drawer_reserve = width
        fn = getattr(self._parent_window, "_apply_agent_drawer_reserve", None)
        if callable(fn):
            try:
                fn(width)
            except Exception:
                pass

    def is_open(self) -> bool:
        return self._open

    def open_window(self) -> None:
        if self._open:
            return
        self._open = True
        self._canvas_rect = self.canvas_rect()
        self._apply_window_geometry()
        self.host.show()
        self.raise_overlay()
        if self._parent_window is not None and self._parent_window.isVisible():
            self.pill.show()
        self.pill.set_open(True)
        self._refresh_skill_count()
        self._refresh_model_menu()
        self._fade_to(1.0, 180)
        self.input_edit.setFocus()
        self.opened_changed.emit(True)

    def close_window(self) -> None:
        if not self._open:
            return
        self._open = False
        self.pill.set_open(False)
        self._apply_drawer_reserve(0)
        self._fade_to(0.0, 150, on_done=self.host.hide)
        self.opened_changed.emit(False)

    def toggle_window(self) -> None:
        self.close_window() if self._open else self.open_window()

    def _fade_to(self, target: float, ms: int, on_done=None) -> None:
        """整窗淡入 / 淡出；结束后恢复用户设置的不透明度（或移除效果）。"""
        if self._fade_anim is not None:
            self._fade_anim.stop()
            self._fade_anim = None
        if not self.isVisible() and target > 0:
            self.host.show()
        eff = self.host.graphicsEffect()
        if not isinstance(eff, QGraphicsOpacityEffect):
            eff = QGraphicsOpacityEffect(self.host)
            eff.setOpacity(1.0 if target <= 0 else 0.0)
            self.host.setGraphicsEffect(eff)
        else:
            eff.setOpacity(1.0 if target <= 0 else eff.opacity())
        anim = QPropertyAnimation(eff, b"opacity", self.host)
        anim.setDuration(ms)
        anim.setStartValue(eff.opacity())
        anim.setEndValue(target)
        self._fade_anim = anim

        def _done():
            self._fade_anim = None
            if on_done is not None:
                on_done()
            self._apply_user_opacity()
        anim.finished.connect(_done)
        anim.start()

    def _apply_user_opacity(self) -> None:
        """用户设置的「背景不透明度」只作用于底色与对话卡片（QSS alpha）；
        整窗 OpacityEffect 仅在开合淡入淡出期间存在，这里统一移除。"""
        if self._fade_anim is not None:
            return
        self.host.set_opacity(1.0)
        self.set_background_alpha(self._user_opacity)

    def _on_opacity_changed(self, v: float) -> None:
        self._user_opacity = max(0.3, min(1.0, float(v)))
        self._qsettings.setValue(self._KEY_OPACITY, self._user_opacity)
        self._apply_user_opacity()

    # ================= 忙态 / 运行指示 =================
    def _set_running(self, on: bool) -> None:
        self._running = max(0, self._running + (1 if on else -1))
        self.pill.set_running(self._running > 0)

    def _set_chat_busy(self, busy: bool) -> None:
        self.set_send_busy(busy)
        if busy:
            self._add_thinking()
        else:
            self._remove_thinking()
        self._set_running(busy)
        self.busy_changed.emit(busy)

    def _add_thinking(self) -> None:
        if self._thinking_row is not None:
            return
        row = ThinkingRow()
        row.start()
        self._thinking_row = row
        self._add_widget(row, before_footer=True)

    def _remove_thinking(self) -> None:
        row = self._thinking_row
        if row is None:
            return
        self._thinking_row = None
        row.stop()
        self._remove_widget_anywhere(row)
        row.deleteLater()

    # ================= 对话渲染 =================
    def _conv_widgets(self, mode: Optional[str] = None) -> List[QWidget]:
        return self._convs[mode or self._conv_mode()]

    def _add_widget(self, w: QWidget, *, before_footer: bool = False) -> None:
        """写入「当前会话所属模式」的消息列表；该模式正显示时同步加入对话区。

        before_footer：本轮的页脚（重新生成 / 删除）正位于列表末尾时插到它前面，
        让页脚始终停在整轮最后（回复 → 执行结果 → 脚本输出 → 页脚）。"""
        mode = self._conv_mode()
        lst = self._conv_widgets(mode)
        footer = getattr(self, "_turn_footer_row", None)
        if before_footer and footer is not None and footer in lst:
            self._insert_widget(w, mode, lst.index(footer))
            return
        lst.append(w)
        if mode == self._agent_mode:
            self.chat.add_message(w)
            self.chat.show_empty(False)
            self._refresh_recent_list()  # 当前会话从空变为有内容 / 首条提问变了

    def _remove_widget_anywhere(self, w: QWidget) -> None:
        for lst in self._convs.values():
            if w in lst:
                lst.remove(w)
        if w is getattr(self, "_turn_footer_row", None):
            self._turn_footer_row = None
        self.chat.remove_message(w)

    def _insert_widget(self, w: QWidget, mode: str, index: int) -> None:
        """按位置插入某模式的消息列表（重新生成：新回复放回原位置）。"""
        lst = self._conv_widgets(mode)
        lst.insert(max(0, min(index, len(lst))), w)
        if mode == self._agent_mode:
            self.chat.insert_message(index, w)
            self.chat.show_empty(False)

    def _flush(self) -> None:
        self.chat.scroll_to_bottom()
        # 阻塞操作（脚本执行）前让刚加入的系统提示先绘制出来
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def _append_user(self, text: str, images: Optional[List[str]] = None) -> UserMessage:
        msg = UserMessage(text, images=images)
        msg.copy_requested.connect(lambda m=msg: self._on_copy_user(m))
        msg.edit_requested.connect(lambda m=msg: self._on_edit_user(m))
        msg.delete_requested.connect(lambda m=msg: self._on_delete_user(m))
        msg.edit_submit_requested.connect(lambda t, m=msg: self._on_edit_submit(m, t))
        msg.edit_cancel_requested.connect(lambda m=msg: self._on_edit_cancel(m))
        msg.edit_mention_requested.connect(self._show_mention_menu)   # 编辑框里「@」选标注模型
        self._turn_footer_row = None   # 新一轮开始：上一轮的页脚不再承接记录
        self._add_widget(_Row(msg, align_right=True, ratio=0.72, bottom=6))
        return msg

    # ---- 用户消息操作条：复制 / 编辑 / 删除 ----
    def _on_copy_user(self, msg: UserMessage) -> None:
        QApplication.clipboard().setText(msg.text())
        self.show_toast("已复制到剪贴板", kind="success")

    def _set_user_row_wide(self, msg: UserMessage, wide: bool) -> None:
        """编辑态把该行放宽（输入卡片需要更多宽度），退出恢复气泡宽度比例。"""
        row = msg.parentWidget()
        if isinstance(row, _Row):
            row._ratio = 0.95 if wide else 0.72
            self.chat.reapply_widths()

    def _on_edit_user(self, msg: UserMessage) -> None:
        """进入原位编辑：气泡换成输入卡片，提交后清掉旧回复并重新发送。"""
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再编辑", kind="warn")
            return
        msg.start_editing()
        self._set_user_row_wide(msg, True)
        # 停留在正在编辑的这条消息上（已可见则不滚动），不滚到底部
        self.chat.keep_editing_in_view(msg.parentWidget())

    def _on_edit_cancel(self, msg: UserMessage) -> None:
        msg.stop_editing()
        self._set_user_row_wide(msg, False)

    def _on_edit_submit(self, msg: UserMessage, text: str) -> None:
        if not text:
            self.show_toast("内容不能为空", kind="warn")
            return
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再发送", kind="warn")
            return
        row, mode, _idx = self._locate_content(msg)
        if row is None:
            msg.stop_editing()
            return
        if mode == "create":
            self._on_edit_submit_media(msg, text, mode, row)
            return
        # 编辑框里仍保留「@模型」chip 才继续沿用指定的模型；用户删掉了 chip 即视为不再指定
        model = getattr(msg, "edit_model", lambda: None)()
        turn = self._prepare_turn_content(text + self._doc_blocks(getattr(msg, "_user_docs", None) or []),
                                          model=model)
        if turn is None:
            return   # 未就绪提示已弹出，保持编辑态让用户处理
        user_content, system_prompt = turn

        # 清掉这条提问的旧回复与相关系统提示，并从历史撤掉旧的一轮
        removed_ai = self._remove_turn_after(mode, row)
        if self._current_ai in removed_ai:
            self._current_ai = None
        self._pop_turn_by_user(self._history_of(mode), getattr(msg, "_user_content", None))

        # 原位更新提问并退出编辑态；新回复插回提问之后
        msg.set_text(text)
        msg._user_content = user_content
        msg._user_model = model
        msg.stop_editing()
        self._set_user_row_wide(msg, False)
        insert_at = self._convs[mode].index(row) + 1
        self._regenerate_insert = (mode, insert_at)
        self._last_sent_prompt = text
        self._current_ai = None
        self._streaming_active = False
        self._stream_buffer = ""
        self._work_stream_active = False
        self._set_chat_busy(True)
        self.btn_execute.setEnabled(False)
        # 编辑提问后重新发送：沿用这条提问原本附带的图片
        self._launch_turn(user_content, system_prompt, mode,
                          images=getattr(msg, "_user_images", None))
        self._flush()

    def _locate_content(self, content: QWidget):
        """找到某条消息内容所在的行与模式：(row, mode, index)。"""
        for m in _MODES:
            for i, w in enumerate(self._convs[m]):
                if getattr(w, "content", None) is content:
                    return w, m, i
        return None, None, -1

    def _remove_turn_after(self, mode: str, row: QWidget) -> list:
        """删除 row 之后、下一条用户消息之前的全部行（系统提示 / 回复）；返回被删的回复。"""
        lst = self._convs[mode]
        start = lst.index(row) + 1
        end = start
        removed_ai = []
        while end < len(lst):
            content = getattr(lst[end], "content", None)
            if isinstance(content, UserMessage):
                break
            if isinstance(content, AiMessage):
                removed_ai.append(content)
            end += 1
        for w in lst[start:end]:
            self._remove_widget_anywhere(w)
            w.deleteLater()
        self._forget_media_cards(lst[start:end])
        return removed_ai

    def _forget_media_cards(self, rows: Sequence[QWidget]) -> None:
        """被移除的行里若含正在生成的结果卡，清掉引用（它的线程回调随后到达时不再碰界面）。"""
        card = getattr(self, "_media_card", None)
        if card is not None and any(getattr(w, "_media_card", None) is card for w in rows):
            self._media_card = None

    def _on_delete_user(self, msg: UserMessage) -> None:
        """删除这条提问：连同它的回复、前后相关的系统提示，以及历史里的这一轮。"""
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再删除", kind="warn")
            return
        row, mode, _idx = self._locate_content(msg)
        if row is None:
            return
        removed_ai = self._remove_turn_after(mode, row)
        self._remove_widget_anywhere(row)
        row.deleteLater()
        if self._current_ai in removed_ai:
            self._current_ai = None
        self._pop_turn_by_user(self._history_of(mode), getattr(msg, "_user_content", None))
        if mode == "work":
            self._restore_last_script(mode)
        if mode == self._agent_mode and not self._convs[mode]:
            self.chat.show_empty(True)
        if mode == self._agent_mode:
            self._refresh_recent_list()
        self.show_toast("已删除这条提问及其回复", kind="success")

    @staticmethod
    def _pop_turn_by_user(hist: list, user_content: Optional[str]) -> None:
        """按提问内容从历史里撤掉这一轮（user + 其后的 assistant）。"""
        if not user_content:
            return
        for i in range(len(hist) - 1, -1, -1):
            if hist[i].get("role") == "user" and hist[i].get("content") == user_content:
                del hist[i]
                if i < len(hist) and hist[i].get("role") == "assistant":
                    del hist[i]
                return

    def _turn_card(self) -> Optional[AiMessage]:
        """当前轮的统一结果卡（_current_ai 且确在当前显示模式的会话里）；无则 None。"""
        ai = self._current_ai
        if ai is None:
            return None
        row, mode, _idx = self._locate_ai(ai)
        if row is None or mode != self._conv_mode():
            return None
        return ai

    def _append_system(self, text: str, kind: Optional[str] = None,
                       *, footer_after: bool = True) -> None:
        """系统提示行。footer_after=True 表示它属于当前这轮（执行结果等），优先收进
        该轮统一结果卡（执行记录=弱化步骤行、备份摘要=底部信息行），不再散落独立绿字；
        无结果卡时退回独立提示行。回退 / 清除备份这类与某条回复无关的提示传 False，
        直接追加到最底下。"""
        text = (text or "").strip()
        if not text:
            return
        if kind is None:
            if "失败" in text or "异常" in text:
                kind = "error"
            elif text.startswith("执行成功") or "已回退" in text or "已清除" in text:
                kind = "success"
            else:
                kind = "info"
        if footer_after:
            card = self._turn_card()
            if card is not None:
                if text.startswith("已备份"):
                    card.add_info(text)
                else:
                    card.add_step(text, kind)
                if self._conv_mode() == self._agent_mode:
                    self.chat.scroll_to_bottom()
                return
        self._add_widget(_Row(SystemNote(text, kind), ratio=1.0, bottom=10),
                         before_footer=footer_after)

    def _append_output(self, text: str) -> None:
        card = self._turn_card()
        if card is not None:
            self._connect_card(card.add_code_block(text.rstrip("\n"), mode="output"))
            if self._conv_mode() == self._agent_mode:
                self.chat.scroll_to_bottom()
            return
        ai = AiMessage("")
        self._connect_card(ai.add_code_block(text.rstrip("\n"), mode="output"))
        self._add_widget(_Row(ai, ratio=0.88, bottom=14), before_footer=True)

    def _connect_card(self, card: ScriptCard) -> None:
        card.execute_requested.connect(self._execute_card_script)
        card.save_requested.connect(lambda s: self._save_skill(script=s))
        card.copy_clicked.connect(lambda: self.show_toast("已复制到剪贴板", kind="success"))

    def _append_ai(self, text: str, script: Optional[str] = None, status: str = "已完成",
                   state: str = "ok") -> AiMessage:
        ai = AiMessage(status, state)
        ai.set_body(text or "")
        if script and script.strip():
            self._connect_card(ai.add_code_block(script, mode="script"))
        self._add_widget(_Row(ai, ratio=0.88, bottom=6), before_footer=True)
        return ai

    def _append_for_conv(self, role: str, text: str) -> None:
        """旧接口兼容：按角色分发到对应组件。"""
        role = (role or "").strip(":：")
        if role == "你":
            self._append_user(text)
        elif role == "Agent":
            if self._current_ai is not None:
                self._current_ai.set_body(text)
            else:
                self._current_ai = self._append_ai(text)
        elif role == "脚本输出":
            self._append_output(text)
        else:
            self._append_system(text)

    def _execute_card_script(self, script: str) -> None:
        self._last_script = script
        self._do_execute_script(require_confirm=False)

    # ================= 模式 / 会话 =================
    def _conv_mode(self) -> str:
        """当前会话所属模式（后台进行中的会话也归属其发起模式）。"""
        return self._active_conv_mode or self._agent_mode

    def _switch_agent_mode(self, mode: str) -> None:
        if mode not in _MODES or self._agent_mode == mode:
            return
        self._agent_mode = mode
        self.set_mode(mode)
        self._apply_empty_texts(mode)
        self._refresh_model_menu()   # 模型菜单按模式区分：Work / Chat 列对话模型，创作列图像模型
        self.chat.set_messages(self._convs[mode])
        self.chat.show_empty(not self._convs[mode])
        self._refresh_recent_list()  # 首位高亮的「当前会话」随模式切换
        if self._active_conv_mode is None:
            self._pending_user_message = ""

    def _apply_empty_texts(self, mode: str) -> None:
        empty = getattr(self, "empty", None)
        fn = getattr(empty, "set_texts", None)
        if callable(fn):
            fn(*_EMPTY_TEXTS.get(mode, _EMPTY_TEXTS["work"]))

    @property
    def _chat_history(self):
        return self._history_of(self._conv_mode())

    def _history_of(self, mode: Optional[str]) -> List[Dict[str, str]]:
        """某模式的对话历史列表（返回的是当前绑定的那个列表对象本身）。"""
        mode = mode or self._conv_mode()
        if mode == "chat":
            return self._chat_history_chat
        if mode == "create":
            return self._chat_history_create
        return self._chat_history_work

    def _new_session(self) -> None:
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再新建会话", kind="warn")
            return
        archived = self._archive_mode(self._agent_mode)
        self.show_toast("已归档当前会话，开始新会话" if archived else "已经是新会话", kind="success" if archived else "info")

    def _archive_mode(self, mode: str) -> bool:
        """把某模式的当前对话归档到「最近」；空对话不归档。"""
        widgets = self._convs[mode]
        if not widgets:
            return False
        title = self._conv_title(widgets) or "未命名会话"
        hist = list(self._history_of(mode))
        self._sessions.insert(0, {"title": title, "mode": mode, "widgets": widgets,
                                  "history": hist})
        self._convs[mode] = []
        self._history_of(mode)[:] = []
        if mode == self._agent_mode:
            self.chat.set_messages([])
            self.chat.show_empty(True)
        if mode == "work":
            self._last_script = None
            self._last_reply = ""
            self._repair_guard_script = None
            self._current_ai = None
            self._update_execute_button()
        self._refresh_recent_list()
        return True

    @staticmethod
    def _conv_title(widgets: List[QWidget]) -> str:
        """会话标题取第一条提问的首行；没有提问的会话返回空串。"""
        for w in widgets:
            content = getattr(w, "content", None)
            if isinstance(content, (UserBubble, UserMessage)):
                return content.text().strip().split("\n")[0][:36]
        return ""

    def _recent_active_index(self) -> int:
        """当前显示的会话在「最近」列表里的行号；当前会话为空（或没有提问）时返回 -1。"""
        active = self._convs.get(self._agent_mode, [])
        return 0 if self._conv_title(active) else -1

    def _other_in_progress(self) -> List[str]:
        """其他模式下正在进行的会话（有提问才算），按固定顺序排列，对应「最近」里当前会话之后的几行。"""
        return [m for m in _MODES
                if m != self._agent_mode and self._conv_title(self._convs.get(m, []))]

    def _refresh_recent_list(self) -> None:
        """「最近」= 当前正在显示的会话（首位、高亮）+ 其他模式正在进行的会话 + 已归档会话。

        当前会话不再从列表里消失，否则点开一条后列表少一行，看起来像两条会话被合并了。"""
        rows = []
        cur = self._recent_active_index()
        if cur >= 0:
            active = self._convs[self._agent_mode]
            rows.append((self._conv_title(active), self._session_tip(self._agent_mode, len(active), True)))
        for m in self._other_in_progress():
            rows.append((self._conv_title(self._convs[m]),
                         self._session_tip(m, len(self._convs[m]), False)))
        rows.extend(
            (self._conv_title(s["widgets"]) or "未命名会话", self._session_tip(s["mode"], len(s["widgets"]), False))
            for s in self._sessions
        )
        self.set_recent_sessions(rows, current_index=cur)

    @staticmethod
    def _session_tip(mode: str, count: int, current: bool) -> str:
        tip = f"{_MODE_LABELS.get(mode, mode)} 会话 · {count} 条消息"
        return tip + " · 当前会话" if current else tip

    def _open_recent(self, index: int) -> None:
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再切换会话", kind="warn")
            return
        if index < 0:
            return
        if self._recent_active_index() >= 0:
            if index == 0:
                return  # 点的就是当前会话
            index -= 1
        others = self._other_in_progress()
        if index < len(others):
            # 其他模式正在进行的会话：直接切过去，两个模式的会话都保持进行中。
            # 不要归档——旧写法把三个模式的会话全部归档，之后按模式切换就只剩空会话，
            # 只能再点会话记录恢复（用户反馈「切换模式只看到某一个模式的会话」）。
            self._switch_agent_mode(others[index])
            return
        index -= len(others)
        if index >= len(self._sessions):
            return
        session = self._sessions[index]
        mode = session["mode"]
        # 只归档「目标模式」里正在进行的会话（同模式换会话时腾位置）；
        # 当前模式与其他模式的进行中会话保持原样，模式切换时仍能看到。
        self._archive_mode(mode)
        idx = next((i for i, s in enumerate(self._sessions) if s is session), -1)
        if idx < 0:
            return
        self._sessions.pop(idx)
        if mode != self._agent_mode:
            self._agent_mode = mode
            self.set_mode(mode)
            self._apply_empty_texts(mode)
            self._refresh_model_menu()
        self._convs[mode] = session["widgets"]
        self._history_of(mode)[:] = list(session["history"])
        self._current_ai = None
        self._restore_last_script(mode)
        self.chat.set_messages(session["widgets"])
        self.chat.show_empty(False)
        self._refresh_recent_list()

    def _restore_last_script(self, mode: str) -> None:
        script = None
        for w in reversed(self._convs[mode]):
            content = getattr(w, "content", None)
            if isinstance(content, AiMessage):
                for card in content.findChildren(ScriptCard):
                    if card._mode == "script":
                        script = card.code_text()
            if script:
                break
        self._last_script = script
        self._repair_guard_script = None
        self._update_execute_button()

    # ================= 作用范围 =================
    def _scope_display_label(self, scope: str) -> str:
        return {"current": "当前", "all": "目录全部", "external": "外部目录"}.get(scope, str(scope))

    def _executor_scope(self, scope: str) -> str:
        """脚本执行器 scope：外部目录与目录全部等价。"""
        return "all" if scope == "external" else scope

    def _should_sync_main_ui(self) -> bool:
        return self._scope != "external"

    def _get_main_root_folder(self) -> Optional[str]:
        pw = self._parent_window
        if pw is not None and hasattr(pw, "get_agent_root_folder"):
            root = pw.get_agent_root_folder()
            if root and os.path.isdir(root):
                return os.path.normpath(root)
        root = getattr(pw, "root_folder", None) if pw else None
        if root and os.path.isdir(root):
            return os.path.normpath(root)
        return None

    def _get_root_folder(self) -> Optional[str]:
        if self._scope == "external":
            if self._external_root_folder and os.path.isdir(self._external_root_folder):
                return self._external_root_folder
            return None
        return self._get_main_root_folder()

    def _get_scope_files(self, scope: str) -> list:
        if scope == "external":
            root = self._external_root_folder
            if root and os.path.isdir(root):
                return load_directory_json_files(root)
            return []
        return self._get_files(scope)

    def _describe_current_scope(self) -> str:
        scope = self._scope
        label = self._scope_display_label(scope)
        root = self._get_root_folder()
        lines = [f"当前作用范围: {label}"]
        if scope == "external":
            lines.append(f"外部目录: {root}" if root else "尚未选择外部目录，请点击文件夹按钮选择")
        elif scope == "current":
            lines.append(f"root_folder: {root}" if root else "请先在主界面「打开目录」，或在标注模式下打开图片")
            pw = self._parent_window
            if pw is not None and getattr(pw, "label_annotation_mode", False):
                jp = pw._get_agent_current_json_path() if hasattr(pw, "_get_agent_current_json_path") else None
                if jp:
                    lines.append(f"标注模式当前 JSON: {jp}")
                lines.append("仅处理当前显示图片的 JSON 及关联图片")
                if self._auto_attach:
                    lines.append("当前图片会自动以图片形式发给模型（＋ 菜单可关闭）")
            else:
                lines.append("当前未打开图片：请先在主界面「打开目录」")
        else:
            lines.append(f"root_folder: {root}" if root else "请先在主界面「打开目录」")
            lines.append("处理该目录下全部 JSON、图片与子文件夹")
        return "\n".join(lines)

    def _restore_scope(self) -> str:
        """启动时恢复上次选择的作用范围。

        外部目录范围只在记录的目录仍存在时恢复（目录被删 / 换机器则回退「目录全部」）；
        其它非法值一律回退「目录全部」。"""
        try:
            scope = str(self._qsettings.value(self._KEY_SCOPE, "all") or "").strip().lower()
        except Exception:
            scope = "all"
        if scope not in self._SCOPE_KEYS:
            return "all"
        if scope == "external":
            try:
                ext = str(self._qsettings.value(self._KEY_EXTERNAL_DIR, "") or "").strip()
            except Exception:
                ext = ""
            if ext and os.path.isdir(ext):
                self._external_root_folder = os.path.normpath(ext)
            else:
                return "all"
        return scope

    def _read_bool_setting(self, key: str, default: bool) -> bool:
        """读取布尔型 QSettings；兼容返回 bool / 数值 / 字符串的情况。"""
        try:
            raw = self._qsettings.value(key, default)
        except Exception:
            return default
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return bool(raw)
        return str(raw).strip().lower() not in ("false", "0", "no", "off")

    def _read_auto_execute(self) -> bool:
        """读取「生成脚本后自动执行」开关，默认开启。"""
        return self._read_bool_setting(self._KEY_AUTO_EXECUTE, True)

    def _on_auto_execute_changed(self, on: bool) -> None:
        self._auto_execute = bool(on)
        try:
            self._qsettings.setValue(self._KEY_AUTO_EXECUTE, bool(on))
        except Exception:
            pass
        self.show_toast("生成脚本后自动执行：开" if on else "生成脚本后自动执行：关")

    def _on_auto_attach_changed(self, on: bool) -> None:
        self._auto_attach = bool(on)
        try:
            self._qsettings.setValue(self._KEY_AUTO_ATTACH, bool(on))
        except Exception:
            pass
        self.show_toast("自动附带当前图片：开" if on else "自动附带当前图片：关")

    def _on_kb_lookup_changed(self, on: bool) -> None:
        self._kb_lookup = bool(on)
        try:
            self._qsettings.setValue(self._KEY_KB_LOOKUP, bool(on))
        except Exception:
            pass
        if on:
            detail = ""
            try:
                import agent_kb  # 延迟导入：卫星模块
                st = agent_kb.index_info()
                if st.get("error"):
                    detail = f"（{st['error']}）"
                elif st.get("blocks"):
                    detail = f"（已索引 {st['blocks']} 条）"
            except Exception:
                pass
            self.show_toast("回答时参考工具手册：开" + detail)
        else:
            self.show_toast("回答时参考工具手册：关")

    def _current_scope_images(self) -> List[str]:
        """作用范围「当前」时当前样本的图片绝对路径（按 JSON 的 imagePath / imageFullPath 解析）。"""
        if self._scope != "current":
            return []
        out: List[str] = []
        for item in self._get_scope_files("current"):
            if not isinstance(item, dict) or not item.get("path"):
                continue
            data = item.get("data")
            if not isinstance(data, dict):
                continue
            for key in ("imagePath", "absoluteImagePath"):
                rel = str(data.get(key) or "").strip()
                if not rel:
                    continue
                cand = os.path.normpath(os.path.join(os.path.dirname(item["path"]), rel))
                if is_image_path(cand) and os.path.isfile(cand):
                    out.append(cand)
                    break
        return sorted(set(out))

    def _auto_turn_images(self, mode: str, images: Optional[List[str]]) -> List[str]:
        """本轮要自动附带的当前图片：仅 Work 模式 + 作用范围「当前」+ 开关开启，且不与用户已附带的重复。"""
        if mode == "chat" or not self._auto_attach or self._scope != "current":
            return []
        have = {os.path.normcase(os.path.normpath(p)) for p in (images or []) if p}
        return [p for p in self._current_scope_images()
                if os.path.normcase(p) not in have]

    @staticmethod
    def _attach_hint(scope: str, auto_images: List[str]) -> str:
        """告诉模型本轮能否看到图片、以及脚本里应引用的绝对路径。"""
        if scope == "current":
            if auto_images:
                return (
                    "当前样本图片已随本条消息以图片形式发给你（可直接查看画面）。"
                    "脚本中引用该图片请使用以下绝对路径（或 list_all_image_paths()）：\n"
                    + "\n".join(f"- {p}" for p in auto_images)
                )
            return ("当前样本没有可读取的图片文件，你看不到画面；"
                    "需要看图时请让用户在输入框粘贴截图。")
        return ("本作用范围图片数量较多，未自动附带给模型；需要查看某张图片时，"
                "请让用户粘贴截图，或把作用范围切换为「当前」后提问。")

    # ---- 标注工具（与「AI 标注」面板联动） ----
    def _agent_tools(self) -> Dict[str, Any]:
        """注入脚本命名空间的工具函数；主窗口未提供对应能力时给出明确错误。"""
        pw = self._parent_window

        def run_detection(image_path, conf=None, iou=None, classes=None, model=None):
            fn = getattr(pw, "_agent_tool_run_detection", None) if pw is not None else None
            if fn is None:
                raise RuntimeError("当前主窗口不支持检测工具（run_detection）")
            return fn(image_path, conf=conf, iou=iou, classes=classes, model=model)

        def list_models():
            fn = getattr(pw, "_agent_tool_list_models", None) if pw is not None else None
            if fn is None:
                raise RuntimeError("当前主窗口不支持模型目录工具（list_models）")
            return fn()

        def load_model(key):
            fn = getattr(pw, "_agent_tool_load_model", None) if pw is not None else None
            if fn is None:
                raise RuntimeError("当前主窗口不支持模型加载工具（load_model）")
            return fn(key)

        return {"run_detection": run_detection, "list_models": list_models, "load_model": load_model}

    def _tools_hint(self) -> str:
        """上下文里的「可用工具」说明：模型目录（供选型）+ 当前已加载模型。"""
        pw = self._parent_window
        fn = getattr(pw, "_agent_tool_model_info", None) if pw is not None else None
        info = fn() if fn is not None else None
        lines = ["可用工具: run_detection(image_path, conf=None, iou=None, classes=None, model=None)、"
                 "list_models()、load_model(key)。需要图中目标的真实坐标时必须调用 run_detection。"]
        cur = info["title"] if info else None
        lines.append(f"当前已加载模型: {cur}" if cur else "当前未加载检测 / 分割模型（调用 run_detection 前需先 load_model 或让用户在面板选择）。")
        lst = getattr(pw, "_agent_tool_list_models", None) if pw is not None else None
        try:
            models = lst() if lst is not None else []
        except Exception:
            models = []
        if models:
            lines.append("模型目录（id | 名称 | 类型 | 输出 | 状态）:")
            for m in models:
                state = "已加载" if m.get("loaded") else ("可加载" if m.get("weights_present") else "权重未下载")
                lines.append(f"- {m.get('id')} | {m.get('title')} | {m.get('group')} | {'/'.join(m.get('output_modes') or [])} | {state}")
        return "\n".join(lines)

    def _on_dock_mode_changed(self, on: bool) -> None:
        self._dock_mode = bool(on)
        try:
            self._qsettings.setValue(self._KEY_DOCK_MODE, bool(on))
        except Exception:
            pass
        if self._open and self.host.isVisible() and not self.maximized:
            # 用户主动切换：不做位置过渡动画，沿用胶囊开合的淡入淡出——
            # 先 150ms 整窗淡出，淡到 0 后按新模式直接换位（画布同时让位、图片重新自适应），
            # 再 180ms 淡入。淡入/淡出被打断（再次切换 / 胶囊收起）时 _fade_to 会停掉上一段动画，
            # 新的 on_done 会按最新模式重新摆放，不会停在错误的位置上。
            # 放大状态下两种模式的位置完全相同，切换只记录模式、不做淡入淡出（还原时才体现）。
            def _swap():
                self._apply_window_geometry()
                self.raise_overlay()
                self._fade_to(1.0, 180)
            self._fade_to(0.0, 150, on_done=_swap)
        else:
            self._apply_window_geometry()

    def _persist_scope(self) -> None:
        """记住当前作用范围（及外部目录路径），下次启动沿用。"""
        try:
            self._qsettings.setValue(self._KEY_SCOPE, self._scope)
            if self._scope == "external" and self._external_root_folder:
                self._qsettings.setValue(self._KEY_EXTERNAL_DIR, self._external_root_folder)
        except Exception:
            pass

    def _apply_scope_ui(self) -> None:
        scope = self._scope
        self.set_scope_options(_SCOPE_OPTIONS, scope)
        self.set_scope_label(self._scope_display_label(scope), tip=self._describe_current_scope())
        self.btn_folder.setVisible(scope == "external")
        if self._external_root_folder:
            self.btn_folder.setToolTip(
                f"外部目录: {self._external_root_folder}\n点击可切换其它目录")
        else:
            self.btn_folder.setToolTip("选择外部目录")

    def _request_scope(self, key: str) -> None:
        if key not in self._SCOPE_KEYS:
            return
        prev = self._scope
        if key == "external":
            # 与方案稿一致：选「外部目录…」立即弹目录选择；取消则保持原范围
            valid = self._external_root_folder and os.path.isdir(self._external_root_folder)
            if not valid:
                if not self._pick_external_folder(notify=True):
                    self._apply_scope_ui()
                    return
                return
        self._scope = key
        self._apply_scope_ui()
        self._persist_scope()
        if self._scope != prev:
            self.show_toast(f"作用范围：{self._scope_display_label(self._scope)}")

    def _pick_external_folder(self, *, notify: bool = True) -> bool:
        """弹出目录选择；成功则更新外部 root_folder（并切到外部目录范围）。"""
        start = self._external_root_folder or self._get_main_root_folder() or ""
        folder = QFileDialog.getExistingDirectory(self._dialog_parent(), "选择外部目录", start)
        if not folder:
            return bool(self._external_root_folder and os.path.isdir(self._external_root_folder))
        self._external_root_folder = os.path.normpath(folder)
        self._scope = "external"
        self._apply_scope_ui()
        self._persist_scope()
        if notify:
            self.show_toast(f"外部目录：{self._external_root_folder}", 3200)
        return True

    # ================= 模型切换（多提供商） =================
    def _refresh_model_menu(self) -> None:
        """重建模型菜单：Work / Chat 只列对话模型，创作列图像与视频模型（各自记忆当前选择）。"""
        providers = load_providers()
        create = self._agent_mode == "create"
        pid, mid = load_media_active(providers) if create else load_active(providers)
        # 只列已配置（已保存密钥）的提供商；未配置的目录项不出现在菜单里
        configured = [p for p in providers if provider_key_exists(p["id"])]
        if create:
            # 视频 / 图像模型混排：视频模型的显示名后加类型标注，便于区分。
            # 菜单渲染会把显示名再包一层括号（「ID  (显示名)」），所以这里只加「 · 视频」，
            # 不要再写成「（视频）」——否则菜单里显示成双重括号
            def _media_entries(p: dict) -> List[Tuple[str, str]]:
                out: List[Tuple[str, str]] = []
                for m in models_of(p, KIND_IMAGE) + models_of(p, KIND_VIDEO):
                    name = m.get("name", "")
                    if model_kind(m) == KIND_VIDEO:
                        name = f"{name} · 视频" if name else "视频"
                    out.append((m["id"], name))
                return out

            groups = [
                (p["id"], p["name"], _media_entries(p), p.get("base_url", ""))
                for p in configured
            ]
        else:
            groups = [
                (p["id"], p["name"], [(m["id"], m.get("name", "")) for m in models_of(p, KIND_CHAT)],
                 p.get("base_url", ""))
                for p in configured
            ]
        self.set_model_groups(
            groups, pid, mid,
            empty_hint="尚未配置图像 / 视频模型" if create else "尚未配置模型提供商")
        self._sync_model_label(pid, mid)

    def _sync_model_label(self, pid: str, mid: str) -> None:
        providers = load_providers()
        p = find_provider(providers, pid)
        model = next((m for m in (p or {}).get("models", []) if m["id"] == mid), None)
        disp = (model or {}).get("name") or mid
        self.set_model_name(disp, (p or {}).get("name", ""))
        if self._agent_mode == "create":
            # 模型类型决定「张数 / 时长」按钮与输入框占位文字
            self.set_media_kind(model_kind(model) if model else "image")

    def _apply_active_credentials(self) -> bool:
        """按存储中的「当前提供商 + 模型」刷新 _settings（所有 worker 的取值口）。"""
        api_url, model, api_key = active_credentials(load_providers())
        self._settings["api_url"] = api_url
        self._settings["api_key"] = api_key
        self._settings["model"] = model
        return bool(api_key and model and api_url)

    def _select_model(self, pid: str, mid: str) -> None:
        pid, mid = (pid or "").strip(), (mid or "").strip()
        if not pid or not mid or not provider_key_exists(pid):
            return   # 未配置密钥的提供商不进入生效配置
        if self._agent_mode == "create":
            # 创作模式：记忆的是图像 / 视频模型，与对话模型的生效配置互不影响
            save_media_active(pid, mid)
            self._refresh_model_menu()
            self.show_toast(f"已切换{'视频' if self._media_model_is_video(mid) else '图像'}模型：{mid}（立即生效）")
            return
        cur_pid, cur_mid = load_active(load_providers())
        if (pid, mid) == (cur_pid, cur_mid) and self._settings.get("api_key"):
            return
        save_active(pid, mid)
        self._apply_active_credentials()
        self._refresh_model_menu()
        if not self._settings.get("api_key"):
            self.show_toast("该提供商尚未填写 API 密钥，请在「API 设置…」中补充", 3200)
            return
        self.show_toast(f"已切换模型：{mid}（立即生效）")

    def _show_about(self) -> None:
        _show_message_box(
            self._dialog_parent(),
            QMessageBox.Icon.Information,
            "关于 Label Agent",
            "Label Agent：用自然语言批量修改 LabelMe JSON、调用脚本。\n\n"
            "· Work 模式：模型生成 Python 脚本，执行前自动备份，可一键回退\n"
            "· Chat 模式：纯对话，代码块单独成卡可复制\n"
            "· Create 模式：描述画面直接生成图片或视频，可带参考图（图生图 / 图生视频首帧），结果保存在 turbolabel_data/agent_media\n"
            "· Ctrl+Enter 发送；模型返回脚本后自动执行，可用「回退」恢复\n"
            "· 画布底部「AI 助理」胶囊按钮展开 / 收起本窗口",
        )

    # ================= 脚本 =================
    def _refresh_skill_count(self) -> None:
        try:
            self.set_skill_count(len(load_skills()))
        except Exception:
            self.set_skill_count("")

    # ================= 发送 / 流式 =================
    def _send_message(self) -> None:
        if self._agent_mode == "create":
            self._send_create_message()   # 创作：不经过对话模型，直接调用图像 / 视频生成接口
            return
        prompt = self.input_edit.text_with_mentions().strip()   # 「@模型」chip 以 @[显示名] 呈现
        model = self.input_edit.selected_model()                 # 用户本条消息 @ 指定的标注模型 (id, 显示名)
        attachments = self.pending_images()          # 附件条里图片 + 文档混排
        images = [p for p in attachments if is_image_path(p)]
        docs = [p for p in attachments if p not in images]
        if not prompt and not attachments:
            _show_message_box(
                self._dialog_parent(), QMessageBox.Icon.Warning, "提示", "请输入需求"
            )
            return
        if not self._settings.get("api_key"):
            _show_message_box(
                self._dialog_parent(),
                QMessageBox.Icon.Warning,
                "提示",
                "请先在输入框右下角「模型名 ⌄ → 管理模型提供商…」配置 API Key 和模型",
            )
            return

        # 只发图片没写字：给模型一个明确的文字说明（content 数组里 text 放在最前）
        model_prompt = prompt or "（用户发送了图片，未附加文字说明）"
        # 文档附件：读取文本内容（文本 / Word / PDF）以附件块形式随消息发给模型
        model_prompt += self._doc_blocks(docs)
        turn = self._prepare_turn_content(model_prompt, model=model)
        if turn is None:
            return
        user_content, system_prompt = turn

        self._last_sent_prompt = prompt
        self._last_sent_model = model          # 发送失败回填时把 @[显示名] 还原为 chip
        self._last_sent_images = list(attachments)   # 发送失败回填：图片 + 文档一起恢复到附件条
        self._active_conv_mode = self._agent_mode
        self._current_ai = None
        user_msg = self._append_user(prompt, images=attachments)
        user_msg._user_model = model           # 编辑重发：文本里仍含 @[显示名] 时继续沿用
        self.input_edit.clear()
        self.clear_pending_images()
        self._streaming_active = False
        self._stream_buffer = ""
        self._work_stream_active = False
        self._set_chat_busy(True)
        self.btn_execute.setEnabled(False)
        self._flush()

        user_msg._user_content = user_content   # 删除提问时据此从历史里撤掉这一轮
        user_msg._user_images = list(images)    # 重新生成沿用：只含图片，文档内容已在 user_content 文本里
        user_msg._user_docs = list(docs)        # 编辑重发：按原附件重新读取内容
        self._pending_user_message = user_content
        self._launch_turn(user_content, system_prompt, self._agent_mode, images=images)

    @staticmethod
    def _doc_blocks(docs: List[str]) -> str:
        """把文档附件转成随消息发送的【附件】文本块；读不出内容的只告知文件名、大小与原因。"""
        if not docs:
            return ""
        from llm_agent_client import read_attachment_text
        parts: List[str] = []
        for p in docs:
            name = os.path.basename(p)
            try:
                text, note = read_attachment_text(p)
            except Exception as e:
                text, note = None, f"读取失败：{e}"
            if text is None:
                parts.append(f"\n\n【附件：{name}】\n（{note}，模型无法读取其内容，仅知文件名）\n")
            else:
                parts.append(f"\n\n【附件：{name}】{note}\n{text}\n")
        return "".join(parts)

    def _prepare_turn_content(self, prompt: str, model: Optional[Tuple[str, str]] = None):
        """按当前模式组装发给模型的 user 内容与系统提示；作用范围未就绪时弹提示并返回 None。

        model: 用户在输入框用「@」指定的标注模型 (id, 显示名)，仅 Work 模式写进上下文作为硬约束；
        指令随 user_content 进入历史，因此「重新生成」自然沿用，无需另行记录。
        """
        is_chat = self._agent_mode == "chat"
        if is_chat:
            # Chat 模式：直接提问即可，工具手册检索块随 user 内容附上（「重新生成」沿用）
            kb = self._kb_reference(prompt, force=True)
            if kb:
                prompt = prompt + "\n\n" + kb
            return prompt, CHAT_SYSTEM_PROMPT
        scope = self._scope
        files = self._get_scope_files(scope)
        if not self._agent_scope_ready(scope, files):
            _show_message_box(
                self._dialog_parent(),
                QMessageBox.Icon.Warning,
                "提示",
                self._agent_scope_not_ready_message(),
            )
            return None
        context = self._build_context_summary(files, scope=scope)
        # 告诉模型本轮是否附带了当前图片及其绝对路径（重新生成时会在 _launch_turn 重新解析图片）
        context += "\n\n" + self._attach_hint(scope, self._auto_turn_images(self._agent_mode, None))
        context += "\n" + self._tools_hint()
        if model:
            context += "\n\n" + self._model_directive(model)
        # Work 模式只在问题明显是在问工具本身时附工具手册，避免挤占脚本生成的上下文
        kb = self._kb_reference(prompt, force=False)
        if kb:
            context += "\n\n" + kb
        return self._format_user_message(prompt, context), AGENT_SYSTEM_PROMPT

    def _kb_reference(self, prompt: str, force: bool) -> str:
        """按问题检索工具手册（docs/知识库），返回附给模型的参考块；开关关闭或与工具无关时返回空串。

        force=True：Chat 模式，凡是工具手册有命中的问题都注入；
        force=False：Work 模式，仅当问题像在问工具功能时才注入。
        """
        if not self._kb_lookup:
            return ""
        try:
            import agent_kb  # 延迟导入：卫星模块
            if not force and not agent_kb.is_tool_query(prompt):
                return ""
            return agent_kb.compose_reference(prompt)
        except Exception:
            # 工具手册检索任何失败都不影响正常对话
            return ""

    @staticmethod
    def _model_directive(model: Tuple[str, str]) -> str:
        """用户 @ 指定标注模型时追加到 Work 上下文的硬约束，覆盖模型的自主选型规则。"""
        mid, title = model
        return (
            f"【用户为本条消息指定标注模型】id=\"{mid}\"，名称「{title}」。\n"
            f"生成脚本时必须先 load_model(\"{mid}\")，run_detection 的 model 参数也必须传 \"{mid}\"；"
            "禁止按选型规则改用目录中的其他模型。若该模型权重未下载，不要换成其他模型，"
            "而是在回复里提示用户先到「AI 标注」面板下载。"
        )

    def _mention_model_catalog(self) -> List[Dict[str, Any]]:
        """输入框「@」候选目录：Work / Chat 为主窗口的标注模型 list_models()，创作为已配置的图像 / 视频模型。"""
        if self._agent_mode == "create":
            return self._media_model_catalog()
        pw = self._parent_window
        fn = getattr(pw, "_agent_tool_list_models", None) if pw is not None else None
        if fn is None:
            return []
        try:
            return list(fn() or [])
        except Exception:
            return []

    @staticmethod
    def _media_model_catalog() -> List[Dict[str, Any]]:
        """「@」候选的创作模型目录：已配置密钥的提供商下类型为「图像」「视频」的模型，按提供商分组。"""
        out: List[Dict[str, Any]] = []
        for p in load_providers():
            if not provider_key_exists(p["id"]):
                continue
            for m in models_of(p, KIND_IMAGE) + models_of(p, KIND_VIDEO):
                out.append({
                    "id": m["id"], "title": m.get("name") or m["id"], "group": p.get("name") or p["id"],
                    "state": "视频" if model_kind(m) == KIND_VIDEO else "图像", "media": True,
                })
        return out

    def _launch_turn(self, user_content: str, system_prompt: str, mode: str,
                     images: Optional[List[str]] = None) -> None:
        """发起一轮模型请求（发送与「重新生成」共用）；结果由 _on_chat_* 收尾。

        images: 本轮附带的图片路径，随 user 消息以多模态 content 发送，并在收尾时写入历史。
        """
        self._active_conv_mode = mode
        self._pending_user_message = user_content
        # 用户附带的图片写入历史；自动附带的当前图片只随本轮请求发送（切图后历史里不留旧画面）
        self._pending_turn_images = list(images or [])
        self._last_auto_images = self._auto_turn_images(mode, images)
        worker = _AgentChatWorker(
            self._settings["api_key"],
            self._settings["model"],
            self._settings["api_url"],
            user_content,
            self._chat_history,
            system_prompt=system_prompt,
            images=self._pending_turn_images + self._last_auto_images,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.chunk_received.connect(self._on_stream_chunk)
        _connect_to_main(worker.finished, lambda r: self._on_chat_finished(r, thread, worker), self)
        _connect_to_main(worker.stopped, lambda r: self._on_chat_stopped(r, thread, worker), self)
        _connect_to_main(worker.failed, lambda e: self._on_chat_failed(e, thread, worker), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._chat_thread = thread
        self._chat_worker = worker
        thread.start()

    def _stop_message(self) -> None:
        if not self._chat_thread or not self._chat_thread.isRunning():
            return
        if self._chat_worker:
            self._chat_worker.request_cancel()
        self._chat_thread.requestInterruption()
        # 创作：同步接口发出后无法中断，界面立即收尾；线程在当前请求返回后自行退出（结果丢弃）
        if isinstance(self._chat_worker, _MediaJobWorker) and self._chat_thread is not None \
                and self._chat_thread.isRunning():
            self._on_media_stopped(self._chat_thread)

    # ================= 创作：图像 / 视频生成 =================
    def _resolve_media_model(self, mid: str = "") -> Tuple[str, str, str, str, str]:
        """本条消息使用的图像 / 视频模型 → (基础地址, 模型, API Key, 提供商 ID, 提供商名称)。

        mid 为输入框「@」指定的模型：在已配置密钥的提供商里按 ID 查找；为空时取当前生效的创作模型。
        """
        providers = load_providers()
        if mid:
            for p in providers:
                if provider_key_exists(p["id"]) and any(
                        m["id"] == mid for m in models_of(p, KIND_IMAGE) + models_of(p, KIND_VIDEO)):
                    return media_credentials(providers, p["id"], mid)
            return "", "", "", "", ""
        return media_credentials(providers)

    @staticmethod
    def _media_model_is_video(mid: str) -> bool:
        """模型 ID 是否为「视频」类型（用于决定走图像还是视频流程）。"""
        for p in load_providers():
            for m in p.get("models", []):
                if m["id"] == mid:
                    return model_kind(m) == KIND_VIDEO
        return False

    def _no_image_model_box(self) -> None:
        _show_message_box(
            self._dialog_parent(), QMessageBox.Icon.Information, "尚未配置图像 / 视频模型",
            "请点击输入框右下角的「模型名 ⌄ → 管理模型提供商…」，\n"
            "为已配置的提供商添加一行模型，并把类型选为「图像」或「视频」。",
        )

    def _send_create_message(self) -> None:
        prompt = self.input_edit.text_with_mentions().strip()
        model = self.input_edit.selected_model()                 # 「@」指定的创作模型 (id, 显示名)
        refs = [p for p in self.pending_images() if is_image_path(p)]
        if not prompt:
            self.show_toast("请描述想要的画面", kind="warn")
            return
        base, mid, key, pid, _pname = self._resolve_media_model(model[0] if model else "")
        if not mid:
            self._no_image_model_box()
            return
        if not key:
            _show_message_box(
                self._dialog_parent(), QMessageBox.Icon.Warning, "提示",
                "该提供商尚未填写 API 密钥，请先在「模型名 ⌄ → 管理模型提供商…」中补充")
            return
        if self._media_model_is_video(mid):
            spec = {"kind": "video", "prompt": prompt, "model": mid, "pid": pid,
                    "ratio": self._media_ratio, "duration": self._media_duration, "refs": list(refs)}
        else:
            spec = {"kind": "image", "prompt": prompt, "model": mid, "pid": pid,
                    "ratio": self._media_ratio, "count": self._media_count, "refs": list(refs)}
        self._active_conv_mode = "create"
        self._current_ai = None
        self._turn_footer_row = None
        self._last_sent_prompt = prompt
        self._last_sent_model = model
        self._last_sent_images = list(refs)
        user_msg = self._append_user(prompt, images=refs)
        user_msg._user_model = model
        user_msg._media_spec = dict(spec)
        self.input_edit.clear()
        self.clear_pending_images()
        self._set_media_busy(True)
        self._launch_media(spec)
        self._flush()

    def _set_media_busy(self, busy: bool) -> None:
        """创作模式的忙态：发送键变停止、胶囊进入运行态；不显示「正在思考」行（结果卡自带状态）。"""
        self.set_send_busy(busy)
        self._set_running(busy)
        self.busy_changed.emit(busy)

    def _launch_media(self, spec: dict, insert_at: Optional[Tuple[str, int]] = None) -> None:
        """发起一次图像生成（发送 / 重新生成 / 编辑重发共用）；结果由 _on_media_* 收尾。

        insert_at=(mode, index)：把新的结果卡插回被替换结果原来的位置（重新生成）。
        """
        self._active_conv_mode = "create"
        card = MediaResultCard()
        card._spec = dict(spec)
        card.use_ref_requested.connect(self._on_media_use_ref)
        row = _Row(card, ratio=1.0, bottom=6)
        row._media_card = card
        self._media_card = card
        if insert_at is not None:
            self._insert_widget(row, insert_at[0], insert_at[1])
        else:
            self._add_widget(row, before_footer=True)
        base, mid, key, _pid, _pname = self._resolve_media_model(spec.get("model", ""))
        worker = _MediaJobWorker(key, base, mid, spec)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_media_progress)
        worker.notice.connect(self._on_media_notice)
        _connect_to_main(worker.finished, lambda paths, th=thread: self._on_media_finished(paths, th), self)
        _connect_to_main(worker.stopped, lambda th=thread: self._on_media_stopped(th), self, argc=0)
        _connect_to_main(worker.failed, lambda err, th=thread: self._on_media_failed(err, th), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._chat_thread = thread
        self._chat_worker = worker
        thread.start()

    def _on_media_progress(self, text: str) -> None:
        card = self._media_card
        if card is None:
            return
        try:
            card.set_progress(text)
        except RuntimeError:
            pass   # 结果卡已随会话归档 / 删除

    def _on_media_notice(self, text: str) -> None:
        """参考图被忽略 / 跳过等提示：直接显示在结果卡上，避免「以为带了参考图、其实没生效」。"""
        card = self._media_card
        if card is None:
            return
        try:
            card.set_notice(text)
        except RuntimeError:
            pass

    def _stale_media_thread(self, thread: QThread) -> bool:
        """用户点过停止后线程才返回：界面早已收尾，这里只让旧线程退出，不再改动界面。"""
        if thread is self._chat_thread:
            return False
        thread.requestInterruption()      # 视频轮询循环看到后尽快退出
        thread.quit()
        return True

    def _on_media_finished(self, paths: list, thread: QThread) -> None:
        if self._stale_media_thread(thread):
            return
        self._cleanup_chat_thread(thread)
        self._set_media_busy(False)
        card, self._media_card = self._media_card, None
        if card is None:
            return
        try:
            # 状态行的提示里写明这次实际发出的参数，方便核对参考图有没有带上
            spec = getattr(card, "_spec", None) or {}
            _b, _m, _k, _pid, _pn = self._resolve_media_model(spec.get("model", ""))
            dialect = _b and mac.detect_dialect(_b) or "openai"
            if spec.get("kind") == "video":
                summary = mac.describe_video_request(
                    dialect, spec.get("model", ""), spec.get("ratio", "1:1"),
                    spec.get("duration", 5), len(spec.get("refs") or []))
            else:
                summary = mac.describe_request(
                    dialect, spec.get("model", ""), spec.get("ratio", "1:1"),
                    spec.get("count", 1), len(spec.get("refs") or []))
            card.set_done(paths, note=summary + "\n" + "\n".join(paths))
            self._finalize_ai_actions(card)
        except RuntimeError:
            return
        if self._agent_mode == "create":
            self.chat.scroll_to_bottom()
        folder = os.path.dirname(paths[0]) if paths else ""
        if spec.get("kind") == "video":
            done = "已生成视频" if paths else "未生成视频"
        else:
            done = f"已生成 {len(paths)} 张图片" if paths else "未生成图片"
        self.show_toast(f"{done}，保存在 {folder}" if folder else done,
                        3600, kind="success" if paths else "warn")

    def _on_media_stopped(self, thread: QThread) -> None:
        if self._stale_media_thread(thread):
            return
        self._cleanup_chat_thread(thread)
        self._set_media_busy(False)
        card, self._media_card = self._media_card, None
        if card is not None:
            try:
                card.set_stopped()
                self._finalize_ai_actions(card)
            except RuntimeError:
                pass
        self._restore_sent_prompt()
        if self._agent_mode == "create":
            self.input_edit.setFocus()

    def _on_media_failed(self, err: str, thread: QThread) -> None:
        if self._stale_media_thread(thread):
            return
        self._cleanup_chat_thread(thread)
        self._set_media_busy(False)
        card, self._media_card = self._media_card, None
        if card is not None:
            try:
                card.set_error(err)
                self._finalize_ai_actions(card)
            except RuntimeError:
                pass
        self._restore_sent_prompt()
        self.show_toast(f"生成失败：{err}", 4200, kind="error")
        if self._agent_mode == "create":
            self.chat.scroll_to_bottom()

    def _on_media_use_ref(self, paths) -> None:
        """「用作参考图」：把生成结果放进输入框上方的附件条，下一条消息即以它为参考图。

        视频先抽取第一帧存成图片（与视频同文件夹），再把这张图加入附件条。
        """
        images, videos = [], []
        for p in paths or []:
            (videos if mac.is_video_path(p) else images).append(p)
        for v in videos:
            frame = mac.save_frame_as_image(v)
            if frame:
                images.append(frame)
        if videos and not images:
            self.show_toast("无法读取这个视频的画面（需要 OpenCV 或 PyAV），请手动截图后粘贴", 4200, kind="warn")
            return
        if not images:
            return
        if self._agent_mode != "create":
            self._switch_agent_mode("create")
        self.add_pending_images(images)
        self.show_toast("已加入参考图", kind="success")

    def _on_regenerate_media(self, card: MediaResultCard) -> None:
        """重新生成：移除这张结果卡及其后的记录，在原位置用相同参数再生成一次。"""
        row, mode, index = self._locate_ai(card)
        spec = getattr(card, "_spec", None)
        if row is None or not spec:
            self.show_toast("这条结果无法重新生成", kind="warn")
            return
        card.stop_playback()
        base, mid, key, _pid, _pname = self._resolve_media_model(spec.get("model", ""))
        if not mid:
            self._no_image_model_box()
            return
        if not key:
            self.show_toast("该提供商尚未填写 API 密钥，请在「管理模型提供商…」中补充", 3200, kind="warn")
            return
        self._remove_turn_tail(mode, index)
        self._current_ai = None
        self._turn_footer_row = None
        self._set_media_busy(True)
        self._launch_media(dict(spec), insert_at=(mode, index))
        self._flush()

    def _on_delete_media(self, card: MediaResultCard) -> None:
        """删除这条结果：连同它之后的系统提示和页脚一起删；同一轮前面若还有结果卡，给它补回页脚。"""
        row, mode, index = self._locate_ai(card)
        if row is None:
            return
        card.stop_playback()
        self._remove_turn_tail(mode, index)
        self._restore_turn_footer(mode, index)
        if mode == self._agent_mode:
            if not self._convs[mode]:
                self.chat.show_empty(True)
            self._refresh_recent_list()
        self.show_toast("已删除这条生成结果", kind="success")

    def _on_edit_submit_media(self, msg: UserMessage, text: str, mode: str, row: QWidget) -> None:
        """创作模式编辑提问后重发：清掉旧结果，用新的描述在原位置重新生成（参考图沿用原提问的）。"""
        spec = dict(getattr(msg, "_media_spec", None) or {})
        model = getattr(msg, "edit_model", lambda: None)()
        if model and model[0]:
            spec["model"] = model[0]
        if not self._resolve_media_model(spec.get("model", ""))[1]:
            self._no_image_model_box()
            return
        spec["prompt"] = text
        spec["refs"] = list(getattr(msg, "_user_images", None) or [])
        self._remove_turn_after(mode, row)
        msg.set_text(text)
        msg._media_spec = dict(spec)
        msg._user_model = model
        msg.stop_editing()
        self._set_user_row_wide(msg, False)
        self._current_ai = None
        self._turn_footer_row = None
        self._set_media_busy(True)
        self._launch_media(spec, insert_at=(mode, self._convs[mode].index(row) + 1))
        self._flush()

    def _restore_sent_prompt(self) -> None:
        if self._last_sent_prompt or getattr(self, "_last_sent_images", None):
            # 文本里的 @[显示名] 还原为「@模型」chip（发送时 @ 了模型的话）
            self.input_edit.set_text_with_mentions(
                self._last_sent_prompt, getattr(self, "_last_sent_model", None))
            self.set_pending_images(getattr(self, "_last_sent_images", None) or [])

    def _cleanup_chat_thread(self, thread: QThread) -> None:
        self._stream_flush_timer.stop()
        thread.quit()
        self._chat_thread = None
        self._chat_worker = None
        self._active_conv_mode = None

    def _start_ai_message(self) -> AiMessage:
        """首个可见字符到达：移除「正在思考」，新建状态为「正在生成…」的消息。

        若处于「重新生成」流程，新消息插回被替换回复原来的位置，而不是追加到末尾。"""
        self._remove_thinking()
        ai = AiMessage("正在生成…")
        self._current_ai = ai
        row = _Row(ai, ratio=0.88, bottom=6)
        pending = getattr(self, "_regenerate_insert", None)
        self._regenerate_insert = None
        if pending is not None and pending[0] == self._conv_mode():
            self._insert_widget(row, pending[0], pending[1])
        else:
            self._add_widget(row, before_footer=True)
        return ai

    @staticmethod
    def _work_stream_prefix(raw: str) -> str:
        """可铺进面板的可见前缀：遇到代码围栏就截止，尾部半个围栏先压着。"""
        fence = raw.find("```")
        if fence >= 0:
            return raw[:fence].lstrip()
        run = 0
        i = len(raw) - 1
        while i >= 0 and raw[i] == "`" and run < 2:
            run += 1
            i -= 1
        return (raw[: len(raw) - run] if run else raw).lstrip()

    def _on_stream_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        self._stream_buffer += chunk
        if not self._stream_flush_timer.isActive():
            self._stream_flush_timer.start()

    def _flush_stream(self) -> None:
        """把缓冲区铺到界面（由 _stream_flush_timer 合并调用，不逐 chunk 刷新）。"""
        mode = self._conv_mode()
        if mode != "chat":
            # Work 模式：说明随到随铺；一旦出现代码围栏就停在说明处，代码收尾成卡
            visible = self._work_stream_prefix(self._stream_buffer)
            if not visible.strip():
                return
            if not self._work_stream_active:
                self._work_stream_active = True
                self._start_ai_message()
            if self._current_ai is not None:
                self._current_ai.set_body(visible.rstrip())
                self.chat.scroll_to_bottom()
            return
        if not self._streaming_active:
            self._streaming_active = True
            self._start_ai_message()
        if self._current_ai is not None:
            self._current_ai.set_body(self._stream_buffer)
            self.chat.scroll_to_bottom()

    def _on_chat_stopped(self, partial: str, thread: QThread, worker: QObject) -> None:
        self._streaming_active = False
        self._work_stream_active = False
        # 收尾前先停掉流合并定时器并清空缓冲：否则下面任何 processEvents 都会让
        # 残留的最后一次 timeout 再铺出一条新的「正在生成…」消息
        self._stream_flush_timer.stop()
        self._stream_buffer = ""
        self._set_chat_busy(False)
        self._restore_sent_prompt()
        self._last_reply = partial or ""
        self._last_script = None
        self._update_execute_button()
        if partial:
            self._commit_chat_turn(partial)
            turn = getattr(self, "_committed_turn", (None, None))
        else:
            turn = (self._pending_user_message, None)
            self._pending_user_message = ""
        if self._current_ai is not None:
            self._current_ai.set_status("已停止", "warn")
            if self._current_ai._parts == [] and partial:
                self._current_ai.set_body(partial)
            self._finalize_ai_actions(self._current_ai, *turn)
        self._append_for_conv("系统", "已停止生成")
        self._cleanup_chat_thread(thread)

    def _on_chat_finished(self, reply: str, thread: QThread, worker: QObject) -> None:
        self._streaming_active = False
        self._work_stream_active = False
        # 流结束常紧跟着最后一个 chunk（<40ms）到达，此时 _stream_flush_timer 往往还挂着。
        # 下面 _flush()/脚本执行会 processEvents，若不先停表清缓冲，残留的 timeout 会走
        # _flush_stream → _work_stream_active 已为 False → _start_ai_message() 新建一条
        # 「正在生成…」并把旧缓冲整段铺进去，表现为回复重复一遍且没有脚本卡。
        self._stream_flush_timer.stop()
        self._stream_buffer = ""
        self._set_chat_busy(False)
        self._last_reply = reply
        self._commit_chat_turn(reply)
        mode = self._conv_mode()
        if mode == "chat":
            self._finalize_chat_reply(reply)
            self._cleanup_chat_thread(thread)
            return
        self._last_script = extract_python_code(reply)
        self._repair_guard_script = None   # 新生成的脚本允许一轮自动修复
        if not self._current_ai:
            self._current_ai = self._start_ai_message()
        ai = self._current_ai
        visible = _visible_reply_text(reply, self._last_script)
        ai.set_body(visible)
        ai.set_status("已完成", "ok")
        self._finalize_ai_actions(ai, *getattr(self, "_committed_turn", (None, None)))
        if self._last_script and self._last_script.strip():
            self._connect_card(ai.add_code_block(self._last_script, mode="script"))
        self._update_execute_button()
        self._flush()
        if self._last_script and self._last_script.strip():
            user_prompt = self._last_sent_prompt or ""
            if not self._auto_execute:
                self._append_for_conv("系统", "脚本已生成（自动执行已关闭），确认后点击「执行」运行")
            elif _is_casual_message(user_prompt):
                # 打招呼 / 寒暄类消息得到的脚本多半是模型「示例」，不直接执行
                ai.set_status("已完成 · 未自动执行", "warn")
                self._append_for_conv("系统", "这轮只是普通对话，脚本未自动执行；如需运行请点击「执行」")
            else:
                # 生成后直接执行（可在 ＋ 菜单关闭自动执行）；不输出「正在直接执行…」提示
                self._flush()   # 阻塞执行前先让回复卡片绘制出来
                self._do_execute_script(require_confirm=False)
        else:
            self._append_for_conv("系统", "本轮未生成脚本")
        self._cleanup_chat_thread(thread)

    def _finalize_chat_reply(self, reply: str) -> None:
        """Chat 模式收尾：正文与代码块分开成卡，状态置「已完成」。"""
        self._remove_thinking()
        parts = split_code_parts(reply or "")
        ai = self._current_ai
        if ai is None:
            if not parts:
                return
            ai = AiMessage()
            self._current_ai = ai
            self._add_widget(_Row(ai, ratio=0.88, bottom=6), before_footer=True)
        cards = ai.set_parts(parts)
        for card in cards:
            self._connect_card(card)
        ai.set_status("已完成", "ok")
        self._finalize_ai_actions(ai, *getattr(self, "_committed_turn", (None, None)))
        self.chat.scroll_to_bottom()

    def _on_chat_failed(self, err: str, thread: QThread, worker: QObject) -> None:
        self._streaming_active = False
        self._work_stream_active = False
        self._stream_flush_timer.stop()
        self._stream_buffer = ""
        self._set_chat_busy(False)
        self._restore_sent_prompt()
        self._pending_user_message = ""
        if self._current_ai is not None:
            self._current_ai.set_status("失败", "error")
            # 失败未写历史：用尚未清掉的提问补挂，便于直接重新生成
            self._finalize_ai_actions(self._current_ai, self._pending_user_message, None)
        self._append_for_conv("系统", f"调用失败: {err}")
        self._cleanup_chat_thread(thread)

    def _dialog_parent(self):
        return self._parent_window or self.window() or self

    def _update_execute_button(self) -> None:
        has_script = bool(self._last_script and self._last_script.strip())
        self.btn_execute.setEnabled(has_script)

    def _update_rollback_button(self) -> None:
        n = len(self._backup_history)
        self.btn_rollback.setEnabled(n > 0)
        self.set_rollback_count(n)

    def _sync_backup_history_after_run(self, backup_session) -> set:
        """
        脚本执行后，按其删除的备份文件同步回退栈（执行器内存记账，不扫描目录、不监听文件系统）。
        返回本次被删除备份的 path_key 集合（空集表示脚本未清除备份）。
        """
        get_keys = getattr(backup_session, "removed_backup_keys", None)
        keys = set(get_keys()) if callable(get_keys) else set()
        if not keys or not self._backup_history:
            return keys
        before = len(self._backup_history)
        self._backup_history, dropped_sessions, _ = prune_rollback_history(self._backup_history, keys)
        self._update_rollback_button()
        if dropped_sessions:
            after = len(self._backup_history)
            tail = f"（可回退 {before} → {after} 次）" if after else "（已无可回退记录）"
            self._append_system(f"脚本清除了 {len(keys)} 个备份文件，已同步剔除 {dropped_sessions} 条失效回退记录{tail}", "warn")
        return keys

    def _drop_dead_rollback_session(self, session: dict, missing: List[str]) -> None:
        """栈顶备份已不在磁盘上（外部删除 / rmtree 父目录等执行期感知不到的情况）：出栈并刷新徽标。"""
        if self._backup_history and self._backup_history[-1] is session:
            self._backup_history.pop()
        else:
            self._backup_history = [s for s in self._backup_history if s is not session]
        self._update_rollback_button()
        left = len(self._backup_history)
        self._append_system(
            f"该次执行的备份文件已不存在（{len(missing)} 个），已移除对应回退记录"
            + (f"（还可回退 {left} 次）" if left else "（已无可回退记录）"),
            "warn", footer_after=False,
        )

    def _show_work_reply(self, reply: str, code: Optional[str], status: str = "已完成") -> None:
        """Work 模式收尾渲染（自动修复等非流式路径）：说明正文 + 脚本卡片。"""
        self._remove_thinking()
        visible = _visible_reply_text(reply, code)
        self._current_ai = self._append_ai(visible, script=code, status=status)

    # ================= 上下文 / 历史 =================
    def _format_user_message(self, prompt: str, context_summary: str) -> str:
        """组装本轮 user 消息；后续轮次附带更新后的数据上下文。"""
        ctx_label = "当前数据上下文（更新）" if self._chat_history else "当前数据上下文"
        return f"【{ctx_label}】\n{context_summary}\n\n【用户需求】\n{prompt}"

    def _trim_chat_history(self) -> None:
        hist = self._chat_history
        overflow = len(hist) - self._MAX_CHAT_HISTORY_MESSAGES
        if overflow > 0:
            del hist[:overflow]

    def _commit_chat_turn(self, assistant_content: str) -> None:
        """将本轮 user/assistant 写入会话历史。"""
        if not self._pending_user_message or not assistant_content:
            return
        user_entry: Dict[str, Any] = {"role": "user", "content": self._pending_user_message}
        # 图片以本地路径记在历史里（content 仍是纯文本，便于按内容比对/撤销某轮）；发请求时再展开为多模态
        if self._pending_turn_images:
            user_entry["images"] = list(self._pending_turn_images)
        self._chat_history.append(user_entry)
        self._chat_history.append({"role": "assistant", "content": assistant_content})
        # 记到当前消息上：重新生成 / 删除时据此从历史里撤掉这一轮。
        # 纯代码回复时消息此刻可能还没创建（流式阶段无可铺文字），先暂存，
        # 由 _finalize_ai_actions 在收尾时补挂。
        self._committed_turn = (self._pending_user_message, assistant_content)
        ai = self._current_ai
        if ai is not None:
            self._attach_turn(ai, *self._committed_turn)
        self._pending_user_message = ""
        self._trim_chat_history()

    def _attach_turn(self, ai: AiMessage, user_content: str, assistant_content: str) -> None:
        ai._turn_user_content = user_content
        ai._turn_assistant_content = assistant_content
        ai._turn_prompt = self._last_sent_prompt
        ai._turn_images = list(self._pending_turn_images)

    # ================= 回复页脚：重新生成 / 删除 =================
    # 页脚（AiActions）是整轮的收尾：回复 → 执行结果 → 脚本输出 → 页脚。
    # 它只挂在每轮最后一个位置，服务于该轮最后一条回复（自动修复链上即修复回复）；
    # 重新生成 / 删除都从回复行起清到下一条用户消息之前，旧的执行记录不会错挂到新回复下。
    def _turn_segment(self, mode: str, start: int) -> int:
        """从 start 行起到下一条用户消息之前的范围 [start, 返回值)。"""
        lst = self._convs[mode]
        end = start
        while end < len(lst):
            if isinstance(getattr(lst[end], "content", None), UserMessage):
                break
            end += 1
        return end

    def _finalize_ai_actions(self, ai: Optional[AiMessage], user_content: Optional[str] = None,
                             assistant_content: Optional[str] = None) -> None:
        """回复收尾（完成 / 停止 / 失败）：把本轮页脚放到该轮最后一条记录之后。

        本轮已有页脚（自动修复回复接在原回复后面）则复用并移到新末尾，同时改指向这条回复。
        user_content / assistant_content：消息上还没有本轮信息时用它补挂
        （成功 / 停止传已写入历史的那一轮，失败传尚未写入的 _pending_user_message）。"""
        if ai is None:
            return
        if not getattr(ai, "_turn_user_content", None) and user_content:
            self._attach_turn(ai, user_content, assistant_content or "")
        row, mode, index = self._locate_ai(ai)
        if row is None:
            return
        # 本轮已带页脚（自动修复回复接在同一轮里，页脚在它前面）则复用并移到新末尾
        lst = self._convs[mode]
        begin = index
        while begin > 0 and not isinstance(getattr(lst[begin - 1], "content", None), UserMessage):
            begin -= 1
        end = self._turn_segment(mode, index + 1)
        footer_row = None
        for w in lst[begin:end]:
            if getattr(w, "_is_footer", False):
                footer_row = w
                break
        if footer_row is None:
            footer = AiActions()
            footer.copy_requested.connect(lambda f=footer: self._on_copy_ai(f.ai))
            footer.regenerate_requested.connect(lambda f=footer: self._on_regenerate(f.ai))
            footer.delete_requested.connect(lambda f=footer: self._on_delete_ai(f.ai))
            footer_row = _Row(footer, ratio=0.88, bottom=12, top=0)
            footer_row._is_footer = True
        else:
            # 从原位置摘下（不销毁），再放到本轮新末尾
            self._remove_widget_anywhere(footer_row)
            end = self._turn_segment(mode, index + 1)
        footer_row.content.ai = ai
        self._insert_widget(footer_row, mode, end)
        self._turn_footer_row = footer_row

    def _remove_turn_tail(self, mode: str, start: int) -> None:
        """删除 start 行起到下一条用户消息之前的全部行（回复 / 系统提示 / 输出 / 页脚）。"""
        end = self._turn_segment(mode, start)
        removed = self._convs[mode][start:end]
        for w in removed:
            self._remove_widget_anywhere(w)
            w.deleteLater()
        self._forget_media_cards(removed)

    def _restore_turn_footer(self, mode: str, start: int) -> None:
        """删掉链上最后一条回复后，若同一轮前面还有回复（原回复 + 自动修复），给最后那条补回页脚。"""
        lst = self._convs[mode]
        for i in range(min(start, len(lst)) - 1, -1, -1):
            content = getattr(lst[i], "content", None)
            if isinstance(content, UserMessage):
                return
            if isinstance(content, MediaResultCard):
                self._finalize_ai_actions(content)   # 创作模式：给同一轮上一张结果卡补回页脚
                return
            if isinstance(content, AiMessage) and getattr(content, "_turn_user_content", None):
                self._finalize_ai_actions(content)
                return

    def _locate_ai(self, ai: AiMessage):
        """找到某条回复所在的行与模式：(row, mode, index)；不在任何会话里返回 (None, None, -1)。"""
        for m in _MODES:
            for i, w in enumerate(self._convs[m]):
                if getattr(w, "content", None) is ai:
                    return w, m, i
        return None, None, -1

    @staticmethod
    def _pop_turn_from_history(hist: list, assistant_content: Optional[str]) -> None:
        """从历史末尾往前找到这条回复对应的 assistant 项，连同其前一条 user 一起撤掉。"""
        if not assistant_content:
            return
        for i in range(len(hist) - 1, -1, -1):
            item = hist[i]
            if item.get("role") == "assistant" and item.get("content") == assistant_content:
                del hist[i]
                if i - 1 >= 0 and hist[i - 1].get("role") == "user":
                    del hist[i - 1]
                return

    # ---- 回复页脚：复制 ----
    @staticmethod
    def _ai_fallback_text(ai: AiMessage) -> str:
        """回复上没有挂原始文本时（流式中途停止等），从已渲染的正文 / 脚本卡片拼出可见内容。"""
        out: List[str] = []
        for w in getattr(ai, "_parts", []) or []:
            if isinstance(w, ScriptCard):
                code = w.code()
                if code:
                    out.append(f"```python\n{code}\n```")
            elif isinstance(w, QLabel):
                t = re.sub(r"<br\s*/?>", "\n", w.text())
                t = re.sub(r"<[^>]+>", "", t).strip()
                if t:
                    out.append(t)
        return "\n\n".join(out)

    def _on_copy_ai(self, ai) -> None:
        """复制这一轮里模型的全部回复（含脚本代码，按原文 / Markdown 复制）。

        自动修复链上同一轮有多条回复时按先后顺序合并；执行结果、脚本输出不是模型回复，不复制。"""
        if isinstance(ai, MediaResultCard):
            self.show_toast("生成结果没有可复制的文字", kind="warn")
            return
        texts: List[str] = []
        row, mode, index = self._locate_ai(ai)
        if row is not None:
            lst = self._convs[mode]
            begin = index
            while begin > 0 and not isinstance(getattr(lst[begin - 1], "content", None), UserMessage):
                begin -= 1
            for w in lst[begin:self._turn_segment(mode, index + 1)]:
                if getattr(w, "_is_footer", False):
                    continue
                c = getattr(w, "content", None)
                if not isinstance(c, AiMessage):
                    continue
                t = (getattr(c, "_turn_assistant_content", "") or "").strip()
                if not t:
                    try:
                        t = self._ai_fallback_text(c)
                    except Exception:
                        t = ""
                if t:
                    texts.append(t)
        text = "\n\n".join(texts)
        if not text:
            self.show_toast("这条回复没有可复制的文字", kind="warn")
            return
        QApplication.clipboard().setText(text)
        self.show_toast("已复制到剪贴板", kind="success")

    def _on_regenerate(self, ai: AiMessage) -> None:
        if isinstance(ai, MediaResultCard):
            self._on_regenerate_media(ai)   # 页脚同样服务于创作模式的结果卡
            return
        if self._chat_thread is not None and self._chat_thread.isRunning():
            self.show_toast("模型正在回复，请稍候再重新生成", kind="warn")
            return
        if not self._settings.get("api_key"):
            self.show_toast("请先在「模型名 ⌄ → 管理模型提供商…」配置 API Key", kind="warn")
            return
        user_content = getattr(ai, "_turn_user_content", None)
        row, mode, index = self._locate_ai(ai)
        if not user_content or row is None:
            self.show_toast("这条回复无法重新生成", kind="warn")
            return
        hist = self._history_of(mode)
        self._pop_turn_from_history(hist, getattr(ai, "_turn_assistant_content", None))
        # 旧回复连同它的执行记录 / 输出 / 页脚一起移除；新回复由 _start_ai_message 插回同一位置
        self._remove_turn_tail(mode, index)
        self._regenerate_insert = (mode, index)
        self._last_sent_prompt = getattr(ai, "_turn_prompt", "") or ""
        self._current_ai = None
        self._streaming_active = False
        self._stream_buffer = ""
        self._work_stream_active = False
        self._set_chat_busy(True)
        self.btn_execute.setEnabled(False)
        self._launch_turn(
            user_content,
            CHAT_SYSTEM_PROMPT if mode == "chat" else AGENT_SYSTEM_PROMPT,
            mode,
            images=getattr(ai, "_turn_images", None),
        )
        self._flush()

    def _on_delete_ai(self, ai: AiMessage) -> None:
        """删除这条回复：连同它之后的执行记录、脚本输出和页脚一起删（撤回栈不受影响）。"""
        if isinstance(ai, MediaResultCard):
            self._on_delete_media(ai)
            return
        if (self._chat_thread is not None and self._chat_thread.isRunning()
                and self._current_ai is ai):
            self.show_toast("模型正在回复，请稍候再删除", kind="warn")
            return
        row, mode, index = self._locate_ai(ai)
        if row is None:
            return
        hist = self._history_of(mode)
        self._pop_turn_from_history(hist, getattr(ai, "_turn_assistant_content", None))
        self._remove_turn_tail(mode, index)
        if self._current_ai is ai:
            self._current_ai = None
        if mode == "work":
            # 被删的可能正是持有最近脚本的回复：重算「执行」按钮状态
            self._restore_last_script(mode)
        self._restore_turn_footer(mode, index)
        if mode == self._agent_mode and not self._convs[mode]:
            self.chat.show_empty(True)
        if mode == self._agent_mode:
            self._refresh_recent_list()
        self.show_toast("已删除这条回复及其执行记录", kind="success")

    def _build_context_summary(self, files: list, scope: str = "all") -> str:
        root = self._get_root_folder()
        if not root:
            if scope == "external":
                return "（请先点击 📁 选择外部目录。）"
            return "（请先使用「打开目录」加载数据。）"
        if not files:
            scope_label = self._scope_display_label(scope)
            extra = (
                "可用 list_all_image_paths()、os.walk(root_folder) 处理图片与文件夹。"
                if scope in ("all", "external")
                else "当前无 JSON；若仅处理图片请确保已选中有效样本。"
            )
            return (
                f"打开目录 root_folder: {root}\n"
                f"**作用范围: {scope_label}**\n"
                f"files 为空（目录内无可读 .json）。{extra}"
            )
        return build_directory_context_summary(root, files, scope=scope)

    def _agent_scope_ready(self, scope: str, files: list) -> bool:
        """是否允许发起/执行 Agent 任务。"""
        if scope == "external":
            return bool(self._external_root_folder and os.path.isdir(self._external_root_folder))
        if not self._get_main_root_folder():
            return False
        if files:
            return True
        if scope == "current":
            pw = self._parent_window
            if pw is not None and hasattr(pw, "_get_agent_current_json_path"):
                return bool(pw._get_agent_current_json_path())
            return False
        return scope == "all"

    def _agent_scope_not_ready_message(self) -> str:
        if self._scope == "external":
            return "请先点击文件夹按钮选择有效的外部目录"
        if self._scope == "current":
            pw = self._parent_window
            if pw is not None and getattr(pw, "label_annotation_mode", False):
                return "标注模式下请先在画布中打开一张图片"
            return "请先使用「打开目录」加载数据，并选中含 JSON 的样本"
        return "请先使用「打开目录」加载数据"

    def _report_execute_issue(self, message: str, *, popup: bool = False) -> None:
        """执行相关提示统一写入对话区；必要时再弹窗。"""
        self._append_system(message)
        self._flush()
        if popup:
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Warning, "提示", message)

    # ================= 设置 / 脚本 / 备份 =================
    def _open_settings(self) -> None:
        providers = load_providers()
        pid, mid = load_active(providers)
        dlg = AgentSettingsDialog(
            self._dialog_parent(), providers, provider_key_exists, (pid, mid))
        dlg.test_requested.connect(
            lambda url, model, key, pid: self._run_settings_test(dlg, url, model, key, pid))
        dlg.fetch_models_requested.connect(
            lambda url, key, pid: self._run_settings_fetch(dlg, url, key, pid))
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        # ---- 持久化：提供商列表 → 标识变更迁移 Key → 新 Key → 删除的提供商 ----
        new_list = save_providers(dlg.providers())
        for new_id, old_id in dlg.key_migrations().items():
            if find_provider(new_list, new_id) is None:
                continue
            old_key = load_provider_key(old_id)
            if old_key and not provider_key_exists(new_id):
                save_provider_key(new_id, old_key)
            delete_provider_key(old_id)
        for p_id, key in dlg.key_changes().items():
            if find_provider(new_list, p_id) is not None:
                save_provider_key(p_id, key)
        for p_id in dlg.removed_ids():
            delete_provider_key(p_id)
        # 当前提供商 / 模型失效时回退到第一个有模型的提供商（对话与图像各自的生效模型）
        save_active(*load_active(new_list))
        save_media_active(*load_media_active(new_list))
        self._apply_active_credentials()
        self._refresh_model_menu()
        self.show_toast("API 设置已更新")

    def _run_settings_test(self, dlg: AgentSettingsDialog, url: str, model: str, key: str, pid: str) -> None:
        key = key or self._saved_key(url, pid)
        if not key:
            dlg.set_test_state("fail", "未找到已保存的 API 密钥，请先填写")
            return
        worker = _ApiTestWorker(key, model, url)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(worker.finished, lambda ok, msg: self._on_settings_test(dlg, ok, msg, thread), self, argc=2)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        dlg.attach_workers(thread, worker, dlg._fetch_thread, dlg._fetch_worker)
        thread.start()

    def _on_settings_test(self, dlg: AgentSettingsDialog, ok: bool, msg: str, thread: QThread) -> None:
        try:
            dlg.set_test_state("ok" if ok else "fail", msg)
        except RuntimeError:
            pass   # 对话框已销毁（关闭时线程被要求退出，结果无需回填）
        thread.quit()

    def _run_settings_fetch(self, dlg: AgentSettingsDialog, url: str, key: str, pid: str) -> None:
        key = key or self._saved_key(url, pid)
        if not key:
            dlg.set_fetch_result(None, "未找到已保存的 API 密钥，请先填写")
            return
        worker = _ListModelsWorker(key, url)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(worker.finished, lambda ids, err: self._on_settings_fetch(dlg, ids, err, thread), self, argc=2)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        dlg.attach_workers(dlg._test_thread, dlg._test_worker, thread, worker)
        thread.start()

    def _on_settings_fetch(self, dlg: AgentSettingsDialog, ids, err: str, thread: QThread) -> None:
        try:
            dlg.set_fetch_result(ids, err)
        except RuntimeError:
            pass
        thread.quit()

    def _saved_key(self, url: str, pid: str = "") -> str:
        """编辑页留空 Key 时取已保存的：优先按提供商标识，其次按 API 地址匹配。"""
        if pid:
            key = load_provider_key(pid)
            if key:
                return key
        want = (url or "").strip().rstrip("/")
        if want.endswith("/chat/completions"):
            want = want[: -len("/chat/completions")]
        for p in load_providers():
            if (p.get("base_url") or "").rstrip("/") == want:
                key = load_provider_key(p["id"])
                if key:
                    return key
        return ""

    def _confirm_yes_no(self, title: str, message: str, detail: Optional[str] = None,
                        detail_label: str = "脚本预览:") -> bool:
        dlg = _ConfirmDialog(self._dialog_parent(), title, message, detail=detail,
                             detail_label=detail_label)
        return dlg.exec() == QDialog.DialogCode.Accepted

    def _prompt_for_script(self, script: str) -> str:
        """取生成该脚本那轮对话的用户发送消息（脚本卡归属 AiMessage 的 _turn_prompt）。
        在当前模式会话里倒序查找；找不到（如脚本库加载的脚本）返回空串。"""
        target = (script or "").strip()
        if not target:
            return ""
        for w in reversed(self._convs.get(self._agent_mode, [])):
            content = getattr(w, "content", None)
            if isinstance(content, AiMessage):
                for card in content.findChildren(ScriptCard):
                    if card._mode == "script" and (card.code_text() or "").strip() == target:
                        return getattr(content, "_turn_prompt", "") or ""
        return ""

    def _save_skill(self, script: Optional[str] = None) -> bool:
        """把脚本（默认当前脚本）保存到脚本库。返回是否真的保存成功。"""
        script = script if script is not None else self._last_script
        if not script or not script.strip():
            _show_message_box(
                self._dialog_parent(),
                QMessageBox.Icon.Warning,
                "提示",
                "当前没有可保存的脚本，请先让 Agent 生成脚本",
            )
            return False
        existing = find_skill_by_script(script)
        if existing:
            _show_message_box(
                self._dialog_parent(),
                QMessageBox.Icon.Information,
                "提示",
                f"当前脚本已保存在脚本库中（「{existing.get('name', '未命名')}」），无需重复保存",
            )
            return False
        suggested = _clamp_skill_name(self._prompt_for_script(script))
        dlg = _SaveSkillDialog(self._dialog_parent(), self._settings, script,
                               suggested_name=suggested)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            entry = dlg.get_saved_entry()
            if entry:
                self.show_toast(f"脚本已保存: {entry.get('name', '')}")
                self._refresh_skill_count()
                return True
        return False

    def _invoke_skill(self) -> None:
        dlg = _InvokeSkillDialog(self._dialog_parent(), self._settings)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        skill = dlg.get_selected_skill()
        if not skill:
            return
        script = (skill.get("script") or "").strip()
        if not script:
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Warning, "提示", "该脚本为空")
            return
        self._last_script = script
        self._last_reply = skill.get("description") or ""
        self._update_execute_button()
        name = skill.get("name") or "未命名脚本"
        desc = (skill.get("description") or "").strip()
        if self._agent_mode != "work":
            self._switch_agent_mode("work")
        self._current_ai = self._append_ai(
            desc or f"已加载脚本「{name}」，点击「执行」运行。", script=script,
            status=f"已加载脚本「{name}」")
        self._flush()

    def _clear_backup_files(self) -> None:
        root_folder = self._get_root_folder()
        if not root_folder:
            msg = ("请先选择外部目录" if self._scope == "external"
                   else "请先使用「打开目录」加载数据")
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Warning, "提示", msg)
            return

        targets = find_agent_backup_files(root_folder)
        if not targets:
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Information, "清除备份",
                              "当前目录下没有 Agent 备份文件")
            return

        preview = "\n".join(targets[:8])
        if len(targets) > 8:
            preview += f"\n... 另有 {len(targets) - 8} 个文件"
        if not self._confirm_yes_no(
            "清除备份 JSON",
            f"将永久删除当前目录下 {len(targets)} 个 Agent 备份文件，无法恢复。\n\n{preview}",
        ):
            return

        count, deleted, failed = clear_agent_backup_files(root_folder)
        self._backup_history = []
        self._update_rollback_button()

        if failed:
            self._append_system(f"已删除 {count} 个备份，{len(failed)} 个删除失败", footer_after=False)
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Warning, "部分失败",
                              f"成功删除 {count} 个，失败 {len(failed)} 个。")
        else:
            self._append_system(f"已清除 {count} 个备份 JSON 文件", footer_after=False)
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Information, "清除备份",
                              f"已删除 {count} 个备份文件")

    # ================= 执行 / 回退 =================
    def execute_script(self) -> None:
        self._do_execute_script(require_confirm=False)

    def _do_execute_script(self, *, require_confirm: bool = True) -> bool:
        """执行期间点亮胶囊运行灯；失败 / 成功路径统一在 finally 熄灭。"""
        self._set_running(True)
        try:
            return self._do_execute_script_impl(require_confirm=require_confirm)
        finally:
            self._set_running(False)

    def _do_execute_script_impl(self, *, require_confirm: bool = True) -> bool:
        if not self._last_script:
            self._report_execute_issue("没有可执行的脚本", popup=require_confirm)
            return False

        scope = self._scope
        files = self._get_scope_files(scope)
        if not self._agent_scope_ready(scope, files):
            self._report_execute_issue(self._agent_scope_not_ready_message(), popup=require_confirm)
            return False

        scope_label = self._scope_display_label(scope)
        root_hint = ""
        if scope == "external" and self._external_root_folder:
            root_hint = f"\n外部目录: {self._external_root_folder}"
        if require_confirm:
            if files:
                confirm_msg = (
                    f"作用范围：{scope_label}{root_hint}\n"
                    f"将处理 files 中 {len(files)} 个 JSON（脚本还可能处理图片/其它文件）。\n"
                    "执行前会自动备份。"
                )
            else:
                confirm_msg = (
                    f"作用范围：{scope_label}{root_hint}\n"
                    "files 为空；脚本将仅在 root_folder 内处理图片/文件夹等。\n"
                    "执行前会自动备份。"
                )
            if not self._confirm_yes_no("确认执行", confirm_msg, detail=self._last_script,
                                        detail_label="本次执行的脚本预览:"):
                self._append_system("已取消执行")
                return False

        root_folder = self._get_root_folder()
        if not root_folder:
            msg = "请先选择外部目录" if scope == "external" else "请先使用「打开目录」加载数据"
            self._report_execute_issue(msg, popup=require_confirm)
            return False

        if require_confirm:
            self._append_system("已确认，正在执行脚本…")
            self._flush()

        try:
            modified, log, deleted, backup_session, written_paths = run_script_on_files(
                self._last_script, files, root_folder, scope=self._executor_scope(scope),
                tools=self._agent_tools(),
            )
            paths = write_files(modified, skip_paths=deleted, backup_session=backup_session)
            session = build_rollback_session(backup_session)
            # 脚本若清除了备份（clear_agent_* / os.remove 备份文件），同步剔除历史栈与本次记录中的失效备份
            removed_keys = self._sync_backup_history_after_run(backup_session)
            had_data = session_has_rollback_data(session)
            session_dropped_pairs = 0
            if removed_keys and had_data:
                kept, _, session_dropped_pairs = prune_rollback_history([session], removed_keys)
                session = kept[0] if kept else session
            session_pruned = session_dropped_pairs > 0
            if session_has_rollback_data(session):
                self._backup_history.append(session)
                self._update_rollback_button()
            all_touched = list(dict.fromkeys(paths + written_paths + deleted))
            if len(paths) == 0 and not written_paths and not deleted and log.strip():
                msg = "执行成功（文件变更由脚本直接完成）"
            else:
                msg = f"执行成功，已写入 {len(paths)} 个 JSON"
                if written_paths:
                    msg += f"，脚本另写入 {len(written_paths)} 个文件"
                if deleted:
                    msg += f"，已删除 {len(deleted)} 个文件"
            self._append_system(msg, "success")
            if session_has_rollback_data(session):
                stack_n = len(self._backup_history)
                summary = format_backup_session_summary(session)
                if session_pruned:
                    summary += "（部分备份已被脚本清除，仅可回退剩余部分）"
                self._append_system(f"{summary}（可回退 {stack_n} 次）", "success")
            elif had_data:
                self._append_system("本次执行产生的备份已被脚本清除，本次执行不可回退", "warn")
            if log.strip():
                self._append_output(log)
            self._flush()
            if self._should_sync_main_ui():
                self._on_files_changed(all_touched, deleted, bool(written_paths or deleted or paths))
            elif all_touched or deleted:
                self._append_system("外部目录模式：主界面未自动刷新")
            return True
        except Exception as e:
            msg = str(e)
            pip_m = re.search(r"_NEED_PIP_INSTALL_:(\w[\w.-]*)", msg)
            allow_m = re.search(r"_USER_ALLOW_REQ_:(\w[\w.-]*)", msg)
            mod_name = pip_m.group(1) if pip_m else (allow_m.group(1) if allow_m else None)
            if mod_name:
                if pip_m:
                    question = (
                        f"脚本需要「{mod_name}」库（当前未安装）。\n"
                        f"是否自动 pip install {mod_name} 并加入允许列表？"
                    )
                else:
                    question = (
                        f"脚本使用了「{mod_name}」库（已安装但不在允许列表中）。\n是否加入允许列表？"
                    )
                if self._confirm_yes_no("安装依赖", question):
                    from agent_skill_store import add_user_allowed_library
                    try:
                        if pip_m:
                            import subprocess, sys
                            subprocess.check_call([sys.executable, "-m", "pip", "install", mod_name])
                        add_user_allowed_library(mod_name)
                        self._append_system(f"已处理 {mod_name}，正在重新执行…")
                        self._flush()
                        return self._do_execute_script(require_confirm=False)
                    except Exception as install_err:
                        self._append_system(f"操作失败: {install_err}", "error")
                        if require_confirm:
                            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Critical,
                                              "操作失败", str(install_err))
                        return False
                else:
                    self._append_system(f"执行失败: {msg}", "error")
                    if require_confirm:
                        _show_message_box(self._dialog_parent(), QMessageBox.Icon.Critical,
                                          "执行失败", msg)
                    return False
            self._append_system(f"执行失败: {e}", "error")
            self._flush()
            if self._maybe_auto_repair(e, str(e)):
                return False
            if require_confirm:
                _show_message_box(self._dialog_parent(), QMessageBox.Icon.Critical,
                                  "执行失败", str(e))
            return False

    # ---- 执行失败一轮自动修复 ----
    def _maybe_auto_repair(self, err: Exception, msg: str) -> bool:
        """把执行错误反馈给模型，尝试一轮自动修复；返回 True 表示已发起。

        触发条件：脚本执行错误（RuntimeError）、已配置 API、同一脚本未修复过。
        pip/允许列表流程有自己的交互，不走这里。修复后是否自动重跑由
        _repair_auto_execute 决定（未触碰任何文件才自动）。
        """
        if not isinstance(err, RuntimeError):
            return False
        if not self._last_script or not self._settings.get("api_key"):
            return False
        if self._repair_guard_script == self._last_script:
            return False
        if self._chat_thread is not None and self._chat_thread.isRunning():
            return False
        self._repair_guard_script = self._last_script
        self._repair_auto_execute = not execution_touched_files(err)
        repair_msg = (
            "【自动修复】你上一轮生成的脚本执行失败。\n"
            f"【原始需求】\n{self._last_sent_prompt}\n\n"
            f"【失败脚本】\n```python\n{self._last_script}\n```\n\n"
            f"【执行错误】\n{msg}\n\n"
            "请修正脚本（注意错误提示中的相近名称/版本差异/已注入变量），"
            "只输出修正后的完整 ```python 代码块，不要解释。"
        )
        self._pending_user_message = repair_msg
        worker = _AgentChatWorker(
            self._settings["api_key"], self._settings["model"], self._settings["api_url"],
            repair_msg, self._chat_history, system_prompt=AGENT_SYSTEM_PROMPT,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        _connect_to_main(worker.finished, lambda r: self._on_repair_finished(r, thread, worker), self)
        _connect_to_main(worker.stopped, lambda r: self._on_repair_stopped(r, thread, worker), self)
        _connect_to_main(worker.failed, lambda e: self._on_repair_failed(e, thread, worker), self)
        # 工作对象随线程结束在自己的线程里析构：否则 Python 回收它的 C++ 对象时是在
        # 主线程，Qt 会报 "Timers cannot be stopped from another thread" /
        # "Cannot set parent, new parent is in a different thread"
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._chat_thread = thread
        self._chat_worker = worker
        self._current_ai = None
        self._work_stream_active = False
        self._stream_buffer = ""
        self._active_conv_mode = "work"
        self._set_chat_busy(True)
        self.btn_execute.setEnabled(False)
        self._append_for_conv("系统", "正在让模型自动修复脚本（仅一次）…")
        thread.start()
        return True

    def _on_repair_finished(self, reply: str, thread: QThread, worker: QObject) -> None:
        try:
            self._set_chat_busy(False)
            self._commit_chat_turn(reply)
            script = extract_python_code(reply)
            if not script:
                self._append_for_conv("系统", "自动修复未产出脚本，请手动调整或重新描述需求")
                return
            self._last_script = script
            self._last_reply = reply
            self._repair_guard_script = script   # 修复后的脚本若再失败，不再二次修复
            self._show_work_reply(reply, script, status="已完成 · 自动修复")
            # 修复回复是同一轮的最新回复：页脚改指向它并挪到本轮末尾
            self._finalize_ai_actions(self._current_ai, *getattr(self, "_committed_turn", (None, None)))
            self._update_execute_button()
            self._flush()
            if self._repair_auto_execute:
                self._append_for_conv("系统", "自动修复完成，正在重新执行…")
                self._flush()
                self._do_execute_script(require_confirm=False)
            else:
                self._append_for_conv("系统", "自动修复完成，请确认后点击「执行」")
        except Exception as e:
            try:
                self._append_for_conv("系统", f"自动修复处理异常: {e}")
            except Exception:
                pass
        finally:
            self._cleanup_chat_thread(thread)

    def _on_repair_stopped(self, partial: str, thread: QThread, worker: QObject) -> None:
        try:
            self._set_chat_busy(False)
            self._pending_user_message = ""
            if self._current_ai is not None:
                self._current_ai.set_status("已停止", "warn")
            self._append_for_conv("系统", "自动修复已停止")
        finally:
            self._cleanup_chat_thread(thread)

    def _on_repair_failed(self, err: str, thread: QThread, worker: QObject) -> None:
        try:
            self._set_chat_busy(False)
            self._pending_user_message = ""
            if self._current_ai is not None:
                self._current_ai.set_status("失败", "error")
            self._append_for_conv("系统", f"自动修复调用失败: {err}")
        finally:
            self._cleanup_chat_thread(thread)

    def _build_rollback_confirm_message(self, session: dict, remaining: int) -> str:
        json_n = len(session.get("json") or [])
        img_n = len(session.get("images") or [])
        del_n = len(session.get("deleted") or [])
        new_n = len(session.get("created") or [])
        lines = ["将回退最近一次执行："]
        for count, text in (
            (json_n, f"- 还原 JSON {json_n} 个"),
            (img_n, f"- 还原图片 {img_n} 个"),
            (del_n, f"- 恢复已删文件 {del_n} 个"),
            (new_n, f"- 删除本次新建 {new_n} 个"),
        ):
            if count > 0:
                lines.append(text)
        lines.append("回退成功后将删除该次备份文件。")
        if remaining > 0:
            lines.append(f"本次回退后还可继续回退 {remaining} 次。")
        return "\n".join(lines)

    def _rollback(self) -> None:
        # 惰性校验：仅在点击时对栈顶几个备份做 isfile，覆盖执行期感知不到的外部删除（资源管理器手删 / 父目录被删）
        while self._backup_history:
            missing = rollback_session_missing_backups(self._backup_history[-1])
            if not missing:
                break
            self._drop_dead_rollback_session(self._backup_history[-1], missing)
        if not self._backup_history:
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Information, "回退", "没有可用的备份")
            return

        session = self._backup_history[-1]
        deleted_pairs = session.get("deleted") or []
        total_sessions = len(self._backup_history)
        remaining = total_sessions - 1
        if not self._confirm_yes_no(
            "确认回退", self._build_rollback_confirm_message(session, remaining),
        ):
            return
        self._set_running(True)
        try:
            restored, delete_failed = rollback_agent_session(session)
            if self._should_sync_main_ui():
                self._on_files_changed(restored, deleted_pairs, True)
            self._backup_history.pop()
            self._update_rollback_button()
            left = len(self._backup_history)
            msg = (
                f"已回退 {len(restored)} 项，并清除对应备份"
                + (f"（还可回退 {left} 次）" if left else "（已无更多回退）")
            )
            self._append_system(msg, "success", footer_after=False)
            if delete_failed:
                self._append_system(f"有 {len(delete_failed)} 个备份文件未能删除，可通过「清除备份」处理", "warn",
                                    footer_after=False)
        except FileNotFoundError as e:
            # 备份在执行期被外部删除（未经脚本记账）：出栈该条，不让用户卡在一个必然失败的栈顶
            self._drop_dead_rollback_session(
                session, rollback_session_missing_backups(session) or [str(e)])
            self._append_system("若已有部分文件还原，其备份文件会保留在目录中，可通过「清除备份」处理",
                                "warn", footer_after=False)
        except Exception as e:
            _show_message_box(self._dialog_parent(), QMessageBox.Icon.Critical, "回退失败", str(e))
        finally:
            self._set_running(False)

    # ================= 主题 =================
    def refresh_theme(self) -> None:
        super().refresh_theme()
        pill = getattr(self, "pill", None)
        if pill is not None:
            pill.retheme()
            rect = getattr(self, "_canvas_rect", None)
            if rect is not None and not rect.isNull():
                self.relayout(rect)
        host = getattr(self, "host", None)
        if host is not None:
            host.refresh_theme()
        if getattr(self, "_scope", None):
            self._apply_scope_ui()
