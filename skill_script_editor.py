"""Agent 技能脚本的 Python 代码编辑器（QPlainTextEdit + 自写语法高亮，无 QScintilla 依赖）。

QScintilla 为 GPL-3.0 / 商业双许可，开源发布不能用；这里用 Qt 自带的
QPlainTextEdit + QSyntaxHighlighter 实现：行号栏、当前行高亮、Python 语法着色
（关键词 / def·class 名 / 字符串含跨行三引号与 f-string / 数字 / 注释 / 装饰器）、
Tab = 4 空格、回车自动沿用缩进（冒号后多一级）、搜索命中高亮（当前命中用另一种
底色 + 描边）。对外接口与原 QScintilla 版本保持一致（QTextEdit 风格 + 搜索导航方法）。
"""

from __future__ import annotations

from typing import List, Tuple

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPalette,
    QPen,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QWidget

from agent_skill_store import text_search_highlight_ranges

_SEARCH_HIGHLIGHT_COLOR = QColor(255, 170, 0, 90)             # 浅：全部命中
_SEARCH_CURRENT_HIGHLIGHT_COLOR = QColor(90, 130, 200, 120)   # 深：当前命中
_SEARCH_CURRENT_OUTLINE_COLOR = QColor(230, 81, 0)             # #E65100

# 浅色主题配色（关键词加粗、对比度略柔）
_HIGHLIGHT_STYLE_COLORS = {
    "keyword": "#3A5FAD",
    "class": "#4A7FA8",
    "def": "#8A6B3E",
    "string": "#9B4545",
    "number": "#3A7A5C",
    "comment": "#4A8B4A",
    "decorator": "#9A5BAD",
}

# 深色主题（VS Code 风格，配 #1E1E1E 底纸）
_DARK_HIGHLIGHT_STYLE_COLORS = {
    "keyword": "#569CD6",
    "class": "#4EC9B0",
    "def": "#DCDCAA",
    "string": "#CE9178",
    "number": "#B5CEA8",
    "comment": "#6A9955",
    "decorator": "#C586C0",
}

_KEYWORDS = {
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def",
    "del", "elif", "else", "except", "finally", "for", "from", "global", "if",
    "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
    "return", "try", "while", "with", "yield", "None", "True", "False",
}

# 跨行三引号串的 block 状态：0 普通，1 在 """ 内，2 在 ''' 内
_STATE_TRIPLE_DQ = 1
_STATE_TRIPLE_SQ = 2
_PREFIX_CHARS = "rbfRBF"


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


class _PythonHighlighter(QSyntaxHighlighter):
    """手写扫描的 Python 高亮；三引号字符串用 block 状态跨行延续。"""

    def __init__(self, document, colors: dict, base_font: QFont):
        super().__init__(document)
        self._formats = {}
        bold = QFont(base_font)
        bold.setBold(True)
        for key, hex_color in colors.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(hex_color))
            fmt.setFont(bold)
            self._formats[key] = fmt

    def highlightBlock(self, text: str) -> None:
        state = self.previousBlockState()
        if state < 0:
            state = 0
        n = len(text)
        i = 0
        pending = None        # 刚扫到 def / class 关键词，下一个名字按其配色
        while i < n:
            if state:
                close = '"""' if state == _STATE_TRIPLE_DQ else "'''"
                j = text.find(close, i)
                if j == -1:
                    self.setFormat(i, n - i, self._formats["string"])
                    i = n
                else:
                    self.setFormat(i, j + 3 - i, self._formats["string"])
                    i = j + 3
                    state = 0
                continue
            ch = text[i]
            if ch == "#":
                self.setFormat(i, n - i, self._formats["comment"])
                break
            if ch in "\"'":
                # 字符串前缀（f / r / b 及组合）并入字符串着色
                start = i
                while start > 0 and text[start - 1] in _PREFIX_CHARS \
                        and (start - 1 == 0 or not _is_ident_char(text[start - 2])):
                    start -= 1
                if text.startswith(ch * 3, i):
                    j = text.find(ch * 3, i + 3)
                    if j == -1:
                        self.setFormat(start, n - start, self._formats["string"])
                        state = _STATE_TRIPLE_DQ if ch == "\"" else _STATE_TRIPLE_SQ
                        i = n
                    else:
                        self.setFormat(start, j + 3 - start, self._formats["string"])
                        i = j + 3
                else:
                    j = i + 1
                    while j < n:
                        if text[j] == "\\":
                            j += 2
                            continue
                        if text[j] == ch:
                            j += 1
                            break
                        j += 1
                    self.setFormat(start, min(j, n) - start, self._formats["string"])
                    i = min(j, n)
                pending = None
                continue
            if ch.isdigit() and (i == 0 or not _is_ident_char(text[i - 1])):
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] in "._"):
                    j += 1
                self.setFormat(i, j - i, self._formats["number"])
                i = j
                pending = None
                continue
            if ch == "@":
                j = i + 1
                while j < n and (_is_ident_char(text[j]) or text[j] == "."):
                    j += 1
                self.setFormat(i, j - i, self._formats["decorator"])
                i = j
                pending = None
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and _is_ident_char(text[j]):
                    j += 1
                word = text[i:j]
                if word in _KEYWORDS:
                    self.setFormat(i, j - i, self._formats["keyword"])
                    pending = word if word in ("def", "class") else None
                elif pending:
                    self.setFormat(i, j - i, self._formats[pending])
                    pending = None
                else:
                    pending = None
                i = j
                continue
            if not ch.isspace():
                pending = None
            i += 1
        self.setCurrentBlockState(state)


class _LineNumberArea(QWidget):
    def __init__(self, editor: "SkillScriptEditor"):
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor.line_number_width(), 0)

    def paintEvent(self, event) -> None:
        self._editor.paint_line_numbers(event)


class SkillScriptEditor(QPlainTextEdit):
    """带行号、当前行高亮与 Python 语法着色的代码编辑器（接口与原 QScintilla 版一致）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SkillScriptEditor")
        self._line_area = _LineNumberArea(self)
        self._highlighter = None
        self._margin_fg = QColor("#000000")
        self._margin_bg = QColor("#FFFFFF")
        self._current_line_color = QColor(0, 0, 0, 18)

        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(4 * QFontMetricsF(self.font()).horizontalAdvance(" "))

        self.blockCountChanged.connect(self._update_margin_width)
        self.updateRequest.connect(self._update_line_area)
        self.cursorPositionChanged.connect(self._on_cursor_moved)
        self._update_margin_width(0)

        self._search_query = ""
        self._search_ranges: List[Tuple[int, int]] = []
        self._search_current_index = 0
        self._block_search_refresh = False
        self.textChanged.connect(self._on_text_changed)

        self.apply_theme()

    # ------------------------------------------------------------------ 主题
    def apply_theme(self) -> None:
        """按当前主题（深/浅）配置编辑器底色、行号栏与语法配色。"""
        from app_theme import AppTheme

        if AppTheme.is_dark_mode():
            paper, text = QColor("#1E1E1E"), QColor("#D4D4D4")
            colors = _DARK_HIGHLIGHT_STYLE_COLORS
            self._margin_fg, self._margin_bg = QColor("#858585"), QColor("#252526")
            self._current_line_color = QColor(255, 255, 255, 20)
        else:
            paper, text = QColor("#FFFFFF"), QColor("#000000")
            colors = _HIGHLIGHT_STYLE_COLORS
            self._margin_fg, self._margin_bg = QColor("#000000"), QColor("#FFFFFF")
            self._current_line_color = QColor(0, 0, 0, 18)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Base, paper)
        pal.setColor(QPalette.ColorRole.Text, text)
        self.setPalette(pal)
        self._highlighter = _PythonHighlighter(self.document(), colors, self.font())
        self._highlighter.rehighlight()
        self._line_area.update()
        self._refresh_extra_selections()

    # ------------------------------------------------------------------ 行号栏
    def line_number_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def paint_line_numbers(self, event) -> None:
        painter = QPainter(self._line_area)
        painter.fillRect(event.rect(), self._margin_bg)
        painter.setPen(self._margin_fg)
        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        offset = self.contentOffset()
        top = round(self.blockBoundingGeometry(block).translated(offset).top())
        height = self.fontMetrics().height()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and top + height >= event.rect().top():
                painter.drawText(0, top, self._line_area.width() - 8, height,
                                 Qt.AlignmentFlag.AlignRight, str(block_number + 1))
            block = block.next()
            block_number += 1
            top += round(self.blockBoundingRect(block).height())
        painter.end()

    def _update_margin_width(self, _count) -> None:
        self.setViewportMargins(self.line_number_width(), 0, 0, 0)

    def _update_line_area(self, rect, dy) -> None:
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_margin_width(0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_area.setGeometry(
            QRect(cr.left(), cr.top(), self.line_number_width(), cr.height()))

    def _on_cursor_moved(self) -> None:
        self._refresh_extra_selections()

    def _refresh_extra_selections(self) -> None:
        """当前行底色（最底层）+ 搜索命中（普通 / 当前命中）。"""
        selections = []
        line_sel = QTextEdit.ExtraSelection()
        line_sel.format.setBackground(self._current_line_color)
        line_sel.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
        line_sel.cursor = self.textCursor()
        line_sel.cursor.clearSelection()
        selections.append(line_sel)
        if self._search_ranges:
            for index, (start, end) in enumerate(self._search_ranges):
                sel = QTextEdit.ExtraSelection()
                if index == self._search_current_index:
                    sel.format.setBackground(_SEARCH_CURRENT_HIGHLIGHT_COLOR)
                    sel.format.setProperty(
                        QTextFormat.Property.OutlinePen, QPen(_SEARCH_CURRENT_OUTLINE_COLOR, 1))
                else:
                    sel.format.setBackground(_SEARCH_HIGHLIGHT_COLOR)
                sel.cursor = QTextCursor(self.document())
                sel.cursor.setPosition(start)
                sel.cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                selections.append(sel)
        self.setExtraSelections(selections)

    # ------------------------------------------------------------------ 缩进
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Tab:
            # 与原 QScintilla 版（setIndentationsUseTabs(False)）一致：Tab 始终由编辑器吃掉，
            # 转成 4 个空格；焦点用鼠标 / Esc 切走。
            self.textCursor().insertText("    ")
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._insert_newline_keep_indent()
            return
        super().keyPressEvent(event)

    def _insert_newline_keep_indent(self) -> None:
        cursor = self.textCursor()
        line = cursor.block().text()[:cursor.positionInBlock()]
        indent = line[:len(line) - len(line.lstrip())]
        extra = "    " if line.rstrip().endswith(":") else ""
        cursor.insertText("\n" + indent + extra)
        self.ensureCursorVisible()

    # ------------------------------------------------------------------ 搜索
    def _on_text_changed(self) -> None:
        if self._block_search_refresh:
            return
        self._refresh_search_highlight(scroll_to_current=False)

    def apply_search_highlight(self, query: str, *, reset_index: bool = False) -> None:
        self._search_query = query or ""
        if reset_index:
            self._search_current_index = 0
        self._refresh_search_highlight(scroll_to_current=reset_index)

    def search_match_count(self) -> int:
        return len(self._search_ranges)

    def search_current_number(self) -> int:
        """1-based index of the current match, or 0 when there are no matches."""
        if not self._search_ranges:
            return 0
        return self._search_current_index + 1

    def goto_next_search_match(self) -> None:
        if not self._search_ranges:
            return
        self._search_current_index = (self._search_current_index + 1) % len(self._search_ranges)
        self._refresh_search_highlight(scroll_to_current=True)

    def goto_prev_search_match(self) -> None:
        if not self._search_ranges:
            return
        self._search_current_index = (self._search_current_index - 1) % len(self._search_ranges)
        self._refresh_search_highlight(scroll_to_current=True)

    def current_search_match_text(self) -> str:
        if not self._search_ranges:
            return ""
        start, end = self._search_ranges[self._search_current_index]
        return self.toPlainText()[start:end]

    def replace_current_search_match(self, replacement: str) -> bool:
        if not self._search_ranges:
            return False
        start, end = self._search_ranges[self._search_current_index]
        return bool(self._apply_text_replacements([(start, end)], replacement, advance=True))

    def replace_all_search_matches(self, replacement: str) -> int:
        if not self._search_ranges:
            return 0
        return self._apply_text_replacements(
            sorted(self._search_ranges, key=lambda r: r[0], reverse=True),
            replacement, advance=False)

    def _apply_text_replacements(self, ranges, replacement: str, *, advance: bool) -> int:
        if not ranges:
            return 0
        current_index = self._search_current_index
        text = self.toPlainText()
        replaced = 0
        for start, end in ranges:
            if start < 0 or end > len(text) or start >= end:
                continue
            text = text[:start] + replacement + text[end:]
            replaced += 1
        if replaced <= 0:
            return 0
        self._block_search_refresh = True
        try:
            self.setPlainText(text)
        finally:
            self._block_search_refresh = False
        if advance and replaced == 1:
            self._search_current_index = current_index
        self._refresh_search_highlight(scroll_to_current=True)
        return replaced

    def _refresh_search_highlight(self, *, scroll_to_current: bool = False) -> None:
        query = (self._search_query or "").strip()
        if not query:
            self._search_ranges = []
            self._search_current_index = 0
            self._refresh_extra_selections()
            return
        self._search_ranges = text_search_highlight_ranges(self.toPlainText(), query)
        if not self._search_ranges:
            self._search_current_index = 0
            self._refresh_extra_selections()
            return
        self._search_current_index = min(self._search_current_index, len(self._search_ranges) - 1)
        self._refresh_extra_selections()
        if scroll_to_current:
            self._scroll_to_range(self._search_ranges[self._search_current_index])

    def _scroll_to_range(self, match_range: Tuple[int, int]) -> None:
        start, end = match_range
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()
