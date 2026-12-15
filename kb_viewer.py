# -*- coding: utf-8 -*-
"""知识库只读查看器（「帮助 → 帮助说明」）。

把 docs/知识库/TurboLabel知识库.md 渲染成「左侧目录树 + 右侧只读正文」的帮助窗口：
左侧按 Markdown 标题层级生成目录（点击跳到对应章节，滚动时反向高亮当前章节），
右侧是标题 / 表格 / 蓝色链接的只读正文，整体配色跟随主题。

Markdown 由内置的轻量转换器处理（标题、表格、列表、引用、代码块、分隔线、
行内粗体 / 代码 / 链接），不依赖第三方库；知识库改 Markdown 即生效，无需改代码。
"""
import html as _html
import os
import re

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QSplitter, QTextBrowser, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

# 知识库文件：与主程序同目录的 docs/知识库/TurboLabel知识库.md
KB_RELATIVE_PATH = os.path.join("docs", "知识库", "TurboLabel知识库.md")


def default_kb_path():
    """知识库 Markdown 的默认位置（程序目录下 docs/知识库/）。"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), KB_RELATIVE_PATH)


# ---------------------------------------------------------------------------
# Markdown → HTML（内置轻量实现，只覆盖知识库用到的语法）
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_IMG_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")


def _slug(text):
    """标题 → 页内锚点（与 GitHub 风格一致：小写、去标点、空格变 -），中文保留。"""
    s = re.sub(r"[^\w\s-]", "", text.strip().lower())
    return re.sub(r"\s+", "-", s)


def _plain(text):
    """去掉行内 Markdown 标记，得到纯文本（用于目录文字 / 标题定位）。"""
    return re.sub(r"[`*]", "", text).strip()


def _inline(text):
    """行内 Markdown → HTML：行内代码、粗体、链接（图片退化为替代文字）。"""
    codes = []

    def _stash(m):
        codes.append("<code>%s</code>" % _html.escape(m.group(1)))
        return "\x00%d\x00" % (len(codes) - 1)

    text = _CODE_RE.sub(_stash, text)
    text = _html.escape(text)
    text = _IMG_RE.sub(r"\1", text)
    text = _BOLD_RE.sub(r"<b>\1</b>", text)
    text = _LINK_RE.sub(
        lambda m: '<a href="%s">%s</a>' % (_html.escape(m.group(2), quote=True), m.group(1)),
        text)
    for i, c in enumerate(codes):
        text = text.replace("\x00%d\x00" % i, c)
    return text


def _split_row(line):
    """表格一行 → 单元格列表（支持 \\| 转义竖线）。"""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    s = s.replace("\\|", "\x01")
    return [c.strip().replace("\x01", "|") for c in s.split("|")]


def _sep_aligns(sep_line):
    aligns = []
    for c in _split_row(sep_line):
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def _render_table(rows, aligns):
    """GFM 管道表：首行为表头，分隔行决定对齐。"""
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    parts = ['<table cellspacing="0" cellpadding="4" width="100%">']
    for ri, row in enumerate(rows):
        row = row + [""] * (ncol - len(row))
        parts.append("<tr>")
        for ci, cell in enumerate(row):
            tag = "th" if ri == 0 else "td"
            al = aligns[ci] if ci < len(aligns) else "left"
            parts.append('<%s align="%s">%s</%s>' % (tag, al, _inline(cell), tag))
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def markdown_to_html(text):
    """Markdown → HTML 片段。返回 (html, toc)，toc 为 (层级, 纯文本, 锚点) 列表。"""
    lines = text.replace("\r\n", "\n").split("\n")
    out, toc = [], []
    used = {}
    list_stack = []   # 每层 {"indent", "tag", "li_open"}
    para = []

    def flush_para():
        nonlocal para
        if para:
            out.append("<p>%s</p>" % _inline(" ".join(para)))
            para = []

    def close_lists():
        nonlocal list_stack
        while list_stack:
            st = list_stack.pop()
            if st["li_open"]:
                out.append("</li>")
            out.append("</%s>" % st["tag"])

    def add_list_item(indent, ordered, body):
        nonlocal list_stack
        if not list_stack or indent > list_stack[-1]["indent"]:
            list_stack.append({"indent": indent, "tag": "ol" if ordered else "ul", "li_open": False})
            out.append("<%s>" % list_stack[-1]["tag"])
        else:
            while len(list_stack) > 1 and list_stack[-1]["indent"] > indent:
                st = list_stack.pop()
                if st["li_open"]:
                    out.append("</li>")
                out.append("</%s>" % st["tag"])
            if indent < list_stack[-1]["indent"]:
                list_stack.append({"indent": indent, "tag": "ol" if ordered else "ul", "li_open": False})
                out.append("<%s>" % list_stack[-1]["tag"])
            elif list_stack[-1]["li_open"]:
                out.append("</li>")
        out.append("<li>%s" % body)
        list_stack[-1]["li_open"] = True

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # 标题
        m = _HEADING_RE.match(line)
        if m:
            flush_para()
            close_lists()
            level, title = len(m.group(1)), m.group(2).strip()
            slug = _slug(title)
            k = used.get(slug, 0)
            used[slug] = k + 1
            if k:
                slug = "%s-%d" % (slug, k)
            toc.append((level, _plain(title), slug))
            out.append("<h%d>%s</h%d>" % (level, _inline(title), level))
            i += 1
            continue

        # 围栏代码块
        if stripped.startswith("```"):
            flush_para()
            close_lists()
            buf = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append("<pre>%s</pre>" % _html.escape("\n".join(buf)))
            continue

        # 表格（当前行以 | 开头且下一行是分隔行）
        if stripped.startswith("|") and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1] or ""):
            flush_para()
            close_lists()
            aligns = _sep_aligns(lines[i + 1])
            rows = [_split_row(lines[i])]   # 首行为表头
            i += 2   # 跳过表头行与分隔行
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            out.append(_render_table(rows, aligns))
            continue

        # 分隔线
        if _HR_RE.match(line):
            flush_para()
            close_lists()
            out.append("<hr>")
            i += 1
            continue

        # 引用块
        if line.lstrip().startswith(">"):
            flush_para()
            close_lists()
            buf = []
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("<blockquote>%s</blockquote>" % "<br>".join(_inline(b) for b in buf))
            continue

        # 列表项（空行不结束列表，避免有序列表重新编号）
        m = _UL_RE.match(line) or _OL_RE.match(line)
        if m:
            flush_para()
            indent = len(m.group(1).expandtabs(4))
            ordered = m.group(0)[0].isdigit()
            add_list_item(indent, ordered, _inline(m.group(2)))
            i += 1
            continue

        # 空行
        if not stripped:
            flush_para()
            i += 1
            continue

        # 段落（连续多行合并）
        if not para:
            close_lists()
        para.append(stripped)
        i += 1

    flush_para()
    close_lists()
    return "\n".join(out), toc


# ---------------------------------------------------------------------------
# 只读查看窗口
# ---------------------------------------------------------------------------

class KnowledgeBaseDialog(QDialog):
    """左侧目录树 + 右侧只读正文的知识库窗口。"""

    def __init__(self, parent=None, md_path=None):
        super().__init__(parent)
        from app_theme import AppTheme   # 延迟导入：主题模块

        dark = AppTheme.is_dark_mode()
        c_text = AppTheme.safe_color("text", "#333333")
        c_dim = AppTheme.safe_color("mid", "#888888")
        c_mid = AppTheme.safe_color("mid", "#cccccc")
        c_alt = AppTheme.safe_color("alternate_base", "#f5f5f5")
        c_hl = AppTheme.safe_color("highlight", "#2196f3")
        c_hl_soft = AppTheme.alpha("highlight", 0.22)
        c_link = "#4f9cff" if dark else "#0066cc"
        mono = "Consolas, 'Microsoft YaHei'"

        self.setWindowTitle("帮助说明")
        try:
            avail = self.screen().availableGeometry()
            self.resize(min(1180, avail.width() - 80), min(960, avail.height() - 80))
        except Exception:
            self.resize(1100, 860)
        self.setMinimumSize(760, 520)

        # ---- 布局：左目录 / 右正文 ----
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left = QWidget()
        left.setObjectName("_KbSide")
        side_lay = QVBoxLayout(left)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(0)
        title = QLabel("目录")
        title.setObjectName("_KbSideTitle")
        self.tree = QTreeWidget()
        self.tree.setObjectName("_KbTree")
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setIndentation(14)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        side_lay.addWidget(title)
        side_lay.addWidget(self.tree, 1)

        self.browser = QTextBrowser()
        self.browser.setObjectName("_KbView")
        self.browser.setReadOnly(True)
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)

        splitter.addWidget(left)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 900])
        layout.addWidget(splitter)

        self.setStyleSheet(f"""
            QDialog {{ background: {AppTheme.safe_color('window', '#ffffff')}; }}
            #_KbSide {{ background: {AppTheme.safe_color('window', '#ffffff')};
                        border-right: 1px solid {c_mid}; }}
            #_KbSideTitle {{ font-size: 15px; font-weight: 600; color: {c_text};
                             padding: 12px 14px 6px 14px; }}
            #_KbTree {{ background: transparent; border: none; font-size: 13px; color: {c_text}; }}
            #_KbTree::item {{ padding: 4px 4px; }}
            #_KbTree::item:hover {{ background: {c_alt}; }}
            #_KbTree::item:selected {{ background: {c_hl_soft}; color: {c_text};
                                      border-left: 2px solid {c_hl}; }}
            #_KbTree::branch {{ background: transparent; }}
            #_KbView {{ background: {AppTheme.safe_color('base', '#ffffff')}; border: none;
                        selection-background-color: {c_hl_soft}; }}
        """)

        # Qt 富文本不读取默认样式表里 body 的 color：正文 / 表格文字跟随控件的调色板文字色，
        # 这里按主题显式设置（否则浅色主题下会沿用系统深色调色板，文字发白不可读）。
        from PySide6.QtGui import QPalette, QColor
        pal = self.browser.palette()
        pal.setColor(QPalette.ColorRole.Text, QColor(c_text))
        pal.setColor(QPalette.ColorRole.Highlight, QColor(c_hl))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor(AppTheme.safe_color("highlighted_text", "#ffffff")))
        self.browser.setPalette(pal)

        # Qt 富文本支持的样式子集（表头底色、边框、链接色等）
        self.browser.document().setDefaultStyleSheet(f"""
            body {{ font-family: 'Microsoft YaHei'; font-size: 14px; color: {c_text}; }}
            h1 {{ font-size: 22px; font-weight: 600; color: {c_text};
                  margin-top: 22px; margin-bottom: 12px;
                  border-bottom: 1px solid {c_mid}; padding-bottom: 6px; }}
            h2 {{ font-size: 18px; font-weight: 600; color: {c_text}; margin-top: 20px; margin-bottom: 10px; }}
            h3 {{ font-size: 15px; font-weight: 600; color: {c_text}; margin-top: 16px; margin-bottom: 8px; }}
            p {{ margin-top: 4px; margin-bottom: 8px; }}
            table {{ border-collapse: collapse; margin-top: 6px; margin-bottom: 12px; }}
            td, th {{ border: 1px solid {c_mid}; padding: 4px 8px; }}
            th {{ background-color: {c_alt}; font-weight: bold; }}
            a {{ color: {c_link}; text-decoration: none; }}
            code {{ font-family: {mono}; background-color: {c_alt}; }}
            pre {{ font-family: {mono}; background-color: {c_alt}; padding: 6px;
                   margin-top: 6px; margin-bottom: 12px; }}
            blockquote {{ color: {c_dim}; margin-left: 8px; margin-right: 8px;
                          margin-top: 6px; margin-bottom: 6px; }}
            hr {{ border: 0; border-top: 1px solid {c_mid}; }}
            ul, ol {{ margin-top: 4px; margin-bottom: 8px; }}
        """)

        self._toc = []          # [(层级, 纯文本, 锚点)]
        self._anchor_pos = []    # 每个标题在文档中的 y（文档坐标），未定位到为 None
        self._slug_to_idx = {}
        self._syncing = False

        self.tree.currentItemChanged.connect(self._on_tree_current)
        self.browser.anchorClicked.connect(self._on_anchor_clicked)
        self.browser.verticalScrollBar().valueChanged.connect(self._on_scroll)

        self._load(md_path or default_kb_path())

    # ---- 加载与渲染 ----

    def _load(self, path):
        md_text, error = None, None
        try:
            with open(path, "r", encoding="utf-8") as f:
                md_text = f.read()
        except Exception as e:
            error = str(e)
        if md_text is None:
            from app_theme import AppTheme
            self.browser.setHtml(
                "<p>未能加载知识库文件：</p><p><code>%s</code></p><p>%s</p>"
                % (_html.escape(path), _html.escape(error or "")))
            self.tree.clear()
            return

        html_body, self._toc = markdown_to_html(md_text)
        self.browser.setHtml(html_body)
        self._build_tree()
        self._collect_heading_positions()
        # 默认选中第一项
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    def _build_tree(self):
        self.tree.clear()
        parents = {}
        for idx, (level, text, slug) in enumerate(self._toc):
            self._slug_to_idx[slug] = idx
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.ItemDataRole.UserRole, idx)
            parent = parents.get(level - 1)
            if parent is not None:
                parent.addChild(item)
            else:
                self.tree.addTopLevelItem(item)
            parents[level] = item
            for deeper in [k for k in parents if k > level]:
                del parents[deeper]
        self.tree.expandAll()

    def _collect_heading_positions(self):
        """按顺序把目录项对到正文标题块上，记录每个标题的 y（用于目录 ↔ 滚动联动）。"""
        self._anchor_pos = []
        doc = self.browser.document()
        layout = doc.documentLayout()
        block = doc.begin()
        ti = 0
        while block.isValid() and ti < len(self._toc):
            if block.text().strip() == self._toc[ti][1]:
                self._anchor_pos.append(round(layout.blockBoundingRect(block).top()))
                ti += 1
            block = block.next()
        while len(self._anchor_pos) < len(self._toc):
            self._anchor_pos.append(None)

    def _scroll_to_idx(self, idx):
        if idx is None or idx < 0 or idx >= len(self._anchor_pos):
            return
        y = self._anchor_pos[idx]
        if y is None:
            return
        self._syncing = True
        try:
            bar = self.browser.verticalScrollBar()
            bar.setValue(max(0, y - 2))
            # 目标在文末时滚动条已到底、不会再触发 valueChanged，这里直接同步目录高亮
            item = self._item_for_idx(idx)
            if item is not None:
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
        finally:
            self._syncing = False

    # ---- 事件 ----

    def _on_tree_current(self, cur, _prev):
        if self._syncing or cur is None:
            return
        self._scroll_to_idx(cur.data(0, Qt.ItemDataRole.UserRole))

    def _on_anchor_clicked(self, url):
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(QUrl(url))
            return
        slug = url.fragment() if url.fragment() else url.toString().lstrip("#")
        self._scroll_to_idx(self._slug_to_idx.get(slug))

    def _on_scroll(self, value):
        """滚动正文时反向高亮当前章节（以最靠近视口顶部的标题为准）。"""
        if self._syncing or not self._anchor_pos:
            return
        bar = self.browser.verticalScrollBar()
        cur_idx = 0
        if value >= bar.maximum() and bar.maximum() > 0:
            cur_idx = len(self._anchor_pos) - 1
        else:
            for idx, y in enumerate(self._anchor_pos):
                if y is not None and y - 24 <= value:
                    cur_idx = idx
        item = self._item_for_idx(cur_idx)
        if item is not None and item is not self.tree.currentItem():
            self._syncing = True
            try:
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
            finally:
                self._syncing = False

    def _item_for_idx(self, idx):
        for item in self._iter_items(self.tree):
            if item.data(0, Qt.ItemDataRole.UserRole) == idx:
                return item
        return None

    @staticmethod
    def _iter_items(tree):
        stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._toc:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._collect_heading_positions)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._toc:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._collect_heading_positions)
