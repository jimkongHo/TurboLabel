# -*- coding: utf-8 -*-
"""AI 助理工具手册问答：把 docs/知识库 下的 Markdown 切成带来源的条目，
按用户问题做轻量检索，将相关条目作为参考上下文附给模型。

用户在 AI 助理里直接问「锁定标签在哪」「反馈窗口怎么打开」之类的问题时，
模型据此回答功能位置 / 按键作用 / 操作步骤，无需用户手动上传文档。

实现要点（独立实现，仅借鉴「切块 + 词重合度检索」这一思路）：
- 切条：以标题层级拼出「章 › 节 › 小节」来源路径；表格逐行、段落逐段成条；
  代码围栏跳过；表头行剔除；来源里 Dock 面板的左右位置抹掉（面板可拖动）。
- 分词：先去掉疑问 / 填充词与语气助词；中文切相邻二字组，英文 / 数字 / 快捷键按整词。
- 打分：问题词与条目词的重合度 × 逆文档频率（越少见的词越能区分），
  命中标题路径加权，泛化操作词降权；按问题词数设最低分门槛过滤闲聊。
- 缓存：以 (路径, mtime, 大小) 指纹判定工具手册是否变化，变了才重建索引。
"""

from __future__ import annotations

import math
import os
import re
import sys
import threading

# 工具手册相对程序目录的位置；打包（onedir）后模块在 <dist>/TurboLabel/_internal/，
# 对应 spec 的 datas 项 ('docs/知识库', 'docs/知识库')。若 exe 同级另有 docs/知识库
# 则优先用它——更新工具手册只需替换该目录，不必重新打包。
_KB_SUBDIR = os.path.join("docs", "知识库")


def _resolve_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    bundled = os.path.join(here, _KB_SUBDIR)
    try:
        if getattr(sys, "frozen", False):
            beside_exe = os.path.join(
                os.path.dirname(os.path.abspath(sys.executable)), _KB_SUBDIR)
            if os.path.isdir(beside_exe):
                return beside_exe
    except Exception:
        pass
    return bundled


KB_ROOT = _resolve_root()

# ---------------------------------------------------------------- 分词规则
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_RUN = re.compile(r"[A-Za-z0-9_+./:%-]+")
# 分词前整段剔除的疑问 / 填充词，避免与关键词组成跨字二字组（「怎么导出」→「么导」）稀释得分
_FILLER_PHRASE = re.compile(
    r"怎么样|怎样|怎么|如何|什么意思|什么作用|有什么用|有什么|是什么|是啥|"
    r"干什么用|干什么|干嘛|是干啥|啥意思|啥作用|哪里|在哪|在什么地方|什么位置|"
    r"请问|告诉我|能不能|可不可以|一下|这个|那个|用处|作用|意思|功能|介绍|效果")
# 语气 / 结构助词：「点的大小」与工具手册里的「点大小」须切成同样的二字组才对得上
_PARTICLE = re.compile(r"[的了啦吗呢啊呀]")
# 几乎每条都出现、区分不了的二字组，直接不计
_DROP_GRAMS = frozenset({
    "什么", "怎么", "哪里", "在哪", "作用", "功能", "介绍", "效果", "如何",
    "这个", "那个", "可以", "使用", "意思", "怎样", "请问", "告诉", "一下",
    "有什", "么意", "么作", "么用", "么样", "是什", "的意", "些什", "个什",
})
# 泛化的动词 / 操作词：问题里几乎总会出现，却不指向具体功能（「怎么调整」「在哪里更改」），
# 在工具手册里恰好少见时 IDF 会误当成特征词，这里统一降权；具体名词（点大小、线宽、锁定）不受影响
_SOFT_WORDS = frozenset({
    "更改", "调整", "修改", "改标", "设置", "设定", "配置", "进行", "操作",
    "方法", "位置", "显示", "打开", "关闭", "启用", "禁用", "切换", "改变",
    "变动", "调大", "调小",
})
_SOFT_FACTOR = 0.25
_PATH_BONUS = 1.6
_LATIN_WEIGHT = 1.5

# 每轮最多注入的条目数 / 字符数（控制 token）
TOP_K = 6
MAX_CHARS = 4500
# 判定为「工具问题」的关键词：命中则至少给章节目录，提示模型工具手册里有哪些内容
_TOOL_QUERY = re.compile(
    r"功能|按钮|图标|菜单|面板|快捷键|在哪|怎么用|如何用|什么意思|什么作用|"
    r"有什么用|怎么设|在哪里|怎么打|怎么进|怎么开|怎么关|标签列表|工具列|"
    r"审核模式|标注模式|AI 助理|AI助理|手册|知识库|导出|导入|备份|筛选|锁定|涂抹|反馈|批注|组合")


def _split_words(text: str) -> dict:
    """中文相邻二字组（权重 1）+ 英文 / 数字 / 快捷键整词（权重 _LATIN_WEIGHT）。"""
    freq: dict = {}
    if not text:
        return freq
    text = _FILLER_PHRASE.sub(" ", text.lower())
    text = _PARTICLE.sub("", text)
    for run in _CJK_RUN.findall(text):
        if len(run) < 2:
            continue  # 单字没有区分意义，却会因极少见而拿满分
        for i in range(len(run) - 1):
            gram = run[i:i + 2]
            if gram in _DROP_GRAMS:
                continue
            freq[gram] = freq.get(gram, 0.0) + 1.0
    for word in _LATIN_RUN.findall(text):
        word = word.strip(".:-")
        if len(word) < 2 and not word.isdigit():
            continue
        freq[word] = freq.get(word, 0.0) + _LATIN_WEIGHT
    return freq


# ---------------------------------------------------------------- 切条
_HEAD = re.compile(r"^(#{1,4})\s+(.*?)\s*$")
_TABLE_DIV = re.compile(r"^\|[\s:\-|]+\|\s*$")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
# 来源路径里 Dock 面板的左右位置（面板可拖动，回答不应说绝对位置）；「左侧工具列」固定，保留
_SIDE_PAREN = re.compile(r"[（(]\s*(?:默认[^）)]*)?[左右]侧[^）)]*[）)]")
_SIDE_DOCK = re.compile(r"[左右]侧\s*(Dock\s*)?面板")


def _neutralize_path(path: str) -> str:
    path = _SIDE_PAREN.sub("", path)
    path = _SIDE_DOCK.sub(lambda m: "Dock 面板" if m.group(1) else "面板", path)
    return re.sub(r"\s{2,}", " ", path).strip()


def _cell_row(cells: list) -> str:
    cells = [c.strip() for c in cells]
    while cells and not cells[-1]:
        cells.pop()
    if not cells:
        return ""
    # 工具手册表格：最后一列是说明，前面的列都是名称，合并成「名称：说明」
    # 两列：控件 | 功能介绍；三列：工具 | 进入方式 | 操作；多列原样拼接
    if len(cells) == 2:
        return f"{cells[0]}：{cells[1]}"
    if len(cells) == 3:
        return f"{cells[0]} / {cells[1]}：{cells[2]}"
    return " ｜ ".join(cells)


def _md_to_blocks(text: str, fallback_title: str):
    """返回 (条目列表, 章节目录)。目录按一级标题（章）分组：[[章, [节, ...]], ...]。

    切条只认标题路径、与文件个数无关：工具手册无论是多个分册还是合并成的单文件，
    切条与检索都一致；目录按章分组后，单文件也能列出「章 → 节」目录。
    """
    blocks: list = []
    outline: list = []
    stack: list = []
    para: list = []
    in_fence = False

    def src() -> str:
        return _neutralize_path(" › ".join(stack)) or fallback_title

    def flush_para():
        body = " ".join(s.strip() for s in para if s.strip())
        para.clear()
        if not body:
            return
        body = _MD_LINK.sub(r"\1", body)  # 链接只留文字
        if len(body) >= 6:
            blocks.append({"path": src(), "body": body[:1000], "title": False})

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            flush_para()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        head = _HEAD.match(line)
        if head:
            flush_para()
            level = len(head.group(1))
            title = head.group(2).strip()
            stack = stack[: level - 1] + [title]
            if level == 1:
                outline.append([title, []])
            elif level == 2:
                if not outline:
                    outline.append([fallback_title, []])
                outline[-1][1].append(title)
            continue
        if line.startswith("|"):
            flush_para()
            if _TABLE_DIV.match(line):
                # 分隔线的上一行一定是表头，不是知识点，去掉
                if blocks and blocks[-1].get("row"):
                    blocks.pop()
                continue
            cells = line.strip().strip("|").split("|")
            row = _cell_row(cells)
            if row:
                blocks.append({"path": src(), "body": row, "row": True,
                               "title": False})
            continue
        if not line.strip():
            flush_para()
            continue
        para.append(line)
    flush_para()
    return blocks, outline


# ---------------------------------------------------------------- 索引与缓存
def _fingerprint(paths: list) -> tuple:
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((p, int(st.st_mtime), int(st.st_size)))
        except OSError:
            out.append((p, 0, 0))
    return tuple(out)


class _Store:
    """线程安全的索引容器：指纹未变则复用，变了整体重建。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.root = ""
        self.sig = None
        self.blocks: list = []
        self.outline: list = []
        self.df: dict = {}
        self.error = ""

    def ensure(self, root: str) -> None:
        files = []
        if os.path.isdir(root):
            files = [os.path.join(root, n) for n in sorted(os.listdir(root))
                     if n.lower().endswith(".md")]
        sig = _fingerprint(files)
        with self._lock:
            if (self.root == root and self.sig == sig
                    and (self.blocks or not sig)):
                return
            self.sig = sig
            self._rebuild(root, files)

    def _rebuild(self, root: str, files: list) -> None:
        blocks: list = []
        outline: list = []
        err = ""
        for p in files:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception as e:  # 单个文件读失败不影响其它
                err = f"读取失败 {os.path.basename(p)}: {e}"
                continue
            title = os.path.splitext(os.path.basename(p))[0]
            file_blocks, file_outline = _md_to_blocks(text, title)
            for b in file_blocks:
                b["file"] = title
            blocks.extend(file_blocks)
            for chapter, sections in file_outline:
                if sections:
                    outline.append(f"{chapter}：{'、'.join(sections)}")
        for b in blocks:
            b["tok"] = _split_words(b["path"] + " " + b["body"])
        df: dict = {}
        for b in blocks:
            for t in b["tok"]:
                df[t] = df.get(t, 0) + 1
        self.root = root
        self.blocks = blocks
        self.outline = outline
        self.df = df
        self.error = err if files else f"未找到工具手册目录：{root}"


_STORE = _Store()


# ---------------------------------------------------------------- 对外接口
def kb_root() -> str:
    return KB_ROOT


def index_info() -> dict:
    """索引状态（供提示 / 调试）：目录、文件数、条目数、错误。"""
    _STORE.ensure(KB_ROOT)
    return {
        "root": _STORE.root,
        "files": len(_STORE.sig or ()),
        "blocks": len(_STORE.blocks),
        "error": _STORE.error,
    }


def is_tool_query(text: str) -> bool:
    return bool(text) and bool(_TOOL_QUERY.search(text))


def retrieve(query: str, limit: int = TOP_K) -> list:
    """按问题检索，返回按得分降序的条目（附带 score）。"""
    _STORE.ensure(KB_ROOT)
    q = _split_words(query)
    if not q:
        return []
    blocks = _STORE.blocks
    df = _STORE.df
    n = max(1, len(blocks))

    def idf(t: str) -> float:
        d = df.get(t, 0)
        return 1.0 + math.log(n / d) if d else 1.0 + math.log(n)

    # 门槛：问题词越多要求命中越多，避免闲聊（「今天天气怎么样」）误命中；
    # 只有一两个词的问题（「all」「F1」）则只要有命中就算
    floor = 5.0 if len(q) >= 3 else 0.5
    scored = []
    for b in blocks:
        btok = b.get("tok") or {}
        ptok = _split_words(b.get("path", ""))
        score = 0.0
        for t, w in q.items():
            if t not in btok:
                continue
            factor = _SOFT_FACTOR if t in _SOFT_WORDS else 1.0
            bonus = _PATH_BONUS if t in ptok else 1.0
            score += w * idf(t) * factor * bonus
        if score >= floor:
            scored.append((score, b))
    scored.sort(key=lambda x: -x[0])
    out = []
    for score, b in scored[:limit]:
        d = dict(b)
        d["score"] = round(score, 2)
        out.append(d)
    return out


def compose_reference(query: str, limit: int = TOP_K, budget: int = MAX_CHARS) -> str:
    """生成附给模型的【工具手册参考】文本块；与工具无关的问题返回空串。

    - 有命中：注入前 limit 条（控制总字数），每条带来源路径。
    - 无命中但像工具问题：只注入章节目录，让模型能告诉用户工具手册里有哪些内容。
    - 其余（寒暄、与工具无关的聊天）：不注入，节省 token。
    """
    hits = retrieve(query, limit=limit)
    if hits:
        parts: list = []
        used = 0
        for h in hits:
            piece = f"[{h['path']}]\n{h['body']}"
            if used + len(piece) > budget and parts:
                break
            parts.append(piece)
            used += len(piece)
        return (
            "【工具手册参考（按问题检索，共 %d 条）】\n"
            "以下是 TurboLabel 工具手册中与问题相关的条目，仅供你作答时参考："
            "请直接说明功能所在的面板 / 菜单、按键的作用和操作步骤，"
            "不要出现「根据工具手册」「根据您提供的条目」「参考资料」等暴露来源的措辞，也不要复述本段说明。\n"
            "注意：Dock 面板（标签列表、图片列表、标签管理、反馈窗口、对比结果、AI 标注等）"
            "的位置可以由用户拖动自定义，即使条目里写了「默认停靠左侧 / 右侧」，"
            "回答时也不要说面板「位于左侧 / 右侧」，改用「视图菜单 → 某面板」或面板标题名指代，"
            "并说明关闭后可从「视图」菜单重新打开；固定的工具列、菜单、按钮、快捷键照常说明。\n\n" % len(parts)
            + "\n\n".join(parts)
        )
    if is_tool_query(query) and _STORE.outline:
        return (
            "【工具手册参考（未检索到精确条目，以下为章节目录）】\n"
            "工具手册中没有与问题直接对应的条目。可以告诉用户目前能查到以下章节、请对方指明具体按钮名称；"
            "不要编造功能，也不要出现「工具手册」「条目」等暴露来源的措辞。\n"
            + "\n".join(_STORE.outline)
        )
    return ""