# -*- coding: utf-8 -*-
"""第三方代码相似度扫描（开源合规自查）。

把本项目全部 .py 的每个函数，与任意指定的上游项目源码的每个函数做
「归一化代码行」比对，找出疑似复制的函数，用于发布前确认未引入
不兼容许可证的代码。

两级比对：
- L1 精确行：去掉注释 / 空白 / docstring 后逐行完全相同；
- L2 匿名行：再把所有标识符替换成占位符（捕捉只改变量名的复制）。

用法（--upstream 可重复，指向任一上游项目的源码目录或已安装的包目录）：
    python tools/license_similarity_scan.py --upstream "<上游项目源码目录>" \
        --upstream "<另一上游包目录>" --out 扫描报告.md
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import keyword
import os
import re
import sys
import tokenize
from collections import defaultdict

IDENT = re.compile(r"^[A-Za-z_]\w*$")
TRIVIAL = {"try:", "else:", "pass", "return", "return None", "continue", "break",
           "except:", "except Exception:", "finally:", "return False", "return True",
           "@staticmethod", "@classmethod", "@property", "super().__init__()", "..."}


def _iter_py_files(root: str, exclude_dirs=()):
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in exclude_dirs and not d.startswith(".")
                  and d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".py"):
                yield os.path.join(dp, fn)


def _read(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _strip_comment_and_strings(line: str) -> str:
    line = re.sub(r"#.*$", "", line)
    line = re.sub(r"\"[^\"]*\"", '""', line)
    line = re.sub(r"'[^']*'", "''", line)
    line = re.sub(r"\s+", "", line)
    return line.strip()


def _normalize_lines(src: str) -> list:
    """归一化函数体：去注释/字符串/空白/琐碎行。"""
    out = []
    try:
        # 去掉 docstring：按 token 流粗略处理
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        toks = []
    doc_ranges = []
    i = 0
    while i < len(toks) - 1:
        if toks[i].type == tokenize.STRING and toks[i].string[:1] in "\"'":
            prev = [t for t in toks[:i] if t.type not in (tokenize.NL, tokenize.NEWLINE,
                                                           tokenize.COMMENT, tokenize.INDENT,
                                                           tokenize.DEDENT, tokenize.ENCODING)]
            if prev and prev[-1].type == tokenize.OP and prev[-1].string in ":\n" \
                    and prev[-1].line.strip().endswith(":"):
                doc_ranges.append((toks[i].start[0], toks[i].end[0]))
        i += 1
    for ln, raw in enumerate(src.splitlines(), 1):
        if any(a <= ln <= b for a, b in doc_ranges):
            continue
        s = _strip_comment_and_strings(raw)
        if len(s) < 12 or s in TRIVIAL:
            continue
        out.append(s)
    return out


_SIMPLE_ASSIGN = re.compile(r"^X\.X=(None|True|False|-?\d+(\.\d+)?|\[\]|\{\}|\"\"|''|\(\))$")


def _anonymize(line: str) -> str:
    parts = re.split(r"(\W+)", line)
    return "".join(p if not IDENT.match(p) or keyword.iskeyword(p) else "X" for p in parts)


def _anonymize_lines(lines):
    """匿名行；纯属性赋字面量（self.x = None 等）没有判别力，直接剔除。"""
    out = []
    for x in lines:
        a = _anonymize(x)
        if _SIMPLE_ASSIGN.match(a):
            continue
        out.append(a)
    return out


def _hash(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).hexdigest()


def extract_functions(root: str, exclude_dirs=()):
    """返回 [{file, func, lines, alines}]；lines 为 L1 归一化行，alines 为 L2 匿名行。"""
    funcs = []
    for path in _iter_py_files(root, exclude_dirs):
        try:
            tree = ast.parse(_read(path))
        except SyntaxError:
            continue
        rel = os.path.relpath(path, root)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    src = ast.get_source_segment(_read(path), node) or ""
                except Exception:
                    src = ""
                lines = _normalize_lines(src)
                if len(lines) < 6:
                    continue
                alines = _anonymize_lines(lines)
                funcs.append({"file": rel, "func": node.name, "line": node.lineno,
                              "lines": lines, "alines": alines})
    return funcs


def build_index(funcs):
    """索引：L1 归一化行 2-gram，L2 匿名行 3-gram。"""
    idx1, idx2 = defaultdict(list), defaultdict(list)
    for i, f in enumerate(funcs):
        for g in set(_ngrams(f["lines"], 2)):
            idx1[g].append(i)
        for g in set(_ngrams(f["alines"], 3)):
            idx2[g].append(i)
    return idx1, idx2


def _ngrams(seq, n):
    return [_hash("\n".join(seq[i:i + n])) for i in range(len(seq) - n + 1)]


def compare(targets, ups, idx1, idx2, min_lines, min_ratio):
    """按连续行匹配：L1 = 归一化行连续 2 行相同（≥ min_lines 行参与），
    L2 = 匿名行连续 3 行相同（捕捉只改变量名 / 字符串的复制）。"""
    results = []
    for t in targets:
        for level, seq, idx, n, need_lines in (("L1", t["lines"], idx1, 2, min_lines),
                                                ("L2", t["alines"], idx2, 3, min_lines)):
            grams = _ngrams(seq, n)
            if not grams:
                continue
            hits = defaultdict(int)
            for g in set(grams):
                for ui in idx.get(g, ()):
                    hits[ui] += 1
            for ui, ng in hits.items():
                u = ups[ui]
                if ng < 1:
                    continue
                # 参与匹配的行数 ≈ 匹配到的 n-gram 覆盖的行
                matched_lines = min(len(t["lines"]), ng + n - 1)
                if matched_lines < need_lines or matched_lines / max(1, len(t["lines"])) < min_ratio:
                    continue
                results.append({"level": level, "n": matched_lines, "grams": ng, "tgt": t, "up": u,
                                "tgt_n": len(t["lines"]), "up_n": len(u["lines"])})
    # 同一目标函数只保留每个级别最强的命中
    best = {}
    for r in results:
        key = (r["level"], id(r["tgt"]))
        if key not in best or r["n"] > best[key]["n"]:
            best[key] = r
    results = sorted(best.values(), key=lambda r: (-r["n"], r["tgt"]["file"]))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--upstream", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-lines", type=int, default=4)
    ap.add_argument("--min-ratio", type=float, default=0.25)
    a = ap.parse_args()

    targets = extract_functions(a.project, exclude_dirs={".git", "tools", "__pycache__"})
    ups, labels = [], []
    for u in a.upstream:
        fs = extract_functions(u)
        for f in fs:
            f["file"] = os.path.basename(u.rstrip("\\/")) + "/" + f["file"]
        ups.extend(fs)
        labels.append((os.path.basename(u.rstrip("\\/")), len(fs)))

    idx1, idx2 = build_index(ups)
    results = compare(targets, ups, idx1, idx2, a.min_lines, a.min_ratio)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("# 第三方代码相似度扫描报告\n\n")
        f.write(f"- 项目：`{a.project}`，函数数 {len(targets)}（≥6 行有效代码）\n")
        for name, n in labels:
            f.write(f"- 上游：`{name}`，函数数 {n}\n")
        f.write(f"- 阈值：L1 归一化代码行连续 2 行相同且参与匹配 ≥ {a.min_lines} 行、占目标函数 ≥ {a.min_ratio:.0%}；"
                f"L2 匿名行（标识符替换为占位符）连续 3 行相同，同样门槛\n\n")
        f.write("## 命中列表\n\n")
        f.write("| 级别 | 项目函数 | 上游函数 | 匹配行/目标行/上游行 | 连续片段数 |\n|---|---|---|---|---|\n")
        for r in results:
            t, u = r["tgt"], r["up"]
            f.write(f"| {r['level']} | `{t['file']}:{t['func']}` (L{t['line']}) | `{u['file']}:{u['func']}` "
                    f"| {r['n']} / {r['tgt_n']} / {r['up_n']} | {r['grams']} |\n")
        f.write("\n## 命中明细（项目函数中与上游相同的连续行）\n\n")
        for r in results:
            t, u = r["tgt"], r["up"]
            f.write(f"### {r['level']} `{t['file']}:{t['func']}` ← `{u['file']}:{u['func']}`\n\n")
            if r["level"] == "L1":
                ul = {_hash(x) for x in u["lines"]}
                marked = [i for i in range(len(t["lines"]) - 1)
                          if _hash(t["lines"][i]) in ul and _hash(t["lines"][i + 1]) in ul]
            else:
                ug = set(_ngrams(u["alines"], 3))
                # 匿名行索引 -> 原始行索引
                keep = [i for i, x in enumerate(t["lines"])
                        if not _SIMPLE_ASSIGN.match(_anonymize(x))]
                ta = [_anonymize(t["lines"][i]) for i in keep]
                tg = _ngrams(ta, 3)
                marked = [keep[i] for i in range(len(ta) - 2) if tg[i] in ug]
                t_lines_show = t["lines"]
            shown = set()
            for i in marked:
                for j in (i, i + 1, i + 2):
                    if j not in shown and j < len(t_lines_show):
                        shown.add(j)
                        f.write(f"    {t_lines_show[j][:140]}\n")
                f.write("\n")
            f.write("\n")
    print(f"targets={len(targets)} upstream={len(ups)} hits={len(results)} -> {a.out}")
    for r in results[:60]:
        print(r["level"], r["n"], r["tgt"]["file"], r["tgt"]["func"], "<-", r["up"]["file"], r["up"]["func"])


if __name__ == "__main__":
    main()
