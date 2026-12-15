"""
Agent 脚本持久化：保存可复用的脚本（QSettings，当前用户）。
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QSettings

_ORG = "TurboLabel"
_APP = "LabelAgent"
_KEY_SKILLS = "agent_skills_v1"
_KEY_CATEGORIES = "agent_skill_categories_v1"
_KEY_FOLDER_EXPANDED = "agent_skill_folder_expanded_v1"
_KEY_LAST_SKILL = "agent_skill_last_selected_v1"
SKILL_FILE_FORMAT = "TurboLabel_agent_skills"
SKILL_FILE_VERSION = 1
UNCATEGORIZED_CATEGORY_ID = ""
DEFAULT_UNCATEGORIZED_NAME = "未分类"


def _settings() -> QSettings:
    return QSettings(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, _ORG, _APP)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_script(script: str) -> str:
    """规范化脚本文本，便于比较是否重复。"""
    return (script or "").replace("\r\n", "\n").strip()


def normalize_search_text(text: str) -> str:
    """搜索用规范化：去首尾空白、大小写不敏感、全角英数字转半角。"""
    text = (text or "").strip().casefold()
    chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            chars.append(chr(code - 0xFEE0))
        elif code == 0x3000:
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars)


def parse_search_keywords(query: str) -> List[str]:
    """从搜索框解析多个关键字（空白分隔，顺序无关）。"""
    import re

    parts = re.split(r"[\s\u3000]+", (query or "").strip())
    keys: List[str] = []
    seen: set = set()
    for part in parts:
        key = normalize_search_text(part)
        if key and key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


def skill_name_matches(name: str, keyword: str) -> bool:
    """所有关键字均出现在脚本名称中即匹配（仅名称，顺序无关）。"""
    keys = parse_search_keywords(keyword)
    if not keys:
        return True
    norm_name = normalize_search_text(name or "")
    return all(k in norm_name for k in keys)


def _normalize_chars_with_index_map(text: str) -> Tuple[str, List[int]]:
    """逐字符规范化，并保留 norm 下标到原文下标的映射。"""
    norm_chars: List[str] = []
    index_map: List[int] = []
    for i, ch in enumerate(text or ""):
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            nc = chr(code - 0xFEE0)
        elif code == 0x3000:
            nc = " "
        else:
            nc = ch
        norm_chars.append(nc.casefold())
        index_map.append(i)
    return "".join(norm_chars), index_map


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    sorted_ranges = sorted(ranges)
    merged: List[Tuple[int, int]] = [sorted_ranges[0]]
    for start, end in sorted_ranges[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def skill_name_highlight_ranges(name: str, query: str) -> List[Tuple[int, int]]:
    """在原始脚本名称中找出各关键字对应的高亮区间（用于列表绘制）。"""
    keywords = parse_search_keywords(query)
    if not keywords or not name:
        return []
    norm_name, index_map = _normalize_chars_with_index_map(name)
    if not index_map:
        return []
    ranges: List[Tuple[int, int]] = []
    for kw in keywords:
        start = 0
        while True:
            pos = norm_name.find(kw, start)
            if pos == -1:
                break
            end_pos = pos + len(kw)
            orig_start = index_map[pos]
            orig_end = index_map[end_pos - 1] + 1
            ranges.append((orig_start, orig_end))
            start = pos + 1
    return _merge_ranges(ranges)


def text_search_highlight_ranges(text: str, query: str) -> List[Tuple[int, int]]:
    """在文本中找出完整搜索词（保留内部空格，不拆分多关键字）的匹配区间。"""
    keyword = normalize_search_text(query)
    if not keyword or not text:
        return []
    norm_text, index_map = _normalize_chars_with_index_map(text)
    if not index_map:
        return []
    ranges: List[Tuple[int, int]] = []
    start = 0
    while True:
        pos = norm_text.find(keyword, start)
        if pos == -1:
            break
        end_pos = pos + len(keyword)
        orig_start = index_map[pos]
        orig_end = index_map[end_pos - 1] + 1
        ranges.append((orig_start, orig_end))
        start = pos + 1
    return ranges


def find_skill_by_script(script: str) -> Optional[Dict[str, Any]]:
    """按脚本内容查找已保存脚本（忽略首尾空白与换行差异）。"""
    norm = normalize_script(script)
    if not norm:
        return None
    for skill in load_skills():
        if normalize_script(skill.get("script", "")) == norm:
            return skill
    return None


def find_skill_by_name(name: str, exclude_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """按名称查找脚本（名称 trim 后精确匹配）。"""
    key = (name or "").strip()
    if not key:
        return None
    for skill in load_skills():
        if exclude_id and skill.get("id") == exclude_id:
            continue
        if (skill.get("name") or "").strip() == key:
            return skill
    return None


def load_skills() -> List[Dict[str, Any]]:
    raw = _settings().value(_KEY_SKILLS, "") or ""
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    skills = [s for s in data if isinstance(s, dict) and s.get("id")]
    skills.sort(key=lambda s: s.get("updated_at") or s.get("created_at") or "", reverse=True)
    return skills


def _persist(skills: List[Dict[str, Any]]) -> None:
    s = _settings()
    s.setValue(_KEY_SKILLS, json.dumps(skills, ensure_ascii=False))
    s.sync()


def get_skill(skill_id: str) -> Optional[Dict[str, Any]]:
    for skill in load_skills():
        if skill.get("id") == skill_id:
            return skill
    return None


def save_skill(
    *,
    name: str,
    description: str,
    script: str,
    skill_id: Optional[str] = None,
    category_id: Optional[str] = None,
    imported_from_py: Optional[bool] = None,
) -> Dict[str, Any]:
    """新建或更新脚本，返回保存后的条目。"""
    name = (name or "").strip()
    script = (script or "").strip()
    if not name:
        raise ValueError("脚本名称不能为空")
    if not script:
        raise ValueError("脚本不能为空")

    skills = load_skills()
    now = _now_iso()
    entry: Dict[str, Any]
    if skill_id:
        entry = None  # type: ignore
        for i, skill in enumerate(skills):
            if skill.get("id") == skill_id:
                entry = {
                    **skill,
                    "name": name,
                    "description": (description or "").strip(),
                    "script": script,
                    "updated_at": now,
                }
                if category_id is not None:
                    entry["category_id"] = (category_id or "").strip()
                if imported_from_py is not None:
                    entry["imported_from_py"] = imported_from_py
                skills[i] = entry
                break
        if entry is None:
            raise ValueError("脚本不存在")
    else:
        entry = {
            "id": str(uuid.uuid4()),
            "name": name,
            "description": (description or "").strip(),
            "script": script,
            "created_at": now,
            "updated_at": now,
            "category_id": (category_id or "").strip() if category_id is not None else "",
        }
        if imported_from_py is not None:
            entry["imported_from_py"] = imported_from_py
        skills.append(entry)

    _persist(skills)
    return entry


def delete_skill(skill_id: str) -> bool:
    skills = load_skills()
    new_skills = [s for s in skills if s.get("id") != skill_id]
    if len(new_skills) == len(skills):
        return False
    _persist(new_skills)
    return True


def clear_uncategorized_skills() -> int:
    """删除所有未分类（category_id 为空）的脚本，返回删除数量。"""
    skills = load_skills()
    remaining = [s for s in skills if (s.get("category_id") or "").strip()]
    deleted = len(skills) - len(remaining)
    if deleted:
        _persist(remaining)
    return deleted


def load_categories() -> List[Dict[str, Any]]:
    raw = _settings().value(_KEY_CATEGORIES, "") or ""
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    categories = [c for c in data if isinstance(c, dict) and c.get("id")]
    categories.sort(
        key=lambda c: (c.get("sort_order", 0), (c.get("name") or "").casefold())
    )
    return categories


def _persist_categories(categories: List[Dict[str, Any]]) -> None:
    s = _settings()
    s.setValue(_KEY_CATEGORIES, json.dumps(categories, ensure_ascii=False))
    s.sync()


def find_category_by_name(name: str, exclude_id: Optional[str] = None, parent_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    key = (name or "").strip()
    if not key:
        return None
    for category in load_categories():
        if exclude_id and category.get("id") == exclude_id:
            continue
        if parent_id is not None and (category.get("parent_id") or "") != parent_id:
            continue
        if (category.get("name") or "").strip() == key:
            return category
    return None


def get_category_name(category_id: Optional[str]) -> str:
    cid = (category_id or "").strip()
    if not cid:
        return DEFAULT_UNCATEGORIZED_NAME
    for category in load_categories():
        if category.get("id") == cid:
            return (category.get("name") or "").strip() or DEFAULT_UNCATEGORIZED_NAME
    return DEFAULT_UNCATEGORIZED_NAME


def create_category(name: str, parent_id: str = "") -> Dict[str, Any]:
    name = (name or "").strip()
    if not name:
        raise ValueError("分类名称不能为空")
    if name == DEFAULT_UNCATEGORIZED_NAME:
        raise ValueError(f"不能使用保留名称「{DEFAULT_UNCATEGORIZED_NAME}」")
    if find_category_by_name(name, parent_id=parent_id):
        raise ValueError(f"「{name}」在该层级已存在")
    if parent_id:
        parent = get_category(parent_id)
        if not parent:
            raise ValueError("父分类不存在")
    categories = load_categories()
    sort_order = max((c.get("sort_order", 0) for c in categories), default=-1) + 1
    entry = {
        "id": str(uuid.uuid4()),
        "name": name,
        "parent_id": parent_id,
        "sort_order": sort_order,
        "created_at": _now_iso(),
    }
    categories.append(entry)
    _persist_categories(categories)
    return entry


def get_category(category_id: str) -> Optional[Dict[str, Any]]:
    for category in load_categories():
        if category.get("id") == category_id:
            return category
    return None


def get_child_categories(parent_id: str) -> List[Dict[str, Any]]:
    children = [c for c in load_categories() if (c.get("parent_id") or "") == parent_id]
    children.sort(
        key=lambda c: (c.get("sort_order", 0), (c.get("name") or "").casefold())
    )
    return children


def _get_all_descendant_ids(category_id: str) -> Set[str]:
    """递归获取所有子孙分类 ID（不含自身）。"""
    ids: Set[str] = set()
    for child in get_child_categories(category_id):
        ids.add(child["id"])
        ids |= _get_all_descendant_ids(child["id"])
    return ids


def rename_category(category_id: str, name: str) -> Dict[str, Any]:
    name = (name or "").strip()
    if not name:
        raise ValueError("分类名称不能为空")
    if name == DEFAULT_UNCATEGORIZED_NAME:
        raise ValueError(f"不能使用保留名称「{DEFAULT_UNCATEGORIZED_NAME}」")
    categories = load_categories()
    entry: Optional[Dict[str, Any]] = None
    for c in categories:
        if c.get("id") == category_id:
            entry = c
            break
    if entry is None:
        raise ValueError("分类不存在")
    parent_id = entry.get("parent_id") or ""
    existing = find_category_by_name(name, exclude_id=category_id, parent_id=parent_id)
    if existing:
        raise ValueError(f"「{name}」在该层级已存在")
    for i, category in enumerate(categories):
        if category.get("id") == category_id:
            entry = {**category, "name": name, "updated_at": _now_iso()}
            categories[i] = entry
            break
    _persist_categories(categories)
    return entry


def delete_category(category_id: str) -> bool:
    categories = load_categories()
    target = None
    for c in categories:
        if c.get("id") == category_id:
            target = c
            break
    if target is None:
        return False
    parent_id = target.get("parent_id") or ""

    all_ids = _get_all_descendant_ids(category_id)
    all_ids.add(category_id)

    new_categories = [c for c in categories if c.get("id") not in all_ids]
    if len(new_categories) >= len(categories):
        return False

    skills = load_skills()
    changed = False
    for i, skill in enumerate(skills):
        if (skill.get("category_id") or "") in all_ids:
            skills[i] = {**skill, "category_id": parent_id}
            changed = True
    _persist_categories(new_categories)
    if changed:
        _persist(skills)
    return True


def move_skills_to_category(skill_ids: List[str], category_id: Optional[str]) -> int:
    """将脚本移动到指定分类；category_id 为空表示未分类。返回移动条数。"""
    target = (category_id or "").strip()
    if target:
        if not any(c.get("id") == target for c in load_categories()):
            raise ValueError("目标分类不存在")
    ids = {sid for sid in skill_ids if sid}
    if not ids:
        return 0
    skills = load_skills()
    moved = 0
    for i, skill in enumerate(skills):
        if skill.get("id") not in ids:
            continue
        current = (skill.get("category_id") or "").strip()
        if current == target:
            continue
        skills[i] = {**skill, "category_id": target}
        moved += 1
    if moved:
        _persist(skills)
    return moved


def _unique_copy_skill_name(base: str) -> str:
    candidate = f"{base} (副本)"
    if not find_skill_by_name(candidate):
        return candidate
    n = 2
    while find_skill_by_name(f"{base} (副本{n})"):
        n += 1
    return f"{base} (副本{n})"


def copy_skills_to_category(skill_ids: List[str], category_id: Optional[str]) -> int:
    """复制脚本到指定分类，原脚本保留不动。返回成功复制条数。"""
    target = (category_id or "").strip()
    if target:
        if not any(c.get("id") == target for c in load_categories()):
            raise ValueError("目标分类不存在")
    copied = 0
    for sid in skill_ids:
        if not sid:
            continue
        skill = get_skill(sid)
        if not skill:
            continue
        script = normalize_script(skill.get("script", ""))
        if not script:
            continue
        new_name = _unique_copy_skill_name((skill.get("name") or "未命名脚本").strip())
        save_skill(
            name=new_name,
            description=skill.get("description") or "",
            script=script,
            category_id=target,
        )
        copied += 1
    return copied


def group_skills_by_category(skills: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """按分类 id 分组脚本；空 id 表示未分类。"""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for skill in skills:
        cid = (skill.get("category_id") or "").strip()
        grouped.setdefault(cid, []).append(skill)
    for items in grouped.values():
        items.sort(
            key=lambda s: (
                (s.get("name") or "").casefold(),
                s.get("updated_at") or s.get("created_at") or "",
            )
        )
    return grouped


def load_skill_folder_expanded_state() -> Dict[str, bool]:
    """读取调用脚本窗口中各分类文件夹的展开状态（category_id -> expanded）。"""
    raw = _settings().value(_KEY_FOLDER_EXPANDED, "") or ""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): bool(v) for k, v in data.items()}


def save_skill_folder_expanded_state(state: Dict[str, bool]) -> None:
    """持久化分类文件夹展开状态。"""
    s = _settings()
    s.setValue(_KEY_FOLDER_EXPANDED, json.dumps(state, ensure_ascii=False))
    s.sync()


def load_skill_last_selected() -> str:
    """读取上次关闭调用脚本面板时选中的脚本 ID。"""
    return _settings().value(_KEY_LAST_SKILL, "") or ""


def save_skill_last_selected(skill_id: str) -> None:
    """持久化当前选中的脚本 ID。"""
    s = _settings()
    s.setValue(_KEY_LAST_SKILL, skill_id)
    s.sync()


_IMPORTED_SKILL_DESCRIPTION = (
    ""
)

_ROOT_PATH_VAR_NAMES = frozenset({
    "root_dir", "root", "root_path", "base_dir", "base_path", "input_dir", "input_path",
    "output_dir", "output_path", "data_dir", "data_path", "work_dir", "target_dir",
    "src_dir", "dst_dir", "folder", "dir_path", "image_dir", "json_dir", "save_dir", "path",
    "root_1", "root_2", "root_3", "root_4", "root_5", "root_all",
    "source_directory", "destination_directory", "target_directory",
    "source", "dest", "dst", "target", "save",
})

_STRING_ASSIGN_RE = re.compile(
    r'^(\w+)\s*=\s*((?:r|u|f|rf|fr)?)(["\'])(.*?)\3\s*(#.*)?$'
)
_INPUT_ASSIGN_RE = re.compile(r"^(\w+)\s*=\s*input\s*\((.*)\)\s*(#.*)?$")
_MAIN_GUARD_RE = re.compile(
    r"""^if\s+__name__\s*==\s*(['"])__main__\1\s*:\s*(#.*)?$"""
)


def _path_like_input_prompt(prompt_expr: str) -> bool:
    text = (prompt_expr or "").lower()
    return any(k in text for k in ("路径", "目录", "folder", "path", "dir", "root"))


def _unwrap_main_guard(script: str) -> Tuple[str, List[str]]:
    """展开 if __name__ == '__main__': 代码块，便于 Agent 直接执行。"""
    lines = script.splitlines()
    notes: List[str] = []
    out: List[str] = []
    i = 0
    changed = False
    while i < len(lines):
        stripped = lines[i].strip()
        if _MAIN_GUARD_RE.match(stripped):
            changed = True
            i += 1
            while i < len(lines):
                block_line = lines[i]
                if block_line.strip() and not block_line.startswith((" ", "\t")):
                    break
                if block_line.startswith("    "):
                    out.append(block_line[4:])
                elif block_line.startswith("\t"):
                    out.append(block_line[1:])
                else:
                    out.append(block_line)
                i += 1
            continue
        out.append(lines[i])
        i += 1
    if changed:
        pass
        # notes.append("已展开 if __name__ == '__main__' 代码块以适配 Agent 执行")
    return "\n".join(out), notes


def _adapt_input_path_lines(script: str) -> Tuple[str, List[str]]:
    notes: List[str] = []
    new_lines: List[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        m = _INPUT_ASSIGN_RE.match(stripped)
        if m:
            var_name, prompt_expr = m.group(1), m.group(2)
            if _path_like_input_prompt(prompt_expr) or _looks_like_path_variable(var_name):
                indent = line[: len(line) - len(stripped)]
                new_lines.append(f"{indent}# {stripped}  # 导入时已改为 root_folder")
                new_lines.append(f"{indent}{var_name} = root_folder")
                # notes.append(f"已将 input() 路径输入 {var_name} 改为 root_folder")
                continue
        new_lines.append(line)
    return "\n".join(new_lines), notes


def _remove_json_dump_writes(script: str) -> Tuple[str, List[str]]:
    """检测并注释掉 json.dump() 回写操作（Agent 执行后自动写回）。"""
    lines = script.splitlines()
    notes: List[str] = []
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(
            r'^(\s*)with\s+open\s*\((.+?),\s*["\']w["\'][^)]*\)\s+as\s+(\w+)\s*:\s*$',
            line,
        )
        if m:
            indent = m.group(1)
            fh_var = m.group(3)
            if i + 1 < len(lines):
                ns = lines[i + 1].strip()
                if re.match(
                    r'json\.dump\s*\(.*?,\s*' + re.escape(fh_var) + r'\s*[),]',
                    ns,
                ):
                    out.append(f"{indent}# {line.strip()}  # Agent 自动写回，已注释")
                    out.append(f"{indent}# {lines[i + 1].strip()}")
                    i += 2
                    continue
        out.append(line)
        i += 1
    result = "\n".join(out)
    if result != script:
        pass
        # notes.append("已注释 json.dump 显式回写（Agent 自动写回数据）")
    return result, notes


def adapt_imported_skill_script(script: str) -> Tuple[str, List[str]]:
    """
    导入时改写脚本：展开 __main__、input 路径、硬编码根路径改为 root_folder。
    """
    from label_agent_executor import normalize_agent_script

    notes: List[str] = []
    script = normalize_agent_script(script or "")
    script, main_notes = _unwrap_main_guard(script)
    notes.extend(main_notes)
    script, input_notes = _adapt_input_path_lines(script)
    notes.extend(input_notes)
    new_lines: List[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            new_lines.append(line)
            continue
        m = _STRING_ASSIGN_RE.match(stripped)
        if m:
            var_name, _, _, value = m.group(1), m.group(2), m.group(3), m.group(4)
            if _is_absolute_path_literal(value) and _looks_like_path_variable(var_name):
                indent = line[: len(line) - len(stripped)]
                new_lines.append(f"{indent}# {stripped}  # 导入时已改为 root_folder")
                new_lines.append(f"{indent}{var_name} = root_folder")
                # notes.append(f"已将 {var_name} 改为 root_folder")
                continue
        new_lines.append(line)

    result = "\n".join(new_lines)
    result, dump_notes = _remove_json_dump_writes(result)
    notes.extend(dump_notes)
    if re.search(r'''["'][A-Za-z]:[/\\][^"']*["']''', result):
        # notes.append("脚本中仍可能存在硬编码路径，请改为 root_folder 或 list_all_*()")
        pass
    elif "root_folder" not in result and re.search(
        r"\b(os\.walk|os\.listdir|glob\.glob|shutil\.)\s*\(\s*['\"][^'\"]+['\"]",
        result,
    ):
        notes.append("建议将 os.walk/listdir/glob 的根路径参数改为 root_folder")
    return result, notes


_EXTERNAL_IMPORT_WARN = frozenset({
    "xlwt", "xlrd", "openpyxl", "natsort", "tqdm",
    "pandas", "matplotlib", "skimage", "sklearn",
    "PIL", "Image", "tensorflow", "torch", "premailer",
})


def diagnose_agent_script_issues(script: str) -> List[str]:
    """检测与 TurboLabel Agent 执行环境不兼容的常见写法。"""
    issues: List[str] = []
    s = script or ""
    if not s.strip():
        return ["脚本为空"]

    uses_files = bool(
        re.search(r"\bfor\s+\w+\s+in\s+files\b", s)
        or re.search(r"""item\s*\[\s*['"]data['"]\s*\]""", s)
    )
    has_json_io = bool(re.search(r"\bjson\.(load|dump)\s*\(", s))
    has_open_write = bool(re.search(r"""open\s*\([^)]*['"][wa]""", s))

    if has_json_io and not uses_files:
        issues.append(
            "脚本通过 json.load/json.dump 直接读写 JSON，但未修改 files 中的 item['data']；"
            "执行结束后 write_files 会用内存中的旧数据覆盖磁盘改动"
        )
    if has_open_write and has_json_io and not uses_files:
        issues.append(
            "脚本 open(..., 'w') 写 JSON 文件；应改为修改 item['data']，由工具自动写回"
        )
    if re.search(r"\bos\.walk\s*\(", s) and re.search(r"\.json", s, re.I) and not uses_files:
        issues.append(
            "使用 os.walk 扫描 JSON；批量改标注请改用 list_all_json_paths() 或 for item in files: 修改 item['data']"
        )
    if re.search(r"\bglob\.glob\s*\(", s) and not re.search(r"list_all_(json|image)_paths", s):
        if re.search(r"\.(json|jpg|jpeg|png|bmp|tif|tiff|webp)", s, re.I):
            issues.append(
                "使用 glob 枚举文件；JSON 请用 list_all_json_paths()，图片请用 list_all_image_paths()"
            )
    if re.search(r"\binput\s*\(", s):
        issues.append("Agent 不支持交互 input()；路径请改用已注入的 root_folder")
    if re.search(r"if\s+__name__\s*==", s):
        issues.append("存在 if __name__ == '__main__'；Agent 需展开为顶层可执行代码")
    if re.search(r"""["'][A-Za-z]:[/\\][^"']*["']""", s):
        pass
        # issues.append("存在硬编码绝对路径；应改为 root_folder 或 list_all_*()")

    # D: 检测外部 import（非注入标准库）
    import_lines = re.findall(r'^(?:import\s+(\S+)|from\s+(\S+)\s+import)', s, re.MULTILINE)
    for m in import_lines:
        mod = (m[0] or m[1]).split(".")[0]
        if mod in _EXTERNAL_IMPORT_WARN:
            issues.append(
                f"脚本使用了「{mod}」库，Agent 环境默认未注入，执行前请确认是否已安装"
            )
    return issues


def adapt_skill_script_for_agent(script: str) -> Tuple[str, List[str]]:
    """
    将外部/单机脚本适配为 Agent 可正确执行的写法（规则层）。
    返回 (适配后脚本, 说明/待人工确认项)。
    """
    adapted, notes = adapt_imported_skill_script(script or "")
    remaining = diagnose_agent_script_issues(adapted)
    for issue in remaining:
        if issue not in notes:
            notes.append(issue)
    return adapted, notes


def _is_absolute_path_literal(value: str) -> bool:
    v = (value or "").strip()
    if not v:
        return False
    if re.match(r"^[A-Za-z]:[/\\]", v):
        return True
    if v.startswith("\\\\") or (v.startswith("/") and not v.startswith("//")):
        return True
    return False


def _looks_like_path_variable(name: str) -> bool:
    key = name.lower()
    if key in _ROOT_PATH_VAR_NAMES:
        return True
    return key.endswith(("_dir", "_path", "_folder", "_root", "_directory"))


def _normalize_import_item(item: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("脚本条目格式无效")
    script = normalize_script(item.get("script", ""))
    if not script:
        raise ValueError("脚本缺少脚本内容")
    name = (item.get("name") or "").strip() or "未命名脚本"
    description = (item.get("description") or "").strip()
    result: Dict[str, Any] = {"name": name, "description": description, "script": script}
    category = (item.get("category") or "").strip()
    if category:
        result["category"] = category
    return result


def _finalize_import_item(item: Dict[str, Any], *, from_py: bool) -> Tuple[Dict[str, Any], List[str]]:
    script, adapt_notes = adapt_imported_skill_script(item["script"])
    out = {**item, "script": script}
    if from_py and not out.get("description"):
        out["description"] = _IMPORTED_SKILL_DESCRIPTION
    return out, adapt_notes


def import_skills_into_store(
    items: List[Dict[str, Any]],
    category_id: Optional[str] = None,
) -> Tuple[int, int, List[str]]:
    """
    将解析后的脚本写入本地库。
    返回 (新增数, 跳过数, 提示信息列表)。跳过含：脚本内容已存在、脚本名称与本地重复。
    """
    added = 0
    skipped = 0
    notes: List[str] = []
    cat_cache: Dict[str, str] = {}
    for item in items:
        script = item["script"]
        if find_skill_by_script(script):
            skipped += 1
            continue
        name = item["name"]
        if find_skill_by_name(name):
            skipped += 1
            notes.append(f"「{name}」与已有脚本同名，已跳过")
            continue

        effective_cat_id = category_id
        if effective_cat_id is None:
            cat_name = (item.get("category") or "").strip()
            if cat_name:
                if cat_name not in cat_cache:
                    if cat_name == DEFAULT_UNCATEGORIZED_NAME:
                        cat_cache[cat_name] = UNCATEGORIZED_CATEGORY_ID
                    else:
                        existing = find_category_by_name(cat_name)
                        if existing:
                            cat_cache[cat_name] = existing["id"]
                        else:
                            entry = create_category(cat_name)
                            cat_cache[cat_name] = entry["id"]
                effective_cat_id = cat_cache[cat_name]
            else:
                effective_cat_id = UNCATEGORIZED_CATEGORY_ID

        save_skill(
            name=name,
            description=item["description"],
            script=script,
            category_id=effective_cat_id,
            imported_from_py=item.get("imported_from_py", False),
        )
        added += 1
    return added, skipped, notes


def parse_import_file(path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """从脚本包 JSON 或 Python 脚本解析待导入条目，并适配 root_folder。"""
    adapt_notes: List[str] = []
    if not path or not os.path.isfile(path):
        raise ValueError("文件不存在")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        with open(path, "r", encoding="utf-8") as f:
            script = f.read()
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        name = stem or "导入脚本"
        item, notes = _finalize_import_item(
            {"name": name, "description": "", "script": normalize_script(script)},
            from_py=True,
        )
        item["imported_from_py"] = True
        adapt_notes.extend(notes)
        return [item], adapt_notes

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    if not raw.strip():
        raise ValueError("文件为空")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"不是合法的 JSON 脚本包: {e}") from e

    items_raw: List[Any] = []
    if isinstance(data, dict):
        if data.get("format") == SKILL_FILE_FORMAT or "skills" in data:
            skills = data.get("skills")
            if not isinstance(skills, list):
                raise ValueError("脚本包中 skills 字段无效")
            items_raw = skills
        elif "script" in data:
            items_raw = [data]
        else:
            raise ValueError("无法识别的脚本文件格式")
    elif isinstance(data, list):
        items_raw = data
    else:
        raise ValueError("无法识别的脚本文件格式")

    if not items_raw:
        raise ValueError("脚本文件中没有可导入的脚本")
    items: List[Dict[str, Any]] = []
    for raw_item in items_raw:
        if not isinstance(raw_item, dict):
            continue
        item, notes = _finalize_import_item(_normalize_import_item(raw_item), from_py=False)
        items.append(item)
        adapt_notes.extend(notes)
    if not items:
        raise ValueError("脚本文件中没有可导入的脚本")
    return items, adapt_notes


def build_export_payload(
    skills: List[Dict[str, Any]],
    group_by_category: bool = False,
) -> Dict[str, Any]:
    """构建单文件脚本包 JSON 结构（不含本地 id）。"""
    cat_name_map: Dict[str, str] = {}
    if group_by_category:
        for cat in load_categories():
            cid = cat.get("id")
            if cid:
                cat_name_map[cid] = cat.get("name") or DEFAULT_UNCATEGORIZED_NAME
    items = []
    for skill in skills:
        script = normalize_script(skill.get("script", ""))
        if not script:
            continue
        entry: Dict[str, Any] = {
            "name": (skill.get("name") or "").strip() or "未命名脚本",
            "description": (skill.get("description") or "").strip(),
            "script": script,
        }
        if group_by_category:
            cid = (skill.get("category_id") or "").strip()
            entry["category"] = cat_name_map.get(cid) if cid else DEFAULT_UNCATEGORIZED_NAME
        items.append(entry)
    if not items:
        raise ValueError("没有可导出的脚本")
    return {
        "format": SKILL_FILE_FORMAT,
        "version": SKILL_FILE_VERSION,
        "exported_at": _now_iso(),
        "skills": items,
    }


_KEY_USER_ALLOWED_LIBS = "agent_user_allowed_libraries_v1"


def get_user_allowed_libraries() -> Set[str]:
    """获取用户已批准导入的第三方库列表。"""
    raw = _settings().value(_KEY_USER_ALLOWED_LIBS, "") or ""
    if not raw:
        return set()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return set()
    if not isinstance(data, list):
        return set()
    return {name.strip() for name in data if isinstance(name, str) and name.strip()}


def add_user_allowed_library(name: str) -> None:
    """将第三方库加入用户允许导入列表并持久化。"""
    name = name.strip()
    if not name:
        return
    allowed = get_user_allowed_libraries()
    if name in allowed:
        return
    allowed.add(name)
    _settings().setValue(
        _KEY_USER_ALLOWED_LIBS,
        json.dumps(sorted(allowed), ensure_ascii=False),
    )
    _settings().sync()


def export_skills_to_file(
    path: str,
    skills: List[Dict[str, Any]],
    group_by_category: bool = False,
) -> int:
    """导出为一个 JSON 脚本包文件，返回导出条数。"""
    payload = build_export_payload(skills, group_by_category=group_by_category)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return len(payload["skills"])


def suggest_export_filename(skills: List[Dict[str, Any]]) -> str:
    """生成默认导出文件名。"""
    if len(skills) == 1:
        name = (skills[0].get("name") or "skill").strip() or "skill"
        safe = re.sub(r'[<>:"/\\|?*]', "_", name)[:80]
        return f"{safe}.json"
    return "agent_skills.json"
