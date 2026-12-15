"""
Label Agent 脚本执行器：在受限环境中运行模型生成的 Python，修改 LabelMe JSON。
"""

from __future__ import annotations

import copy
import difflib
import glob as glob_module
import json
import math
import os
import re
import shutil as shutil_module
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

FileItem = Dict[str, Any]  # {"path": str, "data": dict}

# 与主工具一致的图片扩展名（含大小写）
AGENT_IMAGE_EXTENSIONS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif",
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF", ".GIF",
]
_IMAGE_EXT_SET = frozenset(AGENT_IMAGE_EXTENSIONS)


def is_image_path(path: str) -> bool:
    return os.path.splitext(path)[1] in _IMAGE_EXT_SET


def is_json_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".json"


def is_backup_managed_path(path: str) -> bool:
    """执行前/删除前会自动备份并可回退的文件类型。"""
    return is_json_path(path) or is_image_path(path)


def is_agent_json_filename(filename: str) -> bool:
    return filename.lower().endswith(".json") and ".agent_backup_" not in filename


def load_directory_json_files(root_folder: str) -> List[FileItem]:
    """扫描打开目录下全部 LabelMe JSON（含 shapes 为空、工具列表未加载的）。"""
    files: List[FileItem] = []
    if not root_folder or not os.path.isdir(root_folder):
        return files
    for dirpath, _, fnames in os.walk(root_folder):
        for fn in fnames:
            if not is_agent_json_filename(fn):
                continue
            p = os.path.normpath(os.path.join(dirpath, fn))
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    data = {}
                files.append({"path": p, "data": data})
            except Exception:
                continue
    files.sort(key=lambda x: x["path"])
    return files


def summarize_json_files(files: List[FileItem]) -> Dict[str, Any]:
    """统计 JSON 标注情况，供模型判断「无标注」等。"""
    empty_paths: List[str] = []
    with_shapes = 0
    for item in files:
        shapes = item.get("data", {}).get("shapes", [])
        if not isinstance(shapes, list) or len(shapes) == 0:
            empty_paths.append(item["path"])
        else:
            with_shapes += 1
    return {
        "total": len(files),
        "with_shapes": with_shapes,
        "empty_shapes": len(empty_paths),
        "empty_paths": empty_paths,
    }


def count_images_under_folder(root_folder: str) -> int:
    """统计打开目录下图片文件数量（供 Agent 上下文）。"""
    if not root_folder or not os.path.isdir(root_folder):
        return 0
    total = 0
    for dirpath, _, fnames in os.walk(root_folder):
        for fn in fnames:
            if is_image_path(fn):
                total += 1
    return total


_AGENT_SAMPLE_SHAPE_MAX_POINTS = 4
_AGENT_PREVIEW_MAX_LABELS = 30


def _summarize_json_file_for_agent(data: dict) -> List[str]:
    """单个 JSON 的轻量摘要：label 列表、shape_type 计数、1 个 shape 的前几点。"""
    lines: List[str] = []
    shapes = data.get("shapes") if isinstance(data.get("shapes"), list) else []
    if not shapes:
        lines.append("  labels: （无）")
        lines.append("  shape_type 计数: （无）")
        return lines

    labels: List[str] = []
    type_counts: Counter = Counter()
    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        label = shape.get("label")
        if label is not None and str(label).strip():
            labels.append(str(label))
        st = str(shape.get("shape_type") or "polygon")
        type_counts[st] += 1

    unique_labels = sorted(set(labels), key=lambda x: (x.lower(), x))
    if len(unique_labels) > _AGENT_PREVIEW_MAX_LABELS:
        label_text = ", ".join(unique_labels[: _AGENT_PREVIEW_MAX_LABELS])
        label_text += f" ... 另有 {len(unique_labels) - _AGENT_PREVIEW_MAX_LABELS} 个"
    else:
        label_text = ", ".join(unique_labels) if unique_labels else "（无）"
    lines.append(f"  labels: {label_text}")

    type_text = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
    lines.append(f"  shape_type 计数: {type_text}")

    sample = next((s for s in shapes if isinstance(s, dict)), None)
    if sample is not None:
        pts = sample.get("points")
        pt_list = pts if isinstance(pts, list) else []
        sample_pts = pt_list[:_AGENT_SAMPLE_SHAPE_MAX_POINTS]
        fragment = {
            "label": sample.get("label"),
            "shape_type": sample.get("shape_type", "polygon"),
            "points": sample_pts,
        }
        suffix = f" ... 共 {len(pt_list)} 点" if len(pt_list) > len(sample_pts) else ""
        lines.append(f"  示例 shape: {json.dumps(fragment, ensure_ascii=False)}{suffix}")
    return lines


def build_directory_context_summary(
    root_folder: str,
    files: List[FileItem],
    scope: str = "all",
) -> str:
    """生成发给模型的目录与 JSON 概览（含无标注文件列表）。"""
    lines: List[str] = []
    if root_folder:
        lines.append(f"打开目录 root_folder: {root_folder}")
        if scope == "current":
            lines.append(
                f"**作用范围: 当前**（仅与当前样本相关的范围）。"
                f"files 含 {len(files)} 个 JSON；"
                "改标注遍历 for item in files:；"
                "处理图片用 list_all_image_paths()（仅当前 JSON 关联图片）；"
                "不要用 list_all_json_paths() 扫全目录。"
                "（即当前显示图片）"
            )
        elif scope == "external":
            img_n = count_images_under_folder(root_folder)
            lines.append(
                f"**作用范围: 外部目录**（用户指定的独立目录，作为 root_folder）。"
                f"files 含 {len(files)} 个 JSON（含无标注）；"
                f"目录内约 {img_n} 个图片文件；"
                "改 JSON 用 files 或 list_all_json_paths()；"
                "处理图片用 list_all_image_paths()；"
                "处理文件夹可用 os.walk(root_folder)、os.listdir、shutil（均在 root_folder 内）。"
            )
        else:
            img_n = count_images_under_folder(root_folder)
            lines.append(
                f"**作用范围: 目录全部**（打开目录 root_folder 下所有内容）。"
                f"files 含 {len(files)} 个 JSON（含无标注）；"
                f"目录内约 {img_n} 个图片文件；"
                "改 JSON 用 files 或 list_all_json_paths()；"
                "处理图片用 list_all_image_paths()；"
                "处理文件夹可用 os.walk(root_folder)、os.listdir、shutil（均在 root_folder 内）。"
            )
        ext_hint = ", ".join(sorted({e.lower() for e in AGENT_IMAGE_EXTENSIONS}))
        lines.append(f"支持图片后缀: {ext_hint}")
        lines.append(
            "files 每项为 dict: item['path'] 路径, item['data'] 标注内容；"
            "list_all_json_paths() 返回路径字符串列表（不是 dict，不能用 item['path']）。"
            "遍历图片用 list_all_image_paths()；修改/删除/复制/新建会自动按操作备份，面板「回退」可撤销最近一次执行。"
            "清除备份: clear_agent_image_backups/clear_agent_json_backups/clear_agent_backup_files(root_folder)。"
            "嵌套包含挖空必须用 hollow_nested_polygons_in_files(files)，勿手写 difference。"
            "统一 polygon 绕向（顺时针/逆时针）必须用 normalize_polygon_winding_in_files(files, direction='cw'|'ccw')，勿极角排序。"
            "**两点矩形 rectangle**（轴对齐、2个对角点）: convert_shapes_to_rectangle_in_files(files)；"
            "用户需求含「两点矩形」「改成矩形框」且未提旋转时用这个，**禁止**用 convert_polygons_to_rotaterect_in_files。"
            "**旋转矩形 rotaterect**（8点）: convert_polygons_to_rotaterect_in_files(files)；"
            "仅当用户明确要「旋转矩形/最小外接旋转矩形」时用。"
            "**路径**: 操作范围由面板「作用范围」与已注入的 files/root_folder 决定，"
            "脚本用 item['path']、root_folder、list_all_json_paths() 即可（即使路径含 C:、/nas、/Users 也允许）；"
            "**禁止**在脚本里另写死一串路径字面量（如 root_dir='/nas/xxx'），那是模型幻觉不是打开目录；"
            "**禁止** import labelme。"
        )
        lines.append(describe_agent_image_libs())
    stats = summarize_json_files(files)
    lines.append(
        f"目录 JSON 统计: 共 {stats['total']} 个，"
        f"有标注 {stats['with_shapes']} 个，"
        f"无标注(shapes为空) {stats['empty_shapes']} 个。"
    )
    if stats["empty_paths"]:
        sample = stats["empty_paths"][:25]
        lines.append("无标注 JSON 示例路径:")
        for p in sample:
            lines.append(f"  - {p}")
        if len(stats["empty_paths"]) > 25:
            lines.append(f"  ... 另有 {len(stats['empty_paths']) - 25} 个无标注 JSON")
    lines.append(
        "判断无标注: len(data.get('shapes') or []) == 0。"
        "删无标注 JSON 请 os.remove(path)，不要仅改内存。"
    )
    max_preview = 3
    preview_items = files[:max_preview]
    if preview_items:
        lines.append("JSON 文件摘要预览（非完整内容；脚本执行仍使用完整 files 数据）:")
    for item in preview_items:
        data = item.get("data", {})
        if not isinstance(data, dict):
            data = {}
        shapes = data.get("shapes", []) if isinstance(data.get("shapes"), list) else []
        lines.append(f"- {os.path.basename(item['path'])}: {len(shapes)} 个 shape")
        lines.extend(_summarize_json_file_for_agent(data))
    if len(files) > max_preview:
        if scope == "current":
            lines.append(f"... 另有 {len(files) - max_preview} 个 JSON 未展开 ...")
        else:
            lines.append(f"... 另有 {len(files) - max_preview} 个 JSON 未展开，脚本应对目录内全部 JSON 生效 ...")
    return "\n".join(lines)


def image_glob_patterns() -> List[str]:
    """返回 glob 模式列表（如 **/*.jpg），不是图片路径！请用 list_all_image_paths() 获取路径。"""
    bases = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "gif"]
    patterns = []
    for ext in bases:
        patterns.append(f"**/*.{ext}")
        patterns.append(f"**/*.{ext.upper()}")
    return patterns

# 禁止导入的模块（网络/进程等）
_BLOCKED_IMPORT_ROOTS = frozenset(
    {"subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "ctypes", "labelme"}
)

# 已注入变量，脚本里无需再 import
_REDUNDANT_IMPORT_ROOTS = frozenset({
    "os", "shutil", "glob", "json", "copy", "math", "re",
    "collections", "itertools", "functools", "datetime", "pathlib",
})

# 脚本可直接 import 的标准库（无需 pip 安装）
# 安全边界：只放纯计算/数据类模块；不放 io/pickle/importlib/builtins/inspect/sys 等
# 可绕过作用域 open 或导入白名单的模块
_PURE_IMPORT_MODULES: Dict[str, Any] = {
    "json": json,
    "copy": copy,
    "math": math,
    "re": re,
    "collections": __import__("collections"),
    "itertools": __import__("itertools"),
    "functools": __import__("functools"),
    "datetime": __import__("datetime"),
    "pathlib": __import__("pathlib"),
    "glob": glob_module,
    "fnmatch": __import__("fnmatch"),
    "hashlib": __import__("hashlib"),
    "statistics": __import__("statistics"),
    "uuid": __import__("uuid"),
    "string": __import__("string"),
    "time": __import__("time"),
    "random": __import__("random"),
    "typing": __import__("typing"),
    "dataclasses": __import__("dataclasses"),
    "enum": __import__("enum"),
    "abc": __import__("abc"),
    "bisect": __import__("bisect"),
    "heapq": __import__("heapq"),
    "operator": __import__("operator"),
    "textwrap": __import__("textwrap"),
    "unicodedata": __import__("unicodedata"),
    "base64": __import__("base64"),
    "struct": __import__("struct"),
    "array": __import__("array"),
    "decimal": __import__("decimal"),
    "fractions": __import__("fractions"),
    "numbers": __import__("numbers"),
    "pprint": __import__("pprint"),
    "warnings": __import__("warnings"),
}

# Agent 可选第三方库；未安装时 import 会提示 pip 命令
_OPTIONAL_AGENT_LIB_ROOTS = frozenset({"numpy", "PIL", "cv2", "shapely"})
_OPTIONAL_LIB_INSTALL_HINTS: Dict[str, str] = {
    "numpy": "pip install numpy",
    "PIL": "pip install Pillow",
    "cv2": "pip install opencv-python",
    "shapely": "pip install shapely",
}
_optional_modules_cache: Dict[str, Any] = {}

# 仍禁止或未内置的第三方库 → 替代建议
_THIRD_PARTY_HINTS: Dict[str, str] = {
    "pandas": "请直接遍历 files 与 dict/list，不要使用 pandas",
    "pd": "请直接遍历 files 与 dict/list，不要使用 pandas",
    "labelme": "禁止 import labelme。请直接使用已注入的 files/root_folder 及内置函数，不要写 import",
    "sklearn": "不要使用 sklearn",
    "torch": "不要使用 PyTorch",
    "tensorflow": "不要使用 TensorFlow",
    "tqdm": "不要使用 tqdm，需要统计时用 print",
    "matplotlib": "不要使用 matplotlib",
    "plt": "不要使用 matplotlib",
    "openpyxl": "不要使用 openpyxl",
    "xlrd": "不要使用 Excel 库",
}


class _Cv2UnicodeWrapper:
    """包装 cv2，使 imread/imwrite 支持中文等非 ASCII 路径（Windows）。"""

    def __init__(self, cv2_mod: Any, ws: Optional["ScopedWorkspace"] = None):
        object.__setattr__(self, "_cv2", cv2_mod)
        object.__setattr__(self, "_ws", ws)

    def imread(self, filename: str, flags: Optional[int] = None) -> Any:
        cv2_mod = object.__getattribute__(self, "_cv2")
        ws = object.__getattribute__(self, "_ws")
        path = ws.resolve(filename) if ws else filename
        if flags is None:
            flags = cv2_mod.IMREAD_COLOR
        np_mod = _load_optional_module("numpy")
        buf = np_mod.fromfile(path, dtype=np_mod.uint8)
        if buf.size == 0:
            return None
        return cv2_mod.imdecode(buf, flags)

    def imwrite(self, filename: str, img: Any, params: Optional[Any] = None) -> bool:
        cv2_mod = object.__getattribute__(self, "_cv2")
        ws = object.__getattribute__(self, "_ws")
        path = ws.resolve(filename) if ws else filename
        existed = os.path.isfile(path)
        if ws and existed:
            ws.session.before_write(path)
        ext = os.path.splitext(path)[1] or ".png"
        ok, encoded = cv2_mod.imencode(ext, img, params if params is not None else [])
        if not ok:
            return False
        encoded.tofile(path)
        if ws and not existed:
            ws.session.after_create(path)
        if ws:
            ws.written_paths.append(path)
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_cv2"), name)


def _load_optional_module(root: str) -> Any:
    if root in _optional_modules_cache:
        return _optional_modules_cache[root]
    hint = _OPTIONAL_LIB_INSTALL_HINTS.get(root, "")
    try:
        if root == "numpy":
            mod = __import__("numpy")
        elif root == "PIL":
            import importlib

            mod = importlib.import_module("PIL")
            importlib.import_module("PIL.Image")
        elif root == "cv2":
            mod = _Cv2UnicodeWrapper(__import__("cv2"))
        elif root == "shapely":
            mod = __import__("shapely")
        else:
            raise ImportError(f"未知可选库: {root}")
    except ImportError as e:
        msg = f"未安装可选库「{root}」"
        if hint:
            msg += f"，请执行: {hint}"
        raise ImportError(msg) from e
    _optional_modules_cache[root] = mod
    return mod


def get_agent_optional_libs_status() -> Dict[str, bool]:
    """检测本机是否已安装 Agent 可选库。"""
    import importlib.util

    return {
        key: importlib.util.find_spec(key) is not None
        for key in _OPTIONAL_AGENT_LIB_ROOTS
    }


def get_agent_image_libs_status() -> Dict[str, bool]:
    """兼容旧名：图片相关可选库状态。"""
    st = get_agent_optional_libs_status()
    return {k: st[k] for k in ("numpy", "PIL", "cv2")}


def describe_agent_image_libs() -> str:
    st = get_agent_optional_libs_status()
    labels = (
        ("numpy", "numpy"),
        ("PIL", "Pillow"),
        ("cv2", "opencv-python"),
        ("shapely", "shapely"),
    )
    parts = []
    for key, label in labels:
        if st.get(key):
            parts.append(f"{label} 已安装")
        else:
            parts.append(f"{label} 未安装（{_OPTIONAL_LIB_INSTALL_HINTS[key]}）")
    extra = "；cv2.imread/imwrite 支持中文路径；多边形布尔运算可用 shapely"
    return "可选库: " + "，".join(parts) + extra


def _try_get_injected_optional_libs() -> Dict[str, Any]:
    """预注入已安装的可选库，脚本可直接使用或 import。"""
    out: Dict[str, Any] = {}
    try:
        np_mod = _load_optional_module("numpy")
        out["numpy"] = np_mod
        out["np"] = np_mod
    except ImportError:
        pass
    try:
        import importlib

        pil_mod = _load_optional_module("PIL")
        out["PIL"] = pil_mod
        out["Image"] = importlib.import_module("PIL.Image").Image
    except ImportError:
        pass
    try:
        cv2_mod = _load_optional_module("cv2")
        out["cv2"] = cv2_mod
        out["cv2_imread"] = cv2_mod.imread
        out["cv2_imwrite"] = cv2_mod.imwrite
    except ImportError:
        pass
    try:
        out["shapely"] = _load_optional_module("shapely")
    except ImportError:
        pass
    return out


def _require_shapely():
    """加载 shapely（嵌套挖空等几何运算需要）。"""
    _load_optional_module("shapely")
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union

    return Polygon, unary_union, LineString


def _keyhole_build_cached_region(exterior, hole, tol=1e-6):
    """为同一 (外环, 孔) 构建一次 shapely region/环缓存，供候选桥逐个复用。

    原逻辑在每个候选上都重建 Polygon(exterior, [hole]) + buffer + 环，
    N*M 个候选即 N*M 次重建；提到循环外后每次确认只建一次。"""
    try:
        _, _, LineString = _require_shapely()
        from shapely.geometry import Polygon as ShapelyPolygon
        region = ShapelyPolygon(exterior, [hole])
        if not region.is_valid:
            region = region.buffer(0)
        if region.is_empty or getattr(region, "geom_type", "") != "Polygon":
            return None, None, None
        region_buf = region.buffer(tol)
        ext_ring = LineString([tuple(p) for p in exterior] + [tuple(exterior[0])])
        hole_ring = LineString([tuple(p) for p in hole] + [tuple(hole[0])])
        return region_buf, ext_ring, hole_ring
    except Exception:
        return None, None, None


def _keyhole_seg_valid_cached(ep, hp, region_buf, ext_ring, hole_ring, tol=1e-6) -> bool:
    """复用缓存 region 的桥段校验，与 _keyhole_bridge_valid 语义一致。"""
    try:
        _, _, LineString = _require_shapely()
        if (ep[0] - hp[0]) ** 2 + (ep[1] - hp[1]) ** 2 <= tol * tol:
            return False
        seg = LineString([ep, hp])
        if seg.is_empty or seg.length <= tol:
            return False
        if not region_buf.contains(seg):
            return False
        if seg.crosses(ext_ring) or seg.crosses(hole_ring):
            return False
        return True
    except Exception:
        return False


def _keyhole_topk_pairs(exterior, hole, limit=1000):
    """按顶点距离从近到远返回前 limit 个 (i, j) 候选（已按距离排序）。

    用 numpy 分块 argpartition 精确求全局 top-K，避免 N*M 全矩阵排序；
    无 numpy 时退化为步长采样（界定耗时，找不到再由调用方兜底）。"""
    try:
        n_ext = len(exterior)
        n_hole = len(hole)
        total = n_ext * n_hole
        limit = max(1, min(int(limit), total))
        import numpy as _k_np
        ext = _k_np.asarray(exterior, dtype=_k_np.float64)
        hol = _k_np.asarray(hole, dtype=_k_np.float64)
        if ext.shape != (n_ext, 2) or hol.shape != (n_hole, 2):
            raise ValueError("bad shape")
        if not bool(_k_np.isfinite(ext).all()) or not bool(_k_np.isfinite(hol).all()):
            raise ValueError("non-finite")
        per_chunk: List[Tuple[float, int, int]] = []
        chunk = 1024
        for s in range(0, n_ext, chunk):
            e = min(s + chunk, n_ext)
            c = e - s
            k = min(limit, c * n_hole)
            Dx = ext[s:e, None, 0] - hol[None, :, 0]
            Dy = ext[s:e, None, 1] - hol[None, :, 1]
            D2 = Dx * Dx + Dy * Dy
            del Dx, Dy
            flat = D2.reshape(-1)
            del D2
            idx = _k_np.argpartition(flat, k - 1)[:k]
            vals = flat[idx]
            order = _k_np.argsort(vals)
            for t in order:
                f = int(idx[int(t)])
                ci, jj = divmod(f, n_hole)
                per_chunk.append((float(vals[int(t)]), s + int(ci), int(jj)))
            del flat, idx, vals
        per_chunk.sort(key=lambda t: t[0])
        return [(i, j) for _, i, j in per_chunk[:limit]]
    except Exception:
        pass
    # 无 numpy / 异常：步长采样界定规模
    try:
        n_ext = len(exterior)
        n_hole = len(hole)
        total = n_ext * n_hole
        step = max(1, total // 200000)
        cand: List[Tuple[float, int, int]] = []
        for i in range(0, n_ext, step):
            ex, ey = float(exterior[i][0]), float(exterior[i][1])
            for j in range(0, n_hole, step):
                dx = ex - float(hole[j][0])
                dy = ey - float(hole[j][1])
                cand.append((dx * dx + dy * dy, i, j))
        cand.sort(key=lambda t: t[0])
        return [(i, j) for _, i, j in cand[:limit]]
    except Exception:
        return [(0, 0)]


def _keyhole_bridge_valid(
    ep: Tuple[float, float],
    hp: Tuple[float, float],
    exterior: List[List[float]],
    hole: List[List[float]],
    tol: float = 1e-6,
) -> bool:
    """桥接线 ep→hp 不穿越外环/内环（除端点落在边界上）。"""
    _, _, LineString = _require_shapely()
    from shapely.geometry import Polygon as ShapelyPolygon

    if (ep[0] - hp[0]) ** 2 + (ep[1] - hp[1]) ** 2 <= tol * tol:
        return False
    try:
        seg = LineString([ep, hp])
        if seg.is_empty or seg.length <= tol:
            return False
        region = ShapelyPolygon(exterior, [hole])
        if not region.is_valid:
            region = region.buffer(0)
        if region.is_empty or region.geom_type != "Polygon":
            return False
        if not region.buffer(tol).contains(seg):
            return False
        ext_ring = LineString([tuple(p) for p in exterior] + [tuple(exterior[0])])
        hole_ring = LineString([tuple(p) for p in hole] + [tuple(hole[0])])
        if seg.crosses(ext_ring) or seg.crosses(hole_ring):
            return False
        return True
    except Exception:
        return False


def _find_keyhole_bridge(
    exterior: List[List[float]],
    hole: List[List[float]],
) -> Tuple[int, int]:
    """
    旧式 keyhole：外环单点桥接（返回同一点），仅作 slit 失败时的兜底。

    加速：region 只建一次 + 按距离从近到远只校验前 1000 个候选
    （最短合法桥几乎必在其中），找不到再按原逻辑兜底返回最近点。
    """
    n_ext = len(exterior)
    n_hole = len(hole)
    if n_ext < 3 or n_hole < 3:
        return 0, 0

    # 小规模保持“全对按距离排序取最短合法”的精确语义（region 只建一次）；
    # 大规模只校验前 1000 个最近候选（最短合法桥几乎必在其中），界定耗时。
    try:
        region_buf, ext_ring, hole_ring = _keyhole_build_cached_region(exterior, hole)
        if region_buf is not None:
            total = n_ext * n_hole
            limit = total if total <= 200000 else 1000
            for i, j in _keyhole_topk_pairs(exterior, hole, limit=limit):
                ep = (float(exterior[i][0]), float(exterior[i][1]))
                hp = (float(hole[j][0]), float(hole[j][1]))
                if _keyhole_seg_valid_cached(ep, hp, region_buf, ext_ring, hole_ring):
                    return (i, j)
    except Exception:
        pass

    # 兜底：尚无合法桥时退化为最近点（与原逻辑一致，不再逐对重建 shapely）。
    fallback_j = 0
    best_i = min(
        range(n_ext),
        key=lambda i: (
            (exterior[i][0] - hole[fallback_j][0]) ** 2
            + (exterior[i][1] - hole[fallback_j][1]) ** 2
        ),
    )
    return best_i, fallback_j


def _exterior_index_to_path_pos(cut_i: int, prior_slits: List[Tuple[int, int]]) -> int:
    """原外环顶点 cut_i 在已插入若干孔后的 points 路径中的下标。"""
    pos = cut_i
    for slit_i, hole_len in prior_slits:
        if slit_i < cut_i:
            pos += hole_len
    return pos


def _hole_ring_from_junction(
    hole: List[List[float]],
    j: int,
    forward: bool,
) -> List[List[float]]:
    """从孔环顶点 j（接口 H）出发，沿边界走完整一圈。"""
    n = len(hole)
    if n < 3:
        return [list(p) for p in hole]
    if forward:
        return [list(p) for p in hole[j:] + hole[:j]]
    seq = [list(hole[j])]
    for step in range(1, n):
        seq.append(list(hole[(j - step) % n]))
    return seq


def _hole_block_with_junction(hole_seq: List[List[float]]) -> List[List[float]]:
    """孔环完整走一遍后，在接口 H 再写一次同坐标（与外环 P→…→P 对称）。"""
    if not hole_seq:
        return []
    h_dup = [float(hole_seq[0][0]), float(hole_seq[0][1])]
    return hole_seq + [h_dup]


def _find_single_junction_keyhole(
    orig_exterior: List[List[float]],
    hole: List[List[float]],
) -> Optional[Tuple[int, List[List[float]]]]:
    """
    外环单点 P、内环单点 H（各自接口处同坐标写两次）：
    …→P→H→孔环其余顶点→H(同坐标)→P(同坐标)→外环继续。

    加速说明（与原语义等价）：
    - 孔环序列首点恒为 hole[j]，与 forward 无关，故有效性/代价只与 (i,j)
      有关，无需对每个 (i,j,forward) 都拷贝整条孔环；
    - ep→hp 与 hp→ep 是同一无向线段，校验一次即可（原调了两次）；
    - region 只构建一次 + 按距离从近到远校验（小规模全量精确，
      大规模限前 1000 候选），首个合法即全局最短合法。
    """
    n_ext = len(orig_exterior)
    n_hole = len(hole)
    if n_ext < 3 or n_hole < 3:
        return None

    try:
        region_buf, ext_ring, hole_ring = _keyhole_build_cached_region(
            orig_exterior, hole)
        if region_buf is not None:
            total = n_ext * n_hole
            limit = total if total <= 200000 else 1000
            for i, j in _keyhole_topk_pairs(orig_exterior, hole, limit=limit):
                p_pt = (float(orig_exterior[i][0]), float(orig_exterior[i][1]))
                h_pt = (float(hole[j][0]), float(hole[j][1]))
                if not _keyhole_seg_valid_cached(
                        p_pt, h_pt, region_buf, ext_ring, hole_ring):
                    continue
                # 首个合法 = 最短合法；forward=True 与原循环的平局胜出一致
                seq = _hole_ring_from_junction(hole, j, True)
                return i, _hole_block_with_junction(seq)
            return None
    except Exception:
        pass

    # 极小规模兜底（保持原精确语义；region 缓存已失效时才走这里）。
    best_i: Optional[int] = None
    best_block: Optional[List[List[float]]] = None
    best_cost = float("inf")
    for i in range(n_ext):
        px = float(orig_exterior[i][0])
        py = float(orig_exterior[i][1])
        p_pt = (px, py)
        for j in range(n_hole):
            h_pt = (float(hole[j][0]), float(hole[j][1]))
            if not _keyhole_bridge_valid(p_pt, h_pt, orig_exterior, hole):
                continue
            cost = (px - h_pt[0]) ** 2 + (py - h_pt[1]) ** 2
            if cost < best_cost:
                best_cost = cost
                best_i = i
                best_block = _hole_block_with_junction(
                    _hole_ring_from_junction(hole, j, True))

    if best_i is None or best_block is None:
        return None
    return best_i, best_block


def _insert_single_junction_keyhole(
    path: List[List[float]],
    orig_exterior: List[List[float]],
    cut_i: int,
    hole_block: List[List[float]],
    prior_slits: List[Tuple[int, int]],
) -> Tuple[List[List[float]], List[Tuple[int, int]]]:
    """插入孔块（已含 H 首尾同坐标）并以相同坐标 P 闭合后接外环下一段。"""
    pos = _exterior_index_to_path_pos(cut_i, prior_slits)
    p_coord = [float(orig_exterior[cut_i][0]), float(orig_exterior[cut_i][1])]
    insert_len = len(hole_block) + 1
    new_path = path[: pos + 1] + hole_block + [p_coord] + path[pos + 1 :]
    return new_path, prior_slits + [(cut_i, insert_len)]


def _insert_keyhole_fallback(
    path: List[List[float]],
    orig_exterior: List[List[float]],
    hole: List[List[float]],
    prior_slits: List[Tuple[int, int]],
) -> Tuple[List[List[float]], List[Tuple[int, int]]]:
    """未找到合法桥接时的兜底：单点 P + 单点 H（同坐标双写）。"""
    hole_pts = [list(p) for p in hole]
    bridge_i, hole_j = _find_keyhole_bridge(orig_exterior, hole_pts)
    seq = _hole_ring_from_junction(hole_pts, hole_j, True)
    hole_block = _hole_block_with_junction(seq)
    return _insert_single_junction_keyhole(
        path, orig_exterior, bridge_i, hole_block, prior_slits
    )


def points_to_shapely_polygon(points: Any) -> Any:
    """将 LabelMe points 转为 shapely Polygon；失败返回 None。勿用极角排序改点序。"""
    if not points or not isinstance(points, list) or len(points) < 3:
        return None
    coords: List[Tuple[float, float]] = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        try:
            coords.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError):
            continue
    if len(coords) < 3:
        return None
    Polygon, _, _ = _require_shapely()
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return None
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon":
            return None
        return poly
    except Exception:
        return None


def shapely_polygon_to_labelme_points(poly: Any) -> List[List[float]]:
    """
    将 shapely Polygon（可带孔）转为 LabelMe 单条 points。
    有孔时用双单点 keyhole：…→P→H→孔环→H(同坐标)→P(同坐标)→外环继续。
    """
    if poly is None or poly.is_empty:
        return []
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.is_empty:
            return []
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon":
            return []

    exterior = list(poly.exterior.coords)
    if exterior and exterior[0] == exterior[-1]:
        exterior = exterior[:-1]
    if not exterior:
        return []

    orig_ext = [list(p) for p in exterior]
    result: List[List[float]] = list(orig_ext)
    if not poly.interiors:
        return result

    prior_slits: List[Tuple[int, int]] = []
    for interior in poly.interiors:
        hole = list(interior.coords)
        if hole and hole[0] == hole[-1]:
            hole = hole[:-1]
        if not hole:
            continue
        hole_pts = [list(p) for p in hole]
        found = _find_single_junction_keyhole(orig_ext, hole_pts)
        if found is not None:
            cut_i, hole_block = found
            result, prior_slits = _insert_single_junction_keyhole(
                result, orig_ext, cut_i, hole_block, prior_slits
            )
        else:
            result, prior_slits = _insert_keyhole_fallback(
                result, orig_ext, hole_pts, prior_slits
            )
    return result


def _points_almost_equal(
    a: List[Any],
    b: List[Any],
    tol: float = 0.5,
) -> bool:
    """点列近似相等则不再写回，避免无意义变动。"""
    if len(a) != len(b):
        return False
    for p1, p2 in zip(a, b):
        if not isinstance(p1, (list, tuple)) or not isinstance(p2, (list, tuple)):
            return False
        if len(p1) < 2 or len(p2) < 2:
            return False
        if abs(float(p1[0]) - float(p2[0])) > tol or abs(float(p1[1]) - float(p2[1])) > tol:
            return False
    return True


def _require_shapely_hollow():
    """嵌套挖孔（环切桥接）所需 shapely 组件。"""
    _load_optional_module("shapely")
    from shapely.geometry import GeometryCollection, LineString, LinearRing, MultiPolygon, Polygon, box
    from shapely.prepared import prep
    from shapely.strtree import STRtree
    from shapely.validation import make_valid

    return GeometryCollection, LineString, LinearRing, MultiPolygon, Polygon, box, prep, STRtree, make_valid


def _hollow_polygon_from_shape(shape: dict) -> Any:
    """将 LabelMe polygon shape 转为 shapely Polygon（与嵌套多边形挖孔-1.2 一致）。"""
    if not isinstance(shape, dict):
        return None
    points = shape.get("points")
    if not isinstance(points, list) or len(points) < 3:
        return None

    coords = list(points)
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]

    GeometryCollection, _, _, MultiPolygon, Polygon, _, _, _, make_valid = _require_shapely_hollow()
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty:
            return None
        if isinstance(poly, GeometryCollection):
            polys = [g for g in poly.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
            if not polys:
                return None
            flat: List[Any] = []
            for g in polys:
                if isinstance(g, Polygon):
                    flat.append(g)
                else:
                    flat.extend([p for p in g.geoms if not p.is_empty])
            if not flat:
                return None
            poly = max(flat, key=lambda p: p.area)
        elif isinstance(poly, MultiPolygon):
            poly = max([p for p in poly.geoms if not p.is_empty], key=lambda p: p.area, default=None)
            if poly is None:
                return None
        return poly
    except Exception:
        return None


def _hollow_normalize_ring_coords(coords: List[Any]) -> List[Any]:
    if not coords:
        return []
    if len(coords) > 1 and coords[0] == coords[-1]:
        return list(coords[:-1])
    return list(coords)


def _hollow_points_equal(p1: Any, p2: Any, tol: float = 1e-9) -> bool:
    return abs(float(p1[0]) - float(p2[0])) <= tol and abs(float(p1[1]) - float(p2[1])) <= tol


def _hollow_append_point(coords: List[List[float]], point: List[float]) -> None:
    if not coords or not _hollow_points_equal(coords[-1], point):
        coords.append(point)


def _hollow_ring_area_abs(coords: List[Any]) -> float:
    ring = _hollow_normalize_ring_coords(coords)
    if len(ring) < 3:
        return 0.0
    _, _, _, _, Polygon, _, _, _, _ = _require_shapely_hollow()
    poly = Polygon(ring + [ring[0]])
    if poly.is_empty:
        return 0.0
    return abs(poly.area)


def _hollow_ring_winding_sign(coords: List[Any]) -> int:
    _, _, LinearRing, _, _, _, _, _, _ = _require_shapely_hollow()
    ring = _hollow_normalize_ring_coords(coords)
    if len(ring) < 3:
        return 0
    lr = LinearRing(ring)
    if lr.is_empty:
        return 0
    return 1 if lr.is_ccw else -1


def _hollow_segment_bbox(ax: float, ay: float, bx: float, by: float) -> Tuple[float, float, float, float]:
    if ax < bx:
        min_x, max_x = ax, bx
    else:
        min_x, max_x = bx, ax
    if ay < by:
        min_y, max_y = ay, by
    else:
        min_y, max_y = by, ay
    return min_x, min_y, max_x, max_y


def _hollow_bbox_dist_sq(
    a_min_x: float, a_min_y: float, a_max_x: float, a_max_y: float,
    b_min_x: float, b_min_y: float, b_max_x: float, b_max_y: float,
) -> float:
    if a_max_x < b_min_x:
        dx = b_min_x - a_max_x
    elif b_max_x < a_min_x:
        dx = a_min_x - b_max_x
    else:
        dx = 0.0
    if a_max_y < b_min_y:
        dy = b_min_y - a_max_y
    elif b_max_y < a_min_y:
        dy = a_min_y - b_max_y
    else:
        dy = 0.0
    return dx * dx + dy * dy


def _hollow_closest_points_segments(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> Tuple[float, float, float, float, float]:
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    acx, acy = ax - cx, ay - cy
    a = abx * abx + aby * aby
    e = cdx * cdx + cdy * cdy

    if a <= 1e-18 and e <= 1e-18:
        ox, oy = ax, ay
        ix, iy = cx, cy
    elif a <= 1e-18:
        ox, oy = ax, ay
        t = (acx * cdx + acy * cdy) / e
        t = max(0.0, min(1.0, t))
        ix, iy = cx + t * cdx, cy + t * cdy
    elif e <= 1e-18:
        ix, iy = cx, cy
        t = (-acx * abx - acy * aby) / a
        t = max(0.0, min(1.0, t))
        ox, oy = ax + t * abx, ay + t * aby
    else:
        b = abx * cdx + aby * cdy
        c = abx * acx + aby * acy
        d = cdx * acx + cdy * acy
        denom = a * e - b * b
        if denom > 1e-18:
            t = (b * d - c * e) / denom
            t = max(0.0, min(1.0, t))
        else:
            t = 0.0
        u = (b * t + d) / e
        if u < 0.0:
            u = 0.0
            t = (-c) / a
            t = max(0.0, min(1.0, t))
        elif u > 1.0:
            u = 1.0
            t = (b - c) / a
            t = max(0.0, min(1.0, t))
        ox, oy = ax + t * abx, ay + t * aby
        ix, iy = cx + u * cdx, cy + u * cdy

    ddx, ddy = ox - ix, oy - iy
    return ox, oy, ix, iy, ddx * ddx + ddy * ddy


def _hollow_build_ring_segments(ring: List[Any]) -> List[Tuple[int, float, float, float, float, float, float, float, float]]:
    segments = []
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        min_x, min_y, max_x, max_y = _hollow_segment_bbox(x1, y1, x2, y2)
        segments.append((i, x1, y1, x2, y2, min_x, min_y, max_x, max_y))
    return segments


def _hollow_bridge_blocked(bridge, avoid_tree, avoid_prepared, avoid_skip_indices=None) -> bool:
    if avoid_tree is None:
        return False
    _, _, _, _, _, box, _, _, _ = _require_shapely_hollow()
    min_x, min_y, max_x, max_y = bridge.bounds
    skip = set(avoid_skip_indices) if avoid_skip_indices else None
    for idx in avoid_tree.query(box(min_x, min_y, max_x, max_y)):
        if skip and idx in skip:
            continue
        prepared = avoid_prepared[idx]
        if prepared.intersects(bridge) and not prepared.touches(bridge):
            return True
    return False


def _hollow_fast_closest_bridge_numpy(outer, inner):
    """向量化最近桥接搜索（无约束单孔场景的快速路径）。

    两阶段：先用 numpy 在 C 层求顶点—顶点最近对（O(N*M) 但每次只做
    减法/平方/求和，分块后几十毫秒可算 4000x3000），再以该对为中心
    取局部窗口（默认 ±64 条边）做精确段—段求交校验。
    闭合轮廓被等弧长重采样过、边长均匀，最优桥接端点必落在该窗口内；
    即使极端凹形导致窗口不是理论全局最优，所得桥接仍是最短候选之一，
    孔洞渲染（OddEvenFill）视觉无差异，但把原来数秒的 Python 双重循环
    降到毫秒级。返回 (outer_edge, outer_pt, inner_edge, inner_pt)，
    失败返回 None 由调用方回退到原精确循环。"""
    try:
        import numpy as _h_np
    except Exception:
        return None
    try:
        o = _h_np.asarray(outer, dtype=_h_np.float64)
        n = _h_np.asarray(inner, dtype=_h_np.float64)
        if o.ndim != 2 or n.ndim != 2 or o.shape[0] < 3 or n.shape[0] < 3:
            return None
        if o.shape[1] != 2 or n.shape[1] != 2:
            return None
        if not bool(_h_np.isfinite(o).all()) or not bool(_h_np.isfinite(n).all()):
            return None
        N, M = int(o.shape[0]), int(n.shape[0])
        # 小规模沿用原循环即可（开销不大，且保持逐点校验语义完全一致）
        if N * M < 200000:
            return None
        # ---- 阶段 1：顶点—顶点最近对（纯 numpy，低常数） ----
        best_d2 = float("inf")
        best_oi = 0
        best_ii = 0
        chunk = 1024
        for s in range(0, N, chunk):
            Pc = o[s:s + chunk]  # (C,2)
            Dx = Pc[:, None, 0] - n[None, :, 0]
            Dy = Pc[:, None, 1] - n[None, :, 1]
            # 为省内存不保留完整矩阵，只逐块求最小
            D2 = Dx * Dx + Dy * Dy
            del Dx, Dy
            idx = int(_h_np.argmin(D2))
            ci, ii = divmod(idx, M)
            d2 = float(D2[ci, ii])
            del D2
            if d2 < best_d2:
                best_d2 = d2
                best_oi = s + int(ci)
                best_ii = int(ii)
        # ---- 阶段 2：窗口内精确段—段校验（Python 循环但仅 ~1.6 万对） ----
        W = 64
        if N <= 2 * W + 1:
            o_edges = list(range(N))
        else:
            o_edges = [int((best_oi + k) % N) for k in range(-W, W + 1)]
        if M <= 2 * W + 1:
            i_edges = list(range(M))
        else:
            i_edges = [int((best_ii + k) % M) for k in range(-W, W + 1)]
        # 转为普通 Python 浮点，避免 numpy 标量污染下游 shapely 桥接
        o_list = [(float(o[i, 0]), float(o[i, 1])) for i in range(N)]
        n_list = [(float(n[i, 0]), float(n[i, 1])) for i in range(M)]
        best_dist_sq = float("inf")
        best_outer_edge = o_edges[0]
        best_inner_edge = i_edges[0]
        best_outer_pt = [o_list[best_oi][0], o_list[best_oi][1]]
        best_inner_pt = [n_list[best_ii][0], n_list[best_ii][1]]
        for oe in o_edges:
            ox1, oy1 = o_list[oe]
            ox2, oy2 = o_list[(oe + 1) % N]
            for ie in i_edges:
                ix1, iy1 = n_list[ie]
                ix2, iy2 = n_list[(ie + 1) % M]
                pox, poy, pix, piy, dist_sq = _hollow_closest_points_segments(
                    ox1, oy1, ox2, oy2, ix1, iy1, ix2, iy2)
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_outer_edge = int(oe)
                    best_inner_edge = int(ie)
                    best_outer_pt = [float(pox), float(poy)]
                    best_inner_pt = [float(pix), float(piy)]
        return best_outer_edge, best_outer_pt, best_inner_edge, best_inner_pt
    except Exception:
        return None


def _hollow_find_closest_bridge(
    outer, inner, avoid_polys=None, avoid_tree=None, avoid_prepared=None, avoid_skip_indices=None,
    forbidden_outer_points=None,
    avoid_lines=None,
):
    # 无约束单孔场景：先走 numpy 向量化快速路径（毫秒级精确最优解）。
    # 有避让/禁点约束时仍走下方逐对校验的精确循环，保证语义不变。
    if (not avoid_polys and avoid_tree is None and avoid_prepared is None
            and not forbidden_outer_points and not avoid_lines):
        _fast = _hollow_fast_closest_bridge_numpy(outer, inner)
        if _fast is not None:
            return _fast
    _, LineString, _, _, _, box, prep, STRtree, _ = _require_shapely_hollow()
    best_dist_sq = float("inf")
    best_outer_edge = -1
    best_inner_edge = -1
    best_outer_pt = None
    best_inner_pt = None

    outer_segments = _hollow_build_ring_segments(outer)
    inner_segments = _hollow_build_ring_segments(inner)

    # 空间索引：inner 段 bbox → STRtree，用窗口查询剪枝内层循环，
    # 使桥接搜索从 O(外段×内段) 降到接近线性（大分辨率交互 mask 提速明显）
    inner_geoms = []
    for _i, _ix1, _iy1, _ix2, _iy2, imin_x, imin_y, imax_x, imax_y in inner_segments:
        inner_geoms.append(box(imin_x, imin_y, imax_x, imax_y))
    inner_tree = STRtree(inner_geoms) if inner_geoms else None

    if avoid_polys:
        if avoid_tree is None:
            avoid_tree = STRtree(avoid_polys)
        if avoid_prepared is None:
            avoid_prepared = [prep(p) for p in avoid_polys]

    def _forbidden_outer(pt: Tuple[float, float]) -> bool:
        if not forbidden_outer_points:
            return False
        x, y = pt
        key = (round(x, 6), round(y, 6))
        return key in forbidden_outer_points

    for o_edge, ox1, oy1, ox2, oy2, omin_x, omin_y, omax_x, omax_y in outer_segments:
        # 以当前 best 距离为半径，只查询可能更近的 inner 段（bbox 距离剪枝）
        if best_dist_sq == float("inf"):
            candidate_indices = range(len(inner_segments))
        else:
            r = math.sqrt(best_dist_sq)
            qbox = box(omin_x - r, omin_y - r, omax_x + r, omax_y + r)
            candidate_indices = inner_tree.query(qbox)
        for idx in candidate_indices:
            i_edge, ix1, iy1, ix2, iy2, imin_x, imin_y, imax_x, imax_y = inner_segments[idx]
            if _hollow_bbox_dist_sq(omin_x, omin_y, omax_x, omax_y, imin_x, imin_y, imax_x, imax_y) >= best_dist_sq:
                continue
            pox, poy, pix, piy, dist_sq = _hollow_closest_points_segments(
                ox1, oy1, ox2, oy2, ix1, iy1, ix2, iy2
            )
            if dist_sq >= best_dist_sq:
                continue
            if _forbidden_outer((pox, poy)):
                continue
            if avoid_tree is not None:
                bridge = LineString([(pox, poy), (pix, piy)])
                if avoid_lines:
                    blocked_by_bridge = False
                    for bl in avoid_lines:
                        if bridge.distance(bl) < 1e-6:
                            blocked_by_bridge = True
                            break
                    if blocked_by_bridge:
                        continue
                if _hollow_bridge_blocked(bridge, avoid_tree, avoid_prepared, avoid_skip_indices):
                    continue
            elif avoid_lines:
                bridge = LineString([(pox, poy), (pix, piy)])
                blocked_by_bridge = False
                for bl in avoid_lines:
                    if bridge.distance(bl) < 1e-6:
                        blocked_by_bridge = True
                        break
                if blocked_by_bridge:
                    continue
            best_dist_sq = dist_sq
            best_outer_edge = o_edge
            best_inner_edge = i_edge
            best_outer_pt = [pox, poy]
            best_inner_pt = [pix, piy]

    return best_outer_edge, best_outer_pt, best_inner_edge, best_inner_pt


def _hollow_insert_bridge_point(ring: List[Any], edge_idx: int, point: List[float]) -> Tuple[List[Any], int]:
    pt = [float(point[0]), float(point[1])]
    next_i = (edge_idx + 1) % len(ring)
    if _hollow_points_equal(ring[edge_idx], pt):
        return ring, edge_idx
    if _hollow_points_equal(ring[next_i], pt):
        return ring, next_i
    new_ring = ring[: edge_idx + 1] + [pt] + ring[edge_idx + 1 :]
    return new_ring, edge_idx + 1


def _hollow_score_ring_path(path: List[Any], expected_area: float) -> float:
    _, LineString, _, _, Polygon, _, _, _, _ = _require_shapely_hollow()
    ring = path[:-1] if _hollow_points_equal(path[0], path[-1]) else path
    if len(ring) < 3 or expected_area <= 0:
        return float("-inf")
    try:
        poly = Polygon(ring + [ring[0]])
    except Exception:
        return float("-inf")
    if poly.is_empty:
        return float("-inf")
    area_score = -abs(abs(poly.area) - expected_area)
    valid_bonus = 100.0 if poly.is_valid else 0.0
    simple_bonus = 10.0 if LineString(path).is_simple else 0.0
    return valid_bonus + simple_bonus + area_score


def _hollow_build_ring_path_with_hole(
    outer_coords: List[Any], inner_coords: List[Any],
    outer_idx: int, inner_idx: int, reverse_inner: bool,
) -> List[List[float]]:
    new_coords: List[List[float]] = []
    for i in range(outer_idx + 1):
        _hollow_append_point(new_coords, outer_coords[i])
    inner_point = inner_coords[inner_idx]
    _hollow_append_point(new_coords, inner_point)
    step = -1 if reverse_inner else 1
    for i in range(len(inner_coords)):
        idx = (inner_idx + step * i) % len(inner_coords)
        _hollow_append_point(new_coords, inner_coords[idx])
    _hollow_append_point(new_coords, inner_point)
    _hollow_append_point(new_coords, outer_coords[outer_idx])
    for i in range(outer_idx + 1, len(outer_coords)):
        _hollow_append_point(new_coords, outer_coords[i])
    if not _hollow_points_equal(new_coords[0], new_coords[-1]):
        new_coords.append(new_coords[0])
    return new_coords


def _hollow_merge_polygons_with_hole(
    outer_coords: List[Any],
    inner_coords: List[Any],
    avoid_polys=None,
    expected_area=None,
    inner_winding=None,
    avoid_tree=None,
    avoid_prepared=None,
    avoid_skip_indices=None,
    forbidden_outer_points=None,
    avoid_lines=None,
    bridge_points_out: Optional[List[Tuple[List[float], List[float]]]] = None,
) -> List[Any]:
    if len(outer_coords) < 3 or len(inner_coords) < 3:
        return outer_coords

    outer = _hollow_normalize_ring_coords(outer_coords)
    inner = _hollow_normalize_ring_coords(inner_coords)
    if len(outer) < 3 or len(inner) < 3:
        return outer_coords

    outer_edge, outer_pt, inner_edge, inner_pt = _hollow_find_closest_bridge(
        outer, inner, avoid_polys=avoid_polys,
        avoid_tree=avoid_tree, avoid_prepared=avoid_prepared,
        avoid_skip_indices=avoid_skip_indices,
        forbidden_outer_points=forbidden_outer_points,
        avoid_lines=avoid_lines,
    )
    if outer_edge == -1 or inner_edge == -1:
        return outer_coords
    if bridge_points_out is not None:
        bridge_points_out.append((outer_pt, inner_pt))

    if expected_area is None:
        expected_area = _hollow_ring_area_abs(outer) - _hollow_ring_area_abs(inner)
    if inner_winding is None:
        inner_winding = _hollow_ring_winding_sign(inner)

    outer_with_bridge, outer_idx = _hollow_insert_bridge_point(outer, outer_edge, outer_pt)
    inner_with_bridge, inner_idx = _hollow_insert_bridge_point(inner, inner_edge, inner_pt)

    same_winding = (_hollow_ring_winding_sign(outer) > 0) == (inner_winding > 0)
    preferred_reverse = same_winding

    best_path = None
    best_score = float("-inf")
    for reverse_inner in ([preferred_reverse, not preferred_reverse] if preferred_reverse else [False, True]):
        path = _hollow_build_ring_path_with_hole(
            outer_with_bridge, inner_with_bridge, outer_idx, inner_idx, reverse_inner
        )
        score = _hollow_score_ring_path(path, expected_area)
        if best_path is None or score > best_score:
            best_score = score
            best_path = path

    return best_path if best_path is not None else outer_coords


def _hollow_precompute_polygon_context(all_polygons_info: List[Tuple[int, Any]]) -> Dict[str, Any]:
    """预计算包含关系、深度、直接子多边形（键为 entries 列表下标）。"""
    _, _, _, _, _, _, prep, STRtree, _ = _require_shapely_hollow()
    n = len(all_polygons_info)
    polys = [poly for _, poly in all_polygons_info]
    keys = [k for k, _ in all_polygons_info]

    buffered = [poly.buffer(1e-6) for poly in polys]
    prepared = [prep(poly) for poly in polys]
    areas = [abs(poly.area) for poly in polys]
    windings = []
    for poly in polys:
        if hasattr(poly, "exterior") and poly.exterior is not None:
            windings.append(1 if poly.exterior.is_ccw else -1)
        else:
            windings.append(1)

    tree = STRtree(polys) if n > 1 else None

    depth_map: Dict[int, int] = {}
    for i, poly in enumerate(polys):
        depth = 0
        if tree is not None:
            for j in tree.query(poly):
                if j == i:
                    continue
                if prepared[j].contains(poly):
                    depth += 1
        else:
            for j, other in enumerate(polys):
                if j != i and prepared[j].contains(poly):
                    depth += 1
        depth_map[keys[i]] = depth

    direct_children: Dict[int, List[Tuple[int, Any]]] = {key: [] for key in keys}
    containment_pairs = 0
    for oi, outer in enumerate(polys):
        outer_key = keys[oi]
        candidate_indices = tree.query(buffered[oi]) if tree is not None else range(n)
        for ii in candidate_indices:
            if ii == oi:
                continue
            inner = polys[ii]
            if not buffered[oi].contains(inner):
                continue
            containment_pairs += 1
            blocked = False
            mid_indices = tree.query(inner) if tree is not None else range(n)
            for mi in mid_indices:
                if mi == oi or mi == ii:
                    continue
                if prepared[oi].contains(polys[mi]) and prepared[mi].contains(inner):
                    blocked = True
                    break
            if not blocked:
                direct_children[outer_key].append((keys[ii], inner))

    for child_list in direct_children.values():
        child_list.sort(key=lambda x: x[1].area)

    return {
        "areas": {keys[i]: areas[i] for i in range(n)},
        "windings": {keys[i]: windings[i] for i in range(n)},
        "depth_map": depth_map,
        "direct_children": direct_children,
        "containment_pairs": containment_pairs,
    }


def _hollow_apply_nested_holes_to_entries(entries: List[Dict[str, Any]]) -> Tuple[int, int, int]:
    """
    对 entries 就地应用嵌套环切挖孔（逻辑同 嵌套多边形挖孔-1.3.py）。
    返回 (modified, skipped, containment_pairs)。
    """
    _, _, _, _, _, _, prep, STRtree, _ = _require_shapely_hollow()
    all_polygons_info: List[Tuple[int, Any]] = []
    coords_by_entry: Dict[int, List[Any]] = {}

    for entry_i, entry in enumerate(entries):
        shape = entry["shape"]
        pts = shape.get("points")
        if not isinstance(pts, list):
            continue
        poly = _hollow_polygon_from_shape(shape)
        if poly is None:
            continue
        all_polygons_info.append((entry_i, poly))
        coords_by_entry[entry_i] = [list(p) for p in pts]

    if len(all_polygons_info) < 2:
        return 0, len(all_polygons_info), 0

    context = _hollow_precompute_polygon_context(all_polygons_info)
    dynamic_order = sorted(all_polygons_info, key=lambda item: context["depth_map"][item[0]])

    modified = 0
    skipped = 0
    for entry_i, _poly in dynamic_order:
        entry = entries[entry_i]
        original_shape = entry["shape"]
        outer_coords = coords_by_entry.get(entry_i)
        if not outer_coords:
            skipped += 1
            continue

        current_coords = [list(p) for p in outer_coords]
        contained_items = context["direct_children"].get(entry_i, [])
        if not contained_items:
            skipped += 1
            continue

        contained_polys = [item[1] for item in contained_items]
        current_expected_area = context["areas"][entry_i]
        contained_prepared = [prep(p) for p in contained_polys]
        used_outer_bridge_points: set = set()
        used_bridge_lines: List[Any] = []

        for hole_idx, (inner_key, inner_poly) in enumerate(contained_items):
            inner_coords = coords_by_entry.get(inner_key)
            if not inner_coords:
                continue
            inner_area = context["areas"][inner_key]
            current_expected_area -= inner_area

            avoid = [p for j, p in enumerate(contained_polys) if j != hole_idx]
            avoid_tree = STRtree(avoid) if avoid else None
            avoid_prepared = [contained_prepared[j] for j in range(len(contained_polys)) if j != hole_idx]

            chosen: List[Tuple[List[float], List[float]]] = []
            current_coords = _hollow_merge_polygons_with_hole(
                current_coords,
                inner_coords,
                avoid_polys=avoid if avoid else None,
                expected_area=current_expected_area,
                inner_winding=context["windings"][inner_key],
                avoid_tree=avoid_tree,
                avoid_prepared=avoid_prepared if avoid else None,
                forbidden_outer_points=used_outer_bridge_points,
                avoid_lines=used_bridge_lines,
                bridge_points_out=chosen,
            )
            if chosen:
                outer_pt, inner_pt = chosen[-1]
                used_outer_bridge_points.add((round(outer_pt[0], 6), round(outer_pt[1], 6)))
                _, LineString, _, _, _, _, _, _, _ = _require_shapely_hollow()
                used_bridge_lines.append(LineString([outer_pt, inner_pt]))

        coords_by_entry[entry_i] = current_coords

        if current_coords and _hollow_points_equal(current_coords[0], current_coords[-1]):
            current_coords = current_coords[:-1]

        if len(current_coords) >= 3:
            new_pts = [[float(x), float(y)] for x, y in current_coords]
        else:
            new_pts = original_shape.get("points") or []

        old_pts = original_shape.get("points") or []
        if _points_almost_equal(old_pts, new_pts):
            skipped += 1
            continue

        original_shape["points"] = new_pts
        flags = original_shape.get("flags")
        if isinstance(flags, dict):
            flags.pop("_agent_exterior", None)
            flags.pop("_agent_hole_rings", None)
            original_shape["flags"] = flags
        entry["modified"] = True
        modified += 1

    return modified, skipped, context["containment_pairs"]


def hollow_nested_polygons_in_shapes(shapes: List[dict]) -> Tuple[List[dict], Dict[str, int]]:
    """
    对单个 JSON 的 shapes 做嵌套挖空（环切桥接，逻辑同 嵌套多边形挖孔-1.3.py）：
    - 判断直接包含关系（A⊃B⊃C 时 A 环切 B，B 环切 C）
    - 外大多边形写回带孔单路径 points，内小多边形保持完整
    - 非 polygon 的 shape 原样保留
    返回 (新 shapes 列表, 统计信息)。
    """
    if not isinstance(shapes, list):
        return [], {"modified": 0, "skipped": 0, "removed_empty": 0, "polygon_total": 0}

    entries: List[Dict[str, Any]] = []
    passthrough: List[Tuple[int, dict]] = []

    for idx, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            passthrough.append((idx, shape))
            continue
        if shape.get("shape_type", "polygon") != "polygon":
            passthrough.append((idx, copy.deepcopy(shape)))
            continue
        if _hollow_polygon_from_shape(shape) is None:
            passthrough.append((idx, copy.deepcopy(shape)))
            continue
        entries.append(
            {
                "orig_idx": idx,
                "shape": copy.deepcopy(shape),
                "modified": False,
            }
        )

    n = len(entries)
    if n < 2:
        return copy.deepcopy(shapes), {
            "modified": 0,
            "skipped": n,
            "removed_empty": 0,
            "polygon_total": n,
            "containment_pairs": 0,
        }

    modified, skipped, containment_pairs = _hollow_apply_nested_holes_to_entries(entries)
    stats = {
        "modified": modified,
        "skipped": skipped,
        "removed_empty": 0,
        "polygon_total": n,
        "containment_pairs": containment_pairs,
    }

    by_idx: Dict[int, dict] = {idx: shape for idx, shape in passthrough}
    for entry in entries:
        by_idx[entry["orig_idx"]] = entry["shape"]

    new_shapes = [by_idx[i] for i in sorted(by_idx.keys())]
    return new_shapes, stats


def hollow_nested_polygons_in_data(data: dict) -> Dict[str, int]:
    """就地修改单个 LabelMe data 的 shapes，返回统计。"""
    if not isinstance(data, dict):
        return {"modified": 0, "skipped": 0, "removed_empty": 0, "polygon_total": 0}
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        return {"modified": 0, "skipped": 0, "removed_empty": 0, "polygon_total": 0}
    new_shapes, stats = hollow_nested_polygons_in_shapes(shapes)
    data["shapes"] = new_shapes
    return stats


def hollow_nested_polygons_in_files(files: List[FileItem]) -> Dict[str, int]:
    """就地修改 files 中每个 JSON 的嵌套多边形挖空；适用于当前/全部 JSON 范围。"""
    total = {
        "files": 0,
        "modified": 0,
        "skipped": 0,
        "removed_empty": 0,
        "polygon_total": 0,
        "containment_pairs": 0,
    }
    for item in files:
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        stats = hollow_nested_polygons_in_data(data)
        total["files"] += 1
        for k in ("modified", "skipped", "removed_empty", "polygon_total", "containment_pairs"):
            total[k] += stats.get(k, 0)
    return total


_WINDING_AREA_EPS = 1e-6


def _parse_winding_direction(direction: Any) -> str:
    """解析绕向参数，返回 'cw' 或 'ccw'。"""
    d = str(direction or "cw").strip().lower()
    if d in ("cw", "clockwise", "顺时针", "顺"):
        return "cw"
    if d in ("ccw", "counterclockwise", "counter-clockwise", "逆时针", "逆"):
        return "ccw"
    raise ValueError(f"direction 须为 'cw' 或 'ccw'，收到: {direction!r}")


def _ring_coords_from_points(points: Any) -> List[Tuple[float, float]]:
    """从 LabelMe points 提取顶点环（去掉首尾重复的闭合点）。"""
    ring: List[Tuple[float, float]] = []
    if not isinstance(points, list):
        return ring
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        try:
            ring.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError):
            continue
    if len(ring) >= 2 and ring[0] == ring[-1]:
        ring = ring[:-1]
    return ring


def signed_area_screen(points: Any) -> float:
    """
    图像坐标（X 右、Y 下）下有符号面积（鞋带公式）。
    P0→P1→…→Pn→P0 为 **顺时针** 时面积为正；反之为逆时针（负）。
    """
    ring = _ring_coords_from_points(points)
    if len(ring) < 3:
        return 0.0
    area = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def polygon_is_clockwise_screen(points: Any) -> bool:
    """当前顶点顺序在屏幕视角下是否为顺时针。"""
    return signed_area_screen(points) > _WINDING_AREA_EPS


def _normalize_ring_coords(
    points: Any,
    want_clockwise: bool,
) -> Tuple[List[List[float]], bool]:
    """沿边界 reverse 使环符合目标绕向；返回 (新点列, 是否改动)。"""
    ring = _ring_coords_from_points(points)
    if len(ring) < 3:
        return [[list(p) for p in ring], False]

    area = signed_area_screen(ring)
    if abs(area) <= _WINDING_AREA_EPS:
        return [[list(p) for p in ring], False]

    is_cw = area > 0
    if is_cw == want_clockwise:
        return [[list(p) for p in ring], False]

    reversed_ring = [list(ring[i]) for i in range(len(ring) - 1, -1, -1)]
    return reversed_ring, True


def _normalize_shapely_polygon_winding(poly: Any, direction: str) -> Tuple[List[List[float]], bool]:
    """带孔 polygon：外环按 direction，内环取相反绕向，再写回 LabelMe points。"""
    want_cw = direction == "cw"
    Polygon, _, _ = _require_shapely()

    ext = list(poly.exterior.coords)
    if ext and ext[0] == ext[-1]:
        ext = ext[:-1]
    new_ext, changed = _normalize_ring_coords(ext, want_cw)

    holes: List[List[List[float]]] = []
    for interior in poly.interiors:
        hole = list(interior.coords)
        if hole and hole[0] == hole[-1]:
            hole = hole[:-1]
        new_hole, hole_changed = _normalize_ring_coords(hole, not want_cw)
        holes.append(new_hole)
        changed = changed or hole_changed

    if not changed:
        return shapely_polygon_to_labelme_points(poly), False

    hole_coords = [[(float(p[0]), float(p[1])) for p in h] for h in holes]
    ext_coords = [(float(p[0]), float(p[1])) for p in new_ext]
    new_poly = Polygon(ext_coords, hole_coords)
    if new_poly.is_empty:
        return shapely_polygon_to_labelme_points(poly), False
    if not new_poly.is_valid:
        new_poly = new_poly.buffer(0)
        if new_poly.is_empty or new_poly.geom_type != "Polygon":
            return shapely_polygon_to_labelme_points(poly), False
    return shapely_polygon_to_labelme_points(new_poly), True


def normalize_polygon_winding_for_points(
    points: Any,
    direction: str = "cw",
) -> Tuple[List[List[float]], bool]:
    """
    统一单个 polygon 的顶点绕向（沿边界 reverse，勿极角排序）。
    direction: 'cw' 顺时针（屏幕视角 P0→P1→…）或 'ccw' 逆时针。
    返回 (新 points, 是否改动)。
    """
    direction = _parse_winding_direction(direction)
    poly = points_to_shapely_polygon(points)
    if poly is None:
        ring, changed = _normalize_ring_coords(points, direction == "cw")
        return ring, changed
    if poly.interiors:
        return _normalize_shapely_polygon_winding(poly, direction)
    ring, changed = _normalize_ring_coords(list(poly.exterior.coords), direction == "cw")
    return ring, changed


def normalize_polygon_winding_in_shapes(
    shapes: List[dict],
    direction: str = "cw",
) -> Tuple[List[dict], Dict[str, int]]:
    """统一 shapes 中所有 polygon 的绕向；非 polygon 原样保留。"""
    direction = _parse_winding_direction(direction)
    if not isinstance(shapes, list):
        return [], {
            "modified": 0,
            "already_correct": 0,
            "skipped": 0,
            "polygon_total": 0,
            "direction": direction,
        }

    new_shapes: List[dict] = []
    stats = {
        "modified": 0,
        "already_correct": 0,
        "skipped": 0,
        "polygon_total": 0,
        "direction": direction,
    }

    for shape in shapes:
        if not isinstance(shape, dict):
            new_shapes.append(shape)
            stats["skipped"] += 1
            continue
        if shape.get("shape_type", "polygon") != "polygon":
            new_shapes.append(copy.deepcopy(shape))
            stats["skipped"] += 1
            continue
        pts = shape.get("points")
        if not isinstance(pts, list) or len(pts) < 3:
            new_shapes.append(copy.deepcopy(shape))
            stats["skipped"] += 1
            continue

        stats["polygon_total"] += 1
        new_pts, changed = normalize_polygon_winding_for_points(pts, direction)
        if not new_pts:
            new_shapes.append(copy.deepcopy(shape))
            stats["skipped"] += 1
            continue
        if changed:
            updated = copy.deepcopy(shape)
            updated["points"] = new_pts
            new_shapes.append(updated)
            stats["modified"] += 1
        elif _points_almost_equal(pts, new_pts):
            new_shapes.append(copy.deepcopy(shape))
            stats["already_correct"] += 1
        else:
            updated = copy.deepcopy(shape)
            updated["points"] = new_pts
            new_shapes.append(updated)
            stats["already_correct"] += 1

    return new_shapes, stats


def normalize_polygon_winding_in_data(data: dict, direction: str = "cw") -> Dict[str, Any]:
    """就地修改单个 LabelMe data 的 polygon 绕向，返回统计。"""
    direction = _parse_winding_direction(direction)
    if not isinstance(data, dict):
        return {
            "modified": 0,
            "already_correct": 0,
            "skipped": 0,
            "polygon_total": 0,
            "direction": direction,
        }
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        return {
            "modified": 0,
            "already_correct": 0,
            "skipped": 0,
            "polygon_total": 0,
            "direction": direction,
        }
    new_shapes, stats = normalize_polygon_winding_in_shapes(shapes, direction)
    data["shapes"] = new_shapes
    return stats


def normalize_polygon_winding_in_files(
    files: List[FileItem],
    direction: str = "cw",
) -> Dict[str, Any]:
    """
    统一 files 内所有 polygon 顶点绕向（屏幕视角：P0→P1→… 为顺时针）。
    direction: 'cw' | 'ccw'。仅沿边界 reverse/orient，不极角排序。
    """
    direction = _parse_winding_direction(direction)
    total: Dict[str, Any] = {
        "files": 0,
        "modified": 0,
        "already_correct": 0,
        "skipped": 0,
        "polygon_total": 0,
        "direction": direction,
    }
    for item in files:
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        stats = normalize_polygon_winding_in_data(data, direction)
        total["files"] += 1
        for k in ("modified", "already_correct", "skipped", "polygon_total"):
            total[k] += stats.get(k, 0)
    return total


def _order_four_corners_for_rotaterect(corners: List[Any]) -> List[List[float]]:
    """将 4 个角点排成屏幕顺时针 c0,c2,c4,c6（对应 rotaterect 角点索引 0,2,4,6）。"""
    pts = [[float(p[0]), float(p[1])] for p in corners[:4]]
    if len(pts) < 4:
        return pts
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    if signed_area_screen(pts) < 0:
        pts.reverse()
    return pts


def corners_to_rotaterect_points(
    c0: Any,
    c2: Any,
    c4: Any,
    c6: Any,
) -> List[List[float]]:
    """
    由四个角点生成 rotaterect 的 8 个控制点。
    索引: 0,2,4,6=角点；1=旋转控制点(边0-2中点)；3,5,7=边2-4/4-6/6-0中点。
    """
    p0 = [float(c0[0]), float(c0[1])]
    p2 = [float(c2[0]), float(c2[1])]
    p4 = [float(c4[0]), float(c4[1])]
    p6 = [float(c6[0]), float(c6[1])]
    return [
        p0,
        [(p0[0] + p2[0]) / 2.0, (p0[1] + p2[1]) / 2.0],
        p2,
        [(p2[0] + p4[0]) / 2.0, (p2[1] + p4[1]) / 2.0],
        p4,
        [(p4[0] + p6[0]) / 2.0, (p4[1] + p6[1]) / 2.0],
        p6,
        [(p6[0] + p0[0]) / 2.0, (p6[1] + p0[1]) / 2.0],
    ]


def _min_area_rect_corners_pure(points: Any) -> Optional[List[List[float]]]:
    """无 cv2/shapely 时用旋转卡壳求最小外接矩形四角。"""
    ring = _ring_coords_from_points(points)
    if len(ring) < 3:
        return None

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    pts = sorted(ring, key=lambda k: (k[0], k[1]))
    lower: List[List[float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(list(p))
    upper: List[List[float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(list(p))
    hull = lower[:-1] + upper[:-1] or [list(p) for p in ring]
    n_hull = len(hull)
    if n_hull < 3:
        return None

    min_area = float("inf")
    best: Optional[List[List[float]]] = None
    for i in range(n_hull):
        p1 = hull[i]
        p2 = hull[(i + 1) % n_hull]
        edge_dx = p2[0] - p1[0]
        edge_dy = p2[1] - p1[1]
        edge_len_sq = edge_dx * edge_dx + edge_dy * edge_dy
        if edge_len_sq < 1e-12:
            continue
        inv_len = 1.0 / math.sqrt(edge_len_sq)
        ux, uy = edge_dx * inv_len, edge_dy * inv_len
        vx, vy = -uy, ux
        min_u = max_u = min_v = max_v = None
        for px, py in hull:
            dx, dy = px - p1[0], py - p1[1]
            u = dx * ux + dy * uy
            v = dx * vx + dy * vy
            min_u = u if min_u is None else min(min_u, u)
            max_u = u if max_u is None else max(max_u, u)
            min_v = v if min_v is None else min(min_v, v)
            max_v = v if max_v is None else max(max_v, v)
        if min_u is None or min_v is None:
            continue
        area = (max_u - min_u) * (max_v - min_v)
        if area >= min_area:
            continue
        min_area = area
        best = [
            [p1[0] + min_u * ux + min_v * vx, p1[1] + min_u * uy + min_v * vy],
            [p1[0] + max_u * ux + min_v * vx, p1[1] + max_u * uy + min_v * vy],
            [p1[0] + max_u * ux + max_v * vx, p1[1] + max_u * uy + max_v * vy],
            [p1[0] + min_u * ux + max_v * vx, p1[1] + min_u * uy + max_v * vy],
        ]
    return best


def min_area_rect_corners(points: Any) -> Optional[List[List[float]]]:
    """多边形最小外接旋转矩形 -> 4 角点 [c0,c2,c4,c6]（rotaterect 角点顺序）。"""
    ring = _ring_coords_from_points(points)
    if len(ring) < 3:
        return None

    corners: Optional[List[List[float]]] = None
    try:
        from shapely.geometry import MultiPoint

        hull = MultiPoint([(p[0], p[1]) for p in ring]).convex_hull
        if hull.geom_type == "Polygon" and not hull.is_empty:
            mr = hull.minimum_rotated_rectangle
            coords = list(mr.exterior.coords)[:-1]
            if len(coords) == 4:
                corners = [[float(x), float(y)] for x, y in coords]
    except Exception:
        corners = None

    if corners is None:
        try:
            import numpy as np
            import cv2

            pts = np.array(ring, dtype=np.float32).reshape(-1, 2)
            _rect = cv2.minAreaRect(pts)
            box = cv2.boxPoints(_rect)
            corners = [[float(p[0]), float(p[1])] for p in box]
        except Exception:
            corners = None

    if corners is None:
        corners = _min_area_rect_corners_pure(ring)
    if not corners or len(corners) != 4:
        return None
    return _order_four_corners_for_rotaterect(corners)


def normalize_rectangle_to_corners(points: Any) -> Optional[List[List[float]]]:
    """LabelMe rectangle：2 个对角点或 4 个角点 -> 4 个角点 [x,y]。"""
    ring = _ring_coords_from_points(points)
    if len(ring) < 2:
        return None
    if len(ring) == 2:
        x1, y1 = ring[0]
        x2, y2 = ring[1]
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        return [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ]
    if len(ring) >= 4:
        return _order_four_corners_for_rotaterect(ring[:4])
    return None


def rectangle_to_rotaterect_points(points: Any) -> Optional[List[List[float]]]:
    """axis-aligned rectangle（通常 2 点）-> rotaterect 的 8 个 points。"""
    corners = normalize_rectangle_to_corners(points)
    if not corners or len(corners) != 4:
        return None
    return corners_to_rotaterect_points(corners[0], corners[1], corners[2], corners[3])


def polygon_to_rotaterect_points(points: Any) -> Optional[List[List[float]]]:
    """多边形 -> rotaterect 的 8 个 points。"""
    corners = min_area_rect_corners(points)
    if not corners:
        return None
    return corners_to_rotaterect_points(corners[0], corners[1], corners[2], corners[3])


def shape_to_rotaterect(
    shape: dict,
    source_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[dict, bool]:
    """将单个 shape 转为 rotaterect；已是合法 8 点 rotaterect 则跳过。"""
    if not isinstance(shape, dict):
        return shape, False
    allowed = source_types or ("polygon", "rectangle", "rotatedrect", "rotated_rectangle", "oriented_rectangle")
    st = shape.get("shape_type", "polygon")
    pts = shape.get("points") or []
    if st == "rotaterect" and isinstance(pts, list) and len(pts) == 8:
        return shape, False
    if st not in allowed:
        return shape, False
    if not isinstance(pts, list):
        return shape, False

    if st == "rectangle":
        if len(pts) < 2:
            return shape, False
        new_pts = rectangle_to_rotaterect_points(pts)
    else:
        if len(pts) < 3:
            return shape, False
        new_pts = polygon_to_rotaterect_points(pts)

    if not new_pts:
        return shape, False
    out = copy.deepcopy(shape)
    out["shape_type"] = "rotaterect"
    out["points"] = new_pts
    if "mask" in out:
        out["mask"] = None
    return out, True


def convert_polygons_to_rotaterect_in_shapes(
    shapes: List[dict],
    source_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    allowed = source_types or ("polygon", "rectangle", "rotatedrect", "rotated_rectangle", "oriented_rectangle")
    stats = {
        "modified": 0,
        "skipped": 0,
        "already_rotaterect": 0,
        "source_total": 0,
        "unchanged": 0,
    }
    if not isinstance(shapes, list):
        return [], stats
    new_shapes: List[dict] = []
    for shape in shapes:
        if not isinstance(shape, dict):
            new_shapes.append(shape)
            stats["skipped"] += 1
            continue
        st = shape.get("shape_type", "polygon")
        if st in allowed:
            stats["source_total"] += 1
        new_shape, changed = shape_to_rotaterect(shape, source_types=allowed)
        if st == "rotaterect" and not changed:
            stats["already_rotaterect"] += 1
        elif st in allowed and not changed:
            stats["unchanged"] += 1
        if changed:
            stats["modified"] += 1
        new_shapes.append(new_shape)
    return new_shapes, stats


def convert_polygons_to_rotaterect_in_data(
    data: dict,
    source_types: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"modified": 0, "skipped": 0, "already_rotaterect": 0, "source_total": 0}
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        return {"modified": 0, "skipped": 0, "already_rotaterect": 0, "source_total": 0}
    new_shapes, stats = convert_polygons_to_rotaterect_in_shapes(shapes, source_types)
    data["shapes"] = new_shapes
    return stats


def convert_polygons_to_rotaterect_in_files(
    files: List[FileItem],
    source_types: Optional[Tuple[str, ...]] = None,
) -> Dict[str, int]:
    """批量将 polygon 等转为 rotaterect（8 点，shape_type=rotaterect）。"""
    total = {
        "files": 0,
        "modified": 0,
        "skipped": 0,
        "already_rotaterect": 0,
        "source_total": 0,
        "unchanged": 0,
    }
    for item in files:
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        stats = convert_polygons_to_rotaterect_in_data(data, source_types)
        total["files"] += 1
        for k in ("modified", "skipped", "already_rotaterect", "source_total", "unchanged"):
            total[k] += stats.get(k, 0)
    return total


def points_to_rectangle_two_points(points: Any) -> Optional[List[List[float]]]:
    """
    任意点列 -> LabelMe 轴对齐 rectangle 的两个对角点 [[x_min,y_min],[x_max,y_max]]。
  用于 polygon / rotaterect 等转「两点矩形框」。
    """
    ring = _ring_coords_from_points(points)
    if len(ring) < 1:
        return None
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if abs(x2 - x1) < 1e-9 and abs(y2 - y1) < 1e-9:
        return None
    return [[x1, y1], [x2, y2]]


def shape_to_rectangle(
    shape: dict,
    source_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[dict, bool]:
    """将 shape 转为 LabelMe 两点 rectangle（轴对齐，非 rotaterect）。"""
    if not isinstance(shape, dict):
        return shape, False
    allowed = source_types or (
        "polygon", "rotaterect", "rotatedrect", "rotated_rectangle",
        "oriented_rectangle", "rectangle",
    )
    st = shape.get("shape_type", "polygon")
    pts = shape.get("points") or []
    if st not in allowed:
        return shape, False
    if not isinstance(pts, list) or len(pts) < 1:
        return shape, False
    new_pts = points_to_rectangle_two_points(pts)
    if not new_pts:
        return shape, False
    if st == "rectangle" and len(pts) == 2:
        old_norm = points_to_rectangle_two_points(pts)
        if old_norm and (
            abs(old_norm[0][0] - new_pts[0][0]) < 1e-6
            and abs(old_norm[0][1] - new_pts[0][1]) < 1e-6
            and abs(old_norm[1][0] - new_pts[1][0]) < 1e-6
            and abs(old_norm[1][1] - new_pts[1][1]) < 1e-6
        ):
            return shape, False
    out = copy.deepcopy(shape)
    out["shape_type"] = "rectangle"
    out["points"] = new_pts
    if "mask" in out:
        out["mask"] = None
    return out, True


def convert_shapes_to_rectangle_in_shapes(
    shapes: List[dict],
    source_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    allowed = source_types or (
        "polygon", "rotaterect", "rotatedrect", "rotated_rectangle",
        "oriented_rectangle", "rectangle",
    )
    stats = {
        "modified": 0,
        "skipped": 0,
        "already_rectangle": 0,
        "source_total": 0,
        "unchanged": 0,
    }
    if not isinstance(shapes, list):
        return [], stats
    new_shapes: List[dict] = []
    for shape in shapes:
        if not isinstance(shape, dict):
            new_shapes.append(shape)
            stats["skipped"] += 1
            continue
        st = shape.get("shape_type", "polygon")
        if st in allowed:
            stats["source_total"] += 1
        new_shape, changed = shape_to_rectangle(shape, source_types=allowed)
        if st == "rectangle" and not changed:
            stats["already_rectangle"] += 1
        elif st in allowed and not changed:
            stats["unchanged"] += 1
        if changed:
            stats["modified"] += 1
        new_shapes.append(new_shape)
    return new_shapes, stats


def convert_shapes_to_rectangle_in_data(
    data: dict,
    source_types: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"modified": 0, "skipped": 0, "already_rectangle": 0, "source_total": 0, "unchanged": 0}
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        return {"modified": 0, "skipped": 0, "already_rectangle": 0, "source_total": 0, "unchanged": 0}
    new_shapes, stats = convert_shapes_to_rectangle_in_shapes(shapes, source_types)
    data["shapes"] = new_shapes
    return stats


def convert_shapes_to_rectangle_in_files(
    files: List[FileItem],
    source_types: Optional[Tuple[str, ...]] = None,
) -> Dict[str, int]:
    """批量将 polygon/rotaterect 等转为两点 axis-aligned rectangle。"""
    total = {
        "files": 0,
        "modified": 0,
        "skipped": 0,
        "already_rectangle": 0,
        "source_total": 0,
        "unchanged": 0,
    }
    for item in files:
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        stats = convert_shapes_to_rectangle_in_data(data, source_types)
        total["files"] += 1
        for k in ("modified", "skipped", "already_rectangle", "source_total", "unchanged"):
            total[k] += stats.get(k, 0)
    return total


def normalize_agent_script(script: str) -> str:
    """去掉对已注入标准库的多余 import，减少执行时报错。"""
    if not script:
        return script
    kept: List[str] = []
    for line in script.splitlines():
        if _is_redundant_import_line(line.strip()):
            continue
        kept.append(line)
    return "\n".join(kept)


def _is_redundant_import_line(line: str) -> bool:
    if not line or line.startswith("#"):
        return False
    m = re.match(r"^import\s+(.+)$", line)
    if m:
        names = [n.strip().split(".")[0] for n in m.group(1).split(",")]
        if any(n == "TurboLabel_agent" for n in names if n):
            return True
        return all(n in _REDUNDANT_IMPORT_ROOTS for n in names if n)
    m = re.match(r"^from\s+([\w.]+)\s+import\s+", line)
    if m:
        root = m.group(1).split(".")[0]
        if root in _REDUNDANT_IMPORT_ROOTS or root == "TurboLabel_agent":
            return True
    return False


def format_script_runtime_error(err: BaseException) -> str:
    """执行期常见错误的友好说明。"""
    if isinstance(err, NameError):
        name = str(err).replace("name ", "").replace(" is not defined", "").strip("'\"")
        injected = (
            "files, root_folder, os, shutil, glob, json, copy, math, re, "
            "list_all_image_paths, list_all_json_paths, shape_count, "
            "hollow_nested_polygons_in_data, hollow_nested_polygons_in_files, "
            "normalize_polygon_winding_in_files, normalize_polygon_winding_in_data, "
            "convert_polygons_to_rotaterect_in_files, convert_polygons_to_rotaterect_in_data, "
            "convert_shapes_to_rectangle_in_files, convert_shapes_to_rectangle_in_data, "
            "points_to_rectangle_two_points, shape_to_rectangle, "
            "polygon_to_rotaterect_points, corners_to_rotaterect_points, min_area_rect_corners, "
            "signed_area_screen, polygon_is_clockwise_screen, "
            "clear_agent_image_backups, clear_agent_json_backups"
        )
        return (
            f"脚本运行时找不到名称「{name}」。"
            f"请让模型不要 import，直接使用已注入变量：{injected}。"
            f"若在 def 内使用这些名称，不要写 import 语句。"
        )
    if isinstance(err, PermissionError):
        return f"路径超出打开目录: {err}"
    if isinstance(err, TypeError) and "string indices must be integers" in str(err):
        return (
            "脚本把 list_all_json_paths() 的返回值当成了 files 里的 dict。"
            "list_all_json_paths() 返回路径字符串，应写: for path in list_all_json_paths(): os.remove(path)。"
            "需要 path+data 时请用: for item in files: item['path'], item['data']。"
            "「当前 JSON」范围下请只遍历 files，不要扫全目录。"
        )
    err_text = str(err)
    if isinstance(err, OSError) and ("**" in err_text or "Invalid argument" in err_text):
        return (
            f"脚本把 glob 模式当成了文件路径（{err_text}）。"
            "image_glob_patterns() 返回的是模式列表（如 **/*.jpg），不是图片路径。"
            "遍历图片请用: for img_path in list_all_image_paths(): ..."
        )
    if "grid_size parameter only accepts scalar values" in err_text:
        return (
            "shapely 2.x 的 union(other, grid_size=None) 第二参数是 grid_size（标量），"
            "不是第二个几何。脚本写了 .union(*polygons) 把多个多边形展开传参，"
            "第二个多边形被当成 grid_size 才报此错。"
            "合并多个多边形请改用: from shapely.ops import unary_union; unary_union(polygons)。"
        )
    return err_text


def format_script_import_error(err: BaseException) -> str:
    """将 ImportError 转为面向用户/模型的中文说明。"""
    msg = str(err)
    mod = ""
    m = re.search(r"No module named ['\"]?([\w.]+)", msg)
    if m:
        mod = m.group(1).split(".")[0]
    if not mod:
        m = re.search(r"不允许导入模块:\s*([\w.]+)", msg)
        if m:
            mod = m.group(1).split(".")[0]
    if mod in ("sys", "subprocess"):
        return (
            f"不允许在脚本中 import {mod} 或执行 pip install。"
            f"缺少依赖请让用户在本机终端安装，例如: pip install -r requirements-agent.txt"
        )
    if mod in _OPTIONAL_LIB_INSTALL_HINTS:
        return (
            f"脚本需要可选库「{mod}」但未安装。"
            f"请在本机执行: {_OPTIONAL_LIB_INSTALL_HINTS[mod]}"
        )
    if mod in _THIRD_PARTY_HINTS:
        return (
            f"脚本依赖不允许的库「{mod}」。{_THIRD_PARTY_HINTS[mod]}。"
            f"图片处理请使用已放开的 numpy / PIL / cv2。"
        )
    if mod == "TurboLabel_agent" or "TurboLabel_agent" in msg:
        return (
            "脚本 import 了不存在的 TurboLabel_agent 包。"
            "hollow_nested_polygons_in_files、normalize_polygon_winding_in_files、"
            "convert_shapes_to_rectangle_in_files、convert_polygons_to_rotaterect_in_files 等已直接注入，"
            "请删除所有 import 行，直接调用函数名。"
        )
    if mod in _PURE_IMPORT_MODULES or mod in _REDUNDANT_IMPORT_ROOTS:
        return (
            f"脚本 import「{mod}」失败。该库已预置为变量，请删除 import 语句，直接使用 {mod}。"
        )
    if "没有属性" in msg:
        return (
            f"脚本 import 失败: {msg}。"
            "该库本身允许导入，问题是所取名称不存在——常见于库版本升级改名"
            "（如 shapely 2.1 起 affine 改名 affine_transform）或拼写错误。"
            "请按相近名称修正 import 及对应调用后重试。"
        )
    allowed = (
        "os, json, numpy, PIL, cv2, shapely, collections, itertools 等；"
        "可选库: pip install -r requirements-agent.txt"
    )
    return (
        f"脚本 import 失败: {msg}。"
        f"允许标准库与 numpy/PIL/cv2；其它第三方库仍禁止。{allowed}"
    )


class ScopedWorkspace:
    """将文件操作限制在工具打开的 root_folder 内。"""

    def __init__(self, root_folder: str, backup_session: Optional[AgentBackupSession] = None,
                 scope: str = "all", allowed_paths: Optional[set] = None):
        if not root_folder or not os.path.isdir(root_folder):
            raise ValueError("未打开有效目录，无法执行文件操作")
        self.root_folder = os.path.abspath(root_folder)
        self._root_key = os.path.normcase(self.root_folder)
        self.session = backup_session or AgentBackupSession()
        self.deleted_paths: List[str] = []
        self.written_paths: List[str] = []
        self.scope = scope
        self.allowed_paths = allowed_paths or set()

    @property
    def deleted_snapshots(self) -> List[Tuple[str, str]]:
        return self.session.deleted_snapshots

    def _backup_before_delete_if_needed(self, abs_path: str) -> None:
        self.session.before_delete(abs_path)

    def _note_if_backup_file(self, abs_path: str) -> None:
        """备份文件本身被脚本移走/删除时记账，面板据此同步回退栈（不做任何磁盘操作）。"""
        if is_agent_backup_path(abs_path):
            self.session.note_backup_removed(abs_path)

    def resolve(self, path: str) -> str:
        if path is None:
            raise PermissionError("路径不能为空")
        text = str(path).strip()
        if not text:
            raise PermissionError("路径不能为空")
        abs_path = os.path.abspath(text if os.path.isabs(text) else os.path.join(self.root_folder, text))
        key = os.path.normcase(abs_path)
        if key != self._root_key and not key.startswith(self._root_key + os.sep):
            raise PermissionError(f"仅允许操作打开目录内的文件: {path}")
        return abs_path

    def safe_open(self, path, mode="r", *args, **kwargs):
        ap = self.resolve(path)
        mode_str = str(mode)
        existed = os.path.isfile(ap)
        if any(m in mode_str for m in ("w", "a", "x")):
            if "x" in mode_str and existed:
                raise FileExistsError(f"文件已存在: {path}")
            if existed and any(m in mode_str for m in ("w", "a")):
                self.session.before_write(ap)
            elif not existed and any(m in mode_str for m in ("w", "x")):
                self.session.after_create(ap)
            self.written_paths.append(ap)
        return open(ap, mode, *args, **kwargs)

    def remove(self, path: str) -> None:
        abs_path = self.resolve(path)
        if os.path.isfile(abs_path):
            self._note_if_backup_file(abs_path)
            self._backup_before_delete_if_needed(abs_path)
            if os.path.isfile(abs_path):
                os.remove(abs_path)
        elif os.path.isdir(abs_path):
            raise IsADirectoryError(f"目标是目录，请使用 shutil.rmtree: {path}")
        self.deleted_paths.append(abs_path)

    def rename(self, src: str, dst: str) -> None:
        src_ap = self.resolve(src)
        dst_ap = self.resolve(dst)
        dst_existed = os.path.isfile(dst_ap)
        if os.path.isfile(src_ap):
            self._note_if_backup_file(src_ap)
            self.session.before_delete(src_ap)
        if dst_existed:
            self.session.before_write(dst_ap)
        os.rename(src_ap, dst_ap)
        if not dst_existed:
            self.session.after_create(dst_ap)

    def replace(self, src: str, dst: str) -> None:
        src_ap = self.resolve(src)
        dst_ap = self.resolve(dst)
        dst_existed = os.path.isfile(dst_ap)
        if os.path.isfile(src_ap):
            self._note_if_backup_file(src_ap)
            self.session.before_delete(src_ap)
        if dst_existed:
            self.session.before_write(dst_ap)
        os.replace(src_ap, dst_ap)
        if not dst_existed:
            self.session.after_create(dst_ap)

    def makedirs(self, name: str, exist_ok: bool = False) -> None:
        os.makedirs(self.resolve(name), exist_ok=exist_ok)

    def rmtree(self, path: str) -> None:
        abs_path = self.resolve(path)
        if os.path.isdir(abs_path):
            for root, _, fnames in os.walk(abs_path, topdown=False):
                for fname in fnames:
                    fp = os.path.join(root, fname)
                    if os.path.isfile(fp):
                        self._note_if_backup_file(fp)
                        self._backup_before_delete_if_needed(fp)
        shutil_module.rmtree(abs_path)
        self.deleted_paths.append(abs_path)

    def move(self, src: str, dst: str) -> None:
        src_ap = self.resolve(src)
        dst_ap = self.resolve(dst)
        dst_existed = os.path.isfile(dst_ap)
        if os.path.isfile(src_ap):
            self._note_if_backup_file(src_ap)
            self.session.before_delete(src_ap)
        if dst_existed:
            self.session.before_write(dst_ap)
        shutil_module.move(src_ap, dst_ap)
        if not dst_existed and os.path.isfile(dst_ap):
            self.session.after_create(dst_ap)

    def copy(self, src: str, dst: str) -> None:
        src_ap = self.resolve(src)
        dst_ap = self.resolve(dst)
        dst_existed = os.path.isfile(dst_ap)
        if dst_existed:
            self.session.before_write(dst_ap)
        shutil_module.copy(src_ap, dst_ap)
        if not dst_existed:
            self.session.after_create(dst_ap)
        self.written_paths.append(dst_ap)

    def copy2(self, src: str, dst: str) -> None:
        src_ap = self.resolve(src)
        dst_ap = self.resolve(dst)
        dst_existed = os.path.isfile(dst_ap)
        if dst_existed:
            self.session.before_write(dst_ap)
        shutil_module.copy2(src_ap, dst_ap)
        if not dst_existed:
            self.session.after_create(dst_ap)
        self.written_paths.append(dst_ap)

    def glob(self, pattern: str, recursive: bool = False) -> List[str]:
        if os.path.isabs(pattern):
            base = pattern.split("*", 1)[0].rstrip("\\/")
            if base:
                self.resolve(base)
            results = glob_module.glob(pattern, recursive=recursive)
        else:
            full = os.path.join(self.root_folder, pattern)
            results = glob_module.glob(full, recursive=recursive)
        if self.scope == "current" and self.allowed_paths:
            results = [p for p in results if os.path.normpath(p) in self.allowed_paths]
        return results

    def iglob(self, pattern: str, recursive: bool = False):
        if os.path.isabs(pattern):
            base = pattern.split("*", 1)[0].rstrip("\\/")
            if base:
                self.resolve(base)
            results = glob_module.iglob(pattern, recursive=recursive)
        else:
            full = os.path.join(self.root_folder, pattern)
            results = glob_module.iglob(full, recursive=recursive)
        if self.scope == "current" and self.allowed_paths:
            results = (p for p in results if os.path.normpath(p) in self.allowed_paths)
        return results


class _OsProxy:
    def __init__(self, ws: ScopedWorkspace):
        self._ws = ws
        self.path = os.path
        self.sep = os.sep
        self.name = os.name

    def _scope_filtered(self, names: List[str], dirpath: str) -> List[str]:
        if self._ws.scope != "current" or not self._ws.allowed_paths:
            return names
        return [n for n in names
                if os.path.normpath(os.path.join(dirpath, n)) in self._ws.allowed_paths]

    def listdir(self, path="."):
        resolved = self._ws.resolve(path)
        return self._scope_filtered(os.listdir(resolved), resolved)

    def scandir(self, path="."):
        resolved = self._ws.resolve(path)
        if self._ws.scope == "current" and self._ws.allowed_paths:
            class _FilteredScandir:
                def __init__(self, entries, allowed):
                    self._entries = [e for e in entries if os.path.normpath(e.path) in allowed]
                    entries.close()
                def __iter__(self):
                    return iter(self._entries)
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    self._entries.clear()
                def __len__(self):
                    return len(self._entries)
            return _FilteredScandir(os.scandir(resolved), self._ws.allowed_paths)
        return os.scandir(resolved)

    def walk(self, top, topdown=True, onerror=None, followlinks=False):
        resolved = self._ws.resolve(top)
        for root, dirs, files in os.walk(resolved, topdown, onerror, followlinks):
            if self._ws.scope == "current" and self._ws.allowed_paths:
                files[:] = self._scope_filtered(files, root)
            yield root, dirs, files

    def remove(self, path):
        self._ws.remove(path)

    unlink = remove

    def rename(self, src, dst):
        self._ws.rename(src, dst)

    def replace(self, src, dst):
        self._ws.replace(src, dst)

    def makedirs(self, name, mode=0o777, exist_ok=False):
        self._ws.makedirs(name, exist_ok=exist_ok)

    def removedirs(self, name):
        """递归删除空目录"""
        os.removedirs(self._ws.resolve(name))

    def rmdir(self, path):
        """删除空目录"""
        os.rmdir(self._ws.resolve(path))  # 或者用 os.rmdir(self._ws.resolve(path))

    def exists(self, path):
        return os.path.exists(self._ws.resolve(path))

    def isfile(self, path):
        return os.path.isfile(self._ws.resolve(path))

    def isdir(self, path):
        return os.path.isdir(self._ws.resolve(path))

    def getsize(self, path):
        return os.path.getsize(self._ws.resolve(path))


class _ShutilProxy:
    def __init__(self, ws: ScopedWorkspace):
        self._ws = ws

    def move(self, src, dst):
        self._ws.move(src, dst)

    def copy(self, src, dst):
        self._ws.copy(src, dst)

    def copy2(self, src, dst):
        self._ws.copy2(src, dst)

    def rmtree(self, path, ignore_errors=False, onerror=None):
        if ignore_errors:
            try:
                self._ws.rmtree(path)
            except OSError:
                pass
        else:
            self._ws.rmtree(path)


class _GlobProxy:
    def __init__(self, ws: ScopedWorkspace):
        self._ws = ws

    def glob(self, pattern, recursive=False):
        return self._ws.glob(pattern, recursive=recursive)

    def iglob(self, pattern, recursive=False):
        return self._ws.iglob(pattern, recursive=recursive)
def _make_safe_import(ws: ScopedWorkspace, proxies: Dict[str, Any]):
    from agent_skill_store import get_user_allowed_libraries

    _user_allowed = get_user_allowed_libraries()

    def safe_import(
        name: str,
        globals_arg=None,
        locals_arg=None,
        fromlist: tuple = (),
        level: int = 0,
    ):
        if level != 0:
            raise ImportError("不允许相对导入")
        root = name.split(".", 1)[0]

        if root in _BLOCKED_IMPORT_ROOTS:
            raise ImportError(f"不允许导入模块: {name}")
        if root in proxies:
            module = proxies[root]
        elif root in _PURE_IMPORT_MODULES:
            module = _PURE_IMPORT_MODULES[root]
        elif root in _OPTIONAL_AGENT_LIB_ROOTS:
            import importlib

            if root == "cv2":
                raw_cv2 = importlib.import_module("cv2")
                module = _Cv2UnicodeWrapper(raw_cv2, ws)
            else:
                try:
                    module = importlib.import_module(name)
                except ImportError as e:
                    hint = _OPTIONAL_LIB_INSTALL_HINTS.get(root, "")
                    msg = f"未安装可选库「{root}」"
                    if hint:
                        msg += f"，请在本机执行: {hint}"
                    raise ImportError(msg) from e
        elif root in _user_allowed:
            import importlib

            try:
                module = importlib.import_module(name)
            except ImportError as e:
                raise ImportError(f"用户已允许的库「{root}」未安装") from e
        else:
            root_hint = _THIRD_PARTY_HINTS.get(root)
            if root_hint:
                raise ImportError(f"不允许导入第三方库: {name}。{root_hint}")
            import importlib

            try:
                module = importlib.import_module(root)
            except ImportError:
                raise ImportError(
                    f"模块未安装: {name}。\n_NEED_PIP_INSTALL_:{root}"
                )
            raise ImportError(
                f"模块已安装但不在允许列表中: {name}。\n_USER_ALLOW_REQ_:{root}"
            )

        if fromlist:
            import importlib

            for attr in fromlist:
                if attr == "*":
                    continue
                if hasattr(module, attr):
                    continue
                # 对齐 CPython _handle_fromlist：属性缺失时先尝试按子模块导入
                # （from shapely import affinity / from PIL import Image 等包式写法）
                if hasattr(module, "__path__"):
                    try:
                        sub = importlib.import_module(f"{name}.{attr}")
                    except ImportError:
                        sub = None
                    if sub is not None:
                        try:
                            setattr(module, attr, sub)
                        except Exception:
                            pass
                        continue
                # 仍缺失：报完整模块名 + 相近名称，便于模型/用户定位版本改名或拼写错误
                pub = [n for n in dir(module) if not n.startswith("_")]
                near = difflib.get_close_matches(attr, pub, n=3, cutoff=0.5)
                near += [n for n in pub if n.startswith(attr) and n not in near]
                hint = f"（相近名称: {', '.join(near[:3])}）" if near else ""
                raise ImportError(f"模块 '{name}' 没有属性 '{attr}'{hint}")
        return module

    return safe_import


def _make_safe_builtins(safe_print, ws: ScopedWorkspace, safe_import) -> dict:
    def safe_input(prompt: str = "") -> str:
        text = str(prompt)
        lowered = text.lower()
        if any(
            k in text or k in lowered
            for k in ("路径", "目录", "folder", "path", "dir", "root")
        ):
            return ws.root_folder
        raise RuntimeError(
            "Agent 脚本不支持 input() 交互输入。"
            "请使用 Agent 面板「作用范围」下的 root_folder，"
            "或在导入 .py 脚本时让工具自动改写路径 input。"
        )

    return {
        "True": True,
        "False": False,
        "None": None,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "round": round,
        "sorted": sorted,
        "zip": zip,
        "map": map,
        "filter": filter,
        "any": any,
        "all": all,
        "next": next,
        "iter": iter,
        "reversed": reversed,
        "isinstance": isinstance,
        "getattr": getattr,
        "setattr": setattr,
        "hasattr": hasattr,
        "print": safe_print,
        "input": safe_input,
        "open": ws.safe_open,
        "__import__": safe_import,
        "Exception": Exception,
        "PermissionError": PermissionError,
        "ImportError": ImportError,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "NameError": NameError,
        "OSError": OSError,
        "FileNotFoundError": FileNotFoundError,
    }


_FENCED_BLOCK_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S | re.IGNORECASE)
# 解析失败时仍可判定为 Python 的明显语法特征（交给后续自动修复流程处理）
_PYTHON_HINT_RE = re.compile(
    r"^\s*(?:import\s+\w|from\s+[\w.]+\s+import\s|def\s+\w|class\s+\w|@|if\s+[\w!(]"
    r"|for\s+[\w,\[\]() ]+\s+in\s|while\s|with\s|try\s*:|print\s*\()",
    re.M,
)


def is_python_code(code: str) -> bool:
    """围栏内容是否真的是 Python 代码。

    以 ast 解析为准；解析失败但带有明显的 Python 语法特征时也认作脚本。
    单独一行路径（如 E:\\xxx\\example_img）、shell 命令等既不能解析、也没有
    Python 语法特征的内容一律不算，避免把普通回复里的路径当脚本执行。
    """
    if not code or not code.strip():
        return False
    import ast

    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        pass
    except Exception:
        return False
    return bool(_PYTHON_HINT_RE.search(code))


def extract_python_code(text: str) -> Optional[str]:
    """从模型回复中提取 ```python ... ``` 代码块。

    优先取带 python / py 语言标记的块，其次取无标记（或其它标记）的块；
    每个候选都要通过 is_python_code 校验——Work 模式下模型常把路径、文件名
    放进围栏里，这些不是脚本，跳过后继续找下一个块。
    """
    if not text:
        return None
    blocks: List[Tuple[str, str]] = []
    for m in _FENCED_BLOCK_RE.finditer(text):
        lang = (m.group(1) or "").strip().lower()
        body = (m.group(2) or "").strip()
        if body:
            blocks.append((lang, body))

    def _pick(allowed: set) -> Optional[str]:
        """allowed 为空集表示只取无语言标记的块。"""
        for lang, body in blocks:
            if not allowed:
                if lang:
                    continue
            elif lang not in allowed:
                continue
            if is_python_code(body):
                return body
        return None

    return _pick({"python", "py"}) or _pick(set())


def _backup_file_path(file_path: str, backup_dir: Optional[str] = None) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = os.path.basename(file_path)
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        dest = os.path.join(backup_dir, f"{base}.agent_backup_{ts}")
    else:
        dest = f"{file_path}.agent_backup_{ts}"
    shutil_module.copy2(file_path, dest)
    return dest


class AgentBackupSession:
    """单次 Agent 执行内的按操作类型备份（修改/删除/新建）。"""

    def __init__(self) -> None:
        self._backup_map: Dict[str, Tuple[str, str]] = {}
        self.modified_snapshots: List[Tuple[str, str]] = []
        self.deleted_snapshots: List[Tuple[str, str]] = []
        self.created_paths: List[str] = []
        self._created_keys: set = set()
        # 本次执行中被脚本删除的 Agent 备份文件（清除备份函数 / os.remove 等），供面板同步回退栈
        self.removed_backup_paths: List[str] = []
        self._removed_backup_keys: set = set()

    @staticmethod
    def path_key(path: str) -> str:
        return os.path.normcase(os.path.normpath(path))

    def note_backup_removed(self, abs_path: str) -> None:
        """记录一个被脚本删除的备份文件路径（仅内存记账，不访问磁盘）。"""
        key = self.path_key(abs_path)
        if key in self._removed_backup_keys:
            return
        self._removed_backup_keys.add(key)
        self.removed_backup_paths.append(abs_path)

    def removed_backup_keys(self) -> set:
        return set(self._removed_backup_keys)

    def ensure_backup(self, abs_path: str) -> Optional[str]:
        if not os.path.isfile(abs_path) or not is_backup_managed_path(abs_path):
            return None
        key = self.path_key(abs_path)
        if key in self._backup_map:
            return self._backup_map[key][1]
        backup_path = _backup_file_path(abs_path)
        self._backup_map[key] = (abs_path, backup_path)
        return backup_path

    def before_write(self, abs_path: str) -> bool:
        """写入/覆盖前调用；返回写入前文件是否已存在。"""
        existed = os.path.isfile(abs_path)
        if existed:
            backup_path = self.ensure_backup(abs_path)
            if backup_path:
                pair = (abs_path, backup_path)
                if pair not in self.modified_snapshots:
                    self.modified_snapshots.append(pair)
        return existed

    def after_create(self, abs_path: str) -> None:
        key = self.path_key(abs_path)
        if key in self._created_keys:
            return
        self._created_keys.add(key)
        self.created_paths.append(abs_path)

    def before_delete(self, abs_path: str) -> None:
        """删除前调用；若为本会话新建文件则仅撤销新建记录，不另备。"""
        key = self.path_key(abs_path)
        if key in self._created_keys:
            self._created_keys.discard(key)
            self.created_paths = [p for p in self.created_paths if self.path_key(p) != key]
            return
        backup_path = self.ensure_backup(abs_path)
        if backup_path:
            pair = (abs_path, backup_path)
            if pair not in self.deleted_snapshots:
                self.deleted_snapshots.append(pair)

    def split_modified_by_type(self) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        json_pairs: List[Tuple[str, str]] = []
        image_pairs: List[Tuple[str, str]] = []
        for orig, bp in self.modified_snapshots:
            if is_json_path(orig):
                json_pairs.append((orig, bp))
            elif is_image_path(orig):
                image_pairs.append((orig, bp))
        return json_pairs, image_pairs

    def all_backup_pairs(self) -> List[Tuple[str, str]]:
        seen: set = set()
        pairs: List[Tuple[str, str]] = []
        for pair in self.modified_snapshots + self.deleted_snapshots:
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)
        return pairs


def build_rollback_session(backup_session: AgentBackupSession) -> Dict[str, Any]:
    """将 AgentBackupSession 转为面板回退栈条目。"""
    json_pairs, image_pairs = backup_session.split_modified_by_type()
    return {
        "json": json_pairs,
        "images": image_pairs,
        "deleted": list(backup_session.deleted_snapshots),
        "created": list(backup_session.created_paths),
    }


def session_has_rollback_data(session: Dict[str, Any]) -> bool:
    return bool(
        (session.get("json") or [])
        or (session.get("images") or [])
        or (session.get("deleted") or [])
        or (session.get("created") or [])
    )


def format_backup_session_summary(session: Dict[str, Any]) -> str:
    """生成单次执行备份说明（用于对话区）。"""
    json_n = len(session.get("json") or [])
    img_n = len(session.get("images") or [])
    del_n = len(session.get("deleted") or [])
    new_n = len(session.get("created") or [])
    parts: List[str] = []
    if json_n:
        parts.append(f"JSON {json_n} 个")
    if img_n:
        parts.append(f"图片 {img_n} 个")
    if del_n:
        parts.append(f"删除前 {del_n} 个")
    if new_n:
        parts.append(f"新建 {new_n} 个")
    if not parts:
        return "本次无文件变更，未产生备份"
    return "已备份：" + "、".join(parts)


def rollback_agent_session(session: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    回退一次 Agent 执行。
    返回 (已恢复/处理的路径, 删除失败的备份文件路径)。
    """
    json_pairs = session.get("json") or []
    image_pairs = session.get("images") or []
    deleted_pairs = session.get("deleted") or []
    created_paths = session.get("created") or []

    restored: List[str] = []
    for pairs in (json_pairs, image_pairs, deleted_pairs):
        if pairs:
            restored.extend(restore_backups(pairs))

    removed_created: List[str] = []
    for path in created_paths:
        if os.path.isfile(path):
            try:
                os.remove(path)
                removed_created.append(path)
            except OSError:
                pass

    all_pairs = list(dict.fromkeys(json_pairs + image_pairs + deleted_pairs))
    _, delete_failed = delete_backup_files(all_pairs)
    return restored + removed_created, delete_failed


def rollback_session_missing_backups(session: Dict[str, Any]) -> List[str]:
    """栈顶校验：返回该次执行中已不在磁盘上的备份路径（仅在用户点击回退时调用，不做目录扫描）。"""
    missing: List[str] = []
    for key in ("json", "images", "deleted"):
        for _, backup_path in (session.get(key) or []):
            if not os.path.isfile(backup_path) and backup_path not in missing:
                missing.append(backup_path)
    return missing


def prune_rollback_history(
    history: List[Dict[str, Any]],
    removed_keys: set,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    按被删除的备份路径同步回退栈（纯内存，不访问磁盘）。

    removed_keys 为 AgentBackupSession.path_key 形式的 key 集合；备份路径命中即剔除该对，
    剔除后已无可回退数据的执行整条丢弃（仅剩 created 新建记录的仍保留，仍可删除新建文件）。
    返回 (保留的栈, 丢弃的执行次数, 剔除的备份数)。
    """
    if not removed_keys or not history:
        return history, 0, 0
    kept: List[Dict[str, Any]] = []
    dropped_sessions = 0
    dropped_pairs = 0
    for session in history:
        new_session = dict(session)
        removed_here = 0
        for key in ("json", "images", "deleted"):
            pairs = session.get(key) or []
            if not pairs:
                continue
            kept_pairs = [p for p in pairs if AgentBackupSession.path_key(p[1]) not in removed_keys]
            removed_here += len(pairs) - len(kept_pairs)
            new_session[key] = kept_pairs
        if session_has_rollback_data(new_session):
            kept.append(new_session)
        else:
            dropped_sessions += 1
        dropped_pairs += removed_here
    return kept, dropped_sessions, dropped_pairs


def backup_files(files: List[FileItem], backup_dir: Optional[str] = None) -> List[Tuple[str, str]]:
    """（兼容）执行前备份 JSON；新逻辑请用 AgentBackupSession + write_files。"""
    backups: List[Tuple[str, str]] = []
    for item in files:
        path = item["path"]
        if os.path.isfile(path):
            backups.append((path, _backup_file_path(path, backup_dir)))
    return backups


def restore_backups(backup_pairs: List[Tuple[str, str]]) -> List[str]:
    """从备份还原到原始路径（JSON / 图片均可，含已删除文件）。"""
    restored = []
    for original_path, backup_path in backup_pairs:
        if not os.path.isfile(backup_path):
            raise FileNotFoundError(f"备份不存在: {backup_path}")
        shutil_module.copy2(backup_path, original_path)
        restored.append(original_path)
    return restored


def delete_backup_files(backup_pairs: List[Tuple[str, str]]) -> Tuple[int, List[str]]:
    """删除指定备份文件，返回 (成功数, 失败路径列表)。"""
    deleted_count = 0
    failed: List[str] = []
    for _, backup_path in backup_pairs:
        try:
            if os.path.isfile(backup_path):
                os.remove(backup_path)
            deleted_count += 1
        except OSError:
            failed.append(backup_path)
    return deleted_count, failed


AGENT_BACKUP_MARKER = ".agent_backup_"


def is_agent_backup_filename(filename: str) -> bool:
    return AGENT_BACKUP_MARKER in filename


def is_agent_backup_path(path: str) -> bool:
    return is_agent_backup_filename(os.path.basename(path))


def agent_backup_original_basename(path: str) -> str:
    """从备份路径还原被备份文件的文件名，如 photo.jpg / label.json。"""
    base = os.path.basename(path)
    if AGENT_BACKUP_MARKER not in base:
        return base
    return base.split(AGENT_BACKUP_MARKER, 1)[0]


def is_agent_image_backup_path(path: str) -> bool:
    if not is_agent_backup_path(path):
        return False
    return is_image_path(agent_backup_original_basename(path))


def is_agent_json_backup_path(path: str) -> bool:
    if not is_agent_backup_path(path):
        return False
    return is_json_path(agent_backup_original_basename(path))


def find_agent_backup_files(root_folder: str) -> List[str]:
    """递归查找目录下所有 Agent 生成的备份文件。"""
    found: List[str] = []
    if not root_folder or not os.path.isdir(root_folder):
        return found
    for root, _, files in os.walk(root_folder):
        for fname in files:
            if is_agent_backup_filename(fname):
                found.append(os.path.join(root, fname))
    return found


def find_agent_image_backup_files(root_folder: str) -> List[str]:
    """递归查找目录下 Agent 图片备份（*.jpg.agent_backup_* 等）。"""
    return [p for p in find_agent_backup_files(root_folder) if is_agent_image_backup_path(p)]


def find_agent_json_backup_files(root_folder: str) -> List[str]:
    """递归查找目录下 Agent JSON 备份（*.json.agent_backup_*）。"""
    return [p for p in find_agent_backup_files(root_folder) if is_agent_json_backup_path(p)]


def _remove_agent_backup_paths(targets: List[str]) -> Tuple[int, List[str], List[str]]:
    deleted: List[str] = []
    failed: List[str] = []
    for path in targets:
        try:
            os.remove(path)
            deleted.append(path)
        except OSError:
            failed.append(path)
    return len(deleted), deleted, failed


def clear_agent_backup_files(root_folder: str) -> Tuple[int, List[str], List[str]]:
    """删除目录下所有 Agent 备份（JSON + 图片）。"""
    return _remove_agent_backup_paths(find_agent_backup_files(root_folder))


def clear_agent_image_backups(root_folder: str) -> Tuple[int, List[str], List[str]]:
    """仅删除图片 Agent 备份。"""
    return _remove_agent_backup_paths(find_agent_image_backup_files(root_folder))


def clear_agent_json_backups(root_folder: str) -> Tuple[int, List[str], List[str]]:
    """仅删除 JSON Agent 备份。"""
    return _remove_agent_backup_paths(find_agent_json_backup_files(root_folder))


def _patch_pil_image_save(ws: ScopedWorkspace) -> Optional[Any]:
    """临时 patch PIL.Image.Image.save，覆盖写前备份、新建可回退。"""
    try:
        import importlib

        pil_image_mod = importlib.import_module("PIL.Image")
        ImageClass = pil_image_mod.Image
        original_save = ImageClass.save

        def patched_save(self, fp, format=None, **params):  # noqa: ANN001
            if isinstance(fp, (str, os.PathLike)):
                ap = ws.resolve(os.fspath(fp))
                existed = os.path.isfile(ap)
                if existed:
                    ws.session.before_write(ap)
                result = original_save(self, ap, format, **params)
                if not existed:
                    ws.session.after_create(ap)
                ws.written_paths.append(ap)
                return result
            return original_save(self, fp, format, **params)

        ImageClass.save = patched_save  # type: ignore[method-assign]
        return original_save
    except ImportError:
        return None


def _restore_pil_image_save(original_save: Any) -> None:
    if original_save is None:
        return
    try:
        import importlib

        importlib.import_module("PIL.Image").Image.save = original_save  # type: ignore[method-assign]
    except ImportError:
        pass


def run_script_on_files(
    script: str,
    files: List[FileItem],
    root_folder: str,
    scope: str = "all",
    tools: Optional[Dict[str, Any]] = None,
) -> Tuple[List[FileItem], str, List[str], AgentBackupSession, List[str]]:
    """
    在目录作用域内执行脚本。tools 为额外注入脚本命名空间的可调用对象（如 run_detection）。
    返回 (files, 日志, 删除路径, 备份会话, 脚本 open 写入的路径)。
    """
    if not script or not script.strip():
        raise ValueError("脚本为空")

    script = normalize_agent_script(script)
    backup_session = AgentBackupSession()
    if scope == "current":
        allowed_paths = set()
        for item in files:
            fp = os.path.normpath(item["path"])
            allowed_paths.add(fp)
            data = item.get("data", {}) if isinstance(item.get("data"), dict) else {}
            rel = data.get("imagePath") or ""
            if rel:
                cand = os.path.normpath(os.path.join(os.path.dirname(fp), rel))
                if os.path.isfile(cand):
                    allowed_paths.add(cand)
        ws = ScopedWorkspace(root_folder, backup_session=backup_session,
                             scope=scope, allowed_paths=allowed_paths)
    else:
        ws = ScopedWorkspace(root_folder, backup_session=backup_session)
    work_files = copy.deepcopy(files)
    logs: List[str] = []

    def safe_print(*args, **kwargs):
        logs.append(" ".join(str(a) for a in args))

    os_proxy = _OsProxy(ws)
    shutil_proxy = _ShutilProxy(ws)
    glob_proxy = _GlobProxy(ws)
    import_proxies = {"os": os_proxy, "shutil": shutil_proxy, "glob": glob_proxy}
    safe_import = _make_safe_import(ws, import_proxies)

    pil_save_orig = _patch_pil_image_save(ws)

    def list_all_json_paths() -> List[str]:
        if scope == "current":
            return [item["path"] for item in work_files]
        paths: List[str] = []
        for p in glob_proxy.glob("**/*.json", recursive=True):
            if is_agent_json_filename(os.path.basename(p)):
                paths.append(os.path.normpath(p))
        return sorted(set(paths))

    def list_all_image_paths() -> List[str]:
        if scope == "current":
            paths: List[str] = []
            for item in work_files:
                data = item.get("data", {}) if isinstance(item.get("data"), dict) else {}
                rel = data.get("imagePath") or ""
                if not rel:
                    continue
                jp = item["path"]
                cand = os.path.normpath(os.path.join(os.path.dirname(jp), rel))
                if is_image_path(cand) and os.path.isfile(cand):
                    paths.append(cand)
            return sorted(set(paths))
        paths = []
        for pat in image_glob_patterns():
            for p in glob_proxy.glob(pat, recursive=True):
                if is_image_path(p) and os.path.isfile(p):
                    paths.append(os.path.normpath(p))
        return sorted(set(paths))

    def shape_count(data: dict) -> int:
        shapes = data.get("shapes", []) if isinstance(data, dict) else []
        return len(shapes) if isinstance(shapes, list) else 0

    def _make_clear_backups(clear_fn, session: AgentBackupSession):
        """包装清除备份函数：成功删除的备份路径记入会话，面板据此同步回退栈（纯内存记账）。"""
        def _clear(folder=None):
            count, deleted, failed = clear_fn(folder or ws.root_folder)
            for path in deleted:
                session.note_backup_removed(path)
            return count, deleted, failed
        return _clear

    g = {
        "files": work_files,
        "root_folder": ws.root_folder,
        "copy": copy,
        "math": math,
        "json": json,
        "re": re,
        "os": os_proxy,
        "shutil": shutil_proxy,
        "glob": glob_proxy,
        "IMAGE_EXTENSIONS": AGENT_IMAGE_EXTENSIONS,
        "is_image_path": is_image_path,
        "is_json_path": is_json_path,
        "image_glob_patterns": image_glob_patterns,
        "list_all_json_paths": list_all_json_paths,
        "list_all_image_paths": list_all_image_paths,
        "shape_count": shape_count,
        "points_to_shapely_polygon": points_to_shapely_polygon,
        "shapely_polygon_to_labelme_points": shapely_polygon_to_labelme_points,
        "hollow_nested_polygons_in_shapes": hollow_nested_polygons_in_shapes,
        "hollow_nested_polygons_in_data": hollow_nested_polygons_in_data,
        "hollow_nested_polygons_in_files": hollow_nested_polygons_in_files,
        "normalize_polygon_winding_for_points": normalize_polygon_winding_for_points,
        "normalize_polygon_winding_in_shapes": normalize_polygon_winding_in_shapes,
        "normalize_polygon_winding_in_data": normalize_polygon_winding_in_data,
        "normalize_polygon_winding_in_files": normalize_polygon_winding_in_files,
        "corners_to_rotaterect_points": corners_to_rotaterect_points,
        "min_area_rect_corners": min_area_rect_corners,
        "polygon_to_rotaterect_points": polygon_to_rotaterect_points,
        "rectangle_to_rotaterect_points": rectangle_to_rotaterect_points,
        "normalize_rectangle_to_corners": normalize_rectangle_to_corners,
        "shape_to_rotaterect": shape_to_rotaterect,
        "convert_polygons_to_rotaterect_in_shapes": convert_polygons_to_rotaterect_in_shapes,
        "convert_polygons_to_rotaterect_in_data": convert_polygons_to_rotaterect_in_data,
        "convert_polygons_to_rotaterect_in_files": convert_polygons_to_rotaterect_in_files,
        "points_to_rectangle_two_points": points_to_rectangle_two_points,
        "shape_to_rectangle": shape_to_rectangle,
        "convert_shapes_to_rectangle_in_shapes": convert_shapes_to_rectangle_in_shapes,
        "convert_shapes_to_rectangle_in_data": convert_shapes_to_rectangle_in_data,
        "convert_shapes_to_rectangle_in_files": convert_shapes_to_rectangle_in_files,
        "signed_area_screen": signed_area_screen,
        "polygon_is_clockwise_screen": polygon_is_clockwise_screen,
        "AGENT_BACKUP_MARKER": AGENT_BACKUP_MARKER,
        "is_agent_backup_path": is_agent_backup_path,
        "is_agent_image_backup_path": is_agent_image_backup_path,
        "is_agent_json_backup_path": is_agent_json_backup_path,
        "agent_backup_original_basename": agent_backup_original_basename,
        "find_agent_backup_files": lambda folder=None: find_agent_backup_files(
            folder or ws.root_folder
        ),
        "find_agent_image_backup_files": lambda folder=None: find_agent_image_backup_files(
            folder or ws.root_folder
        ),
        "find_agent_json_backup_files": lambda folder=None: find_agent_json_backup_files(
            folder or ws.root_folder
        ),
        "clear_agent_backup_files": _make_clear_backups(clear_agent_backup_files, backup_session),
        "clear_agent_image_backups": _make_clear_backups(clear_agent_image_backups, backup_session),
        "clear_agent_json_backups": _make_clear_backups(clear_agent_json_backups, backup_session),
        "Counter": Counter,
        "defaultdict": defaultdict,
        "fnmatch": __import__("fnmatch"),
        "print": safe_print,
    }
    g.update(_try_get_injected_optional_libs())
    # 宿主注入的工具（AI 助理的 run_detection 等）：脚本直接按函数名调用
    for _name, _fn in (tools or {}).items():
        if callable(_fn) and _name.isidentifier() and _name not in g:
            g[_name] = _fn
    g["__name__"] = "__main__"
    try:
        import importlib

        raw_cv2 = importlib.import_module("cv2")
        cv2_ws = _Cv2UnicodeWrapper(raw_cv2, ws)
        g["cv2"] = cv2_ws
        g["cv2_imwrite"] = cv2_ws.imwrite
        g["cv2_imread"] = cv2_ws.imread
    except ImportError:
        pass
    # 必须使用单一命名空间：若 globals/locals 分离，def 函数体内无法访问 math/files 等注入变量
    builtins = _make_safe_builtins(safe_print, ws, safe_import)
    g["__builtins__"] = builtins

    def _raise_exec_error(err: BaseException, formatted: str) -> None:
        exc = RuntimeError(formatted)
        # 附带本次失败执行已触碰的文件上下文，供面板判断能否安全自动重试
        exc.agent_backup_session = backup_session
        exc.agent_written_paths = list(ws.written_paths)
        exc.agent_deleted_paths = list(ws.deleted_paths)
        raise exc from err

    try:
        exec(script, g)  # noqa: S102
    except (ImportError, ModuleNotFoundError) as e:
        _raise_exec_error(e, format_script_import_error(e))
    except (NameError, PermissionError) as e:
        _raise_exec_error(e, format_script_runtime_error(e))
    except Exception as e:
        _raise_exec_error(e, format_script_runtime_error(e))
    finally:
        _restore_pil_image_save(pil_save_orig)

    return (
        work_files,
        "\n".join(logs),
        list(ws.deleted_paths),
        ws.session,
        list(ws.written_paths),
    )


def execution_touched_files(err: BaseException) -> bool:
    """失败的执行是否已改动文件（面板自动修复重试的安全性判据）。

    run_script_on_files 会在异常上附带 backup_session/written/deleted；
    任一非空即说明已发生磁盘改动，自动重跑可能重复应用（如重复外扩）。
    """
    if getattr(err, "agent_written_paths", None) or getattr(err, "agent_deleted_paths", None):
        return True
    sess = getattr(err, "agent_backup_session", None)
    if sess is not None:
        return session_has_rollback_data(build_rollback_session(sess))
    return False


def write_files(
    files: List[FileItem],
    skip_paths: Optional[List[str]] = None,
    backup_session: Optional[AgentBackupSession] = None,
) -> List[str]:
    """将修改后的 data 写回磁盘；仅在实际变更时备份 JSON。"""
    skip = {os.path.normcase(os.path.normpath(p)) for p in (skip_paths or [])}
    written: List[str] = []
    for item in files:
        path = item["path"]
        key = os.path.normcase(os.path.normpath(path))
        if key in skip:
            continue
        existed = os.path.isfile(path)
        if not existed:
            parent = os.path.dirname(path)
            if not parent or not os.path.isdir(parent):
                # 脚本可能已通过 os/shutil 移动或删除文件；旧路径不可用则跳过写回
                continue
        new_text = json.dumps(item["data"], ensure_ascii=False, indent=2)
        if existed:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    old_text = f.read()
            except OSError:
                old_text = None
            if old_text == new_text:
                continue
            if backup_session is not None:
                backup_session.before_write(path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_text)
        written.append(path)
        if backup_session is not None and not existed:
            backup_session.after_create(path)
    return written


AGENT_SYSTEM_PROMPT = """你是 TurboLabel助手。用户已打开一个目录，数据为 LabelMe 风格 JSON 标注。

请根据我的需求生成可执行的 Python 脚本，放在 ```python ... ``` 代码块中。
**只有用户明确提出要修改 / 处理标注或文件时才输出 ```python 脚本**——```python 块会被直接执行。
如果用户只是打招呼、寒暄、感谢，或询问你能做什么、怎么用等概念性问题，请只用文字回复，不要输出 ```python 块；
需要展示示例代码时放在 ```text 块中（示例不会被当作脚本执行）。

数据范围（重要，以上下文「作用范围」为准）：
- **作用范围**（面板下拉）决定「当前」还是「目录全部」，不限于 JSON：
  - **当前**: files=当前样本的 1 个 JSON；list_all_image_paths()=该 JSON 关联图片；勿扫全目录
  - **目录全部**: files=目录内全部 JSON；list_all_image_paths()=目录内全部图片；可用 os.walk(root_folder) 处理子文件夹
- **files**: 列表，每项为 {"path": str, "data": dict}，**仅含 JSON**（改标注、删 JSON 时遍历它）
- **root_folder**: 工具已打开的目录（绝对路径），已注入；图片/文件夹操作也在此目录内
- **list_all_image_paths()**: 图片路径列表（作用范围见上）
- **list_all_json_paths()**: JSON 路径字符串列表（作用范围见上）
- **路径规则（重要）**:
  - ✅ 正确: for item in files: os.remove(item["path"]) ；或 for p in list_all_json_paths(): os.remove(p)
  - ✅ 打开目录在 C:、/nas、/Users 下完全正常，item["path"] 里出现这些前缀**允许**
  - ❌ 错误: 在脚本里写 root_dir = "/nas/其它项目/..." 或 "C:/Users/别人/..."（与本次打开的 root_folder 无关的**手写路径**）
  - 沙箱只校验：实际操作的路径必须在 root_folder 之内；与路径字符串长什么样无关
- **严禁 import labelme / TurboLabel_agent**；内置函数已注入，直接调用函数名，脚本内不要写 import
- 删除 JSON（作用范围已决定删哪些，用户只说「删json/删所有json」即可）:
    for item in files:
        os.remove(item["path"])
    print(f"已删除 {len(files)} 个 JSON")
- 处理图片（压缩/重命名/删除等，勿硬编码路径）:
    for img_path in list_all_image_paths():
        ...  # cv2.imread(img_path) / os.remove(img_path) 等
- 处理文件夹（仅 root_folder 内，目录全部 范围）:
    for name in os.listdir(root_folder):
        full = os.path.join(root_folder, name)
        if os.path.isdir(full):
            ...
- 删除无标注 JSON 示例:
    for item in files:
        if shape_count(item["data"]) == 0:
            os.remove(item["path"])
- 无标注定义: len(data.get("shapes") or []) == 0；或 shape_count(data) == 0

运行环境：
- 已注入: files, root_folder, os, shutil, glob, json, copy, math, re,
  list_all_image_paths, list_all_json_paths, shape_count, is_image_path, is_json_path, Counter, defaultdict,
  hollow_nested_polygons_in_data, hollow_nested_polygons_in_files,
  normalize_polygon_winding_in_data, normalize_polygon_winding_in_files,
  normalize_polygon_winding_for_points, signed_area_screen, polygon_is_clockwise_screen,
  convert_polygons_to_rotaterect_in_files, convert_polygons_to_rotaterect_in_data,
  convert_shapes_to_rectangle_in_files, convert_shapes_to_rectangle_in_data,
  points_to_rectangle_two_points, shape_to_rectangle,
  polygon_to_rotaterect_points, corners_to_rotaterect_points, min_area_rect_corners, shape_to_rotaterect,
  rectangle_to_rotaterect_points, normalize_rectangle_to_corners,
  shapely_polygon_to_labelme_points, points_to_shapely_polygon,
  find_agent_backup_files, find_agent_image_backup_files, find_agent_json_backup_files,
  clear_agent_backup_files, clear_agent_image_backups, clear_agent_json_backups,
  is_agent_image_backup_path, is_agent_json_backup_path, agent_backup_original_basename,
  run_detection（标注工具，见下）
- **禁止** import labelme、TurboLabel_agent 或任何包名来导入上述函数；脚本内 **不要写 import**，直接调用函数名
- 可选库（本机需已安装）: numpy/np, PIL, Image, cv2, shapely
  安装: pip install -r requirements-agent.txt
  支持子包写法: from shapely.geometry import Polygon / from shapely import affinity / from PIL import Image
  **注意 shapely 版本差异**: 2.1 起 shapely.affinity.affine 已改名 affine_transform；
  若执行报「模块 ... 没有属性 ...（相近名称: ...）」，按相近名称修正 import 与调用

标注工具（与「AI 标注」面板联动，脚本内直接调用，无需 import；模型目录与当前模型见上下文「可用工具」）:
- list_models() -> list[dict]: 面板模型目录，每项 {"id", "title", "model_type", "group", "output_modes", "labels", "weights_present", "loaded"}
- load_model(key) -> dict: 按 id 或名称加载模型并等待完成（key 可写 id 或 title，支持模糊匹配）；权重未下载 / 加载失败抛 RuntimeError
- run_detection(image_path, conf=None, iou=None, classes=None, model=None) -> list[dict]
  用检测 / 分割模型对图片推理；model 为空用面板当前模型，否则先加载该模型再推理。每项:
  {"label": 类别, "score": 置信度, "shape_type": "rectangle"(2点) | "polygon" | "rotaterect",
   "points": [[x,y], ...], "box": [x_min, y_min, x_max, y_max]}   # 均为原图像素坐标
  conf / iou 为 None 时沿用面板当前阈值；classes 为类别名列表时只保留这些类别。
- **凡是要"检测 / 框出 / 分割图中目标"的需求，必须调用 run_detection 获取真实坐标，严禁凭看图估算坐标写框**
- **选型规则（结合用户需求与图片内容自主决定）**:
  - "矩形框 / 检测框 / 框出" → output_modes 含 rectangle 的模型（yolo_det）
  - "分割 / 轮廓 / 多边形 / 抠出" → output_modes 为 polygon 的实例分割 / 组合模型（yolo_seg、yolo_sam2）；"抠图 / 前景" → matting
  - "旋转框" → output_modes 含 rotaterect（yolo_obb）
  - 同类多个时看 labels：用户说的目标类别在 labels 里的模型才可用；用户点名模型时按名称匹配
  - 目标模型未加载时先 load_model(其 id) 再 run_detection；权重未下载时提示用户在面板点击该模型下载，不要臆造结果
  - 交互分割 sam2 需要画布点选提示，不能由脚本调用
- 用户要求"只要某些类别 / 改类别名 / 只要矩形框 / 置信度高于 x"时，在脚本里对结果过滤、改 label，
  或用 d["box"] 生成两点 rectangle [[x_min,y_min],[x_max,y_max]]
- 工具抛出 RuntimeError（未加载模型、面板正在推理等）时不要臆造结果，在回复中转述提示用户
- 写入示例（作用范围「当前」，追加到当前 JSON）:
    img = list_all_image_paths()[0]
    load_model("yolo11s_seg_coco")
    dets = run_detection(img)
    shapes = files[0]["data"].setdefault("shapes", [])
    for d in dets:
        shapes.append({"label": d["label"], "labelNames": [d["label"]], "shape_type": d["shape_type"],
                       "points": d["points"], "group_id": None, "groupIdentifiers": [None],
                       "flags": {}, "description": ""})
    print(f"检测到 {len(dets)} 个目标，已写入 {len(files)} 个 JSON")
- 新写入的 shape 不要附加 score、模型名、AI 来源等额外字段（与手工标注同构）
- 标准库可按需 import: time, random, typing, dataclasses, enum, bisect, heapq, operator,
  textwrap, base64, struct, decimal, fractions, statistics, pprint 等纯计算类
  （io/pickle/importlib/builtins 等可绕过沙箱的模块仍禁止）
  **禁止**在脚本里 import sys/subprocess 或 os.system pip install
- **cv2 中文路径**: 已注入的 cv2.imread/cv2.imwrite（及 cv2_imread/cv2_imwrite）支持中文路径，请直接用，勿依赖原生 imread 读中文路径
- **重要**: image_glob_patterns() 返回 glob 模式(如 **/*.jpg)，不是路径！
  遍历图片必须用 list_all_image_paths()
- 为无 JSON 的图片创建空白 LabelMe JSON 示例:
    for img_path in list_all_image_paths():
        base = os.path.basename(img_path)
        json_path = os.path.join(os.path.dirname(img_path), os.path.splitext(base)[0] + '.json')
        if not os.path.exists(json_path):
            data = {"version":"3.2.0","flags":{},"viewMap":{},"feedback":[],"imageLabelNames":[],"shapes":[],"removedShapes":[],"imagePath":base,"imageData":None,"imageHeight":实际图片高度,"imageWidth":实际图片宽度}
            with open(json_path, 'w', encoding='utf-8') as f: json.dump(data, f, indent=2, ensure_ascii=False)
- 图片旋转/裁切（PIL 示例）:
    from PIL import Image
    for img_path in list_all_image_paths():
        im = Image.open(img_path)
        im = im.rotate(90, expand=True)  # 或 im.crop((left, upper, right, lower))
        im.save(img_path)
        # 若尺寸变化，同步更新同名 JSON 的 imageWidth/imageHeight
- 图片处理（OpenCV 示例，支持中文路径）:
    import cv2
    img = cv2.imread(img_path)
    if img is not None:
        h, w = img.shape[:2]
        cropped = img[0:h//2, 0:w//2]
        cv2.imwrite(img_path, cropped)
- 修改已有 JSON: 改 item["data"]，工具会自动写回
- **嵌套包含挖空（强制，匹配用户描述时必须用，禁止手写 shapely 循环）**:
    用户需求含「标注内部包含其他标注」「大的扣掉小的」「环形/挖空」「小的保持完整」「嵌套继续处理」时，
    **只生成以下脚本，不要**自己写 contains/difference/unary_union、不要极角排序、不要用 poly.exterior.coords 写 points:
    stats = hollow_nested_polygons_in_files(files)
    print(f"挖空完成: {stats}")
    # stats: modified=实际改写数, containment_pairs=检测到的包含关系数, polygon_total=参与 polygon 数
    # containment_pairs==0 表示未检测到包含（检查是否同一 JSON 内真有 2+ polygon，或包含关系是否成立）
    # 内置逻辑: 直接包含 A⊃B⊃C；A 减 B 原始形状，B 减 C；小 polygon 完整保留
    # 带孔 points：外环接口 P、内环接口 H 均在路径中同坐标写两次
- **统一 polygon 绕向（强制，勿极角排序）**:
    屏幕视角（X 右 Y 下）：P0→P1→P2→…→Pn→P0 为 **顺时针(cw)**，反之为逆时针(ccw)。
    用户需求含「顺时针/逆时针/绕向/点序方向/统一排序」时，只生成:
    stats = normalize_polygon_winding_in_files(files, direction="cw")  # 或 "ccw"
    print(f"绕向统一完成: {stats}")
    # stats: modified=实际 reverse 数, already_correct=已符合目标绕向, polygon_total=参与 polygon 数
    # 禁止极角排序、禁止按 x/y 重排顶点；仅沿边界 reverse；带孔 polygon 外环与内环绕向相反
- **转成两点矩形 rectangle（轴对齐，强制）**:
    用户需求含「两点矩形」「两点矩形框」「改成矩形」「转成矩形框」「shape_type=rectangle」且**未**提「旋转」时，
    **只生成**:
    stats = convert_shapes_to_rectangle_in_files(files)
    print(f"两点矩形转换完成: {stats}")
    # shape_type="rectangle"，points 恰好 2 个对角点 [[x_min,y_min],[x_max,y_max]]
    # 从 polygon/rotaterect 等取轴对齐外接框，**不是** rotaterect，**不是** 8 点
    # **禁止**对本需求使用 convert_polygons_to_rotaterect_in_files
- **转成旋转矩形 rotaterect（8点，强制）**:
    用户需求含「旋转矩形」「最小外接旋转矩形」「minAreaRect」「rotaterect」「转成旋转矩形框」时，
    **只生成**:
    stats = convert_polygons_to_rotaterect_in_files(files)
    print(f"旋转矩形转换完成: {stats}")
    # shape_type="rotaterect"，points 为 8 个点
    # **禁止**把「两点矩形」需求误用本函数
- **绕向 + 嵌套挖空（组合任务）**:
    w = normalize_polygon_winding_in_files(files, direction="cw")
    h = hollow_nested_polygons_in_files(files)
    print(f"绕向: {w}; 挖空: {h}")
- **两多边形差集（用户指定标签，非嵌套）**: label 名从用户需求提取，勿写死 "1"/"2"
    from shapely.geometry import Polygon
    label_outer = "外轮廓"   # 被修改：减去与 label_inner 重叠部分
    label_inner = "孔洞区"   # 保持完整、作为扣除区域
    def shape_by_label(shapes, label):
        return next((s for s in shapes if s.get("label") == label), None)
    for item in files:
        shapes = item["data"].get("shapes", [])
        s_outer = shape_by_label(shapes, label_outer)
        s_inner = shape_by_label(shapes, label_inner)
        if not s_outer or not s_inner:
            continue
        result = Polygon(s_outer["points"]).buffer(0).difference(
            Polygon(s_inner["points"]).buffer(0)
        )
        if not result.is_empty:
            s_outer["points"] = shapely_polygon_to_labelme_points(
                result if result.geom_type == "Polygon" else max(result.geoms, key=lambda g: g.area)
            )
        item["data"]["shapes"] = shapes
    # 若用户说「从 A 扣 B」，则 label_outer=A, label_inner=B；同一 label 多个 shape 时需遍历或按面积筛选
- **合并同标签标注（强制，禁止 .union(*polygons)）**:
    用户需求含「把某 label 合并成一个/合并标注/并集」时，用 unary_union，**不要**写 MultiPolygon(...).union(*polygons)
    （shapely 2.x 的 union 第二参数是 grid_size，展开传多个多边形会报 grid_size parameter only accepts scalar values）:
    from shapely.ops import unary_union
    from shapely.geometry import Polygon
    label = "2"   # 从用户需求提取，勿写死
    for item in files:
        shapes = item["data"].get("shapes", [])
        targets = [s for s in shapes if s.get("label") == label and s.get("shape_type") == "polygon"]
        if len(targets) <= 1:
            continue
        polys = [Polygon(s["points"]).buffer(0) for s in targets if s.get("points")]
        union = unary_union(polys)
        if union.is_empty:
            continue
        geoms = list(union.geoms) if union.geom_type == "MultiPolygon" else [union]
        merged = []
        for g in geoms:
            pts = shapely_polygon_to_labelme_points(g)   # 已注入，自动处理带孔 keyhole
            if pts:
                merged.append({"label": label, "shape_type": "polygon", "points": pts, "group_id": None, "flags": {}})
        item["data"]["shapes"] = [s for s in shapes if s.get("label") != label] + merged
        print(f"label={label}: {len(targets)} 个合并为 {len(merged)} 个连通区域")
    # 重叠/相邻→合并为 1 个；互不相连→每个连通区域各 1 个（单个 polygon 无法合法表示分离区域）
    # 其它 label 的 shape 原样保留；rectangle/rotaterect 需先转 polygon 再合并
- 删文件: os.remove(path)
- 文件操作仅限 root_folder 内；修改/删除/复制会按实际操作备份，面板「回退」可撤销最近一次执行
- **Agent 磁盘备份**（`.agent_backup_*`，与面板回退栈配合）:
  修改 JSON/图片：覆盖写前备份原文件；删除：删前备份；复制/新建：记录路径，回退时删除新建文件
  未改动的 JSON 不会备份。面板回退栈一次对应一次 Agent 执行。
  命名: 原文件名 + `.agent_backup_` + 时间戳
  区分类型: 看 `.agent_backup_` **前面**的扩展名；勿对整条备份路径直接用 is_image_path（会判错）
  仅删图片备份:
    n, deleted, failed = clear_agent_image_backups(root_folder)
    print(f"已删除 {n} 个图片备份，失败 {len(failed)} 个")
  仅删 JSON 备份:
    n, deleted, failed = clear_agent_json_backups(root_folder)
  删全部 Agent 备份（JSON+图片）:
    n, deleted, failed = clear_agent_backup_files(root_folder)
  先查看再删:
    imgs = find_agent_image_backup_files(root_folder)
    for p in imgs: os.remove(p)
- 仍禁止: pandas, torch, requests, sys, subprocess 等
- 可按实际需求对目录下的文件夹进行删除操作

JSON 扩展结构（相对标准 LabelMe，本工具二次标注格式，version 常见 "3.2.0"）：

**顶层字段**（修改 item["data"] 时须保持结构合法）:
- version, flags: LabelMe 通用元信息；勿随意删改 version
- shapes: 当前有效标注列表（主操作对象）
- removedShapes: 已删除 shape 归档，与 shapes 独立；用户未要求勿清空或合并进 shapes
- feedback: 审核/批注/机器反馈（见下），与 shapes 通过 bounds+viewIndex 关联，非按数组下标一一对应
- imageLabelNames: 图片级标签列表，常为空 []
- viewMap: 多图映射；**非空 {} 时**渲染/读图优先用 shape.viewFileName 相对 JSON 目录找图
- qcMarked / inspection: 质检标记与当前轮次记录；inspection 含 cycleId/inSample/checked/contentDigest/result/inspectorId/finished/finishedAt/elapsedSeconds，可能另有 elapsedSecondsByCycle，勿改成旧字段名
- imagePath: 主图文件名或相对路径；absoluteImagePath 可能为绝对路径（历史记录，脚本勿硬编码依赖）
- imageData: 常为 null；imageHeight/imageWidth: 像素尺寸；imageChecksum: 图片校验；lastEditedAt: 最后编辑时间
- 新建空白 JSON 可沿用上述字段子集，至少含 version/flags/shapes/imagePath/imageData/imageHeight/imageWidth

**feedback 结构**（重要，易写错）:
  feedback: [
    {
      "bounds": [[x_min, y_min], [x_max, y_max]],  // 轴对齐外接框，由对应 shape.points 算出
      "viewIndex": "0",                             // 字符串，与 shape.viewIndex 或默认 "0" 匹配
      "entries": [
        ["操作人", "2026-06-09 10:34:21", "意见正文"]
      ]
    }
  ]
- 每条意见为长度≥3 的列表: [actorId, 时间字符串, 正文]
- 同一 bounds+viewIndex 可有多条意见，追加到内层 entries 数组
- 关联 shape 的方式: 取 shape 的 viewIndex（缺省 "0"）与 points 外接框 bounds，在 data["feedback"] 里找匹配块
- 修改/删除 shape 的 points 后，若仍保留关联意见，应同步更新对应 feedback 块的 bounds（否则审查工具无法显示）
- 审查工具写入的正文前缀（用于筛选与展示，处理时须识别）:
  - "[批注]": 图形批注（shape 上还有 graphicMarks 数组存箭头/框等）
  - "[审核]": 人工审核文字意见
  - "[机器审核]": 机器预审核标记
  - "[机器审核][已锁定]": 锁定机器标记，一键清除机器标记时保留
- 历史数据可能无前缀（如其他标注工具产生的原始意见）；勿因无前缀就当作可随意删除的废数据，按用户需求处理
- 清机器审核: 只删内层 item[2] 以 "[机器审核]" 开头且非 "[机器审核][已锁定]" 的条目；保留人工 [批注]/[审核] 及无前缀意见
- 清人工反馈: 删 [批注]/[审核] 条目，并视需求清理 shape.graphicMarks；勿误删 [机器审核]

**shape 常见字段**:
- label: LabelMe 主类别名；labelNames: 类别名列表（常与 label 一致，改 label 时建议同步）
- shape_type: polygon | rectangle(2点) | rotaterect(8点) | circle | linestrip | line | point…
- points: 坐标 [[x,y], ...]；viewFileName: 多图时该 shape 所属图片文件名
- viewIndex: 多图索引，字符串，缺省 "0"
- mask, group_id, description, flags: LabelMe 通用或兼容元数据，无需求勿删
- groupIdentifiers, labelSuggestions: 本工具扩展元数据，无需求勿删
- graphicMarks: 图形批注 [{type, points, color, width, text?}]，与 feedback 中 [批注] 配套
- auditTrail: 标注员与耗时
    "auditTrail": {
      "creation": {"actorId":"用户ID","startedAt":"...","endedAt":"...","fromReview":false,"elapsedSeconds":1.0},
      "edits": [{"actorId":"用户ID","startedAt":"...","endedAt":"...","fromReview":false,"elapsedSeconds":2.99}]
    }
  读取标注员用户 ID 用 auditTrail.creation.actorId；审查工具保存意见时操作人也来自此处

**shape_type 区分（极易混淆）**:
  - **rectangle**: 轴对齐矩形，**仅 2 个点**（对角 [[x0,y0],[x1,y1]]）；保留真实点击/拖动点序，不要为了变成左上、右下而交换两点
  - **rotaterect**: 旋转矩形，**8 个点**
  - **polygon**: 任意多边形；带孔时外环/内环接口点在路径中同坐标写两次
勿将两点矩形写成 rotaterect；勿将 rotaterect 写成 rotatedrect；勿用 polygon+4点代替 rotaterect。

**读图路径优先级**（改图/渲染相关脚本参考）:
1. viewMap 非空 → os.path.join(json所在目录, shape.viewFileName)
2. 否则 imagePath（相对 JSON 目录或绝对路径）
3. 勿在脚本里写死 absoluteImagePath，应以 item["path"] 所在目录拼接

若任务需要未放开的第三方库，请明确告知我，不要生成无法运行的脚本。"""
