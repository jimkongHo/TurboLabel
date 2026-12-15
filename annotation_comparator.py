# -*- coding: utf-8 -*-
"""标注对比纯逻辑模块（无 Qt 依赖，可被后台线程安全调用）。

将「自己的标注目录」与「参考标注目录」内的 LabelMe JSON 按相对路径配对，
对每张图的 shapes 做几何归一化 + IoU 贪心匹配 + 标签核对，产出每图差异：

- matched        同标签且 IoU >= IOU_MATCH_THRESHOLD（含 IoU 偏低的范围偏差子集）
- label_mismatch 几何重合但标签不同（错标）
- missing        参考有、自己无（漏标）
- extra          自己有、参考无（多标）

匹配分两阶段：先同标签桶内按 IoU 贪心配对，再对剩余 shape 跨标签二次配对，
用于发现「框对了但标签写错」的情况。
"""

import json
import math
import os
from dataclasses import dataclass, field

# 同标签/跨标签配对所需的最低 IoU（point 用距离判定，见 POINT_MATCH_DIST）
IOU_MATCH_THRESHOLD = 0.2
# 匹配成功但 IoU 低于该值 → 视为「范围偏差」（边界画得不够准）
LOW_IOU_THRESHOLD = 0.70
# point 标注配对的最大像素距离
POINT_MATCH_DIST = 10.0
# circle 转多边形近似的边数
CIRCLE_SEGMENTS = 32
# 无 shapely 时网格采样 IoU 的每边采样数
GRID_SAMPLES = 64

_IMAGE_EXTS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif",
)


@dataclass
class MatchPair:
    """一条配对结果（下标指向各自 shapes 列表）。"""

    own_idx: int
    ref_idx: int
    iou: float
    own_label: str
    ref_label: str


@dataclass
class ImageDiff:
    """单张图的对比结果。"""

    key: str = ""                # JSON 相对路径（normcase，用于两侧配对）
    image_path: str = ""         # 自己目录内图片的绝对路径（用于跳转导航）
    own_json: str = ""
    ref_json: str = ""
    own_shapes: list = field(default_factory=list)
    ref_shapes: list = field(default_factory=list)
    matched: list = field(default_factory=list)        # list[MatchPair] 同标签
    label_mismatch: list = field(default_factory=list)  # list[MatchPair] 错标
    missing: list = field(default_factory=list)         # list[shape] 参考有自己无
    extra: list = field(default_factory=list)           # list[int] 自己有参考无
    no_own_json: bool = False
    no_ref_json: bool = False
    iou_thr: float = IOU_MATCH_THRESHOLD
    low_iou_thr: float = LOW_IOU_THRESHOLD

    @property
    def n_missing(self):
        return len(self.missing)

    @property
    def n_extra(self):
        return len(self.extra)

    @property
    def n_mismatch(self):
        return len(self.label_mismatch)

    @property
    def n_low_iou(self):
        thr = self.low_iou_thr
        return sum(1 for p in self.matched if p.iou < thr)

    @property
    def min_iou(self):
        vals = [p.iou for p in self.matched] + [
            p.iou for p in self.label_mismatch]
        return min(vals) if vals else None

    @property
    def has_issue(self):
        if self.no_own_json:
            return bool(self.ref_shapes)
        if self.no_ref_json:
            return bool(self.own_shapes)
        return bool(self.missing or self.extra or self.label_mismatch
                    or self.n_low_iou)

    @property
    def severity(self):
        """排序用严重度：整图漏标 > 标签不一致 ≈ 漏标 > 多标 > 范围偏差。"""
        if self.no_own_json and self.ref_shapes:
            return 10000 + len(self.ref_shapes)
        if self.no_ref_json and self.own_shapes:
            return 5000 + len(self.own_shapes)
        return (self.n_mismatch * 100 + self.n_missing * 50
                + self.n_extra * 30 + self.n_low_iou * 10)

    @property
    def status_text(self):
        if self.no_own_json:
            return "✗ 整图漏标" if self.ref_shapes else "✓ 一致"
        if self.no_ref_json:
            return "△ 参考缺文件" if self.own_shapes else "✓ 一致"
        if self.has_issue:
            return "✗ 有问题"
        return "✓ 一致"


@dataclass
class FolderDiffReport:
    """整个目录的对比报告。"""

    own_root: str
    ref_root: str
    iou_thr: float = IOU_MATCH_THRESHOLD
    low_iou_thr: float = LOW_IOU_THRESHOLD
    diffs: list = field(default_factory=list)   # list[ImageDiff]
    errors: list = field(default_factory=list)  # list[str] 读取失败的 JSON
    by_image: dict = field(default_factory=dict)  # normpath(image_path) → ImageDiff

    def finalize(self):
        self.by_image = {}
        for d in self.diffs:
            if d.image_path:
                self.by_image.setdefault(os.path.normpath(d.image_path), d)
        return self

    @property
    def n_total(self):
        return len(self.diffs)

    @property
    def issue_diffs(self):
        return [d for d in self.diffs if d.has_issue]

    @property
    def n_issue(self):
        return sum(1 for d in self.diffs if d.has_issue)

    @property
    def total_missing(self):
        return sum(d.n_missing for d in self.diffs)

    @property
    def total_extra(self):
        return sum(d.n_extra for d in self.diffs)

    @property
    def total_mismatch(self):
        return sum(d.n_mismatch for d in self.diffs)

    @property
    def total_low_iou(self):
        return sum(d.n_low_iou for d in self.diffs)


# ---------------- 几何基础 ----------------

def _as_float_points(points):
    out = []
    for p in points or []:
        try:
            out.append((float(p[0]), float(p[1])))
        except Exception:
            continue
    return out


def _shape_label(shape):
    return (shape.get("label", "") or "").strip()


def _shape_kind(shape):
    st = (shape.get("shape_type") or "polygon").strip() or "polygon"
    if st == "point":
        return "point"
    if st in ("line", "linestrip"):
        return "line"
    n = len(shape.get("points") or [])
    if st in ("polygon", "rectangle", "rectangle4", "rotaterect", "circle"):
        return "area"
    return "area" if n >= 3 else ("line" if n >= 2 else "point")


def shape_polygon(shape):
    """面积型 shape 归一化为多边形顶点；非面积型/退化返回 None。"""
    st = (shape.get("shape_type") or "polygon").strip() or "polygon"
    pts = _as_float_points(shape.get("points"))
    if st == "point" or st in ("line", "linestrip"):
        return None
    if st in ("rectangle", "rectangle4"):
        if len(pts) >= 2:
            (x1, y1), (x2, y2) = pts[0], pts[1]
            return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return None
    if st == "circle":
        if len(pts) >= 2:
            (cx, cy), (ex, ey) = pts[0], pts[1]
            r = math.hypot(ex - cx, ey - cy)
            if r <= 1e-9:
                return None
            a0 = math.atan2(ey - cy, ex - cx)
            step = 2.0 * math.pi / CIRCLE_SEGMENTS
            return [
                (cx + r * math.cos(a0 + i * step),
                 cy + r * math.sin(a0 + i * step))
                for i in range(CIRCLE_SEGMENTS)
            ]
        return None
    if st == "rotaterect":
        return pts[:8] if len(pts) >= 8 else None
    if len(pts) >= 3:
        return pts
    if len(pts) == 2:
        # 退化两点多边形：补第三点使其可算面积
        return [pts[0], pts[1], ((pts[0][0] + pts[1][0]) * 0.5,
                                 (pts[0][1] + pts[1][1]) * 0.5)]
    return None


def _poly_area(poly):
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _poly_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_overlap(b1, b2, eps=1e-9):
    return not (b1[2] < b2[0] - eps or b2[2] < b1[0] - eps
                or b1[3] < b2[1] - eps or b2[3] < b1[1] - eps)


def _bbox_iou(b1, b2):
    if not _bbox_overlap(b1, b2):
        return 0.0
    ix = min(b1[2], b2[2]) - max(b1[0], b2[0])
    iy = min(b1[3], b2[3]) - max(b1[1], b2[1])
    inter = max(0.0, ix) * max(0.0, iy)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _points_bbox(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _grid_polygon_iou(a, b, n=GRID_SAMPLES):
    """纯 Python 网格采样估算两个多边形的 IoU（shapely 缺失时的回退）。"""
    bx = _poly_bbox(a)
    by = _poly_bbox(b)
    if not _bbox_overlap(bx, by):
        return 0.0
    minx = max(bx[0], by[0])
    miny = max(bx[1], by[1])
    maxx = min(bx[2], by[2])
    maxy = min(bx[3], by[3])
    # 只在交叠 bbox 内采样交集；再按面积比例换算 union —— 直接对并集 bbox 采样更简单准确
    minx = min(bx[0], by[0])
    miny = min(bx[1], by[1])
    maxx = max(bx[2], by[2])
    maxy = max(bx[3], by[3])
    w = maxx - minx
    h = maxy - miny
    if w <= 0 or h <= 0:
        return 0.0
    step_x = w / n
    step_y = h / n
    inter = 0
    union = 0
    for i in range(n):
        x = minx + (i + 0.5) * step_x
        for j in range(n):
            y = miny + (j + 0.5) * step_y
            ia = _point_in_poly(x, y, a)
            ib = _point_in_poly(x, y, b)
            if ia and ib:
                inter += 1
                union += 1
            elif ia or ib:
                union += 1
    return inter / union if union else 0.0


_SHAPLEY_STATE = None  # None=未探测 True=可用 False=不可用


def _shapely_polygon_iou(a, b):
    try:
        from shapely.geometry import Polygon
    except Exception:
        return None
    try:
        pa = Polygon(a)
        pb = Polygon(b)
        if not pa.is_valid:
            pa = pa.buffer(0)
        if not pb.is_valid:
            pb = pb.buffer(0)
        if pa.is_empty or pb.is_empty:
            return 0.0
        inter = pa.intersection(pb).area
        union = pa.area + pb.area - inter
        if union <= 0:
            return 0.0
        return float(inter / union)
    except Exception:
        return None


def polygon_iou(a, b):
    """两个多边形的 IoU；优先 shapely，缺失/失败时网格采样回退。"""
    global _SHAPLEY_STATE
    if not a or not b or len(a) < 3 or len(b) < 3:
        return 0.0
    if _poly_area(a) <= 0 or _poly_area(b) <= 0:
        return 0.0
    if not _bbox_overlap(_poly_bbox(a), _poly_bbox(b)):
        return 0.0
    if _SHAPLEY_STATE is not False:
        r = _shapely_polygon_iou(a, b)
        if r is not None:
            _SHAPLEY_STATE = True
            return r
        _SHAPLEY_STATE = False
    return _grid_polygon_iou(a, b)


def _point_similarity(s1, s2):
    p1 = _as_float_points(s1.get("points"))
    p2 = _as_float_points(s2.get("points"))
    if not p1 or not p2:
        return 0.0
    d = math.hypot(p1[0][0] - p2[0][0], p1[0][1] - p2[0][1])
    return 1.0 if d <= POINT_MATCH_DIST else 0.0


def _line_similarity(s1, s2):
    p1 = _as_float_points(s1.get("points"))
    p2 = _as_float_points(s2.get("points"))
    if len(p1) < 2 or len(p2) < 2:
        return 0.0
    try:
        from shapely.geometry import LineString
        la = LineString(p1).buffer(2.0)
        lb = LineString(p2).buffer(2.0)
        inter = la.intersection(lb).area
        union = la.area + lb.area - inter
        if union > 0:
            return float(inter / union)
    except Exception:
        pass
    return _bbox_iou(_points_bbox(p1), _points_bbox(p2))


def shape_similarity(s1, s2):
    """两个 shape 的几何相似度（IoU 或点距离判定）；类型不同返回 0。"""
    k1 = _shape_kind(s1)
    k2 = _shape_kind(s2)
    if k1 != k2:
        return 0.0
    if k1 == "point":
        return _point_similarity(s1, s2)
    if k1 == "line":
        return _line_similarity(s1, s2)
    p1 = shape_polygon(s1)
    p2 = shape_polygon(s2)
    if p1 and p2:
        return polygon_iou(p1, p2)
    # 退化形状：用 bbox IoU 近似
    r1 = _as_float_points(s1.get("points"))
    r2 = _as_float_points(s2.get("points"))
    if r1 and r2:
        return _bbox_iou(_points_bbox(r1), _points_bbox(r2))
    return 0.0


def diff_image(own_shapes, ref_shapes, iou_thr=IOU_MATCH_THRESHOLD,
               low_iou_thr=LOW_IOU_THRESHOLD):
    """单图对比：两阶段贪心 IoU 匹配 + 标签核对。"""
    own_shapes = list(own_shapes or [])
    ref_shapes = list(ref_shapes or [])
    d = ImageDiff(own_shapes=own_shapes, ref_shapes=ref_shapes,
                  iou_thr=iou_thr, low_iou_thr=low_iou_thr)

    candidates = []
    for i, so in enumerate(own_shapes):
        for j, sr in enumerate(ref_shapes):
            s = shape_similarity(so, sr)
            if s >= iou_thr:
                candidates.append((s, i, j))
    candidates.sort(key=lambda t: -t[0])

    used_own = set()
    used_ref = set()
    # 第一阶段：同标签桶内贪心配对
    for s, i, j in candidates:
        if i in used_own or j in used_ref:
            continue
        lo = _shape_label(own_shapes[i])
        lr = _shape_label(ref_shapes[j])
        if lo != lr:
            continue
        used_own.add(i)
        used_ref.add(j)
        d.matched.append(MatchPair(i, j, s, lo, lr))
    # 第二阶段：剩余 shape 跨标签配对 → 错标
    for s, i, j in candidates:
        if i in used_own or j in used_ref:
            continue
        used_own.add(i)
        used_ref.add(j)
        d.label_mismatch.append(MatchPair(
            i, j, s, _shape_label(own_shapes[i]), _shape_label(ref_shapes[j])))

    d.extra = [i for i in range(len(own_shapes)) if i not in used_own]
    d.missing = [ref_shapes[j] for j in range(len(ref_shapes))
                 if j not in used_ref]
    return d


def rediff_image(diff, iou_thr=None, low_iou_thr=None, own_json=None):
    """基于已有 ImageDiff 的配对信息（own_json / ref_json）重算单图差异。

    用于「改完标注就刷新对比结果」：只重新读取并对比这一张图的两个 JSON，
    不重扫整个目录（目录级 diff_folders 对 NAS 上的大目录要跑几十秒）。
    配对关系（key / ref_json / no_ref_json / image_path）沿用原 ImageDiff ——
    目录结构没变，只有标注内容变了。

    own_json 可显式传入：「整图漏标」条目在报告生成时自己侧还没有 JSON
    （own_json 为空），用户补标落盘后必须按新路径重读，否则重算仍读不到
    自有标注，结果依旧是整图漏标（表现为改完标注差异层不刷新）。
    返回新的 ImageDiff；无法重算（非 LabelMe / 读不出）时返回 None。
    """
    if diff is None:
        return None
    if own_json is None:
        own_json = getattr(diff, "own_json", "") or ""
    else:
        own_json = own_json or ""
    ref_json = getattr(diff, "ref_json", "") or ""
    if iou_thr is None:
        iou_thr = getattr(diff, "iou_thr", IOU_MATCH_THRESHOLD)
    if low_iou_thr is None:
        low_iou_thr = getattr(diff, "low_iou_thr", LOW_IOU_THRESHOLD)
    own_data = _load_json(own_json) if own_json else {}
    ref_data = _load_json(ref_json) if ref_json else {}
    if own_json and own_data is None:
        own_data = {}
    if ref_json and ref_data is None:
        ref_data = {}
    if not _is_labelme(own_data) and not _is_labelme(ref_data):
        return None
    d = diff_image(_shapes_of(own_data), _shapes_of(ref_data),
                   iou_thr=iou_thr, low_iou_thr=low_iou_thr)
    d.key = getattr(diff, "key", "") or ""
    d.own_json = own_json
    d.ref_json = ref_json
    # 自己侧 JSON 的有无按当前磁盘状态重算：补上「整图漏标」的新 JSON 后这里
    # 必须翻成 False，状态/严重度/筛选才会从「✗ 整图漏标」回到正常对比口径
    d.no_own_json = (not own_json) or (not os.path.isfile(own_json))
    d.no_ref_json = bool(getattr(diff, "no_ref_json", not ref_json))
    # 图片路径不变（改的是标注内容，不是文件结构），沿用原值
    d.image_path = getattr(diff, "image_path", "")
    return d


# ---------------- 目录级对比 ----------------

def _scan_json_files(root):
    """扫描目录下全部 JSON，返回 {normcase 相对路径: 绝对路径}。"""
    result = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if not fn.lower().endswith(".json"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace("\\", "/")
            key = os.path.normcase(rel)
            result.setdefault(key, full)
    return result


def _load_json(path):
    try:
        # utf-8-sig：兼容带 BOM 的 UTF-8（Windows 记事本/PowerShell 生成的常见情况）
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return None


def _is_labelme(data):
    return isinstance(data, dict) and ("shapes" in data or "imagePath" in data)


def _shapes_of(data):
    if not isinstance(data, dict):
        return []
    shapes = data.get("shapes")
    return list(shapes) if isinstance(shapes, list) else []


def _resolve_image_path(json_path, root, data):
    """由 JSON 解析图片绝对路径（优先 imagePath，其次同名常见扩展名）。"""
    ip = (data or {}).get("imagePath") or ""
    if isinstance(ip, str) and ip:
        for base in (os.path.dirname(json_path), root):
            cand = os.path.normpath(os.path.join(base, ip))
            if os.path.exists(cand):
                return cand
    stem = os.path.splitext(json_path)[0]
    for ext in _IMAGE_EXTS:
        for e in (ext, ext.upper()):
            cand = stem + e
            if os.path.exists(cand):
                return cand
    # 图片确实缺失时返回推断路径（整图漏标场景仍可提示）
    if isinstance(ip, str) and ip:
        return os.path.normpath(os.path.join(os.path.dirname(json_path), ip))
    return stem + ".jpg"


def diff_folders(own_root, ref_root, iou_thr=IOU_MATCH_THRESHOLD,
                 low_iou_thr=LOW_IOU_THRESHOLD, progress_cb=None,
                 cancel_cb=None):
    """按相对路径配对两个目录的 JSON 并逐图对比。

    progress_cb(cur, tot, msg)：扫描阶段 tot 为 0（不定进度）。
    cancel_cb() 返回 True 时中止并返回 None。
    """
    def _emit(cur, tot, msg):
        if progress_cb is not None:
            try:
                progress_cb(cur, tot, msg)
            except Exception:
                pass

    def _cancelled():
        if cancel_cb is None:
            return False
        try:
            return bool(cancel_cb())
        except Exception:
            return False

    own_root = os.path.abspath(own_root)
    ref_root = os.path.abspath(ref_root)
    _emit(0, 0, "正在扫描目录…")
    if _cancelled():
        return None
    own_scan = _scan_json_files(own_root)
    if _cancelled():
        return None
    ref_scan = _scan_json_files(ref_root)
    if _cancelled():
        return None

    all_keys = sorted(set(own_scan) | set(ref_scan))
    total = len(all_keys)
    report = FolderDiffReport(own_root=own_root, ref_root=ref_root,
                              iou_thr=iou_thr, low_iou_thr=low_iou_thr)
    _emit(0, total, f"共 {total} 个标注文件，开始对比…")

    for n, key in enumerate(all_keys):
        if _cancelled():
            return None
        own_json = own_scan.get(key)
        ref_json = ref_scan.get(key)
        own_data = _load_json(own_json) if own_json else {}
        ref_data = _load_json(ref_json) if ref_json else {}
        if own_json and own_data is None:
            report.errors.append(own_json)
            own_data = {}
        if ref_json and ref_data is None:
            report.errors.append(ref_json)
            ref_data = {}
        # 两侧都不是 LabelMe 标注（如配置 JSON）→ 跳过
        if not _is_labelme(own_data) and not _is_labelme(ref_data):
            continue

        d = diff_image(_shapes_of(own_data), _shapes_of(ref_data),
                       iou_thr=iou_thr, low_iou_thr=low_iou_thr)
        d.key = key
        d.own_json = own_json or ""
        d.ref_json = ref_json or ""
        d.no_own_json = own_json is None
        d.no_ref_json = ref_json is None
        if own_json:
            d.image_path = _resolve_image_path(own_json, own_root, own_data)
        elif ref_json:
            # 参考有、自己无 JSON：按同相对结构推断自己目录内的图片位置
            rel = os.path.relpath(ref_json, ref_root)
            fake_own = os.path.join(own_root, rel)
            d.image_path = _resolve_image_path(fake_own, own_root, ref_data)
        report.diffs.append(d)
        _emit(n + 1, total,
              f"对比 {n + 1}/{total}: {os.path.basename(d.image_path or key)}")

    _emit(total, total, "对比完成")
    return report.finalize()
