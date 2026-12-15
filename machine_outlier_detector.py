"""
按标签对标注裁切图提取深度特征，叠加多种 CPU 离群/跨类检测（高召回 OR 合并）。
依赖: torch, torchvision, numpy, Pillow, scikit-learn
"""

from __future__ import annotations

import sys
import json
import os
import threading

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

_torch_cache = os.path.join(os.path.expanduser("~"), ".TurboLabel_ml_cache")
os.makedirs(_torch_cache, exist_ok=True)
os.environ.setdefault("TORCH_HOME", _torch_cache)

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

IMAGE_EXT = [".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP"]

# =============================================================================
# 分步收敛误报（保持真错误已被检出后的推荐顺序）
# -----------------------------------------------------------------------------
# 第1步  ML_VOTE_MIN_HITS = 2  （已默认）+ ML_STRONG_CROSS_KNN_ALONE = True
#        → 深度/颜色需至少再有一路印证；纯错类仍可由跨类/k-NN 单独报出
# 第2步  ML_USE_DEEP_PERCENTILE = False  （已默认关）→ 不再强制每类标 Top 8%
# 第3步  ML_USE_COLOR_HIST = False  → 若光照差误报仍多，先关颜色路
# 第4步  ML_USE_DEEP_IFOREST = False  → 与深度 z 重叠大，关 IF 减误报
# 第5步  略收紧数值：ML_TOP_OUTLIER_RATIO↓、ML_Z_THRESH↑、ML_KNN_AGREE_RATIO↑
# 恢复召回：ML_VOTE_MIN_HITS = 1 或 单独打开某路 USE_*
# =============================================================================

# # ---------- 合并投票（收敛误报的核心旋钮） ----------
# # 1=任一路命中即报（高召回）；2=至少两「类」命中（推荐平衡）
# ML_VOTE_MIN_HITS = 2
# # 跨类中心 / k-NN 视为强信号，单独命中也报（保住真·错标）
# ML_STRONG_CROSS_KNN_ALONE = True
#
# # ---------- 检测逻辑开关 ----------
# ML_USE_DEEP_Z = True
# ML_USE_DEEP_PERCENTILE = False  # 关掉强制 Top 8%（减误报最大的一刀）
# ML_USE_DEEP_IFOREST = True  # 与「深度 z / 余弦」重叠大，关掉少一批“单深度类”误报
# ML_USE_DEEP_COSINE = True
# ML_USE_COLOR_HIST = False    # 颜色
# ML_USE_CROSS_CENTROID = True
# ML_USE_KNN_LABEL = True
#
# # ---------- 深度特征类内 ----------
# ML_Z_THRESH = 3.4   # 2.6 → 2.8 深度 z 更严
# ML_TOP_OUTLIER_RATIO = 0.05 # 若仍开 percentile，用 5% 别用 8%
# ML_MIN_SAMPLES_DEEP_OUTLIER = 5
#
# # ---------- 深度余弦（相对类内中位向量） ----------
# ML_EMBED_SIM_PERCENTILE = 1 # 6 → 4 只标最不像中位向量的
# ML_EMBED_SIM_ABS_MAX = 0.66 # 0.75 → 0.72 只标最不像中位向量的
#
# # ---------- Isolation Forest ----------
# ML_IF_MIN_SAMPLES = 10
# ML_IF_CONTAMINATION = 0.01  # 0.03 → 0.02 IF 更保守
#
# # ---------- 颜色 HSV 直方图类内 ----------
# ML_COLOR_Z_THRESH = 2.3
# ML_COLOR_TOP_RATIO = 0.05
# ML_COLOR_MIN_SAMPLES = 5
#
# # ---------- 跨标签（类中心） ----------
# ML_CROSS_LABEL_RATIO = 0.81 # 跨类更严 0.90 → 0.87 跨类要明显更近
#
# # ---------- k-NN 邻域投票（全局） ----------
# ML_KNN_K = 7
# ML_KNN_MIN_NEIGHBORS = 5
# ML_KNN_AGREE_RATIO = 0.85   # 邻域更一致才报,0.70 → 0.75
# ML_KNN_MIN_TOTAL = 20






# # ---------- 合并投票（收敛误报的核心旋钮） ----------
# 1=任一路命中即报（高召回）；2=至少两「类」命中（推荐平衡）
ML_VOTE_MIN_HITS = 3    # 2
# 跨类中心 / k-NN 视为强信号，单独命中也报（保住真·错标）
ML_STRONG_CROSS_KNN_ALONE = True

# ---------- 检测逻辑开关 ----------
ML_USE_DEEP_Z = True
ML_USE_DEEP_PERCENTILE = False  # 关掉强制 Top 8%（减误报最大的一刀）
ML_USE_DEEP_IFOREST = False  # 与「深度 z / 余弦」重叠大，关掉少一批“单深度类”误报 # True
ML_USE_DEEP_COSINE = True
ML_USE_COLOR_HIST = False    # 颜色
ML_USE_CROSS_CENTROID = True
ML_USE_KNN_LABEL = True

# ---------- 深度特征类内 ----------
ML_Z_THRESH = 4   # 3.6 → 3.8 深度 z 更严
ML_TOP_OUTLIER_RATIO = 0.05 # 若仍开 percentile，用 5% 别用 8%
ML_MIN_SAMPLES_DEEP_OUTLIER = 5

# ---------- 深度余弦（相对类内中位向量） ----------
ML_EMBED_SIM_PERCENTILE = 1 # 6 → 4 只标最不像中位向量的
ML_EMBED_SIM_ABS_MAX = 0.66 # 0.75 → 0.72 只标最不像中位向量的

# ---------- Isolation Forest ----------
ML_IF_MIN_SAMPLES = 10
ML_IF_CONTAMINATION = 0.01  # 0.03 → 0.02 IF 更保守

# ---------- 颜色 HSV 直方图类内 ----------
ML_COLOR_Z_THRESH = 2.3
ML_COLOR_TOP_RATIO = 0.05
ML_COLOR_MIN_SAMPLES = 5

# ---------- 跨标签（类中心） ----------
ML_CROSS_LABEL_RATIO = 0.75 # 跨类更严 0.85 → 0.80 跨类要明显更近

# ---------- k-NN 邻域投票（全局） ----------
ML_KNN_K = 7
ML_KNN_MIN_NEIGHBORS = 5
ML_KNN_AGREE_RATIO = 0.9   # 邻域更一致才报,0.80 → 0.85
ML_KNN_MIN_TOTAL = 20






try:
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def check_torch_available() -> Tuple[bool, str]:
    if not HAS_TORCH:
        return False, (
            "未安装 PyTorch。建议在 conda 环境中执行：\n"
            "  conda install pytorch torchvision cpuonly -c pytorch\n"
            "或: pip install torch torchvision"
        )
    return True, ""


def _resolve_render_img_path(sample: dict) -> Optional[str]:
    json_path = sample["json_path"]
    json_dir = os.path.dirname(json_path)
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        shape = data["shapes"][sample["shape_idx"]]
        image_name_list = data.get("viewMap", {})
        if image_name_list:
            image_name = shape.get("viewFileName", "")
            if image_name:
                test_path = os.path.join(json_dir, image_name)
                if os.path.exists(test_path):
                    return test_path
        image_path = data.get("imagePath", "")
        if image_path:
            test_path = image_path if os.path.isabs(image_path) else os.path.join(json_dir, image_path)
            if os.path.exists(test_path):
                return test_path
    except Exception:
        pass
    img_path = sample.get("img_path")
    if img_path and os.path.exists(img_path):
        return img_path
    return None


def _normalize_polygon_points(points: list, shape_type: str) -> list:
    if shape_type == "rectangle" and len(points) >= 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    if shape_type == "circle" and len(points) >= 2:
        # LabelMe circle 存储为 [圆心, 圆周上一点]；离散成 32 边正多边形以走 polygon 裁剪/mask 流程
        import math
        cx, cy = points[0]
        px, py = points[1]
        r = math.hypot(px - cx, py - cy)
        if r <= 0:
            return [[cx, cy], [cx, cy], [cx, cy]]  # 退化：返回重合点，后续 min_size 兜底过滤
        n = 32
        return [[cx + r * math.cos(2 * math.pi * i / n),
                 cy + r * math.sin(2 * math.pi * i / n)] for i in range(n)]
    return points


def crop_sample_patch(
    sample: dict,
    margin_ratio: float = 0.15,
    min_size: int = 32,
    out_size: int = 128,
    open_image: Optional[Image.Image] = None,
    max_side: Optional[int] = None,
) -> Optional[Image.Image]:
    """裁切标注区域：只保留多边形内部像素，外部填充中性灰。
    max_side：裁剪框长边超过该值时先等比降采样再做遮罩合成——大范围标注
    （如全图 2/3）的合成/缩放成本随面积线性上涨会导致闭合等待超时，
    预降采样把成本与区域面积解耦；最终输出仅 out_size，对特征影响可忽略。"""
    try:
        points = _normalize_polygon_points(sample["points"], sample.get("shape_type", "polygon"))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        w, h = x2 - x1, y2 - y1
        margin = max(margin_ratio * max(w, h), 4)
        if open_image is not None:
            im = open_image
        else:
            img_path = _resolve_render_img_path(sample)
            if not img_path:
                return None
            im = Image.open(img_path).convert("RGB")
        iw, ih = im.size
        cx1 = max(0, int(x1 - margin))
        cy1 = max(0, int(y1 - margin))
        cx2 = min(iw, int(x2 + margin))
        cy2 = min(ih, int(y2 + margin))
        if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
            return None
        crop = im.crop((cx1, cy1, cx2, cy2))
        sx = sy = 1.0
        if max_side is not None and max(crop.size) > max_side:
            long_side = float(max(crop.size))
            new_size = (max(1, int(round(crop.size[0] * max_side / long_side))),
                        max(1, int(round(crop.size[1] * max_side / long_side))))
            crop = crop.resize(new_size, Image.Resampling.BILINEAR)
            sx = new_size[0] / float(cx2 - cx1)
            sy = new_size[1] / float(cy2 - cy1)

        from PIL import ImageDraw
        rel_pts = [((p[0] - cx1) * sx, (p[1] - cy1) * sy) for p in points]
        mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(mask).polygon(rel_pts, fill=255)

        _IMAGENET_MEAN_RGB = (124, 116, 104)
        bg = Image.new("RGB", crop.size, _IMAGENET_MEAN_RGB)
        masked = Image.composite(crop, bg, mask)

        return masked.resize((out_size, out_size), Image.Resampling.LANCZOS)
    except Exception:
        return None


def color_histogram_feature(pil: Image.Image, bins_per_channel: int = 8) -> np.ndarray:
    """HSV 直方图，对颜色/明暗异常敏感"""
    hsv = np.array(pil.convert("HSV"), dtype=np.float32)
    feats = []
    for ch in range(3):
        hist, _ = np.histogram(hsv[..., ch], bins=bins_per_channel, range=(0, 256))
        feats.append(hist.astype(np.float32))
    out = np.concatenate(feats)
    out /= float(out.sum()) + 1e-8
    return out


ML_BATCH_SIZE = 32


def _ensure_mobilenet_weights() -> str:
    """确保 MobileNetV3-Small 权重文件在本地，返回文件路径。
    优先使用本地缓存，缓存不存在时下载（自动处理 SSL 问题）。"""
    weights_dir = os.path.join(_torch_cache, "hub", "checkpoints")
    os.makedirs(weights_dir, exist_ok=True)
    weights_filename = "mobilenet_v3_small-047dcff4.pth"
    local_path = os.path.join(weights_dir, weights_filename)
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 1_000_000:
        return local_path
    url = "https://download.pytorch.org/models/" + weights_filename
    import urllib.request
    import ssl
    try:
        urllib.request.urlretrieve(url, local_path)
        return local_path
    except Exception:
        pass
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, context=ctx) as resp, open(local_path, "wb") as f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        return local_path
    except Exception as e:
        if os.path.exists(local_path):
            try:
                os.remove(local_path)
            except OSError:
                pass
        raise RuntimeError(
            f"无法下载模型权重。\n"
            f"请手动下载：{url}\n"
            f"并放置到：{local_path}\n"
            f"错误：{e}"
        )


class FeatureExtractor:
    def __init__(self):
        ok, msg = check_torch_available()
        if not ok:
            raise RuntimeError(msg)
        # CPU 线程数调优：设为物理核数（逻辑核数过多反而因线程切换变慢）；
        # 留 1 核给 Qt 主线程，避免 MobileNet 预加载/批量推理占满全部核心导致 UI 假死
        try:
            physical = os.cpu_count() or 4
            torch.set_num_threads(max(1, physical - 1))
        except Exception:
            pass
        weights_path = _ensure_mobilenet_weights()
        self.model = mobilenet_v3_small(weights=None)
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.classifier = torch.nn.Identity()
        self.model.eval()
        self.transform = MobileNet_V3_Small_Weights.DEFAULT.transforms()
        # JIT 编译：减少 Python 调用开销，CPU 推理提速 20-40%（精度无损）
        try:
            dummy = torch.zeros(1, 3, 224, 224)
            self.model = torch.jit.trace(self.model, dummy)
            self.model.eval()
        except Exception:
            pass  # JIT 失败则回退原始模型

    @torch.no_grad()
    def extract(self, pil_image: Image.Image) -> np.ndarray:
        tensor = self.transform(pil_image).unsqueeze(0)
        feat = self.model(tensor).squeeze().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(feat)) + 1e-8
        return feat / norm

    @torch.no_grad()
    def extract_batch(self, pil_images: List[Image.Image]) -> np.ndarray:
        if not pil_images:
            return np.zeros((0, 576), dtype=np.float32)
        tensors = torch.stack([self.transform(img) for img in pil_images])
        feats = self.model(tensors).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats / norms


_extractor: Optional[FeatureExtractor] = None
_extractor_lock = threading.Lock()


def get_feature_extractor() -> FeatureExtractor:
    """单例特征提取器，避免每次检测重复加载 MobileNet"""
    global _extractor
    with _extractor_lock:
        if _extractor is None:
            _extractor = FeatureExtractor()
        return _extractor


def warmup_ml_backend() -> Tuple[bool, str]:
    """
    预加载 PyTorch / MobileNet / sklearn 并做一次空推理。
    可在后台线程调用；与 get_feature_extractor 共用锁，避免重复加载。
    """
    ok, msg = check_torch_available()
    if not ok:
        return False, msg
    try:
        if HAS_SKLEARN:
            from sklearn.cluster import KMeans  # noqa: F401
            from sklearn.ensemble import IsolationForest  # noqa: F401
            from sklearn.neighbors import NearestNeighbors  # noqa: F401
        ext = get_feature_extractor()
        dummy = Image.new("RGB", (128, 128), color=(64, 64, 64))
        ext.extract(dummy)
        return True, ""
    except Exception as e:
        return False, str(e)


def ensure_ml_ready() -> Tuple[bool, str]:
    """确保检测引擎已就绪（首次可能较慢，之后几乎瞬时）"""
    return warmup_ml_backend()


def _mad_outlier_scores(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med)) + 1e-6
    return 0.6745 * (values - med) / mad


def _hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)))


def _deep_z_scores(embeddings: np.ndarray) -> np.ndarray:
    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    k = max(2, min(8, n // 15 + 2))
    if HAS_SKLEARN and n >= k + 2:
        km = KMeans(n_clusters=min(k, n - 1), random_state=42, n_init=10)
        lbls = km.fit_predict(embeddings)
        dists = np.array([
            np.linalg.norm(embeddings[i] - km.cluster_centers_[lbls[i]])
            for i in range(n)
        ], dtype=np.float32)
    else:
        centroid = np.median(embeddings, axis=0)
        dists = np.linalg.norm(embeddings - centroid, axis=1).astype(np.float32)
    return _mad_outlier_scores(dists)


def _flag_by_z_and_percentile(
    scores: np.ndarray,
    z_thresh: float,
    top_ratio: float,
    min_n: int,
) -> Set[int]:
    flagged: Set[int] = set()
    n = len(scores)
    if n < min_n:
        return flagged
    if ML_USE_DEEP_Z:
        for i, s in enumerate(scores):
            if s >= z_thresh:
                flagged.add(i)
    if ML_USE_DEEP_PERCENTILE and n >= 5:
        k = max(1, int(round(n * top_ratio)))
        order = np.argsort(-scores)[:k]
        flagged.update(int(i) for i in order)
    return flagged


def _flag_color_outliers(hists: np.ndarray) -> Set[int]:
    flagged: Set[int] = set()
    n = len(hists)
    if n < ML_COLOR_MIN_SAMPLES:
        return flagged
    median_h = np.median(hists, axis=0)
    dists = np.array([_hist_distance(h, median_h) for h in hists], dtype=np.float32)
    z = _mad_outlier_scores(dists)
    for i, s in enumerate(z):
        if s >= ML_COLOR_Z_THRESH:
            flagged.add(i)
    if n >= 5:
        k = max(1, int(round(n * ML_COLOR_TOP_RATIO)))
        order = np.argsort(-z)[:k]
        flagged.update(int(i) for i in order)
    return flagged


def _flag_iforest(embeddings: np.ndarray) -> Set[int]:
    flagged: Set[int] = set()
    if not ML_USE_DEEP_IFOREST or not HAS_SKLEARN:
        return flagged
    n = len(embeddings)
    if n < ML_IF_MIN_SAMPLES:
        return flagged
    contam = min(0.12, max(ML_IF_CONTAMINATION, 2.0 / n))
    try:
        clf = IsolationForest(
            contamination=contam,
            random_state=42,
            n_jobs=1,
        )
        pred = clf.fit_predict(embeddings)
        for i, p in enumerate(pred):
            if p == -1:
                flagged.add(i)
    except Exception:
        pass
    return flagged


def _flag_low_cosine_to_median(embeddings: np.ndarray) -> Set[int]:
    flagged: Set[int] = set()
    if not ML_USE_DEEP_COSINE or len(embeddings) < 4:
        return flagged
    med = np.median(embeddings, axis=0)
    med = med / (float(np.linalg.norm(med)) + 1e-8)
    sims = embeddings @ med
    pct_thr = float(np.percentile(sims, ML_EMBED_SIM_PERCENTILE))
    thr = min(pct_thr, ML_EMBED_SIM_ABS_MAX)
    for i, s in enumerate(sims):
        if float(s) <= thr:
            flagged.add(i)
    return flagged


def detect_cross_label_centroid(
    label: str,
    emb: np.ndarray,
    centroids: Dict[str, np.ndarray],
    ratio_thresh: float = ML_CROSS_LABEL_RATIO,
) -> Optional[str]:
    if label not in centroids:
        return None
    own = float(np.linalg.norm(emb - centroids[label]))
    best_label = None
    best_dist = own
    for other, cen in centroids.items():
        if other == label:
            continue
        d = float(np.linalg.norm(emb - cen))
        if d < best_dist:
            best_dist = d
            best_label = other
    if best_label and best_dist < own * ratio_thresh:
        return best_label
    return None


def _should_flag_sample(
    deep_hit: bool,
    color_hit: bool,
    cross_hit: bool,
    knn_hit: bool,
) -> bool:
    """按「检测类」计票：深度类内 / 颜色 / 跨类中心 / k-NN 共最多 4 类"""
    if ML_VOTE_MIN_HITS <= 1:
        return deep_hit or color_hit or cross_hit or knn_hit
    votes = sum([deep_hit, color_hit, cross_hit, knn_hit])
    if ML_STRONG_CROSS_KNN_ALONE and (cross_hit or knn_hit):
        return True
    return votes >= ML_VOTE_MIN_HITS


def _build_knn_index(
    all_embeddings: np.ndarray,
) -> Optional["NearestNeighbors"]:
    if not ML_USE_KNN_LABEL or not HAS_SKLEARN:
        return None
    n_total = len(all_embeddings)
    if n_total < ML_KNN_MIN_TOTAL:
        return None
    k = min(ML_KNN_K + 1, n_total)
    try:
        nn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=1)
        nn.fit(all_embeddings)
        return nn
    except Exception:
        return None


def _knn_check_label(
    nn_index,
    all_embeddings: np.ndarray,
    all_labels: List[str],
    current_label: str,
    indices_in_class: List[int],
) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if nn_index is None:
        return out
    query = all_embeddings[indices_in_class]
    if len(query) == 0:
        return out
    try:
        dists, idxs = nn_index.kneighbors(query)
    except Exception:
        return out
    for local_i, global_i in enumerate(indices_in_class):
        neighbor_idxs = [int(j) for j in idxs[local_i] if j != global_i]
        if len(neighbor_idxs) < ML_KNN_MIN_NEIGHBORS:
            continue
        votes: Dict[str, int] = defaultdict(int)
        for j in neighbor_idxs:
            votes[all_labels[j]] += 1
        if not votes:
            continue
        winner = max(votes.items(), key=lambda x: x[1])
        if winner[0] == current_label:
            continue
        if winner[1] / len(neighbor_idxs) >= ML_KNN_AGREE_RATIO:
            out[local_i] = winner[0]
    return out


def run_detection(
    samples_by_label: Dict[str, List[dict]],
    margin_ratio: float = 0.15,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """
    多路检测，按 ML_VOTE_MIN_HITS 合并（默认至少 2 类命中；错类强信号可单独报）。
    返回: {sample, score, reason, suggested_label?}
    """
    extractor = get_feature_extractor()
    label_data: Dict[str, List[Tuple[dict, np.ndarray, np.ndarray]]] = defaultdict(list)

    all_samples_flat: List[Tuple[str, dict]] = []
    for lb in samples_by_label:
        if lb and not lb.startswith("——"):
            for s in samples_by_label[lb]:
                all_samples_flat.append((lb, s))

    img_groups: Dict[str, List[Tuple[str, dict]]] = defaultdict(list)
    for lb, s in all_samples_flat:
        img_groups[s.get("img_path", "")].append((lb, s))

    total_steps = len(all_samples_flat)
    step = 0
    batch_patches: List[Image.Image] = []
    batch_meta: List[Tuple[str, dict]] = []

    def _flush_batch():
        if not batch_patches:
            return
        try:
            embs = extractor.extract_batch(batch_patches)
            for j, (lbl, smp) in enumerate(batch_meta):
                hist = color_histogram_feature(batch_patches[j])
                label_data[lbl].append((smp, embs[j], hist))
        except Exception:
            pass
        batch_patches.clear()
        batch_meta.clear()

    for img_path, group in img_groups.items():
        open_img = None
        try:
            if img_path and os.path.exists(img_path):
                open_img = Image.open(img_path).convert("RGB")
        except Exception:
            pass

        for lb, sample in group:
            if cancel_check and cancel_check():
                return []
            step += 1
            if progress_callback:
                progress_callback(step, total_steps, "thinking")
            patch = crop_sample_patch(sample, margin_ratio=margin_ratio, open_image=open_img)
            if patch is None:
                continue
            batch_patches.append(patch)
            batch_meta.append((lb, sample))
            if len(batch_patches) >= ML_BATCH_SIZE:
                _flush_batch()

        if open_img is not None:
            open_img.close()

    _flush_batch()

    centroids: Dict[str, np.ndarray] = {}
    for label, rows in label_data.items():
        if len(rows) >= 3:
            mat = np.stack([r[1] for r in rows])
            centroids[label] = np.median(mat, axis=0)

    all_embeddings_list: List[np.ndarray] = []
    all_labels_list: List[str] = []

    for label, rows in label_data.items():
        for local_i, (sample, emb, _hist) in enumerate(rows):
            gid = len(all_embeddings_list)
            all_embeddings_list.append(emb)
            all_labels_list.append(label)
            sample["_ml_gid"] = gid

    all_embeddings = (
        np.stack(all_embeddings_list) if all_embeddings_list else np.zeros((0, 1), dtype=np.float32)
    )

    nn_index = _build_knn_index(all_embeddings)

    results: List[dict] = []
    total_labels = len(label_data)
    li = 0

    for label, rows in label_data.items():
        li += 1
        if cancel_check and cancel_check():
            return []
        if progress_callback:
            progress_callback(li, total_labels, "thinking")
        if not rows:
            continue

        samples = [r[0] for r in rows]
        embeddings = np.stack([r[1] for r in rows])
        hists = np.stack([r[2] for r in rows])
        n = len(rows)

        z_scores = _deep_z_scores(embeddings)
        deep_flags = _flag_by_z_and_percentile(
            z_scores, ML_Z_THRESH, ML_TOP_OUTLIER_RATIO, ML_MIN_SAMPLES_DEEP_OUTLIER
        )
        deep_flags |= _flag_iforest(embeddings)
        deep_flags |= _flag_low_cosine_to_median(embeddings)
        color_flags = _flag_color_outliers(hists) if ML_USE_COLOR_HIST else set()

        gids = [s.get("_ml_gid", i) for i, s in enumerate(samples)]
        knn_wrong = _knn_check_label(
            nn_index, all_embeddings, all_labels_list, label, gids
        )

        for i in range(n):
            score = float(z_scores[i]) if i < len(z_scores) else 0.0
            deep_hit = i in deep_flags
            color_hit = i in color_flags

            cross_hit = False
            cross_alt = None
            if ML_USE_CROSS_CENTROID:
                cross_alt = detect_cross_label_centroid(label, embeddings[i], centroids)
                if cross_alt:
                    cross_hit = True

            knn_hit = i in knn_wrong
            knn_alt = knn_wrong[i] if knn_hit else None
            suggested = cross_alt or knn_alt

            if not _should_flag_sample(deep_hit, color_hit, cross_hit, knn_hit):
                continue

            reasons: List[str] = []
            # if deep_hit:
            #     reasons.append(f"深度特征异常 z={score:.2f}")
            # if color_hit:
            #     reasons.append("颜色/明暗分布异常")
            # if cross_hit and cross_alt:
            #     reasons.append(f"\n特征更接近「{cross_alt}」")
            # if knn_hit and knn_alt:
            #     reasons.append(f"\n邻域样本多属「{knn_alt}」")

            results.append({
                "sample": samples[i],
                "score": score,
                "reason": "；".join(dict.fromkeys(reasons)),
                "suggested_label": suggested,
            })

    for rows in label_data.values():
        for sample, _e, _h in rows:
            sample.pop("_ml_local_idx", None)
            sample.pop("_ml_gid", None)

    return results
