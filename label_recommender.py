"""
标注标签推荐引擎：复用 machine_outlier_detector 的 MobileNet 深度特征，
对「当前目录内已标注样本」累积学习，在标注闭合时推荐 Top-3 标签。

- 学习库（LabelLearningStore）：label -> 特征向量列表（累加每一次标注）。
- 目录初始化：扫描目录内全部 LabelMe 标注，提取特征建立初始学习库。
- 增量学习：每次标注闭合确认标签后，把该裁剪块特征立即加入学习库。
- 跨会话复用：学习库按样本 key(json_path, shape_idx) 记录行，可对增量/删除做精确增删，
  数据未变化时直接复用缓存学习库，避免重复的深度特征提取。
- 推荐：余弦相似度，按每个标签 Top-k 相似均值作为置信度，降序取 Top-N。
"""
from __future__ import annotations

import os
import json
import glob
import hashlib
import itertools
import threading
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

EMB_DIM = 576  # MobileNetV3-Small 分类头去掉后的特征维数
MAX_PER_LABEL = 500  # 单标签学习样本上限（超出忽略新增，防失控膨胀）
MAX_TOTAL = 12000    # 学习库总量上限（目录初始化时截断）
REC_MIN_SIZE = 10    # 推荐裁剪最小边长（比机器审核的 32 更宽松，小目标也能学习）

# 预测标签库文件格式版本（.npz）；加载时校验，便于日后格式演进
STORE_FORMAT_VERSION = 1

try:
    from machine_outlier_detector import (
        check_torch_available,
        crop_sample_patch,
        get_feature_extractor,
        _resolve_render_img_path,
        ML_BATCH_SIZE,
    )
except Exception:  # pragma: no cover
    check_torch_available = None
    crop_sample_patch = None
    get_feature_extractor = None
    _resolve_render_img_path = None
    ML_BATCH_SIZE = 32


def recommendation_backend_ready() -> bool:
    """深度特征后端是否可用（ONNX(onnxruntime) 优先，PyTorch 回退）。"""
    if check_torch_available is None:
        return False
    try:
        ok, _msg = check_torch_available()
        return bool(ok)
    except Exception:
        return False


class LabelLearningStore:
    """标签->深度特征 的累积学习库（线程安全）。

    每一行与一个「样本 key」对应（默认 (json_path, shape_idx)），
    从而在数据变更时可以精确移除旧样本行、避免跨会话重复学习。
    """

    def __init__(self, max_total: float = MAX_TOTAL, max_per_label: float = MAX_PER_LABEL):
        """max_total/max_per_label：本库的存量上限（float('inf') 表示不限制）。

        目录自动建库仍用模块默认上限防爆胀；外部 .npz 加载/合并的库
        需要完整保留原样本，调用方传入 inf 关闭截断。
        """
        self._max_total = float(max_total)
        self._max_per_label = float(max_per_label)
        self._labels: List[str] = []
        self._keys: List[tuple] = []
        self._matrix = np.zeros((0, EMB_DIM), dtype=np.float32)
        self._size = 0            # 有效行数（<= _capacity，_matrix 可能有预留空间）
        self._capacity = 0
        self._count_by_label: Dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self._seq = itertools.count()

    def _ensure_capacity(self, needed: int) -> None:
        """预分配 + 倍增扩容：让单行 add 摊还 O(1)，避免每次 np.vstack 全量拷贝 O(n²)。"""
        if needed <= self._capacity:
            return
        new_cap = max(needed, self._capacity * 2, 64)
        if self._capacity == 0:
            new_mat = np.zeros((new_cap, EMB_DIM), dtype=np.float32)
        else:
            new_mat = np.zeros((new_cap, EMB_DIM), dtype=np.float32)
            new_mat[:self._size] = self._matrix[:self._size]
        self._matrix = new_mat
        self._capacity = new_cap

    def add(self, label: str, emb, key: Optional[tuple] = None) -> None:
        """添加单个样本（每次标注闭合后调用）。key 为该样本的稳定标识（json_path, shape_idx）。"""
        label = (label or "").strip()
        if not label:
            return
        arr = np.asarray(emb, dtype=np.float32).ravel()
        with self._lock:
            if self._size >= self._max_total:
                return
            if self._count_by_label[label] >= self._max_per_label:
                return
            if key is None:
                key = ("_anon", next(self._seq))
            self._ensure_capacity(self._size + 1)
            self._matrix[self._size] = arr
            self._size += 1
            self._labels.append(label)
            self._keys.append(key)
            self._count_by_label[label] += 1

    def add_many(self, labels: List[str], embs, keys: Optional[List[Optional[tuple]]] = None) -> None:
        """批量添加（目录初始化/增量变更时一次一插，避免逐条写入的摊还开销）。"""
        if not labels:
            return
        mat = np.asarray(embs, dtype=np.float32)
        with self._lock:
            add_labels: List[str] = []
            add_rows = []
            add_keys: List[tuple] = []
            for i, lb in enumerate(labels):
                lb = (lb or "").strip()
                if not lb or self._count_by_label[lb] >= self._max_per_label:
                    continue
                add_labels.append(lb)
                add_rows.append(mat[i])
                k = keys[i] if keys is not None else None
                if k is None:
                    k = ("_anon", next(self._seq))
                add_keys.append(k)
            n_add = len(add_rows)
            if n_add == 0:
                return
            self._ensure_capacity(self._size + n_add)
            for j, row in enumerate(add_rows):
                self._matrix[self._size + j] = row
            self._size += n_add
            self._labels.extend(add_labels)
            self._keys.extend(add_keys)
            for lb in add_labels:
                self._count_by_label[lb] += 1

    def remove_keys(self, keys_to_remove: Set[tuple]) -> None:
        """按样本 key 移除已失效/变更的行（幂等；不存在的 key 忽略）。"""
        if not keys_to_remove:
            return
        with self._lock:
            keep = [k not in keys_to_remove for k in self._keys]
            if all(keep):
                return
            new_mat = np.zeros((self._size, EMB_DIM), dtype=np.float32)
            out = 0
            for i, kp in enumerate(keep):
                if kp:
                    new_mat[out] = self._matrix[i]
                    out += 1
            self._matrix = new_mat
            self._size = out
            self._capacity = out
            self._labels = [lb for lb, kp in zip(self._labels, keep) if kp]
            self._keys = [k for k, kp in zip(self._keys, keep) if kp]
            self._count_by_label = defaultdict(int)
            for lb in self._labels:
                self._count_by_label[lb] += 1

    def keys(self) -> List[tuple]:
        """返回所有样本 key（快照）。"""
        with self._lock:
            return list(self._keys)

    def snapshot(self) -> Tuple[List[str], np.ndarray]:
        """返回 (labels, 特征矩阵) 快照；矩阵是有效行的视图，引用安全
        （只增不改，旧对象不可变，预分配扩容时新建数组不影响已取出的视图）。"""
        with self._lock:
            return list(self._labels), self._matrix[:self._size]

    def snapshot_with_keys(self) -> Tuple[List[str], List[tuple], np.ndarray]:
        """返回 (labels, keys, 特征矩阵) 的一致性快照（同一把锁内取出，供序列化/合并用）。"""
        with self._lock:
            return list(self._labels), list(self._keys), self._matrix[:self._size]

    def count(self) -> int:
        with self._lock:
            return self._size

    def raise_limits_for_merge(self, extra_labels: Dict[str, int], extra_total: int) -> None:
        """抬高存量上限，保证随后一次「纯追加合并」能完整容纳 extra_total 行。

        只抬不降：不影响目录自动建库原有的防失控膨胀上限；
        若本库上限已是 inf 则保持不变。
        """
        with self._lock:
            need_total = self._size + max(0, int(extra_total))
            if need_total > self._max_total:
                self._max_total = float(need_total)
            per_need = max(
                (self._count_by_label.get(lb, 0) + int(c)
                 for lb, c in extra_labels.items()),
                default=0,
            )
            if per_need > self._max_per_label:
                self._max_per_label = float(per_need)

    def label_counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._count_by_label)

    def empty(self) -> bool:
        with self._lock:
            return self._size == 0


def recommend_labels(
    embedding,
    store: Optional[LabelLearningStore],
    top_n: int = 3,
) -> List[Tuple[str, float]]:
    """按余弦相似度对学习库做标签推荐。

    对每个标签取该标签下与查询最相似的前 k(k<=3) 个样本的相似度均值作为置信度，
    置信度降序，返回 Top-N。置信度越高排越前。
    """
    if store is None or embedding is None:
        return []
    labels, matrix = store.snapshot()
    n = matrix.shape[0]
    if n == 0 or len(labels) != n:
        return []
    q = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    qn = q / (float(np.linalg.norm(q)) + 1e-8)
    sims = matrix @ qn.reshape(-1, 1)
    sims = sims.ravel()

    per_label: Dict[str, List[float]] = defaultdict(list)
    for lb, s in zip(labels, sims):
        per_label[lb].append(float(s))

    scored: List[Tuple[str, float]] = []
    for lb, arr in per_label.items():
        arr.sort(reverse=True)
        k = min(3, len(arr))
        conf = sum(arr[:k]) / k
        scored.append((lb, conf))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


def build_store_from_directory(
    root_folder: str,
    store: Optional[LabelLearningStore] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> LabelLearningStore:
    """递归扫描目录内所有 *.json，将有效标注加入学习库。返回该学习库。"""
    if store is None:
        store = LabelLearningStore()
    samples = collect_samples_from_directory(root_folder, cancel_check=cancel_check)
    return build_store_from_samples(samples, store=store,
                                    progress_callback=progress_callback,
                                    cancel_check=cancel_check)


def collect_samples_from_directory(
    root_folder: str,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_total: int = MAX_TOTAL,
) -> List[dict]:
    """递归扫描目录内所有 *.json，收集有效标注样本（不做特征提取）。

    收集逻辑与 build_store_from_directory 一致，供样本摘要/增量更新复用。
    每个样本含 label/points/shape_type/json_path/shape_idx 及可选 render_img_path。
    """
    samples: List[dict] = []
    if not root_folder or not os.path.isdir(root_folder):
        return samples
    try:
        json_files = glob.glob(os.path.join(root_folder, "**", "*.json"), recursive=True)
    except Exception:
        json_files = []
    for jp in json_files:
        if cancel_check and cancel_check():
            break
        try:
            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        shapes = data.get("shapes", []) or []
        for shape_idx, shape in enumerate(shapes):
            label = (shape.get("label") or "").strip()
            if not label or label.startswith("——"):
                continue
            pts = shape.get("points", []) or []
            stype = shape.get("shape_type", "polygon")
            if not pts:
                continue
            sample = {
                "label": label,
                "points": pts,
                "shape_type": stype,
                "json_path": jp,
                "shape_idx": shape_idx,
            }
            # 复用机器审核的图片路径解析（含 imageNameList 组合）
            if _resolve_render_img_path is not None:
                try:
                    img = _resolve_render_img_path(sample)
                except Exception:
                    img = None
                if img:
                    sample["render_img_path"] = img
            samples.append(sample)
        if len(samples) >= max_total:
            break
    return samples


def sample_key(sample: dict) -> Optional[tuple]:
    """样本稳定标识：(json_path 规范化, shape_idx)。缺字段返回 None。"""
    jp = sample.get("json_path")
    idx = sample.get("shape_idx")
    if not jp or idx is None:
        return None
    return (os.path.normpath(jp), int(idx))


def sample_content_hash(sample: dict) -> str:
    """样本内容摘要：标签/类型/裁剪路径/顶点坐标（顶点四舍五入到 0.1 容差）。
    用于判断「同一 key 的样本内容是否变化」（决定是否需要重新提取特征）。"""
    pts = sample.get("points") or []
    try:
        rounded = tuple(tuple(round(float(px), 1) for px in p) for p in pts)
    except Exception:
        rounded = ()
    rep = (
        sample.get("label") or "",
        sample.get("shape_type") or "polygon",
        rounded,
        os.path.normpath(sample.get("render_img_path") or sample.get("img_path") or ""),
    )
    return hashlib.md5(repr(rep).encode("utf-8")).hexdigest()


def samples_digest(samples: List[dict]) -> Tuple[tuple, str]:
    """返回 (digest_list, digest_hash)。

    digest_list：按 (key, content_hash) 排序的元组，跨会话比对数据是否变化——
    内容不变时逐项相等；任一标注增删改都会导致不同。digest_hash 为其 md5。
    """
    items = []
    for s in samples or []:
        k = sample_key(s)
        if k is None:
            continue
        items.append((k, sample_content_hash(s)))
    items.sort()
    digest_list = tuple(items)
    digest_hash = hashlib.md5(repr(digest_list).encode("utf-8")).hexdigest()
    return digest_list, digest_hash


def diff_samples(
    old_digest_list: Optional[tuple],
    new_digest_list: Optional[tuple],
    current_samples: List[dict],
) -> Tuple[Set[tuple], List[dict]]:
    """对比新旧样本摘要，返回 (remove_keys, changed_samples)。

    - remove_keys：需从学习库移除的样本 key（被删除、或被修改需重新学习的）。
    - changed_samples：新增/内容变化的样本（需重新提取特征并加入学习库）。
    """
    old_map = dict(old_digest_list or ())
    new_map = dict(new_digest_list or ())
    changed_keys: Set[tuple] = set()
    for k, h in new_map.items():
        if k not in old_map or old_map[k] != h:
            changed_keys.add(k)
    for k in old_map:
        if k not in new_map:
            changed_keys.add(k)
    remove_keys = changed_keys
    changed_samples = [s for s in current_samples if sample_key(s) in changed_keys]
    return remove_keys, changed_samples


def build_store_from_samples(
    samples: List[dict],
    store: Optional[LabelLearningStore] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> LabelLearningStore:
    """从样本 dict 列表（含 label/points/shape_type/render_img_path|img_path）累积学习库。
    每行记录样本 key(json_path, shape_idx)，供后续增量增删精确匹配。"""
    if store is None:
        store = LabelLearningStore()
    if crop_sample_patch is None or get_feature_extractor is None:
        return store

    extractor = get_feature_extractor()  # 首个调用会加载模型（后台线程，允许较慢）

    valid: List[tuple] = []
    for s in samples:
        lb = (s.get("label") or "").strip()
        if not lb or lb.startswith("——"):
            continue
        pts = s.get("points") or []
        stype = s.get("shape_type", "polygon")
        if not pts:
            continue
        img = s.get("render_img_path") or s.get("img_path") or ""
        valid.append((lb, stype, pts, img, s))

    if not valid:
        return store

    groups: Dict[str, List[tuple]] = defaultdict(list)
    for item in valid:
        groups[item[3]].append(item)

    total = len(valid)
    step = 0
    batch_patches = []
    batch_labels: List[str] = []
    batch_meta: List[tuple] = []
    batch_keys: List[Optional[tuple]] = []

    def flush():
        if not batch_patches:
            return
        try:
            embs = extractor.extract_batch(batch_patches)
            store.add_many(batch_labels, embs, keys=batch_keys)
        except Exception:
            pass
        batch_patches.clear()
        batch_labels.clear()
        batch_meta.clear()
        batch_keys.clear()

    for img_path, items in groups.items():
        open_img = None
        if img_path and os.path.exists(img_path):
            try:
                open_img = Image.open(img_path).convert("RGB")
            except Exception:
                open_img = None
        for lb, stype, pts, _img, _s in items:
            if cancel_check and cancel_check():
                if open_img is not None:
                    open_img.close()
                return store
            step += 1
            if progress_callback:
                progress_callback(step, total)
            if store.count() >= store._max_total:
                if open_img is not None:
                    open_img.close()
                return store
            patch = crop_sample_patch(
                {"points": pts, "shape_type": stype, "img_path": img_path},
                min_size=REC_MIN_SIZE,
                open_image=open_img,
                max_side=512,
            )
            if patch is None:
                continue
            batch_patches.append(patch)
            batch_labels.append(lb)
            batch_meta.append((lb, stype, pts))
            batch_keys.append(sample_key(_s))
            if len(batch_patches) >= ML_BATCH_SIZE:
                flush()
        if open_img is not None:
            open_img.close()

    flush()
    return store


# ===================== 预测标签库文件（.npz）存取与合并 =====================
def _encode_keys(keys: List[tuple]) -> str:
    """把样本 key 列表编码为 JSON 字符串（每项 [path, idx] 或 null）。"""
    out = []
    for k in keys:
        if isinstance(k, (tuple, list)) and len(k) == 2:
            try:
                out.append([str(k[0]), int(k[1])])
                continue
            except Exception:
                pass
        out.append(None)
    return json.dumps(out, ensure_ascii=False)


def _decode_keys(text: str) -> List[Optional[tuple]]:
    """把 JSON 字符串解码回样本 key 列表（非法项回退为 None）。"""
    out: List[Optional[tuple]] = []
    try:
        raw = json.loads(text or "[]")
    except Exception:
        raw = []
    for item in raw:
        if isinstance(item, list) and len(item) == 2:
            try:
                out.append((str(item[0]), int(item[1])))
                continue
            except Exception:
                pass
        out.append(None)
    return out


def save_store_to_npz(store: "LabelLearningStore", path: str) -> int:
    """把学习库保存为 .npz 文件（不依赖 pickle，加载更安全）。

    文件内含 labels_json / keys_json / matrix(float32 N×EMB_DIM) / meta 四项。
    返回保存的样本行数。
    """
    labels, keys, matrix = store.snapshot_with_keys()
    matrix = np.asarray(matrix, dtype=np.float32)
    meta = json.dumps({
        "format": "TurboLabel-LabelLibrary",
        "version": STORE_FORMAT_VERSION,
        "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        "count": int(matrix.shape[0]),
        "label_count": len(set(labels)),
    }, ensure_ascii=False)
    np.savez_compressed(
        path,
        labels_json=np.array(json.dumps(list(labels), ensure_ascii=False)),
        keys_json=np.array(_encode_keys(keys)),
        matrix=matrix,
        meta=np.array(meta),
    )
    return int(matrix.shape[0])


def load_store_from_npz(path: str) -> Tuple["LabelLearningStore", dict]:
    """从 .npz 文件加载预测标签库，返回 (学习库, meta 信息)。

    加载的库不设存量上限（inf）：后续打开新数据再合并时，原样本完整保留，
    保证「保存的新 npz = 打开数据的样本 + 原 npz 样本」之和语义。
    校验标签/key/特征行数一致且特征维度与当前模型匹配，否则抛 ValueError。
    """
    with np.load(path, allow_pickle=False) as z:
        try:
            labels = json.loads(str(z["labels_json"].item()))
        except Exception as e:
            raise ValueError(f"无法解析标签列表: {e}")
        keys = _decode_keys(str(z["keys_json"].item()))
        matrix = np.asarray(z["matrix"], dtype=np.float32)
        try:
            meta = json.loads(str(z["meta"].item()))
        except Exception:
            meta = {}
    if matrix.ndim != 2:
        raise ValueError("预测标签库文件损坏：特征矩阵维度非法")
    if matrix.shape[0] != len(labels) or matrix.shape[0] != len(keys):
        raise ValueError("预测标签库文件损坏：标签/key/特征数量不一致")
    if matrix.shape[1] != EMB_DIM:
        raise ValueError(
            f"预测标签库维度不匹配：文件为 {matrix.shape[1]} 维，"
            f"当前特征模型为 {EMB_DIM} 维（可能由不同版本生成）")
    store = LabelLearningStore(
        max_total=float("inf"), max_per_label=float("inf"))
    if matrix.shape[0] > 0:
        store.add_many(list(labels), matrix, keys=keys)
    return store, meta


def merge_store(dst: "LabelLearningStore", src: "LabelLearningStore") -> int:
    """把 src 学习库合并进 dst：纯追加，保证「dst = dst ∪ src」之和语义。

    此前按样本 key (json_path, shape_idx) 去重：npz 库与打开数据自动建库
    对同一标注的 key 不一定一致（不同次扫描/不同目录路径不同，shape 序号
    也可能变化），导致同一份数据被当作重复丢弃，新保存的 npz 少于两者之和。
    现改为纯追加不去重：同名标注重复入库只会让该标签相似样本更多、
    推荐更稳健，不会影响推荐正确性；同时存盘时不再有"神秘丢失"。
    返回 dst 实际净新增的行数。"""
    if dst is None or src is None:
        return 0
    labels, keys, matrix = src.snapshot_with_keys()
    n = matrix.shape[0]
    if n == 0 or len(labels) != n or len(keys) != n:
        return 0
    # 预先抬高 dst 上限（只抬不降），保证合并不发生静默截断，
    # 维持「合并后 = 打开数据样本 + npz 样本」之和语义
    per_label_before = defaultdict(int)
    for lb in labels:
        per_label_before[lb] += 1
    dst.raise_limits_for_merge(per_label_before, n)
    add_labels: List[str] = []
    add_rows = []
    add_keys: List[Optional[tuple]] = []
    for i in range(n):
        k = keys[i]
        # 匿名行（_anon）传 None，由 add_many 分配独立匿名 key，避免 key 冲突
        if isinstance(k, (tuple, list)) and len(k) == 2 \
                and str(k[0]) != "_anon":
            add_keys.append((str(k[0]), int(k[1])))
        else:
            add_keys.append(None)
        add_labels.append(labels[i])
        add_rows.append(matrix[i])
    na = dst.count()
    dst.add_many(add_labels, np.asarray(add_rows, dtype=np.float32), keys=add_keys)
    return dst.count() - na
