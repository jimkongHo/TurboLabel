# -*- coding: utf-8 -*-
"""跟踪后端抽象：lite（检测+关联+逐帧组合分割）/ single（lite 单目标）/ sam2_video（记忆链）。

lite 后端复用 auto_labeling 现有资产：yolo_onnx 检测、yolo_sam2 的
_prompt_polygon/_polygon_from_binary（含小目标阈值自适应与放宽重试）、
共享 SAM2 实例（encode 不持锁，见主程序 §13.20 锁语义）。
本模块不 import TurboLabel；SAM2/combo 实例由调用方注入。
"""

from . import tracking


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def _rect_detector(combo, gran):
    """矩形粒度快路判定：组合带检测器时返回检测器（跟随不跑 SAM2）。"""
    if gran != "rect":
        return None
    return getattr(combo, "_yolo", None)


def _fast_label_ok(yolo, label):
    """矩形快路类别兼容：该标签能否靠检测器跟（在类别表且未被过滤排除）。

    模型外标签（yolo26s COCO 之外自定义标签，如「1」）检测器出不了同标签框，
    快路 IoU/重定位都关联不上 → 返回 False，调用方退 SAM2 box prompt 兜底
    （类别无关，掩码 bbox 落矩形）。无法内省类别表的检测器（离屏假件等）
    保持旧快路行为，不强行降级。
    """
    if yolo is None:
        return False
    fn = getattr(yolo, "has_label", None)
    if callable(fn):
        return bool(fn(label))
    labels = getattr(yolo, "_labels", None)
    if labels is None:
        return True
    return bool(label) and label in labels


def _relocate_box(yolo, image, box, label, max_shift_factor=6.0, shapes=None):
    """大位移重定位：同标签 + 尺寸相近的最近中心检测框（单目标无 ID 歧义）。

    目标跳出上一帧框（IoU≈0）时，用当前帧检测找回它：限制同类、面积比
    [0.3,3]、中心距 ≤ max_shift_factor×盒尺寸，取最近中心。找不到返回 None。
    shapes 可传已算好的当前帧检测框（一帧多 track 时复用同一次推理）。
    """
    if yolo is None:
        return None
    bw, bh = box[2] - box[0], box[3] - box[1]
    src_area = max(1.0, bw * bh)
    bcx, bcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    cap = max(max_shift_factor * max(bw, bh), 96.0)   # 小目标的绝对搜索半径下限
    best, best_d = None, None
    for s in (yolo.predict_shapes(image, None).shapes if shapes is None else shapes):
        if s.shape_type != "rectangle":
            continue
        if label and s.label and s.label != label:
            continue
        (x1, y1), (x2, y2) = s.points
        b = (float(x1), float(y1), float(x2), float(y2))
        da = (b[2] - b[0]) * (b[3] - b[1])
        if not (0.3 <= da / src_area <= 3.0):
            continue
        d = ((b[0] + b[2]) / 2.0 - bcx) ** 2 + ((b[1] + b[3]) / 2.0 - bcy) ** 2
        if d <= cap * cap and (best_d is None or d < best_d):
            best, best_d = b, d
    return best


def _gray(img):
    """BGR/灰度 → 单通道灰度；不可用返回 None。"""
    if img is None:
        return None
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if getattr(img, "ndim", 0) == 3 else img


def _flow_shift(g0, g1, box, poly=None):
    """LK 稀疏光流估平移：在目标区域内取网格点前向跟踪，取位移中位数。

    采样点优先落在上一帧的真实掩码多边形内（小目标放在大框里时，框内背景点会把
    中位数拉向 0，等于没预测）；掩码不可用时退回框内 4×4 网格。
    要求足量点被跟踪上且离散度小（目标整体平移）；不满足视为不可信返回 None。
    """
    import numpy as np
    import cv2
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    side = max(bw, bh)
    h, w = g0.shape[:2]
    win = 21 if side >= 30 else (15 if side >= 16 else 9)
    pts = None
    if poly is not None and len(poly) >= 3:
        arr = np.asarray(poly, np.float32).reshape(-1, 2)
        gx = np.linspace(arr[:, 0].min(), arr[:, 0].max(), 6)
        gy = np.linspace(arr[:, 1].min(), arr[:, 1].max(), 6)
        cand = np.array([[a, b] for b in gy for a in gx], np.float32)
        inside = [cv2.pointPolygonTest(arr.reshape(-1, 1, 2), (float(a), float(b)), False) >= 0
                  for a, b in cand]
        if sum(inside) >= 3:
            pts = cand[np.asarray(inside)]
    if pts is None:
        xs = np.linspace(x1 + bw * 0.12, x2 - bw * 0.12, 4)
        ys = np.linspace(y1 + bh * 0.12, y2 - bh * 0.12, 4)
        pts = np.array([[a, b] for b in ys for a in xs], np.float32)
    pts = pts.reshape(-1, 1, 2)
    pts[:, :, 0] = np.clip(pts[:, :, 0], 0, w - 1)
    pts[:, :, 1] = np.clip(pts[:, :, 1], 0, h - 1)
    nxt, st, err = cv2.calcOpticalFlowPyrLK(
        g0, g1, pts, None, winSize=(win, win), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    if nxt is None or st is None:
        return None
    ok = st.ravel().astype(bool)
    if err is not None:
        e = err.ravel()
        ok = ok & np.isfinite(e) & (e < 12.0)
    if ok.sum() < 3:
        return None
    d = (nxt.reshape(-1, 2) - pts.reshape(-1, 2))[ok]
    dx, dy = float(np.median(d[:, 0])), float(np.median(d[:, 1]))
    if float(np.max(np.abs(d - (dx, dy)))) > max(4.0, 0.5 * side):
        return None                      # 区域内点位移不一致（形变/多目标）：不可信
    if abs(dx) > 8.0 * side or abs(dy) > 8.0 * side:
        return None                      # 离谱位移：不拿它 prompt
    return dx, dy


def _template_shift(g0, g1, box, poly=None, max_side=400, pad_factor=1.6,
                    min_pad=72, min_score=0.55, work_side=32):
    """模板匹配：上一帧目标区域为模板，在当前帧外扩窗口里找最佳位置。

    模板区优先取掩码多边形外接框（比 prompt 框更贴目标；用整个框做模板时静止
    背景会主导匹配、把结果拉回 0），无掩码才退回框。
    只裁「模板 + 搜索窗」两块再缩放（work_side≈32px），代价与目标尺寸无关；
    纯色模板相关系数无意义，直接跳过。返回 (dx, dy, score) 或 None。
    """
    import numpy as np
    import cv2
    x1, y1, x2, y2 = (float(v) for v in box)
    if poly is not None and len(poly) >= 3:
        arr = np.asarray(poly, np.float32).reshape(-1, 2)
        px1, py1 = float(arr[:, 0].min()), float(arr[:, 1].min())
        px2, py2 = float(arr[:, 0].max()), float(arr[:, 1].max())
        if (px2 - px1) >= 5 and (py2 - py1) >= 5:
            x1, y1, x2, y2 = px1, py1, px2, py2
    side = max(x2 - x1, y2 - y1)
    if side < 5 or side > max_side:
        return None
    h, w = g0.shape[:2]
    pad = int(max(pad_factor * side, min_pad))
    tx1, ty1 = max(0, int(round(x1))), max(0, int(round(y1)))
    tx2, ty2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if tx2 - tx1 < 5 or ty2 - ty1 < 5:
        return None
    tpl = g0[ty1:ty2, tx1:tx2]
    if float(tpl.std()) < 1.0:
        return None
    ox, oy = max(0, tx1 - pad), max(0, ty1 - pad)
    ex, ey = min(w, tx2 + pad), min(h, ty2 + pad)
    search = g1[oy:ey, ox:ex]
    if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
        return None
    scale = min(1.0, work_side / float(max(tpl.shape)))
    if scale < 1.0:
        tpl_s = cv2.resize(tpl, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        search_s = cv2.resize(search, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
    else:
        tpl_s, search_s = tpl, search
    if min(tpl_s.shape[:2]) < 4:
        return None
    if search_s.shape[0] < tpl_s.shape[0] or search_s.shape[1] < tpl_s.shape[1]:
        return None
    res = cv2.matchTemplate(search_s, tpl_s, cv2.TM_CCOEFF_NORMED)
    _mn, maxv, _ml, maxloc = cv2.minMaxLoc(res)
    if not np.isfinite(maxv) or maxv < min_score:
        return None
    dx = (maxloc[0] - (tx1 - ox) * scale) / scale
    dy = (maxloc[1] - (ty1 - oy) * scale) / scale
    return float(dx), float(dy), float(maxv)


def estimate_shift(prev_img, cur_img, box, poly=None, fast_trust=12.0):
    """相邻两帧目标平移估计（光流主 + 模板互校）；不可信返回 None。

    只估平移不估尺度：把 prompt 框整体平移后尺寸不变，_prompt_polygon 的
    area_guard 面积比口径（掩码 bbox vs prompt 框）依然成立。反过来靠「放大搜索框」
    找目标会把面积比稀释，正确掩码反而被守卫丢掉。

    光流报出 >=fast_trust 的位移就直接采信（省掉模板匹配这一步）；只在光流
    给不出位移（None）或停在接近 0（LK 在「小目标 + 静止背景」里的已知失败模式：
    窗口被背景主导，收敛回原位）时，才用掩码模板匹配互校，相关度 >=0.85 即改用它。
    poly 传上一帧掩码多边形，光流采样点与模板区都会落在目标上；poly 为 None 时
    退化到框内采样/整框模板。
    """
    g0, g1 = _gray(prev_img), _gray(cur_img)
    if g0 is None or g1 is None or g0.shape[:2] != g1.shape[:2]:
        return None
    flow = _flow_shift(g0, g1, box, poly)
    if flow is not None and max(abs(flow[0]), abs(flow[1])) >= fast_trust:
        return flow
    tpl = _template_shift(g0, g1, box, poly)
    if tpl is None:
        return flow
    tdx, tdy, tscore = tpl
    if flow is None:
        return tdx, tdy
    if max(abs(tdx - flow[0]), abs(tdy - flow[1])) <= 4.0:
        return flow
    return (tdx, tdy) if tscore >= 0.85 else flow

def _center_near(box, ref, base, tol_factor=0.5, tol_px=10.0):
    """分割结果中心是否贴近预测位置（防「平移后切到邻物」蒙过面积守卫）。"""
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    rx, ry = (ref[0] + ref[2]) / 2.0, (ref[1] + ref[3]) / 2.0
    side = max(1.0, base[2] - base[0], base[3] - base[1])
    tol = max(tol_factor * side, tol_px)
    return abs(cx - rx) <= tol and abs(cy - ry) <= tol


class TrackingBackend:
    name = "base"

    def run_frame(self, frame_idx, image, session, opts):
        raise NotImplementedError

    def propagate(self, frame_indices, images, session, opts,
                  on_progress=None, cancel=None):
        """逐帧 run_frame；images: idx→BGR ndarray 或路径。返回处理帧数。"""
        n = 0
        total = len(frame_indices)
        for k, idx in enumerate(frame_indices):
            if cancel is not None and cancel():
                break
            img = images[idx] if isinstance(images, dict) else images[k]
            self.run_frame(idx, img, session, opts)
            n += 1
            if on_progress is not None:
                on_progress(k + 1, total, idx)
        return n


class DetTrackBackend(TrackingBackend):
    """检测+关联（只用于「当前帧检测」建轨）：每帧 YOLO 检测 → 两阶段关联稳 ID
    → 逐框 SAM2 分割（按粒度档）。

    注意：它按检测框/检测标签重排目标，且会给未匹配检测另建 track，**不是**
    「按 track 跟随」链路；走帧跟随与向前/向后/全片传播一律用 SingleTrackBackend /
    Sam2VideoBackend（见设计 §13）。
    """

    name = "lite"

    def __init__(self, combo, sam):
        self._combo = combo
        self._sam = sam

    def run_frame(self, frame_idx, image, session, opts):
        import numpy as np
        if isinstance(image, str):
            from .base import AutoLabelModel
            image = AutoLabelModel.load_cv_image(image)
        h, w = image.shape[:2]
        gran = opts.get("granularity", "both")
        det = self._combo._yolo.predict_shapes(image, None)
        dets = []
        for s in det.shapes:
            if s.shape_type != "rectangle":
                continue
            (x1, y1), (x2, y2) = s.points
            dets.append({"box": (float(x1), float(y1), float(x2), float(y2)),
                         "score": float(s.score), "label": s.label})
        matches, new_dets, lost = session.associate_frame(
            frame_idx, dets,
            iou_thr=float(opts.get("iou_thr", 0.3)),
            high_score=float(opts.get("high_score", 0.5)),
            coast_frames=int(opts.get("coast_frames", 15)))
        need_poly = gran in ("polygon", "both")
        emb = self._sam.encode(image) if (matches or new_dets) and need_poly else None
        for t, d in matches:
            poly = None
            if need_poly:
                poly = self._combo._prompt_polygon(self._sam, emb, d["box"], w, h)
            session.record(frame_idx, t, d["box"], poly)
            t.label = d["label"] or t.label
            t.score = d["score"]
        for d in new_dets:
            poly = None
            if need_poly:
                poly = self._combo._prompt_polygon(self._sam, emb, d["box"], w, h)
            session.add_track(d["label"], d["box"], frame_idx,
                              granularity=gran, poly=poly, score=d["score"])
        for t in lost:
            session.mark_lost(frame_idx, t)
        return len(matches) + len(new_dets)


class SingleTrackBackend(TrackingBackend):
    """逐帧「跟随」后端：上一记录帧的框作 box prompt → 当前帧 SAM2 分割 →
    掩码 bbox 驱动下一帧。Ctrl+←/→ 走帧跟随与「单目标传播 / 向前 / 向后 / 全片」
    传播共用这一条链路（同一 prompt 源规则、同一漂移守卫、同一宽容口径）。

    - only_track=tid：只跟该 track（= 选中 track 时按 Ctrl+←/→ / 单目标传播）；
    - only_track=None：逐帧跟全部 active track（= 未选中时按 Ctrl+←/→ / 向前向后全片）。

    prompt 源（决定「跟的是哪个目标」）：
      1) opts.follow_src：走帧跟随显式传入的源帧（须在该 track 记录里）；
      2) 否则 tracking.chain_source_frame：按 opts.follow_dir 取方向上「上一个已记录
         帧」。**不能**用 nearest_source_frame——它含当前帧自身与未来帧，重传播时
         会拿本帧旧记录 / 后方旧记录当 prompt，链条断在旧结果上（现象就是不跟 track
         自己的目标）。方向链上没有种子 → 该 track 跳过该帧，不拿远框乱 prompt。

    关键帧是人工锚点：批量传播（follow_dir≠0）跳过关键帧不覆盖；经过时把 lost
    恢复 active，让后续批量接上人工纠正。

    漂移守卫：掩码面积相对源帧骤变（小目标自适应带宽，见 tracking.area_drift_ok）
    或空掩码 → follow_lenient=True 时跳过该帧、不标 lost、下帧继续重试（与
    Ctrl+←/→ 一致）；否则 mark_lost 停标（设计 §9）。矩形粒度走检测快路，不跑
    SAM2；但 track 标签不在检测器类别表（或被类别过滤排除）时快路永远关联不上，
    按 track 退 SAM2 box prompt 兜底，掩码 bbox 落矩形（类别无关，见 _fast_label_ok）。
    """

    name = "lite_single"

    def __init__(self, combo, sam):
        self._combo = combo
        self._sam = sam
        self._img_cache = {}       # frame_idx → BGR：给运动估计取源帧图像（LRU 4）

    def encode_image(self, image):
        """走帧跟随/预取共用：单帧编码一次，多目标复用（省 n×encode）。"""
        return self._sam.encode(image)

    def _remember_image(self, idx, image):
        self._img_cache[int(idx)] = image
        while len(self._img_cache) > 4:
            self._img_cache.pop(next(iter(self._img_cache)))

    def _poly_of(self, emb, box, w, h, prev):
        """box prompt → 掩码多边形 + 面积漂移守卫；失败返回 None。"""
        poly = self._combo._prompt_polygon(self._sam, emb, box, w, h, area_guard=True)
        if poly is None:
            return None
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        nb = (min(xs), min(ys), max(xs), max(ys))
        area = (nb[2] - nb[0]) * (nb[3] - nb[1])
        pb = prev["box"]
        parea = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
        if not tracking.area_drift_ok(area, parea):
            return None
        return nb, poly

    @staticmethod
    def _rect_shapes(yolo, image):
        """矩形快路的当前帧检测框（一帧多 track 只推理一次）。"""
        return [s for s in yolo.predict_shapes(image, None).shapes
                if s.shape_type == "rectangle"]

    def run_frame(self, frame_idx, image, session, opts):
        tid = opts.get("only_track")
        tracks = [session.get(tid)] if tid is not None else list(session.active_tracks())
        tracks = [t for t in tracks if t is not None and t.state != "lost"]
        if not tracks:
            return 0
        if isinstance(image, str):
            from .base import AutoLabelModel
            image = AutoLabelModel.load_cv_image(image)
        h, w = image.shape[:2]
        self._remember_image(frame_idx, image)
        gran = opts.get("granularity", "both")
        direction = int(opts.get("follow_dir") or 0)
        follow_src = opts.get("follow_src")
        lenient = bool(opts.get("follow_lenient"))
        yolo = _rect_detector(self._combo, gran)
        emb = opts.get("follow_emb")
        rect_shapes = None
        n = 0
        for t in tracks:
            if direction and int(frame_idx) in t.keyframes:
                # 人工关键帧是锚点：批量传播不覆盖；经过它时恢复 active
                # （走帧跟随丢标 → 人工纠正后，批量传播可从这里接上继续跟）
                if t.state == "lost":
                    t.state = "active"
                    t.lost_since = None
                    session.touched.add(int(frame_idx))
                    session.dirty = True
                continue
            src = follow_src if (follow_src is not None and follow_src in t.frames) \
                else tracking.chain_source_frame(t.frames, frame_idx, direction)
            if src is None or src not in t.frames:
                continue
            prev = t.frames[src]
            box = prev["box"]
            if yolo is not None and _fast_label_ok(yolo, t.label):
                # 矩形快路：当前帧检测 + 源框 IoU 关联，不跑 SAM2（实机 large encode ~9.5s/帧）；
                # 小目标自适应阈值 + 中心距救援（平移几像素不应漏标）；仍关联不上宁缺勿错：
                # 不记录、不标 lost，等下一帧关联或人工纠正
                if rect_shapes is None:
                    rect_shapes = self._rect_shapes(yolo, image)
                base_thr = float(opts.get("iou_thr", 0.3))
                bw, bh = box[2] - box[0], box[3] - box[1]
                eff_thr = base_thr * tracking.small_scale(max(1.0, bw * bh))
                bcx, bcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                best, best_iou, best_score = None, eff_thr, 0.0
                rescue, rescue_dist, rescue_score = None, None, 0.0
                radius = 0.75 * max(bw, bh)
                for s in rect_shapes:
                    (x1, y1), (x2, y2) = s.points
                    b = (float(x1), float(y1), float(x2), float(y2))
                    i = _iou(box, b)
                    if i > best_iou:
                        best, best_iou, best_score = b, i, float(s.score)
                    if eff_thr < base_thr and i > 0.05:
                        d = ((b[0] + b[2]) / 2.0 - bcx) ** 2 + \
                            ((b[1] + b[3]) / 2.0 - bcy) ** 2
                        if d <= radius * radius and (rescue_dist is None or d < rescue_dist):
                            rescue, rescue_dist, rescue_score = b, d, float(s.score)
                if best is None and rescue is not None:
                    best, best_score = rescue, rescue_score
                if best is None:
                    # 大位移兜底：目标跳出源框（IoU≈0）时按同标签最近中心检测重定位
                    best = _relocate_box(yolo, image, box, t.label, shapes=rect_shapes)
                    if best is not None:
                        best_score = 0.0
                if best is None:
                    continue
                session.record(frame_idx, t, best, None)
                t.score = best_score
                n += 1
                continue
            if emb is None:
                emb = self._sam.encode(image)
            # 运动预测：相邻帧位移达到框尺寸量级时（几十像素），上一帧框已经完全不
            # 覆盖目标，直接用旧框 prompt 会切到背景/邻物 → 先用光流/模板估出平移，
            # 把框整体挪到目标新位置再 prompt（框尺寸不变，面积守卫口径不受影响）
            src_img = opts.get("follow_src_img")
            if src_img is None:
                src_img = self._img_cache.get(int(src))
            pred = None
            if src_img is not None:
                shift = estimate_shift(src_img, image, box, prev.get("poly"))
                if shift is not None and max(abs(shift[0]), abs(shift[1])) >= 4.0:
                    pred = (box[0] + shift[0], box[1] + shift[1],
                            box[2] + shift[0], box[3] + shift[1])
            got = None
            if pred is not None:
                got = self._poly_of(emb, pred, w, h, prev)
                if got is not None and not _center_near(got[0], pred, box):
                    got = None      # 平移后切到了别的东西：不算数
            if got is None:
                got = self._poly_of(emb, box, w, h, prev)
            newbox, poly = got if got is not None else (None, None)
            if newbox is None:
                # 大位移/漂移重定位：目标跳出 prompt 框时用检测找回同标签最近目标再分割；
                # 模型外标签检测器出不了同标签框，放开标签约束按几何找（单目标无歧义）
                ref = pred if pred is not None else box
                det = getattr(self._combo, "_yolo", None)
                rb = _relocate_box(det, image, ref,
                                   t.label if _fast_label_ok(det, t.label) else None)
                if rb is not None:
                    got = self._poly_of(emb, rb, w, h, prev)
                    if got is not None:
                        newbox, poly = got
                if newbox is None:
                    if not lenient:
                        session.mark_lost(frame_idx, t)
                    continue
            session.record(frame_idx, t, newbox,
                           poly if gran in ("polygon", "both") else None)
            n += 1
        return n


class Sam2VideoBackend(TrackingBackend):
    """P2：SAM2 视频版 ONNX 记忆链传播（四模块，ORT CPU）。

    记忆库口径对齐官方 sam2_base（tiny 配置实测契约，见 docs/SAM2视频模型导出.md）：
    - 首帧（cond）：image_embed = vision_feats + no_mem_embed（directly_add_no_mem_embed=true）；
    - 后续帧：memory_attention 条件化，memory = [cond maskmem…, 最近 noncond maskmem…, obj ptrs]，
      memory_pos = [maskmem_pos_enc + temporal_code[age]…, 全零 obj pos]（tiny add_tpos_enc_to_obj_ptrs=false）；
    - decoder 每帧仍用上一帧框作 box prompt（导出图 tokens 数被 trace 常量化的兼容口径），
      记忆条件化特征改善漂移；掩码 bbox 驱动下一帧 prompt；
    - 漂移守卫同 SingleTrackBackend；双向传播由调用方帧序决定（reset 后首帧即 cond）。
    """

    name = "sam2_video"
    NUM_MASKMEM = 7
    MAX_OBJ_PTRS = 16

    def __init__(self, model_dir=None):
        import os
        if model_dir is None:
            from . import default_models_dir
            model_dir = os.path.join(default_models_dir(),
                                     "sam2_video_tiny-r20261122")
        self._dir = str(model_dir)
        self._sess = None
        self._no_mem = None
        self._banks = {}
        self._last = {}
        self._img_cache = {}       # frame_idx → BGR：给运动估计取源帧图像（LRU 4）
        self._tc = None
        self._tc_cache = None

    # ---- 资产守卫 ----
    @staticmethod
    def ensure_model(model_dir):
        """本地导出资产校验：四 onnx + mem_aux.npz 存在且 sha256 与 manifest 一致。
        缺失/损坏抛 RuntimeError（指引项目文档复现导出，不走网络下载）。"""
        import os
        import json
        import hashlib
        mp = os.path.join(str(model_dir), "manifest.json")
        if not os.path.isfile(mp):
            raise RuntimeError(
                f"SAM2 视频版模型缺失: {model_dir}\n"
                "本地导出资产，需自行导出，步骤见项目 docs/SAM2视频模型导出.md")
        manifest = json.load(open(mp, encoding="utf-8"))
        for name, meta in manifest.items():
            p = os.path.join(str(model_dir), name + ("" if name.endswith(".npz") else ".onnx"))
            if not os.path.isfile(p):
                raise RuntimeError(f"SAM2 视频版模型缺文件: {p}（见项目 docs/SAM2视频模型导出.md）")
            want = meta.get("sha256", "")
            if want:
                got = hashlib.sha256(open(p, "rb").read()).hexdigest()
                if got != want:
                    raise RuntimeError(f"SAM2 视频版模型校验失败: {name}（见项目 docs/SAM2视频模型导出.md 重新导出）")
        return True

    def _ensure(self):
        if self._sess is not None:
            return
        import os
        import numpy as np
        import onnxruntime as ort
        self.ensure_model(self._dir)
        ort.set_default_logger_severity(3)
        # 会话私有线程池：ORT 默认全局共享池跨线程复用会原生挂死（见 TurboLabel _sam_ort_opts）
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        self._sess = {}
        for n in ("image_encoder", "memory_attention", "image_decoder", "memory_encoder"):
            self._sess[n] = ort.InferenceSession(
                os.path.join(self._dir, n + ".onnx"),
                sess_options=opts, providers=["CPUExecutionProvider"])
        aux = np.load(os.path.join(self._dir, "mem_aux.npz"))
        self._no_mem = aux["no_mem_embed"].astype(np.float32).reshape(1, 256, 1, 1)

    def reset(self):
        """每次传播开始前清记忆库（帧序首帧即 cond，双向通用）。"""
        self._banks = {}
        self._last = {}

    def _run(self, n, **kw):
        s = self._sess[n]
        out = s.run(None, kw)
        return dict(zip([o.name for o in s.get_outputs()], out))

    def _encode(self, image):
        import numpy as np
        import cv2
        im = cv2.resize(image, (1024, 1024)).astype(np.float32) / 255.0
        im = (im - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = im.transpose(2, 0, 1)[None].astype(np.float32)
        return self._run("image_encoder", image=x)

    def encode_image(self, image):
        """走帧跟随/预取共用：单帧编码一次，多目标/seed 复用。"""
        self._ensure()
        return self._encode(image)

    def _mem_inputs(self, tid, frame_idx):
        import numpy as np
        bank = self._banks[tid]
        cond = bank["cond"]
        noncond = sorted(bank["noncond"], key=lambda r: abs(frame_idx - r[0]))
        noncond = noncond[:max(0, self.NUM_MASKMEM - len(cond))]
        mem_frames = list(cond) + list(noncond)
        # obj ptrs：cond 全取 + noncond 按时间距离 1..MAX-1，封顶 MAX_OBJ_PTRS
        ptrs = [(abs(frame_idx - r[0]), r[3]) for r in cond]
        ptrs += [(abs(frame_idx - r[0]), r[3]) for r in noncond
                 if 1 <= abs(frame_idx - r[0]) < self.MAX_OBJ_PTRS]
        ptrs = sorted(ptrs, key=lambda pr: pr[0])[:self.MAX_OBJ_PTRS]
        m1 = np.stack([r[1].reshape(64, 64, 64) for r in mem_frames]).astype(np.float32) \
            if mem_frames else np.zeros((0, 64, 64, 64), np.float32)
        mp_parts = []
        for r in cond:
            age = 0
            mp_parts.append(r[2].reshape(4096, 1, 64) + self._tpos(age))
        for r in noncond:
            age = min(self.NUM_MASKMEM - 1, abs(frame_idx - r[0]))
            mp_parts.append(r[2].reshape(4096, 1, 64) + self._tpos(age))
        m0 = np.stack([p[1].reshape(256) for p in ptrs]).astype(np.float32) \
            if ptrs else np.zeros((0, 256), np.float32)
        mp_parts.append(np.zeros((4 * m0.shape[0], 1, 64), np.float32))
        mp = np.concatenate(mp_parts, axis=0).astype(np.float32)
        return m0, m1, mp

    def _tpos(self, age):
        return self._tc_cache[age]

    def _ensure_tc(self):
        import numpy as np
        if self._tc is None:
            dummy = np.zeros((1, 1, 1024, 1024), np.float32)
            # temporal_code 与输入无关（参数导出），取一次缓存
            e0 = self._encode(np.zeros((8, 8, 3), np.uint8))
            me0 = self._run("memory_encoder", mask_for_mem=dummy, pix_feat=e0["pix_feat"])
            self._tc = me0["temporal_code"].reshape(7, 1, 1, 64).astype(np.float32)
            self._tc_cache = [self._tc[i] for i in range(7)]

    def _decode_iter(self, e, box, w, h):
        """box prompt 迭代收敛：首遍给定框（扩 8% 余量），后续遍用上一遍掩码 bbox，
        消除记忆链+box prompt 的单帧滞后（实测漂移 5px → 收敛后 <1px）。
        返回 (mask, newbox, decoder_out)；空掩码时 newbox=None。"""
        import numpy as np
        import cv2
        newbox = tuple(float(v) for v in box)
        mask, d = None, None
        for _ in range(3):
            bw, bh = newbox[2] - newbox[0], newbox[3] - newbox[1]
            # 小盒给最小绝对余量（8% 对 17px 盒仅 1.4px，上下文不足）；大盒 8% 不变
            mx, my = max(0.08 * bw, 3.0), max(0.08 * bh, 3.0)
            px1 = max(0.0, newbox[0] - mx)
            py1 = max(0.0, newbox[1] - my)
            px2 = min(float(w), newbox[2] + mx)
            py2 = min(float(h), newbox[3] + my)
            pts = np.array([[[px1 / w * 1024, py1 / h * 1024],
                             [px2 / w * 1024, py2 / h * 1024]]], np.float32)
            lbl = np.array([[2, 3]], np.float32)
            d = self._run("image_decoder", point_coords=pts, point_labels=lbl,
                          image_embed=e["emb"], high_res_feats_0=e["high_res_feat0"],
                          high_res_feats_1=e["high_res_feat1"])
            mask1024 = (d["pred_mask"][0, 0] > 0).astype(np.uint8)
            mask = cv2.resize(mask1024, (w, h), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(mask)
            if xs.size == 0:
                return mask, None, d
            nb = (float(xs.min()), float(ys.min()),
                  float(xs.max() + 1), float(ys.max() + 1))
            moved = max(abs(nb[0] - newbox[0]), abs(nb[1] - newbox[1]),
                        abs(nb[2] - newbox[2]), abs(nb[3] - newbox[3]))
            newbox = nb
            if moved < 1.0:
                break
        return mask, newbox, d

    def seed(self, frame_idx, image, session, tid, box, emb=None):
        """走帧跟随：以指定框在 src 帧建 cond 记忆（不落记录、不改 keyframes）。
        emb 可传预编码结果（缓存命中省一次 encode）。"""
        self._ensure()
        self._ensure_tc()
        if isinstance(image, str):
            from .base import AutoLabelModel
            image = AutoLabelModel.load_cv_image(image)
        h, w = image.shape[:2]
        e = emb if emb is not None else self._encode(image)
        e["emb"] = e["vision_feats"] + self._no_mem
        mask, newbox, d = self._decode_iter(e, box, w, h)
        if newbox is None:
            return False
        me = self._run("memory_encoder", mask_for_mem=d["mask_for_mem"],
                       pix_feat=e["pix_feat"])
        self._banks[tid] = {
            "cond": [(int(frame_idx), me["maskmem_features"],
                      me["maskmem_pos_enc"], d["obj_ptr"])],
            "noncond": []}
        self._last[tid] = (newbox, int(mask.sum()))
        return True

    def run_frame(self, frame_idx, image, session, opts):
        import numpy as np
        from contour_smooth import mask_to_smooth_polygons
        self._ensure()
        self._ensure_tc()
        if isinstance(image, str):
            from .base import AutoLabelModel
            image = AutoLabelModel.load_cv_image(image)
        h, w = image.shape[:2]
        self._img_cache[int(frame_idx)] = image
        while len(self._img_cache) > 4:
            self._img_cache.pop(next(iter(self._img_cache)))
        gran = opts.get("granularity", "both")
        only = opts.get("only_track")
        tracks = [session.get(only)] if only is not None else session.active_tracks()
        tracks = [t for t in tracks if t is not None and t.state != "lost"]
        if not tracks:
            return 0
        e = opts["follow_emb"] if "follow_emb" in opts else self._encode(image)
        direction = int(opts.get("follow_dir") or 0)
        follow_src = opts.get("follow_src")
        n = 0
        for t in tracks:
            if direction and int(frame_idx) in t.keyframes:
                # 人工关键帧锚点：批量传播不覆盖；经过时恢复 active 续跟
                if t.state == "lost":
                    t.state = "active"
                    t.lost_since = None
                    session.touched.add(int(frame_idx))
                    session.dirty = True
                continue
            bank = self._banks.setdefault(t.id, {"cond": [], "noncond": []})
            is_cond = not bank["cond"] and not bank["noncond"]
            if is_cond:
                emb = e["vision_feats"] + self._no_mem
            else:
                m0, m1, mp = self._mem_inputs(t.id, frame_idx)
                emb = self._run(
                    "memory_attention",
                    current_vision_feat=e["vision_feats"],
                    current_vision_pos_embed=e["vision_pos_embed"],
                    memory_0=m0, memory_1=m1, memory_pos_embed=mp)["image_embed"]
            # 与 SingleTrackBackend 同一条链：走帧跟随显式 follow_src，批量传播按方向
            # 取上一个已记录帧（不用「最近帧含自身/未来帧」，否则重传播拿旧结果当 prompt）
            src = follow_src if (follow_src is not None and follow_src in t.frames) \
                else tracking.chain_source_frame(t.frames, frame_idx, direction)
            if src is None or src not in t.frames:
                continue
            pbox = t.frames[src]["box"]
            src_poly = t.frames[src].get("poly")
            # 与 lite 同口径：先按光流/模板估出的平移把 prompt 框挪到目标新位置
            src_img = opts.get("follow_src_img")
            if src_img is None:
                src_img = self._img_cache.get(int(src))
            if src_img is not None:
                shift = estimate_shift(src_img, image, pbox, src_poly)
                if shift is not None and max(abs(shift[0]), abs(shift[1])) >= 4.0:
                    pbox = (pbox[0] + shift[0], pbox[1] + shift[1],
                            pbox[2] + shift[0], pbox[3] + shift[1])
            e["emb"] = emb
            mask, newbox, d = self._decode_iter(e, pbox, w, h)
            lenient = bool(opts.get("follow_lenient"))
            if newbox is None:
                if not lenient:
                    session.mark_lost(frame_idx, t)
                continue
            area = int(mask.sum())
            prev = self._last.get(t.id)
            floor = 4 if (prev is not None and prev[1] < tracking.SMALL_AREA) else 8
            if area < floor or (prev is not None and not tracking.area_drift_ok(area, prev[1])):
                if not lenient:
                    session.mark_lost(frame_idx, t)
                continue
            poly = None
            if gran in ("polygon", "both"):
                thr = max(8.0, min(w * h * 0.0005, area * 0.25))
                polys = mask_to_smooth_polygons(mask, thr, largest_only=True)
                poly = polys[0] if polys else None
            session.record(frame_idx, t, newbox, poly)
            me = self._run("memory_encoder", mask_for_mem=d["mask_for_mem"],
                           pix_feat=e["pix_feat"])
            entry = (int(frame_idx), me["maskmem_features"], me["maskmem_pos_enc"],
                     d["obj_ptr"])
            bank["cond" if is_cond else "noncond"].append(entry)
            if len(bank["noncond"]) > 32:
                bank["noncond"] = bank["noncond"][-32:]
            self._last[t.id] = (newbox, area)
            n += 1
        return n
