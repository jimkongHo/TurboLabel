# -*- coding: utf-8 -*-
"""跟踪会话与关联算法（独立实现，不复制 ByteTrack 上游代码）。

- Kalman 恒速盒状态 + IoU 代价 + 匈牙利匹配（scipy 懒 import）；
- 两阶段关联：高分框先匹配，低分框二次匹配补遮挡（ByteTrack 思路独立实现）；
- track 状态机 active/lost；lost 保留 Kalman 预测盒 coast 若干帧供重识别；
- 关键帧 / 粒度 / 配色 / 逐帧结果内存态，落盘走 track_store。
numpy/scipy 均懒 import（卫星包重依赖约束）。
"""

import time

TRACK_COLORS = (
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
    "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#9a6324",
)
GRANULARITIES = ("rect", "polygon", "both")

# 小目标自适应口径（面积≈20×20 以下）：小盒 IoU 对位移极敏感（17×17 盒平移 5px
# IoU 即跌破 0.3）、小掩码面积比噪声大，固定阈值/守卫会频繁丢目标或错乱识别。
# 低于 SMALL_AREA 时按面积平滑放宽关联阈值与漂移守卫；大目标行为完全不变。
SMALL_AREA = 400.0


def small_scale(area, small_area=SMALL_AREA, min_factor=0.5):
    """面积→放宽系数 [min_factor, 1]：>=small_area 不放宽，极小不低于 min_factor。"""
    if area >= small_area:
        return 1.0
    return max(min_factor, (max(float(area), 1.0) / small_area) ** 0.5)


def area_ratio_bounds(parea, small_area=SMALL_AREA):
    """漂移守卫面积比带宽：小目标放宽到 [0.1, 6]，大目标保持 [0.25, 4]。"""
    if parea < small_area:
        return 0.1, 6.0
    return 0.25, 4.0


def area_drift_ok(area, parea, small_area=SMALL_AREA):
    """掩码面积相对上一帧是否属正常抖动（小目标另给绝对像素容差）。"""
    if parea <= 0:
        return area >= 4
    lo, hi = area_ratio_bounds(parea, small_area)
    if lo <= area / parea <= hi:
        return True
    if parea < small_area and abs(area - parea) <= max(12.0, 0.1 * parea):
        return True
    return False


def nearest_source_frame(frames, frame_idx):
    """取离目标帧最近的已记录帧作 prompt 源（走帧跟随逐帧补标的兜底口径）。

    注意：该口径**包含当前帧自身**（本帧已有旧记录时 abs=0 直接返回本帧），
    也包含未来帧。批量传播用它会在重传播时拿本帧旧记录 / 后方旧记录当 prompt，
    链条断在旧结果上（表现就是不跟 track 目标）。批量传播应改用
    chain_source_frame。
    """
    if not frames:
        return None
    return min(frames, key=lambda k: (abs(k - frame_idx), k))


def chain_source_frame(frames, frame_idx, direction=1):
    """传播链上的 prompt 源：严格取「方向上的上一个已记录帧」（与 Ctrl+←/→ 同口径）。

    走帧跟随的每一下（Ctrl+←/→）都只用上一帧的记录作 prompt，逐帧增量累积，
    所以链条始终从人工种子往下走。批量传播必须复刻这条链：
    - direction > 0（向后/前向递增传播）：取 k < frame_idx 的最大记录帧；
      前面没有任何记录时，只有本帧自身已记录（种子帧）才用自身，否则 None
      （该方向还没有种子，跳过，不要拿后方/未来帧的框乱 prompt）。
    - direction < 0（向前/递减传播）：对称取 k > frame_idx 的最小记录帧。
    - direction == 0：退化为 nearest_source_frame（非传播场景的旧语义）。
    """
    if not frames:
        return None
    f = int(frame_idx)
    if direction > 0:
        before = [k for k in frames if k < f]
        if before:
            return max(before)
        return f if f in frames else None
    if direction < 0:
        after = [k for k in frames if k > f]
        if after:
            return min(after)
        return f if f in frames else None
    return nearest_source_frame(frames, f)


def _np():
    import numpy as np
    return np


def iou_matrix(boxes_a, boxes_b):
    """boxes: [(x1,y1,x2,y2), ...] → IoU 矩阵 (len(a), len(b))。"""
    np = _np()
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


class KalmanBox:
    """恒速模型 [x1,y1,x2,y2,vx1,vy1,vx2,vy2]，观测为盒四坐标。"""

    def __init__(self, box):
        np = _np()
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = box
        self.F = np.eye(8, dtype=np.float64)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4)
        self.P = np.eye(8, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0
        self.Q = np.eye(8, dtype=np.float64) * 1.0
        self.Q[4:, 4:] *= 0.01
        self.R = np.eye(4, dtype=np.float64) * 1.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return tuple(self.x[:4])

    def update(self, box):
        np = _np()
        z = np.asarray(box, dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return tuple(self.x[:4])


def _hungarian(cost, thr):
    """cost=1-IoU；仅接受 cost<=1-thr 的配对。返回 [(i, j), ...]。

    thr 可为标量或逐对矩阵（小目标自适应阈值按 track 行放宽）。
    """
    from scipy.optimize import linear_sum_assignment
    np = _np()
    if cost.size == 0:
        return []
    rows, cols = linear_sum_assignment(cost)
    thr_arr = np.asarray(thr, dtype=np.float64)
    out = []
    for i, j in zip(rows, cols):
        t = float(thr_arr[i, j]) if thr_arr.ndim == 2 else float(thr_arr)
        if cost[i, j] <= 1.0 - t:
            out.append((int(i), int(j)))
    return out


def _thr_matrix(boxes_t, boxes_d, base_thr):
    """逐对 IoU 阈值矩阵：按 track 预测盒面积放宽（小目标行阈值更低）。"""
    np = _np()
    scales = [small_scale((b[2] - b[0]) * (b[3] - b[1])) for b in boxes_t]
    col = np.asarray(scales, dtype=np.float64)[:, None] * base_thr
    return np.tile(col, (1, max(1, len(boxes_d))))


class Track:
    def __init__(self, tid, label, box, frame_idx, granularity="both",
                 poly=None, score=1.0):
        self.id = int(tid)
        self.label = str(label)
        self.color = TRACK_COLORS[(self.id - 1) % len(TRACK_COLORS)]
        self.granularity = granularity if granularity in GRANULARITIES else "both"
        self.box = tuple(float(v) for v in box)
        self.poly = poly
        self.score = float(score)
        self.state = "active"
        self.lost_since = None
        self.kf = KalmanBox(self.box)
        self.keyframes = [int(frame_idx)]
        self.frames = {}          # frame_idx -> {"box": tuple, "poly": list|None}
        self.created = time.time()
        self.updated = self.created
        self.record(frame_idx, self.box, poly)

    def record(self, frame_idx, box, poly):
        self.frames[int(frame_idx)] = {"box": tuple(float(v) for v in box),
                                       "poly": poly}
        self.box = tuple(float(v) for v in box)
        self.poly = poly
        self.state = "active"
        self.lost_since = None
        self.updated = time.time()

    def mark_keyframe(self, frame_idx):
        f = int(frame_idx)
        if f not in self.keyframes:
            self.keyframes.append(f)
            self.keyframes.sort()

    def to_dict(self):
        return {"id": self.id, "label": self.label, "color": self.color,
                "granularity": self.granularity, "keyframes": list(self.keyframes),
                "lost_ranges": [], "backend": "lite",
                "created": self.created, "updated": self.updated}

    @classmethod
    def from_dict(cls, d, frames=None):
        t = cls(d["id"], d.get("label", ""), d.get("box", (0, 0, 1, 1)),
                (d.get("keyframes") or [0])[0],
                granularity=d.get("granularity", "both"))
        t.color = d.get("color", t.color)
        t.keyframes = list(d.get("keyframes") or [])
        t.created = d.get("created", t.created)
        t.updated = d.get("updated", t.updated)
        t.frames = dict(frames or {})
        if t.frames:
            last = max(t.frames)
            t.box = t.frames[last]["box"]
            t.poly = t.frames[last]["poly"]
            t.kf = KalmanBox(t.box)
        return t


class TrackSession:
    """一次跟踪会话：track 集合 + 源信息 + 脏帧集合（批量落盘用）。"""

    def __init__(self, source=None):
        self.tracks = []
        self.next_id = 1
        self.source = dict(source or {})
        self.touched = set()
        self.dirty = False
        self.removed_ids = set()  # 会话期内删除过的 track id（落盘时清旧形状）

    def active_tracks(self):
        return [t for t in self.tracks if t.state == "active"]

    def get(self, tid):
        for t in self.tracks:
            if t.id == int(tid):
                return t
        return None

    def add_track(self, label, box, frame_idx, granularity="both", poly=None,
                  score=1.0):
        t = Track(self.next_id, label, box, frame_idx, granularity, poly, score)
        self.next_id += 1
        self.tracks.append(t)
        self.touched.add(int(frame_idx))
        self.dirty = True
        return t

    def remove_track(self, tid):
        t = self.get(tid)
        if t is None:
            return False
        self.touched.update(t.frames.keys())
        self.tracks.remove(t)
        self.removed_ids.add(int(t.id))
        self.dirty = True
        return True

    def record(self, frame_idx, track, box, poly):
        track.record(frame_idx, box, poly)
        self.touched.add(int(frame_idx))
        self.dirty = True

    def mark_lost(self, frame_idx, track):
        if track.state != "lost":
            track.state = "lost"
            track.lost_since = int(frame_idx)
        self.touched.add(int(frame_idx))
        self.dirty = True

    def associate_frame(self, frame_idx, dets, iou_thr=0.3, high_score=0.5,
                        coast_frames=15):
        """两阶段关联。dets: [{box, score, label}]。
        返回 (matches[(track, det)], new_dets[det], lost_tracks[track])。"""
        np = _np()
        act = self.active_tracks()
        for t in act:
            t.kf.predict()
        high = [d for d in dets if d["score"] >= high_score]
        low = [d for d in dets if d["score"] < high_score]
        matches = []
        unmatched_tracks = list(act)
        unmatched_high = list(high)
        if act and high:
            boxes_t = [t.kf.x[:4] for t in act]
            boxes_d = [d["box"] for d in high]
            cost = 1.0 - iou_matrix(boxes_t, boxes_d)
            pairs = _hungarian(cost, _thr_matrix(boxes_t, boxes_d, iou_thr))
            for i, j in pairs:
                matches.append((act[i], high[j]))
            used_t = {i for i, _ in pairs}
            used_d = {j for _, j in pairs}
            unmatched_tracks = [t for i, t in enumerate(act) if i not in used_t]
            unmatched_high = [d for j, d in enumerate(high) if j not in used_d]
        # 二阶段：低分框补遮挡（仅与一阶段未匹配 track 配）
        still_tracks = list(unmatched_tracks)
        if still_tracks and low:
            boxes_t = [t.kf.x[:4] for t in still_tracks]
            boxes_d = [d["box"] for d in low]
            cost = 1.0 - iou_matrix(boxes_t, boxes_d)
            pairs = _hungarian(cost, _thr_matrix(boxes_t, boxes_d, iou_thr))
            used_t = {i for i, _ in pairs}
            for i, j in pairs:
                matches.append((still_tracks[i], low[j]))
            still_tracks = [t for i, t in enumerate(still_tracks) if i not in used_t]
        # 三阶段：大位移重关联——IoU 完全失配时按中心距 + 同标签 + 尺寸相近重链接，
        # 避免快速运动目标被当作新 track（ID 跳变）。Hungarian 保证一对一。
        if still_tracks and unmatched_high:
            boxes_t = [t.kf.x[:4] for t in still_tracks]
            boxes_d = [d["box"] for d in unmatched_high]
            ct = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in boxes_t])
            cd = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in boxes_d])
            dist = np.linalg.norm(ct[:, None, :] - cd[None, :, :], axis=2)
            at = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes_t])
            ad = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes_d])
            cap = np.array([6.0 * max(b[2] - b[0], b[3] - b[1]) for b in boxes_t])
            ok = np.zeros_like(dist, dtype=bool)
            for i, t in enumerate(still_tracks):
                for j, d in enumerate(unmatched_high):
                    if t.label and d.get("label") and t.label != d["label"]:
                        continue
                    if not (0.3 <= ad[j] / max(1.0, at[i]) <= 3.0):
                        continue
                    if dist[i, j] <= cap[i]:
                        ok[i, j] = True
            if ok.any():
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(np.where(ok, dist, 1e9))
                used_t3, used_d3 = set(), set()
                for i, j in zip(rows, cols):
                    if ok[i, j]:
                        matches.append((still_tracks[i], unmatched_high[j]))
                        used_t3.add(int(i))
                        used_d3.add(int(j))
                still_tracks = [t for i, t in enumerate(still_tracks) if i not in used_t3]
                unmatched_high = [d for j, d in enumerate(unmatched_high) if j not in used_d3]
        lost = []
        for t in still_tracks:
            if t.lost_since is None:
                t.lost_since = int(frame_idx)
            if int(frame_idx) - t.lost_since > coast_frames:
                t.state = "lost"
                lost.append(t)
            # coast 期内保持 active 供重识别，但本帧无观测不 record
        for d in unmatched_high:
            pass  # 新 track 由调用方 add_track（需分割结果）
        self.dirty = True
        return matches, unmatched_high, lost

    def to_dict(self):
        return {"schema": "turbolabel/tracks@1", "source": dict(self.source),
                "next_id": self.next_id,
                "removed_ids": sorted(self.removed_ids),
                "tracks": [t.to_dict() for t in self.tracks]}

    @classmethod
    def from_dict(cls, d, frames_by_track=None):
        s = cls(d.get("source"))
        s.next_id = int(d.get("next_id", 1))
        s.removed_ids = {int(i) for i in d.get("removed_ids", [])}
        for td in d.get("tracks", []):
            frames = (frames_by_track or {}).get(td["id"])
            s.tracks.append(Track.from_dict(td, frames))
        s.next_id = max([s.next_id] + [t.id + 1 for t in s.tracks])
        return s