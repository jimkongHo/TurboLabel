# -*- coding: utf-8 -*-
"""掩码→平滑多边形共享管线（与交互 F1/猜测模式输出口径一致）。

算法来源：TurboLabel 交互标注掩码确认路径（高斯模糊消阶梯 → 全点轮廓 →
Chaikin 角切割 ×2 → 环形移动平均 win=5 → 面积自适应等弧长重采样）。
TurboLabel 的 _chaikin_smooth / _smooth_closed_contour /
_resample_closed_contour / _adaptive_contour_spacing 委托本模块，
自动标注（组合分割 / 实例分割 / 前景抠图）复用同一实现，保证观感一致。

调参常量与 TurboLabel 顶部 SPACING_* / SMALL_MASK_* 同值；交互路径仍以其
顶部常量为准（委托时显式传入），本模块默认值供自动标注使用。
"""

import math

# 面积自适应点距：spacing = BASE + COEF * (sqrt(area) - REF)，clamp [MIN, MAX]
SPACING_BASE = 2.0
SIZE_COEF = 0.0225
SIZE_REF = 100.0
SPACING_MIN = 2.0
SPACING_MAX = 22.5
# 小色块贴合路径：面积 < SMALL_MASK_AREA 跳过平滑、≈1px 点距；
# 整幅 mask 像素 ≤ SMALL_MASK_TOTAL 跳过高斯模糊（防小色块被平滑缩小）
SMALL_MASK_AREA = 20.0
SMALL_MASK_TOTAL = 48
SMALL_MASK_SPACING = 1.0
MAX_VERTS = 4000


def chaikin_smooth(pts, iterations=2):
    """Chaikin 角切割平滑闭合轮廓：每条边按 1/4、3/4 切点替代顶点。"""
    import numpy as np
    pts = np.asarray(pts, dtype=np.float64)
    for _ in range(iterations):
        n = len(pts)
        if n < 3:
            break
        idx = np.arange(n)
        a = pts[idx]
        b = pts[(idx + 1) % n]
        p = 0.25 * a + 0.75 * b
        q = 0.75 * a + 0.25 * b
        out = np.empty((2 * n, 2), dtype=np.float64)
        out[0::2] = p
        out[1::2] = q
        pts = out
    return pts


def smooth_closed_contour(pts, win=5):
    """闭合轮廓环形移动平均，消除阶梯锯齿（不改变整体形状）。"""
    import numpy as np
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return pts
    k = max(1, min((win - 1) // 2, n // 2))
    ext = np.concatenate([pts[-k:], pts, pts[:k]], axis=0)
    smoothed = np.empty_like(pts)
    for d in range(pts.shape[1]):
        smoothed[:, d] = np.convolve(
            ext[:, d], np.ones(2 * k + 1) / (2 * k + 1),
            mode="same")[k:k + n]
    return smoothed


def resample_closed_contour(pts, spacing):
    """等弧长重采样闭合轮廓，返回间距约 spacing 像素的顶点（不含重复起点）。"""
    import numpy as np
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return pts
    diff = np.roll(pts, -1, axis=0) - pts
    seg = np.sqrt((diff ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return pts
    m = max(3, int(round(total / max(spacing, 0.5))))
    samples = np.linspace(0.0, total, m, endpoint=False)
    out = []
    for s in samples:
        j = int(np.searchsorted(cum, s, side="right")) - 1
        if j >= n:
            j = n - 1
        seg_len = seg[j] if seg[j] > 0 else 1.0
        t = (s - cum[j]) / seg_len
        out.append(pts[j] + (pts[(j + 1) % n] - pts[j]) * t)
    return np.array(out, dtype=np.float64)


def adaptive_contour_spacing(area, base=SPACING_BASE, coef=SIZE_COEF,
                             ref=SIZE_REF, mn=SPACING_MIN, mx=SPACING_MAX):
    """按面积自适应点距：越小越密、越大越疏（等效边长 sqrt(area)）。"""
    size = math.sqrt(max(float(area), 1.0))
    spacing = base + coef * (size - ref)
    return max(mn, min(mx, spacing))


def smooth_mask_edges(binary, small_total=SMALL_MASK_TOTAL):
    """uint8 0/1 掩码 → 轻微高斯模糊 + 50% 阈值二值化（消阶梯锯齿）。

    小面积掩码（总像素 ≤ small_total）或尺寸 <5 跳过模糊，防小色块缩小消失。
    返回 uint8 0/1。
    """
    import cv2
    import numpy as np
    b = (np.asarray(binary) > 0).astype(np.uint8) * 255
    total = int((b > 0).sum())
    if total == 0:
        return (b > 0).astype(np.uint8)
    if total <= small_total or b.shape[0] < 5 or b.shape[1] < 5:
        return (b > 0).astype(np.uint8)
    b = (cv2.GaussianBlur(b, (5, 5), 1.0) > 127).astype(np.uint8) * 255
    return (b > 0).astype(np.uint8)


def smooth_contour_points(pts, area, spacing_scale=1.0, max_verts=MAX_VERTS,
                          small_area=SMALL_MASK_AREA,
                          small_spacing=SMALL_MASK_SPACING, spacing_fn=None):
    """单条闭合轮廓：Chaikin×2 → 移动平均 → 自适应点距等弧长重采样。

    spacing_scale 缩放点距（自动标注「掩码精细度」映射：越小越密）。
    小色块（area < small_area）跳过平滑、按 small_spacing 贴合。
    """
    import numpy as np
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return pts
    if float(area) < small_area:
        return resample_closed_contour(pts, small_spacing)
    pts = chaikin_smooth(pts, iterations=2)
    pts = smooth_closed_contour(pts, win=5)
    fn = spacing_fn or adaptive_contour_spacing
    spacing = max(0.5, float(fn(float(area))) * float(spacing_scale))
    seg = np.sqrt(((pts - np.roll(pts, -1, axis=0)) ** 2).sum(axis=1))
    total = float(seg.sum())
    if total / spacing > max_verts:
        spacing = total / max_verts
    return resample_closed_contour(pts, spacing)


def mask_to_smooth_polygons(binary, min_area, spacing_scale=1.0,
                            largest_only=False, **kw):
    """uint8 0/1 掩码 → 平滑多边形列表（外环，不含孔洞；与自动标注旧语义一致）。

    流程：smooth_mask_edges → findContours(CHAIN_APPROX_NONE) → 面积过滤
    （largest_only=True 仅最大连通域）→ smooth_contour_points。
    返回 [[x, y], ...] 列表的列表；空掩码/无合格轮廓返回 []。
    """
    import cv2
    import numpy as np
    b = smooth_mask_edges(binary)
    if not b.any():
        return []
    cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    if largest_only:
        cnts = cnts[:1]
    polys = []
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < float(min_area):
            continue
        pts = smooth_contour_points(cnt.reshape(-1, 2), area,
                                    spacing_scale=spacing_scale, **kw)
        if len(pts) < 3:
            continue
        polys.append([[float(p[0]), float(p[1])] for p in pts])
    return polys