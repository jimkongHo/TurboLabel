# -*- coding: utf-8 -*-
"""YOLO 检测 + SAM2 prompt 组合分割适配器（独立实现）。

流程：YOLO 出检测框 → 每图编码一次共享 SAM2 → 逐框 prompt 取掩码
（默认 auto：框/中心点/框+中心点三候选按 SAM2 score 选优；可配置 box 纯框）
→ 最大连通域轮廓 → 多边形抽稀落标注。掩码为空时回退该检测框（矩形），保证不丢目标。

SAM2 实例由管理器注入的 `_sam2_provider` 提供：优先复用工具已加载的
SAM2（面板加载或交互标注共享实例），未加载时走交互标注的模型加载链路
（主程序 _get_shared_sam_model）。本适配器**不持有 SAM2 生命周期**，
unload 只释放自己的 YOLO 会话。
"""

import time

from .base import AutoLabelModel
from .types import AutoShape, AutoLabelingResult
from .yolo_onnx import YoloOnnx
from . import tracking


class YoloSam2Combo(AutoLabelModel):
    class Meta:
        required_fields = ["weights"]
        widgets = ["button_run", "conf", "iou", "class_filter", "preserve",
                   "mask_epsilon", "prompt_mode"]
        output_modes = {"polygon": "多边形"}
        default_output_mode = "polygon"
        interactive = False

    def __init__(self, config, on_message=None):
        super().__init__(config, on_message)
        provider = self.config.pop("_sam2_provider", None)
        if provider is None:
            raise RuntimeError("组合模型缺少 SAM2 提供者（需主程序注入 set_sam2_provider）")
        sam = provider()
        if sam is None:
            raise RuntimeError(
                "未找到可用 SAM2 模型：请先按 F1 加载交互 SAM2，"
                "或在面板选择 SAM2 模型后重试组合模型")
        self._sam2 = sam
        self._sam2_provider = provider
        det_cfg = dict(self.config)
        det_cfg["model_type"] = "yolo_det"
        self._yolo = YoloOnnx(det_cfg, on_message=on_message)
        self._mask_epsilon = float(self.param("mask_epsilon", 0.002))
        self._min_area_ratio = float(self.param("min_area_ratio", 0.0005))
        self._prompt_mode = self._norm_prompt_mode(self.param("prompt_mode", "auto"))
        self.output_mode = "polygon"

    @classmethod
    def meta_for(cls, config):
        """不实例化模型读取 UI 能力声明（供面板启动预览）。"""
        m = cls.Meta
        return {"widgets": list(m.widgets), "output_modes": dict(m.output_modes),
                "default_output_mode": m.default_output_mode,
                "interactive": bool(m.interactive)}

    # ---------- 参数接口 ----------
    def set_conf(self, value):
        self._yolo.set_conf(value)

    def set_iou(self, value):
        self._yolo.set_iou(value)

    def set_filter_classes(self, names):
        self._yolo.set_filter_classes(names)

    def set_mask_epsilon(self, value):
        self._mask_epsilon = max(0.0002, min(0.02, float(value)))

    @staticmethod
    def _norm_prompt_mode(value):
        return "box" if str(value) == "box" else "auto"

    def set_prompt_mode(self, mode):
        """auto=框/中心点/框+中心点三候选按 SAM2 score 选优；box=纯框（回退）。"""
        self._prompt_mode = self._norm_prompt_mode(mode)

    def set_output_mode(self, mode):
        if mode in self.Meta.output_modes:
            self.output_mode = mode

    def unload(self):
        # 只释放 YOLO 会话；SAM2 为共享实例，生命周期归管理器/主程序
        try:
            self._yolo.unload()
        except Exception:
            pass
        self._sam2 = None
        self._sam2_provider = None

    # ---------- 推理 ----------
    def predict_shapes(self, image, filename=None):
        t0 = time.perf_counter()
        # 每次推理前重新解析：SAM2 被换模/释放后自动取到新实例，不持有过期会话
        sam = self._sam2_provider() if self._sam2_provider else self._sam2
        if sam is None:
            raise RuntimeError(
                "未找到可用 SAM2 模型：请先按 F1 加载交互 SAM2，"
                "或在面板选择 SAM2 模型后重试组合模型")
        if isinstance(image, str):
            image = self.load_cv_image(image)
        det = self._yolo.predict_shapes(image, filename)
        boxes = [s for s in det.shapes if s.shape_type == "rectangle"]
        shapes = []
        if boxes:
            embedding = sam.encode(image)
            orig_h, orig_w = image.shape[:2]
            for s in boxes:
                (x1, y1), (x2, y2) = s.points
                poly = self._prompt_polygon(sam, embedding, (x1, y1, x2, y2),
                                            orig_w, orig_h)
                if poly is not None:
                    shapes.append(AutoShape(
                        label=s.label, points=poly,
                        shape_type="polygon", score=s.score))
                else:
                    # 掩码确为空（含放宽重试）：回退检测框保证不丢目标（不写额外字段）
                    shapes.append(s)
        return AutoLabelingResult(
            shapes=shapes, replace=False,
            image_path=filename or "",
            model_id=self.config.get("id", ""),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # ---------- 内部 ----------
    def _prompt_polygon(self, sam, embedding, box, orig_w, orig_h, area_guard=False):
        """SAM2 prompt 掩码 → 最大连通域多边形（与抠图管线同抽稀口径）。

        auto：框 / 中心点 / 框+中心点 三候选各自解码，按 SAM2 自估 IoU score
        选优（相当于让模型自置信度代替 guess 模式里人眼挑预览；真实图对照
        实验 7/7 框挑中目检正确结果，而纯点/点集并集存在背景泄漏失败模式）。
        score 并列时优先框（候选顺序在前）。box：纯框 prompt（回退配置）。
        area_guard=True（跟踪单目标/走帧跟随口径）时选优带面积比偏好：掩码 bbox 与
        prompt 框面积比出带宽（大目标 [0.25,4]，小目标放宽 [0.1,6]）的候选（碎片/泄漏）
        不参选，无合格候选才回退纯 score；
        默认 False 保留纯 score 语义（点候选高分选局部掩码是 auto/交互的设计行为）。

        两级重试：常规级失败（掩码空/多边形被面积阈值丢弃）后进入放宽级——
        跳过开运算（保细颈/细杆结构）、候选追加外扩 15% 框（给 SAM2 上下文）、
        面积阈值下限放宽；仍失败才返回 None 由调用方回退检测框。
        """
        x1, y1, x2, y2 = (float(v) for v in box)
        import numpy as np
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = x2 - x1, y2 - y1
        box_area = max(1.0, bw * bh)
        # 小盒 base prompt 给最小绝对余量（原始紧框对 17px 盒上下文不足，易碎/泄漏）；
        # 大盒保持原始紧框（真实图对照实验验证过的候选集不变）
        if box_area < tracking.SMALL_AREA:
            mx, my = max(bw * 0.15, 3.0), max(bh * 0.15, 3.0)
            boxpts = [(max(0.0, x1 - mx), max(0.0, y1 - my), 2),
                      (min(float(orig_w), x2 + mx), min(float(orig_h), y2 + my), 3)]
        else:
            boxpts = [(x1, y1, 2), (x2, y2, 3)]
        cands = [boxpts]
        if self._prompt_mode == "auto":
            cands += [[(cx, cy, 1)], boxpts + [(cx, cy, 1)]]
        pad_x, pad_y = bw * 0.15, bh * 0.15
        padded = [(max(0.0, x1 - pad_x), max(0.0, y1 - pad_y), 2),
                  (min(float(orig_w), x2 + pad_x), min(float(orig_h), y2 + pad_y), 3)]
        for relaxed in (False, True):
            use_cands = cands + ([padded, padded + [(cx, cy, 1)]] if relaxed else [])
            best, best_score = None, -1.0
            best_ok, best_ok_score = None, -1.0
            for pts in use_cands:
                masks, score = sam.predict_masks_with_score(embedding, pts)
                binary = self._binary(masks, skip_open=relaxed)
                if binary is None or not binary.any():
                    continue
                if score > best_score:
                    best, best_score = binary, score
                # 面积比偏好（仅跟踪口径）：掩码 bbox 与 prompt 框面积比出 [0.25,4]
                # 的候选（碎片/全图泄漏）不参与选优，避免高分碎片掩码赢过完整目标
                if area_guard:
                    ys, xs = np.nonzero(binary)
                    ba = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
                    lo, hi = tracking.area_ratio_bounds(box_area)
                    if lo <= ba / box_area <= hi and score > best_ok_score:
                        best_ok, best_ok_score = binary, score
            pick = best_ok if best_ok is not None else best
            if pick is None:
                continue
            poly = self._polygon_from_binary(pick, orig_w, orig_h, box_area)
            if poly is not None:
                return poly
        return None

    @staticmethod
    def _binary(masks, skip_open=False):
        """SAM2 解码 logits → 二值掩码 + 闭运算去噪（空/非法返回 None）。
        skip_open=True 跳过开运算：3×3 开运算会擦除 1~2px 宽的细颈/细杆结构。"""
        import cv2
        import numpy as np
        if masks is None:
            return None
        m = np.squeeze(np.asarray(masks))
        if m.ndim != 2:
            return None
        binary = (m > 0.0).astype(np.uint8)  # SAM2 解码输出为 logits
        if not binary.any():
            return None
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        if not skip_open:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return binary

    def _polygon_from_binary(self, binary, orig_w, orig_h, box_area=None):
        """uint8 0/1 掩码 → 平滑多边形（最大连通域）。

        复用交互 F1/猜测模式的平滑管线（contour_smooth）：高斯消阶梯 →
        Chaikin×2 → 环形移动平均 → 面积自适应等弧长重采样。
        「掩码精细度」mask_epsilon 映射为点距缩放（默认 0.002 = 交互同口径）。

        面积阈值取「整图比例阈值」与「检测框面积 25%」的较小者：小目标掩码
        不再被整图阈值误杀（14×15 花瓶实测被 136px 整图阈值丢弃→回退框），
        大目标仍受整图阈值约束抑制背景噪声碎片。
        """
        from contour_smooth import mask_to_smooth_polygons
        img_thr = orig_w * orig_h * self._min_area_ratio
        thr = img_thr if box_area is None else min(img_thr, box_area * 0.25)
        min_area = max(8.0, thr)
        scale = max(0.25, min(10.0, self._mask_epsilon / 0.002))
        polys = mask_to_smooth_polygons(binary, min_area,
                                        spacing_scale=scale, largest_only=True)
        return polys[0] if polys else None