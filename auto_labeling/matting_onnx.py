# -*- coding: utf-8 -*-
"""前景抠图 / 背景去除 ONNX 推理（独立实现，纯 CPU）。

适用 RMBG-2.0 / BiRefNet 一类「整图前景掩码」模型：
- 预处理：直接拉伸到模型输入尺寸（默认 1024×1024，不做 letterbox）+
  BGR→RGB + /255 + ImageNet 均值方差归一化 + NCHW；
  这类模型（Swin 主干）内部注意力 Reshape 按固定分辨率导出，
  喂其它尺寸会触发 onnxruntime Reshape 报错，必须按声明尺寸输入。
- 后处理：单通道掩码 → 按需 sigmoid（输出已是 0~1 则跳过）→
  缩放回原图 → 阈值二值化 → 形态学去噪 → findContours →
  approxPolyDP 抽稀 → 每个显著前景连通域一条 polygon。

前后处理全部自写；conf 滑杆在本类型中语义为「掩码阈值」。
"""

import time

from .base import AutoLabelModel
from .types import AutoShape, AutoLabelingResult


class MattingOnnx(AutoLabelModel):
    class Meta:
        required_fields = ["weights"]
        widgets = ["button_run", "conf", "mask_epsilon", "preserve"]
        output_modes = {"polygon": "多边形"}
        default_output_mode = "polygon"
        interactive = False

    def __init__(self, config, on_message=None):
        super().__init__(config, on_message)
        import numpy as np
        self._np = np
        model_path = self.resolve_weight("main")
        if not model_path:
            raise FileNotFoundError("未找到模型权重文件（weights.main）")
        runtime = self.config.get("runtime", {}) or {}
        self.session = self.create_onnx_session(
            model_path, runtime.get("num_threads", 0))
        inp = self.session.get_inputs()[0]
        self._input_name = inp.name
        self._input_type = inp.type
        shape = inp.shape
        # 静态导出尺寸优先（RMBG-2.0 量化版内部按 1024 导出）；动态轴用配置值
        size = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self._input_size = int(size or self.param("input_size", 1024))
        self._output_names = [o.name for o in self.session.get_outputs()]
        self._labels = list(self.config.get("labels", []) or []) or ["foreground"]
        self._threshold = float(self.param("confidence", 0.5))
        self._mask_epsilon = float(self.param("mask_epsilon", 0.002))
        self._mean = self._np.asarray(
            self.param("normalize_mean", [0.485, 0.456, 0.406]),
            dtype=self._np.float32)
        self._std = self._np.asarray(
            self.param("normalize_std", [0.229, 0.224, 0.225]),
            dtype=self._np.float32)
        self._min_area_ratio = float(self.param("min_area_ratio", 0.0005))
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
        """本类型中 conf 语义为掩码二值化阈值。"""
        self._threshold = max(0.05, min(0.95, float(value)))

    def set_mask_epsilon(self, value):
        self._mask_epsilon = max(0.0002, min(0.02, float(value)))

    def unload(self):
        self.session = None
        self.release_session()

    # ---------- 推理 ----------
    def predict_shapes(self, image, filename=None):
        t0 = time.perf_counter()
        np = self._np
        if isinstance(image, str):
            image = self.load_cv_image(image)
        orig_h, orig_w = image.shape[:2]
        blob = self._preprocess(image)
        outputs = self.session.run(self._output_names, {self._input_name: blob})
        mask = self._to_mask(outputs[0], orig_w, orig_h)
        shapes = self._mask_shapes(mask, orig_w, orig_h)
        return AutoLabelingResult(
            shapes=shapes, replace=False,
            image_path=filename or "",
            model_id=self.config.get("id", ""),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # ---------- 内部 ----------
    def _preprocess(self, img):
        import cv2
        np = self._np
        size = self._input_size
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1]
        if self._input_type == "tensor(uint8)":
            blob = rgb.transpose(2, 0, 1)[None]
        else:
            x = rgb.astype(np.float32) / 255.0
            x = (x - self._mean) / self._std
            blob = x.transpose(2, 0, 1)[None]
        return np.ascontiguousarray(blob)

    def _to_mask(self, out, orig_w, orig_h):
        import cv2
        np = self._np
        m = np.asarray(out)
        m = np.squeeze(m)
        if m.ndim == 3:          # (C, H, W) 取首通道
            m = m[0]
        if m.ndim != 2:
            raise ValueError(f"不支持的抠图输出形状: {np.asarray(out).shape}")
        # 输出为 logits 时补 sigmoid；已含 sigmoid（0~1）则直接用
        if float(m.min()) < 0.0 or float(m.max()) > 1.0:
            m = 1.0 / (1.0 + np.exp(-m.astype(np.float32)))
        m = m.astype(np.float32)
        if m.shape[0] != orig_h or m.shape[1] != orig_w:
            m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return m

    def _mask_shapes(self, mask, orig_w, orig_h):
        import cv2
        np = self._np
        binary = (mask > self._threshold).astype(np.uint8)
        if not binary.any():
            return []
        # 形态学闭+开：填补量化模型的小空洞、去掉孤立噪点
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        min_area = max(16.0, orig_w * orig_h * self._min_area_ratio)
        score = float(mask[binary > 0].mean())
        label = str(self._labels[0])
        # 复用交互 F1/猜测模式平滑管线（contour_smooth）；mask_epsilon 映射点距缩放
        from contour_smooth import mask_to_smooth_polygons
        scale = max(0.25, min(10.0, self._mask_epsilon / 0.002))
        shapes = []
        for pts in mask_to_smooth_polygons(binary, min_area, spacing_scale=scale):
            shapes.append(AutoShape(label, pts, "polygon", score))
        return shapes