# -*- coding: utf-8 -*-
"""SAM2 适配器：包装主程序已有的 SAM2InteractiveModel（适配而非重写）。

主程序通过 AutoLabelManager.set_sam2_factory() 注入模型类引用，
避免卫星包反向 import 主程序（TurboLabel.py 以 __main__ 运行，
直接 import 会造成模块重复执行）。

F1 交互 / F3 预测模式的画布逻辑保持不变：它们通过
AutoLabelManager.get_loaded_sam2() 获取本适配器持有的模型实例，
embedding 缓存 / 预取线程 / close() 句柄释放全部复用原有实现。
"""

import os

from .base import AutoLabelModel
from .types import AutoLabelingResult


class SAM2Adapter(AutoLabelModel):
    class Meta:
        required_fields = ["weights"]
        # F1/F3 画布自带「平滑+自适应点距+孔洞桥接」的 mask→多边形管线，
        # 不使用 epsilon 抽稀，故不显示掩码精细度控件（该控件仅 YOLO-seg 有效）
        widgets = ["sam_hint"]
        output_modes = {"polygon": "多边形"}
        default_output_mode = "polygon"
        interactive = True

    @classmethod
    def meta_for(cls, config):
        """不实例化模型读取 UI 能力声明（供面板启动预览）。"""
        m = cls.Meta
        return {"widgets": list(m.widgets), "output_modes": dict(m.output_modes),
                "default_output_mode": m.default_output_mode,
                "interactive": bool(m.interactive)}

    def __init__(self, config, on_message=None):
        super().__init__(config, on_message)
        factory = self.config.pop("_sam2_factory", None)
        if factory is None:
            raise RuntimeError("SAM2 模型工厂未注入（需主程序调用 set_sam2_factory）")
        enc = self.resolve_weight("encoder")
        dec = self.resolve_weight("decoder")
        if not enc or not dec:
            raise FileNotFoundError("未找到 SAM2 encoder/decoder 权重文件")
        self.inner = factory(enc, dec)
        try:
            self.inner.warmup()
        except Exception:
            pass
        self._mask_epsilon = float(self.param("mask_epsilon", 0.001))

    @property
    def model_dir_abs(self):
        return os.path.normpath(self.model_dir) if self.model_dir else ""

    def set_mask_epsilon(self, value):
        self._mask_epsilon = max(0.0002, min(0.02, float(value)))

    def predict_shapes(self, image, filename=None):
        """SAM2 为交互模型：单图自动推理不适用，提示走 F1/F3。"""
        self.on_message("SAM2 为交互分割模型：请按 F1 点选分割，或 F3 悬停预测")
        return AutoLabelingResult(shapes=[], image_path=filename or "",
                                  model_id=self.config.get("id", ""))

    def unload(self):
        inner = getattr(self, "inner", None)
        if inner is not None:
            try:
                inner.close()
            except Exception:
                pass
        self.inner = None
        self.release_session()