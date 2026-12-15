# -*- coding: utf-8 -*-
"""模型注册表：model_type → 模型类的懒加载工厂（独立实现）。

新增模型类型时在此追加分支；对应模块只在首次用到时导入。
"""


def get_model_class(model_type):
    if model_type == "sam2":
        from .sam2_adapter import SAM2Adapter
        return SAM2Adapter
    if model_type in ("yolo_det", "yolo_seg", "yolo_obb", "yolo_pose"):
        from .yolo_onnx import YoloOnnx
        return YoloOnnx
    if model_type == "matting":
        from .matting_onnx import MattingOnnx
        return MattingOnnx
    if model_type == "yolo_sam2":
        from .yolo_sam2 import YoloSam2Combo
        return YoloSam2Combo
    raise ValueError(f"未知模型类型: {model_type}")


def supported_types():
    return ("sam2", "yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "matting",
            "yolo_sam2")


def ui_meta(cfg):
    """按配置读取 UI 能力声明：不实例化模型、不触发重依赖导入。

    供面板在「上次模型待加载」时预览控件布局（启动即完整面板）。
    """
    empty = {"widgets": [], "output_modes": {},
             "default_output_mode": "", "interactive": False}
    try:
        cls = get_model_class((cfg or {}).get("model_type"))
    except Exception:
        return empty
    if hasattr(cls, "meta_for"):
        return cls.meta_for(cfg or {})
    m = cls.Meta
    return {"widgets": list(m.widgets), "output_modes": dict(m.output_modes),
            "default_output_mode": m.default_output_mode,
            "interactive": bool(m.interactive)}