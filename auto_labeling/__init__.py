# -*- coding: utf-8 -*-
"""TurboLabel 自动标注卫星包。

采用「模型管理器 + 配置驱动 + 工作线程」架构，独立实现。

约定（与主程序一致）：
- 重依赖（numpy / cv2 / onnxruntime）一律在方法内懒导入，
  且只允许在 AutoLabelManager 的工作线程中触发，主线程绝不导入；
- 本包顶层只允许导入标准库与 PySide6.QtCore（轻量）。
"""

import os

# 模型数据默认根目录：每台电脑的当前用户目录（非公用用户），与程序目录解耦；
# 权重下载/自定义登记/内置模型目录统一落在 <当前用户>/turbolabel_data/models
DEFAULT_DATA_ROOT = os.path.join(os.path.expanduser("~"), "turbolabel_data")


def default_data_root():
    """返回实际使用的数据根目录（当前用户下的 turbolabel_data）。"""
    return DEFAULT_DATA_ROOT


def default_models_dir():
    """默认 models 根目录（数据根目录/models），缺失自动创建。
    创建失败（如无权限）时回退程序目录 models/，保证工具仍可用。"""
    d = os.path.join(default_data_root(), "models")
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except OSError:
        return os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "models"))


# 能力集合：按 model_type 判断模型具备哪些交互能力
SEG_TYPES = {"sam2"}                      # 点/框交互分割模型（F1/F3 可用）
CONF_TYPES = {"yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "matting",
              "yolo_sam2"}  # 有阈值（matting 为掩码阈值）
IOU_TYPES = {"yolo_det", "yolo_seg", "yolo_sam2"}  # 有 NMS IoU（end2end 模型运行时自动禁用）
MASK_EPSILON_TYPES = {"sam2", "yolo_seg", "matting", "yolo_sam2"}  # 掩码精细度（mask→多边形抽稀）
OUTPUT_MODE_TYPES = {"yolo_seg"}          # 可切换输出 矩形/多边形
CLASS_FILTER_TYPES = {"yolo_det", "yolo_seg", "yolo_obb", "yolo_pose",
                      "yolo_sam2"}

# 模型分组（面板下拉用）
MODEL_GROUPS = {
    "sam2": "交互分割",
    "yolo_det": "目标检测",
    "yolo_seg": "实例分割",
    "yolo_obb": "旋转框检测",
    "yolo_pose": "关键点检测",
    "matting": "前景抠图",
    "yolo_sam2": "实例分割",
}

__all__ = [
    "SEG_TYPES", "CONF_TYPES", "IOU_TYPES", "MASK_EPSILON_TYPES",
    "OUTPUT_MODE_TYPES", "CLASS_FILTER_TYPES", "MODEL_GROUPS",
    "DEFAULT_DATA_ROOT", "default_data_root", "default_models_dir",
]