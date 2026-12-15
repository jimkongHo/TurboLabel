# -*- coding: utf-8 -*-
"""自动标注结果数据类（独立实现）。

AutoShape 与 LabelMe 的 shape 字段一一对应；按已确认决策，
落盘结果与手工标注完全同构，不附加任何 AI 标记字段。
score 仅供面板内部排序/过滤使用，不写入 JSON。
"""

from dataclasses import dataclass, field


@dataclass
class AutoShape:
    """单个自动标注形状。

    shape_type 取值与 TurboLabel 画布一致：
    rectangle（2点）/ polygon（多点）/ rotaterect（4角点）/ point / linestrip。
    """
    label: str
    points: list                      # [[x, y], ...] 原图像素坐标
    shape_type: str = "polygon"
    score: float = 1.0                # 置信度（仅内部使用，不落盘）
    group_id: object = None

    def to_labelme_dict(self, image_name=""):
        """转为 LabelMe shape dict（与手标同构：flags={}、description=""）。

        附带 TurboLabel 约定的 labelNames / viewFileName 冗余字段，
        与画布 _append_shape_by_output_type 的落盘结构保持一致。
        """
        d = {
            "label": self.label,
            "labelNames": [self.label],
            "shape_type": self.shape_type,
            "points": [[float(p[0]), float(p[1])] for p in self.points],
            "group_id": self.group_id,
            "groupIdentifiers": [self.group_id],
            "flags": {},
            "description": "",
        }
        if image_name:
            d["viewFileName"] = image_name
        return d


@dataclass
class AutoLabelingResult:
    """一次推理的完整结果。"""
    shapes: list = field(default_factory=list)   # list[AutoShape]
    replace: bool = False                        # False=追加保留已有标注 True=整图替换
    image_path: str = ""
    model_id: str = ""                           # 产出该结果的模型 id（仅内部使用）
    elapsed_ms: float = 0.0                      # 推理耗时（仅内部使用）