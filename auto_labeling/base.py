# -*- coding: utf-8 -*-
"""自动标注模型基类（独立实现）。

每个模型子类通过 Meta 声明：必填配置字段、需要的面板控件、
支持的输出格式、是否交互分割模型。面板据此动态显隐控件。
"""

import os


class AutoLabelModel:
    """模型基类。子类必须实现 predict_shapes()；交互模型另需 set_marks()。"""

    class Meta:
        required_fields = []                 # model.json 必填字段
        widgets = ["button_run"]             # 面板控件声明
        output_modes = {"rectangle": "矩形"}  # 支持的输出格式
        default_output_mode = "rectangle"
        interactive = False                  # 是否点/框交互分割模型（F1/F3）

    def __init__(self, config, on_message=None):
        """config: dict（已合并模型目录信息）；on_message: 状态文字回调。"""
        self.config = dict(config or {})
        self.on_message = on_message or (lambda _s: None)
        self.model_dir = self.config.get("model_dir", "")
        self.output_mode = self.Meta.default_output_mode
        missing = [k for k in self.Meta.required_fields if k not in self.config]
        if missing:
            raise ValueError(f"模型配置缺少必填字段: {', '.join(missing)}")

    # ---------- 子类接口 ----------
    def predict_shapes(self, image, filename=None):
        """image: numpy BGR 数组或图像路径；返回 AutoLabelingResult。"""
        raise NotImplementedError

    def set_marks(self, marks):
        """交互模型：设置点/框提示（本方案中 F1/F3 画布直接驱动，预留）。"""

    def set_conf(self, value):
        """检测模型：置信度阈值。"""

    def set_iou(self, value):
        """检测模型：NMS IoU 阈值。"""

    def set_output_mode(self, mode):
        if mode in self.Meta.output_modes:
            self.output_mode = mode

    def set_filter_classes(self, names):
        """类别过滤：names 为放行的类别名列表（空=全放行）。"""

    def set_mask_epsilon(self, value):
        """掩码→多边形抽稀系数。"""

    def set_prompt_mode(self, mode):
        """组合模型：SAM2 prompt 策略（auto 候选选优 / box 纯框）；其余模型忽略。"""

    def warmup(self):
        """预热推理后端，消除首次冷启动（可选）。"""

    def unload(self):
        """释放资源。Windows 下必须释放 ONNX 会话持有的文件句柄。"""

    # ---------- 通用工具 ----------
    def resolve_weight(self, key):
        """把 weights[key] 解析为绝对路径。

        支持：绝对路径直接返回；相对文件名 → model_dir 下查找。
        不存在时返回 None（由管理器决定是否触发下载）。
        """
        weights = self.config.get("weights", {}) or {}
        raw = weights.get(key, "")
        if not raw:
            return None
        if os.path.isabs(raw):
            return raw if os.path.isfile(raw) else None
        if self.model_dir:
            p = os.path.join(self.model_dir, raw)
            if os.path.isfile(p):
                return p
        return None

    def param(self, key, default=None):
        return (self.config.get("params", {}) or {}).get(key, default)

    @staticmethod
    def create_onnx_session(path, num_threads=0):
        """创建纯 CPU 的 ONNX Runtime 会话（懒导入，只应在工作线程调用）。

        num_threads=0 → 自动取物理核心数（os.cpu_count 的一半与核心数取小，
        避免超线程争抢；最少 1）。
        """
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if num_threads and int(num_threads) > 0:
            opts.intra_op_num_threads = int(num_threads)
        else:
            logical = os.cpu_count() or 4
            opts.intra_op_num_threads = max(1, logical // 2)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # 只保留 ERROR 及以上日志：量化模型（RMBG/BiRefNet 等）会话初始化会刷出
        # 数百条 MergeShapeInfo WARNING，刷屏且拖慢启动
        opts.log_severity_level = 3
        opts.log_verbosity_level = 0
        return ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"])

    @staticmethod
    def load_cv_image(image_path):
        """Unicode 安全读图（与主程序一致：np.fromfile + imdecode）。"""
        import numpy as np
        import cv2
        data = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法读取图像: {os.path.basename(image_path)}")
        return img

    @staticmethod
    def release_session():
        """子类 unload() 中先把自身会话属性置 None，再调用本方法触发 gc，
        以释放 Windows 下 ONNX 会话持有的模型文件句柄。"""
        import gc
        gc.collect()