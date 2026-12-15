# -*- coding: utf-8 -*-
"""YOLO 系列 ONNX 推理（独立实现，纯 CPU）。

覆盖 YOLOv5 / YOLOv8 / YOLO11 / YOLO26 的 det / seg / obb 任务：
- 预处理：letterbox + BGR→RGB + /255 + NCHW；输入 dtype 按会话声明自适应
  （float32 / float16 / uint8，兼容 FP16 导出模型）；
- 后处理自适应三种输出布局（配置 layout 可显式声明）：
  * YOLOv5（含 objectness）：(N, 5+nc(+32))，得分 = obj × 类别概率 + numpy NMS；
  * 需 NMS（YOLOv8/11 等）：(4+nc(+32), N)，转置后 xywh→xyxy + numpy NMS；
  * end2end（YOLO26 等）：(N, 6(+32))，已含 x1y1x2y2scorecls，仅过滤；
- seg：32 维掩码系数 × 原型掩码 → sigmoid → 按框裁剪 → 阈值 →
  findContours → approxPolyDP 抽稀 → polygon（可切换输出 rectangle）。

- obb：end2end (N, 7) = cxcywh + 置信度 + 类别 + 角度；原始布局 (4+nc+1, N) 末列为角度，
  角度制 NMS 用旋转框概率 IoU；中心/宽高/角度 → 四角点 → rotaterect（8 控制点，
  与画布手绘旋转矩形同构），可切换输出 矩形 / 多边形。

前后处理全部自写，不依赖 ultralytics（AGPL）代码。
pose 任务预留注册位，后续版本实现。
"""

import os
import time

from .base import AutoLabelModel
from .types import AutoShape, AutoLabelingResult


def sam2_encoder_hint(output_shapes, output_names=None):
    """识别「误把 SAM2 encoder 当 YOLO 权重」：返回引导文案，否则 None。

    判据：输出名含 embed（image_embeddings 等），或输出形状命中 SAM2
    encoder 特征签名 (1,32,256,256) / (1,256,64,64)。YOLO det (1,84,8400)
    与 seg 原型 (1,32,160,160) 均不命中，不误报。
    """
    names = [str(n).lower() for n in (output_names or [])]
    if any("embed" in n for n in names):
        return ("该文件输出含 image_embeddings，是 SAM2 encoder 而非 YOLO 权重："
                "请把任务类型改为「SAM2 交互分割」，并分别填写 encoder/decoder 路径")
    for shp in output_shapes or []:
        if len(shp) == 4 and shp[0] == 1 and all(
                isinstance(v, int) for v in shp[1:]):
            c, h, w = shp[1], shp[2], shp[3]
            if (c == 32 and h == 256 and w == 256) or (
                    c == 256 and h == 64 and w == 64):
                return ("该文件输出形状符合 SAM2 encoder 特征而非 YOLO 权重："
                        "请把任务类型改为「SAM2 交互分割」，并分别填写 encoder/decoder 路径")
    return None


def labels_from_metadata(custom_metadata_map):
    """从 ONNX 元数据 names 读取类别表（ultralytics v5/v8/11/26 导出均内嵌）。

    兼容 "{0: 'person', ...}" 字典字面量与 JSON 列表两种写法；无/解析失败返回 []。
    """
    raw = (custom_metadata_map or {}).get("names", "")
    if not raw:
        return []
    import ast
    import json
    obj = None
    try:
        obj = ast.literal_eval(raw)
    except Exception:
        try:
            obj = json.loads(raw)
        except Exception:
            return []
    if isinstance(obj, dict):
        try:
            return [str(obj[k]) for k in sorted(obj, key=lambda x: int(x))]
        except Exception:
            return [str(v) for v in obj.values()]
    if isinstance(obj, (list, tuple)):
        return [str(v) for v in obj]
    return []


class YoloOnnx(AutoLabelModel):
    class Meta:
        required_fields = ["weights", "labels"]
        widgets = ["button_run", "conf", "iou", "class_filter", "preserve"]
        output_modes = {"rectangle": "矩形"}
        default_output_mode = "rectangle"
        interactive = False

    def __init__(self, config, on_message=None):
        super().__init__(config, on_message)
        import numpy as np
        self._np = np
        self._task = {"yolo_det": "det", "yolo_seg": "seg",
                      "yolo_obb": "obb", "yolo_pose": "pose"}.get(
                          self.config.get("model_type"), "det")
        if self._task == "pose":
            raise ValueError("关键点任务将在后续版本支持，当前请用检测或分割模型")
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
        size = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self._input_size = int(size or self.param("input_size", 640))
        self._output_names = [o.name for o in self.session.get_outputs()]
        self._labels = list(self.config.get("labels", []) or [])
        if not self._labels:
            # 配置未写类别表（如 ONNX 直选模式）：回退读模型元数据 names
            self._labels = labels_from_metadata(
                self.session.get_modelmeta().custom_metadata_map)
        self._enabled_labels = list(self.config.get("enabled_labels", []) or [])
        # 输出布局显式声明（yolov5 / yolov8 / end2end），留空按形状+类别数自适应
        self._layout_cfg = str(self.config.get("layout", "") or "").lower()
        self._conf = float(self.param("confidence", 0.25))
        self._iou = float(self.param("nms_iou", 0.45))
        self._mask_epsilon = float(self.param("mask_epsilon", 0.002))
        self._max_det = int(self.param("max_det", 300))
        # end2end：配置显式声明优先；否则推理时按输出形状自适应
        self._end2end_cfg = self.config.get("end2end", None)
        self._is_end2end = bool(self._end2end_cfg)
        if self._task == "seg":
            self.output_modes = {"polygon": "多边形", "rectangle": "矩形"}
            self.output_mode = "polygon"
        elif self._task == "obb":
            self.output_modes = {"rotaterect": "旋转矩形",
                                 "rectangle": "矩形", "polygon": "多边形"}
            self.output_mode = "rotaterect"
        ui = self.meta_for(self.config)
        self.Meta = type("Meta", (self.Meta,), {})  # 实例级副本，避免污染类属性
        self.Meta.widgets = list(ui["widgets"])
        self.Meta.output_modes = dict(ui["output_modes"])
        self.Meta.default_output_mode = ui["default_output_mode"]

    @classmethod
    def meta_for(cls, config):
        """不实例化模型读取 UI 能力声明（供面板启动预览，与 __init__ 同源）。"""
        cfg = config or {}
        task = {"yolo_det": "det", "yolo_seg": "seg",
                "yolo_obb": "obb", "yolo_pose": "pose"}.get(
                    cfg.get("model_type"), "det")
        widgets = list(cls.Meta.widgets)
        modes = dict(cls.Meta.output_modes)
        default = cls.Meta.default_output_mode
        if task == "seg":
            modes = {"polygon": "多边形", "rectangle": "矩形"}
            default = "polygon"
            widgets += ["output_mode", "mask_epsilon"]
        elif task == "obb":
            modes = {"rotaterect": "旋转矩形", "rectangle": "矩形",
                     "polygon": "多边形"}
            default = "rotaterect"
            widgets += ["output_mode"]
        if cfg.get("end2end"):
            widgets = [w for w in widgets if w != "iou"]
        return {"widgets": widgets, "output_modes": modes,
                "default_output_mode": default, "interactive": False}

    # ---------- 参数接口 ----------
    def set_conf(self, value):
        self._conf = max(0.01, min(0.99, float(value)))

    def set_iou(self, value):
        self._iou = max(0.05, min(0.95, float(value)))

    def set_mask_epsilon(self, value):
        self._mask_epsilon = max(0.0002, min(0.02, float(value)))

    def set_filter_classes(self, names):
        self._enabled_labels = list(names or [])

    def has_label(self, name):
        """类别兼容查询：标签在模型类别表且未被类别过滤排除。

        跟踪矩形快路用它判定「该 track 能否靠本检测器跟」：模型外标签
        （如工业场景自定义标签）检测器永远出不了同标签框，快路走不通，
        须退 SAM2 box prompt 兜底（类别无关）。
        """
        name = str(name or "")
        if not name or name not in self._labels:
            return False
        return not self._enabled_labels or name in self._enabled_labels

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
        blob, ratio, pad_w, pad_h, nh, nw = self._letterbox(image, self._input_size)
        outputs = self.session.run(self._output_names, {self._input_name: blob})
        if self._task == "obb":
            rboxes = self._parse_obb_outputs(outputs)
            shapes = (self._obb_shapes(rboxes, ratio, pad_w, pad_h, orig_w, orig_h)
                      if rboxes is not None else [])
        else:
            dets, coeffs = self._parse_outputs(outputs)
            shapes = []
            if dets is not None and len(dets) > 0:
                if self._task == "seg" and coeffs is not None and len(outputs) > 1:
                    shapes = self._seg_shapes(
                        outputs[1], dets, coeffs, ratio, pad_w, pad_h,
                        nh, nw, orig_w, orig_h)
                else:
                    for x1, y1, x2, y2, score, cls_id in dets:
                        bx1, by1, bx2, by2 = self._restore_box(
                            (x1, y1, x2, y2), ratio, pad_w, pad_h, orig_w, orig_h)
                        label = self._label_name(int(cls_id))
                        shapes.append(AutoShape(
                            label=label,
                            points=[[bx1, by1], [bx2, by2]],
                            shape_type="rectangle",
                            score=float(score)))
        shapes.sort(key=lambda s: s.score, reverse=True)
        return AutoLabelingResult(
            shapes=shapes, replace=False,
            image_path=filename or "",
            model_id=self.config.get("id", ""),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # ---------- 内部 ----------
    def _label_name(self, cls_id):
        if 0 <= cls_id < len(self._labels):
            return str(self._labels[cls_id])
        return str(cls_id)

    def _allowed_classes(self):
        if not self._enabled_labels:
            return None
        return {i for i, name in enumerate(self._labels)
                if name in self._enabled_labels}

    def _letterbox(self, img, size):
        import cv2
        np = self._np
        h, w = img.shape[:2]
        r = min(size / h, size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_w = (size - nw) // 2
        pad_h = (size - nh) // 2
        canvas[pad_h:pad_h + nh, pad_w:pad_w + nw] = resized
        rgb = canvas[:, :, ::-1]
        if self._input_type == "tensor(uint8)":
            blob = rgb.transpose(2, 0, 1)[None]
        elif self._input_type == "tensor(float16)":
            # FP16 导出模型：按会话输入 dtype 喂 float16（ORT 严格校验输入类型）
            blob = (rgb.astype(np.float32) / 255.0).astype(np.float16)
            blob = blob.transpose(2, 0, 1)[None]
        else:
            blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(blob), r, pad_w, pad_h, nh, nw

    def _parse_outputs(self, outputs):
        """统一解析为 dets(N,6: x1y1x2y2scorecls，输入图坐标) 与 coeffs(N,32)。

        支持三种输出布局（配置 layout 显式声明优先，否则自适应）：
        - yolov8/11：(4+nc[+32], N)，无 objectness；
        - yolov5：(N, 5+nc[+32])，第 5 列为 objectness，得分 = obj × 类别概率；
        - end2end：(N, 6[+32])，已含 x1y1x2y2scorecls，仅过滤。
        """
        np = self._np
        out0 = outputs[0]
        arr = np.squeeze(out0, axis=0) if out0.ndim == 3 else out0
        if arr.ndim != 2:
            raise ValueError(f"不支持的输出形状: {out0.shape}")
        # FP16 输出统一升 float32：NMS/ sigmoid 等数值运算更稳
        arr = arr.astype(np.float32)
        # 布局判定：配置优先；否则按「类别数 + 形状」自适应
        nc_cfg = len(self._labels)
        layout = self._layout_cfg
        if not layout:
            if self._end2end_cfg is not None:
                layout = "end2end" if self._end2end_cfg else "yolov8"
            elif (arr.shape[1] == 5 + nc_cfg and nc_cfg > 0
                  and arr.shape[0] > arr.shape[1]):
                layout = "yolov5"
            elif arr.shape[0] == 4 + nc_cfg and arr.shape[1] > arr.shape[0]:
                layout = "yolov8"
            elif arr.shape[1] in (6, 6 + 32) and arr.shape[0] > arr.shape[1]:
                layout = "end2end"
            elif arr.shape[0] > arr.shape[1]:
                layout = "end2end"      # 旧版兜底启发式
            else:
                layout = "yolov8"
        end2end = (layout == "end2end")
        self._is_end2end = end2end
        allowed = self._allowed_classes()
        if end2end:
            # (N, F)：x1,y1,x2,y2,score,cls[,coeffs...]
            rows = arr
            keep = rows[:, 4] >= self._conf
            rows = rows[keep]
            if allowed is not None and len(rows):
                rows = rows[np.isin(rows[:, 5].astype(int), list(allowed))]
            if len(rows) == 0:
                return None, None
            order = rows[:, 4].argsort()[::-1][:self._max_det]
            rows = rows[order]
            dets = rows[:, :6].copy()
            coeffs = rows[:, 6:] if rows.shape[1] > 6 else None
        else:
            # 原始布局：yolov5 为 (N, 5+nc[+32])（含 objectness），
            # yolov8/11 为 (4+nc[+32], N) 需转置；cx,cy,w,h + 得分 [+coeffs...]
            has_obj = (layout == "yolov5")
            preds = arr if has_obj else arr.T
            base = 5 if has_obj else 4
            nc = len(self._labels)
            if preds.shape[1] < base + nc:
                nc = preds.shape[1] - base  # 容错：类别数以输出为准
            boxes = preds[:, :4]
            scores_all = preds[:, base:base + nc]
            cls_ids = scores_all.argmax(axis=1)
            scores = scores_all[np.arange(len(preds)), cls_ids]
            if has_obj:
                scores = scores * preds[:, 4]   # YOLOv5：obj × 类别概率
            keep = scores >= self._conf
            if allowed is not None:
                keep &= np.isin(cls_ids, list(allowed))
            boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]
            if len(boxes) == 0:
                return None, None
            # xywh → xyxy（输入图坐标）
            xyxy = np.empty_like(boxes)
            xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
            xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
            xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
            xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
            keep_idx = self._nms(xyxy, scores, cls_ids, self._iou)
            keep_idx = keep_idx[:self._max_det]
            dets = np.column_stack([
                xyxy[keep_idx], scores[keep_idx], cls_ids[keep_idx]])
            coeffs = (preds[keep][:, base + nc:][keep_idx]
                      if preds.shape[1] > base + nc else None)
        # dets 统一保留输入图（letterbox）坐标：seg 掩码裁剪需要；
        # 矩形输出与 seg 的框还原均通过 _restore_box 换算回原图坐标。
        return dets, coeffs

    def _parse_obb_outputs(self, outputs):
        """解析 OBB 输出为 (N, 7)：cx, cy, w, h, score, cls, angle（输入图坐标，弧度）。

        - end2end（YOLO26 导出，实测 (1, 300, 7)）：cxcywh + score + cls + angle，
          已含 NMS，仅过滤；
        - 原始布局（YOLOv8/11/26 非 end2end 导出）：(4+nc+1, N)，末列为角度，
          按类别取最高分后做旋转框 NMS。
        """
        np = self._np
        out0 = outputs[0]
        arr = np.squeeze(out0, axis=0) if out0.ndim == 3 else out0
        if arr.ndim != 2:
            raise ValueError(f"不支持的 OBB 输出形状: {out0.shape}")
        arr = arr.astype(np.float32)
        nc = len(self._labels)
        is_e2e = (self._end2end_cfg is True or self._layout_cfg == "end2end"
                  or (not self._end2end_cfg and not self._layout_cfg
                      and arr.shape[0] > arr.shape[1]))
        self._is_end2end = bool(is_e2e)
        allowed = self._allowed_classes()
        if is_e2e:
            if arr.shape[1] < 7:
                raise ValueError(f"OBB end2end 输出应为 (N, 7)，实际: {out0.shape}")
            rows = arr[arr[:, 4] >= self._conf]
            if allowed is not None and len(rows):
                rows = rows[np.isin(rows[:, 5].astype(int), list(allowed))]
            if len(rows) == 0:
                return None
            rows = rows[np.argsort(-rows[:, 4])][:self._max_det]
            return rows[:, :7].copy()
        preds = arr.T if arr.shape[0] <= arr.shape[1] else arr
        if preds.shape[1] != 5 + nc or nc < 1:
            raise ValueError(
                f"OBB 原始输出应为 (4+类别数+1, N)，实际: {out0.shape}，类别数: {nc}")
        scores_all = preds[:, 4:4 + nc]
        cls_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(preds)), cls_ids]
        keep = scores >= self._conf
        if allowed is not None:
            keep &= np.isin(cls_ids, list(allowed))
        boxes = np.column_stack([preds[:, :4], preds[:, -1]])[keep]
        scores, cls_ids = scores[keep], cls_ids[keep]
        if len(boxes) == 0:
            return None
        keep_idx = self._rotated_nms(boxes, scores, cls_ids, self._iou)
        keep_idx = keep_idx[:self._max_det]
        return np.column_stack([boxes[keep_idx, :4], scores[keep_idx],
                                cls_ids[keep_idx], boxes[keep_idx, 4]])

    def _rotated_nms(self, boxes, scores, cls_ids, iou_thr):
        """旋转框 NMS：把 (cx, cy, w, h, θ) 看作二维高斯分布，用 Bhattacharyya 系数
        度量重叠（概率 IoU），按类别区分避免跨类抑制。返回保留索引（得分降序）。"""
        np = self._np
        if len(boxes) == 0:
            return np.array([], dtype=int)
        # 协方差 Σ = R·diag((w/2)², (h/2)²)·Rᵀ，按二倍角展开
        half = np.maximum(boxes[:, 2:4], 1e-3) / 2.0
        a = (half ** 2).sum(axis=1) / 2.0
        d = (half[:, 0] ** 2 - half[:, 1] ** 2) / 2.0
        cos, sin = np.cos(2 * boxes[:, 4]), np.sin(2 * boxes[:, 4])
        s11, s22, s12 = a + d * cos, a - d * cos, d * sin
        det1 = s11 * s22 - s12 ** 2
        order = np.argsort(-scores)
        keep = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            same = cls_ids[rest] == cls_ids[i]
            ov = np.zeros(len(rest), dtype=np.float64)
            idx = np.nonzero(same)[0]
            if idx.size:
                j = rest[idx]
                dx = boxes[j, 0] - boxes[i, 0]
                dy = boxes[j, 1] - boxes[i, 1]
                a11 = (s11[i] + s11[j]) / 2.0
                a22 = (s22[i] + s22[j]) / 2.0
                a12 = (s12[i] + s12[j]) / 2.0
                det = a11 * a22 - a12 ** 2 + 1e-9
                # 1/8·ΔμᵀΣ⁻¹Δμ + 1/2·ln(detΣ / √(detΣ₁·detΣ₂))
                q = (dx * (a22 * dx - a12 * dy)
                     + dy * (-a12 * dx + a11 * dy)) / det
                bd = 0.125 * q + 0.5 * np.log(
                    det / np.sqrt(np.maximum(det1[i] * det1[j], 1e-12)))
                ov[idx] = np.exp(-bd)
            order = rest[ov <= iou_thr]
        return np.array(keep, dtype=int)

    def _obb_shapes(self, rboxes, ratio, pad_w, pad_h, orig_w, orig_h):
        """旋转框 → 标注形状（默认 rotaterect，可切 矩形 / 多边形）。"""
        np = self._np
        cx = (rboxes[:, 0] - pad_w) / ratio
        cy = (rboxes[:, 1] - pad_h) / ratio
        w = rboxes[:, 2] / ratio
        h = rboxes[:, 3] / ratio
        theta = rboxes[:, 6]
        cos, sin = np.cos(theta), np.sin(theta)
        # 两条半轴向量（与 ultralytics xyxyxyxy 同构的四角点顺序）
        v1 = np.column_stack([w / 2 * cos, w / 2 * sin])
        v2 = np.column_stack([-h / 2 * sin, h / 2 * cos])
        center = np.column_stack([cx, cy])
        shapes = []
        for i in range(len(rboxes)):
            if w[i] < 2 or h[i] < 2:
                continue
            # 角点按画布顺序排列：首边 c0→c2 沿 w 轴（角度 θ），使旋转矩形的
            # 角度与模型输出一致；四角点仍为中心 ± v1 ± v2 的循环序
            c0 = center[i] + v1[i] + v2[i]
            c2 = center[i] - v1[i] + v2[i]
            c4 = center[i] - v1[i] - v2[i]
            c6 = center[i] + v1[i] - v2[i]
            corners = np.array([c0, c2, c4, c6])
            if (corners[:, 0].max() < 0 or corners[:, 1].max() < 0
                    or corners[:, 0].min() > orig_w
                    or corners[:, 1].min() > orig_h):
                continue     # 完全落在图外
            label = self._label_name(int(rboxes[i, 5]))
            score = float(rboxes[i, 4])
            if self.output_mode == "rectangle":
                lo = corners.min(axis=0)
                hi = corners.max(axis=0)
                pts = [[float(max(0.0, min(lo[0], orig_w))),
                        float(max(0.0, min(lo[1], orig_h)))],
                       [float(max(0.0, min(hi[0], orig_w))),
                        float(max(0.0, min(hi[1], orig_h)))]]
                shapes.append(AutoShape(label, pts, "rectangle", score))
            elif self.output_mode == "polygon":
                shapes.append(AutoShape(
                    label, [[float(p[0]), float(p[1])] for p in corners],
                    "polygon", score))
            else:
                # 与画布手绘旋转矩形同构：0/2/4/6 为四角点，1/3/5/7 为四边中点
                pts = []
                for a, b in ((c0, c2), (c2, c4), (c4, c6), (c6, c0)):
                    pts.append([float(a[0]), float(a[1])])
                    pts.append([float((a[0] + b[0]) / 2.0),
                                float((a[1] + b[1]) / 2.0)])
                shapes.append(AutoShape(label, pts, "rotaterect", score))
        return shapes

    @staticmethod
    def _nms(boxes, scores, cls_ids, iou_thr):
        """numpy 手写 NMS（按类别偏移避免跨类抑制）。返回保留索引。"""
        import numpy as np
        if len(boxes) == 0:
            return np.array([], dtype=int)
        offset = cls_ids.astype(np.float32) * (boxes.max() + 1.0)
        b = boxes + offset[:, None]
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
            order = rest[iou <= iou_thr]
        return np.array(keep, dtype=int)

    def _restore_box(self, box, ratio, pad_w, pad_h, orig_w, orig_h):
        x1, y1, x2, y2 = box
        x1 = (x1 - pad_w) / ratio
        y1 = (y1 - pad_h) / ratio
        x2 = (x2 - pad_w) / ratio
        y2 = (y2 - pad_h) / ratio
        x1 = max(0.0, min(float(orig_w - 1), x1))
        y1 = max(0.0, min(float(orig_h - 1), y1))
        x2 = max(0.0, min(float(orig_w), x2))
        y2 = max(0.0, min(float(orig_h), y2))
        return x1, y1, x2, y2

    def _seg_shapes(self, proto_out, dets, coeffs, ratio, pad_w, pad_h,
                    nh, nw, orig_w, orig_h):
        import cv2
        np = self._np
        protos = np.squeeze(proto_out, axis=0)  # (32, mh, mw)
        if protos.ndim != 3:
            return []
        nm, mh, mw = protos.shape
        if coeffs.shape[1] != nm:
            return []
        size = self._input_size
        masks = 1.0 / (1.0 + np.exp(
            -(coeffs @ protos.reshape(nm, -1))))
        masks = masks.reshape(-1, mh, mw).astype(np.float32)
        sx, sy = mw / size, mh / size
        shapes = []
        for i, (x1, y1, x2, y2, score, cls_id) in enumerate(dets):
            bx1, by1, bx2, by2 = self._restore_box(
                (x1, y1, x2, y2), ratio, pad_w, pad_h, orig_w, orig_h)
            label = self._label_name(int(cls_id))
            if self.output_mode == "rectangle" or bx2 - bx1 < 2 or by2 - by1 < 2:
                shapes.append(AutoShape(label, [[bx1, by1], [bx2, by2]],
                                        "rectangle", float(score)))
                continue
            m = masks[i].copy()
            # 在原型尺度上按框裁剪（框外清零）
            px1 = max(0, int(np.floor(x1 * sx)))
            py1 = max(0, int(np.floor(y1 * sy)))
            px2 = min(mw, int(np.ceil(x2 * sx)))
            py2 = min(mh, int(np.ceil(y2 * sy)))
            if px2 <= px1 or py2 <= py1:
                shapes.append(AutoShape(label, [[bx1, by1], [bx2, by2]],
                                        "rectangle", float(score)))
                continue
            m[:py1, :] = 0
            m[py2:, :] = 0
            m[:, :px1] = 0
            m[:, px2:] = 0
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)
            binary = (m > 0.5).astype(np.uint8)
            # 去掉 letterbox 填充区，再缩放回原图尺寸
            binary = binary[pad_h:pad_h + nh, pad_w:pad_w + nw]
            if binary.size == 0:
                continue
            binary = cv2.resize(binary, (orig_w, orig_h),
                                interpolation=cv2.INTER_NEAREST)
            # 复用交互 F1/猜测模式平滑管线（contour_smooth）；mask_epsilon 映射点距缩放
            from contour_smooth import mask_to_smooth_polygons
            scale = max(0.25, min(10.0, self._mask_epsilon / 0.002))
            polys = mask_to_smooth_polygons(binary, 4.0, spacing_scale=scale,
                                            largest_only=True)
            if not polys:
                shapes.append(AutoShape(label, [[bx1, by1], [bx2, by2]],
                                        "rectangle", float(score)))
                continue
            shapes.append(AutoShape(label, polys[0], "polygon", float(score)))
        return shapes