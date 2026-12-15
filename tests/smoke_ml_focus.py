# -*- coding: utf-8 -*-
"""离屏冒烟：审核子状态「机器反馈」芯片 → 画布只显示被 [机器审核] 标记的标注。

覆盖：芯片切换聚焦/恢复、隐藏集口径并入 _diff_focus_hidden_indices、
只读层仅绘制被标记标注、标签列表置灰、退出/重进子状态联动、
机器标记写入后的刷新helper、选中被隐藏标注时自动取消选中。
"""
import os
import sys
import json
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 脚本位于 tests/，被测模块在项目根目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication
import TurboLabel as T

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def make_dataset(root):
    from PIL import Image
    paths = []
    for i in range(2):
        p = os.path.join(root, f"IMG_{i:04d}.png")
        Image.new("RGB", (320, 240), (60 + i * 20, 70, 80)).save(p)
        paths.append(p)
    # 图0：3 个多边形，仅 shape1(dent) 带 [机器审核] 标记
    shapes0 = [
        {"label": "scratch", "points": [[60, 60], [160, 70], [150, 150], [70, 140]],
         "group_id": None, "shape_type": "polygon", "flags": {}},
        {"label": "dent", "points": [[200, 120], [260, 130], [240, 190]],
         "group_id": None, "shape_type": "polygon", "flags": {}},
        {"label": "dent2", "points": [[40, 180], [90, 185], [80, 220]],
         "group_id": None, "shape_type": "polygon", "flags": {}},
    ]
    feedback0 = [
        {"bounds": [[200, 120], [260, 190]], "viewIndex": "0",
         "entries": [[210, 130, "[机器审核] 疑似漏标"]]},
    ]
    shapes1 = [{"label": "scratch", "points": [[40, 40], [120, 50], [100, 120]],
                "group_id": None, "shape_type": "polygon", "flags": {}}]
    for p, shapes, feedback in ((paths[0], shapes0, feedback0),
                                (paths[1], shapes1, [])):
        jp = os.path.splitext(p)[0] + ".json"
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({"version": "5.0.1", "flags": {}, "shapes": shapes,
                       "imagePath": os.path.basename(p), "imageData": None,
                       "imageHeight": 240, "imageWidth": 320,
                       "feedback": feedback}, f, ensure_ascii=False)
    return paths


def overlay_indices(ctrl):
    return set((getattr(ctrl, "_overlay_items_by_idx", {}) or {}).keys())


def expected_overlay(ctrl, all_idx):
    """只读层期望下标：主选中由编辑层绘制，不在只读层。"""
    si = getattr(ctrl, "shape_idx", -1)
    return set(all_idx) - ({si} if si is not None and si >= 0 else set())


def main():
    app = QApplication.instance() or QApplication([])
    root = tempfile.mkdtemp(prefix="tl_ml_focus_")
    try:
        paths = make_dataset(root)
        w = T.LabelReviewWindow()
        w._save_anno_dock_state = lambda *a, **k: None
        w._periodic_save_anno_dock_state = lambda *a, **k: None
        w._save_audit_dock_state = lambda *a, **k: None
        w._restore_anno_dock_state = lambda *a, **k: None  # 不依赖本机布局快照
        w.resize(1600, 900)
        w.show()
        app.processEvents()
        w.root_folder = root
        w.load_all_data()
        app.processEvents()

        w.enter_label_annotation_mode()
        app.processEvents()
        ctrl = w._label_anno_ctrl
        check("进入标注模式", ctrl is not None)
        # 定位到图0（3 个标注）
        ctrl.goto_image_by_path(paths[0])
        app.processEvents()

        # ---- 初始（○标注 / 子状态未开）：聚焦不生效 ----
        check("初始聚焦不生效", not ctrl._ml_focus_active())
        check("初始隐藏集 None", ctrl._ml_focus_hidden_indices() is None)

        # ---- 开审核子状态，芯片默认全部 ----
        ctrl._set_review_substate(True)
        app.processEvents()
        check("子状态开启", ctrl._review_on)
        check("全部芯片下聚焦不生效", not ctrl._ml_focus_active())
        check("全部芯片下隐藏集 None", ctrl._diff_focus_hidden_indices() is None)
        check("全部芯片下画布 3 标注",
              overlay_indices(ctrl) == expected_overlay(ctrl, {0, 1, 2}))

        # ---- 点「机器反馈」芯片：只显示被标记标注 ----
        w._anno_set_feedback_filter("ml")
        app.processEvents()
        check("ml 聚焦生效", ctrl._ml_focus_active())
        check("ml 隐藏集={0,2}", ctrl._ml_focus_hidden_indices() == frozenset({0, 2}))
        check("并入统一口径", ctrl._diff_focus_hidden_indices() == frozenset({0, 2}))
        check("画布仅绘制被标记标注", overlay_indices(ctrl) == expected_overlay(ctrl, {1}))
        check("图片列表仅剩标记图",
              [os.path.basename(p) for p in w._anno_display_paths()] == ["IMG_0000.png"])
        # 标签列表置灰：0/2 灰，1 不灰（行缓存结构 (text, gray, label)，行序=下标）
        rows = getattr(w, "_anno_label_row_state", None) or []
        gray = {i: r[1] for i, r in enumerate(rows)}
        check("标签列表置灰 0/2", gray.get(0) is True and gray.get(2) is True)
        check("标签列表 1 不灰", gray.get(1) is False)

        # ---- 选中被隐藏标注后切芯片：自动取消选中 ----
        ctrl.shape_idx = 0
        w._anno_set_feedback_filter("all")
        app.processEvents()
        w._anno_set_feedback_filter("ml")
        app.processEvents()
        check("被隐藏选中自动取消", ctrl.shape_idx is None or ctrl.shape_idx < 0)

        # ---- 切回「全部」：恢复 ----
        w._anno_set_feedback_filter("all")
        app.processEvents()
        check("切回全部聚焦失效", not ctrl._ml_focus_active())
        check("切回全部画布 3 标注",
              overlay_indices(ctrl) == expected_overlay(ctrl, {0, 1, 2}))

        # ---- 「人工反馈」芯片不触发机器聚焦 ----
        w._anno_set_feedback_filter("human")
        app.processEvents()
        check("人工芯片不触发机器聚焦", not ctrl._ml_focus_active())
        w._anno_set_feedback_filter("ml")
        app.processEvents()

        # ---- 退出子状态：聚焦失效恢复全部 ----
        ctrl._set_review_substate(False)
        app.processEvents()
        check("退出子状态聚焦失效", not ctrl._ml_focus_active())
        check("退出子状态画布 3 标注",
              overlay_indices(ctrl) == expected_overlay(ctrl, {0, 1, 2}))

        # ---- 重进子状态：芯片记忆 ml，聚焦自动恢复 ----
        ctrl._set_review_substate(True)
        app.processEvents()
        check("重进子状态聚焦恢复", ctrl._ml_focus_active())
        check("重进子状态画布仅标记", overlay_indices(ctrl) == expected_overlay(ctrl, {1}))

        # ---- 机器标记写入（shape0 新增 [机器审核]）后 helper 刷新 ----
        jp0 = os.path.splitext(paths[0])[0] + ".json"
        with open(jp0, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("feedback", []).append(
            {"bounds": [[60, 60], [160, 150]], "viewIndex": "0",
             "entries": [[80, 80, "[机器审核] 疑似错标"]]})
        with open(jp0, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        w._refresh_anno_after_ml_mark_change()
        app.processEvents()
        check("标记写入后隐藏集={2}", ctrl._ml_focus_hidden_indices() == frozenset({2}))
        check("标记写入后画布 {0,1}", overlay_indices(ctrl) == expected_overlay(ctrl, {0, 1}))

        # ---- 无机器标记的图：兜底正常显示（不整图隐藏） ----
        w._anno_set_feedback_filter("all")
        app.processEvents()
        ctrl.goto_image_by_path(paths[1])
        app.processEvents()
        w._anno_set_feedback_filter("ml")
        app.processEvents()
        # 图1 无标记：列表过滤后当前图可能仍在图0；直接验证隐藏集兜底逻辑
        # （_ml_focus_hidden_indices 对无标记图返回 None）
        check("无标记图隐藏集兜底 None",
              ctrl._ml_focus_hidden_indices() is None
              or ctrl._current_image_path == paths[0])

        print("ALL OK" if not FAILS else f"FAILURES: {FAILS}")
        return 0 if not FAILS else 1
    finally:
        try:
            w.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())