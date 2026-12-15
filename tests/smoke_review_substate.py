# -*- coding: utf-8 -*-
"""离屏冒烟测试：审核功能并入标注模式（审核子状态）。

运行（在项目根目录）：python tests/smoke_review_substate.py
覆盖：进标注模式 → 切审核子状态（ml dock/页签栏/反馈芯片显隐）→
合成图双视图（开合/选中标注联动/方向校验/渲染参数）→
反馈筛选与标签总览筛选 → 退出子状态还原。
不修改用户 dock 布局快照（保存函数在测试期间置空）。
"""
import os
import sys
import json
import tempfile
import shutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 脚本位于 tests/，被测模块在项目根目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QTimer

import TurboLabel as T

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def make_dataset(root):
    from PIL import Image
    paths = []
    for i in range(3):
        p = os.path.join(root, f"IMG_{i:04d}.png")
        Image.new("RGB", (320, 240), (60 + i * 20, 70, 80)).save(p)
        paths.append(p)
    # 图0：两个多边形 + 人工反馈（graphicMarks + [审核]）+ 机器反馈（[机器审核]）
    shapes0 = [
        {"label": "scratch", "points": [[60, 60], [160, 70], [150, 150], [70, 140]],
         "group_id": None, "shape_type": "polygon", "flags": {},
         "graphicMarks": [{"type": "rect", "bounds": [[60, 60], [160, 150]]}]},
        {"label": "dent", "points": [[200, 120], [260, 130], [240, 190]],
         "group_id": None, "shape_type": "polygon", "flags": {}},
    ]
    feedback0 = [
        {"bounds": [[60, 60], [160, 150]], "viewIndex": "0",
         "entries": [[80, 80, "[审核] 边界偏大"]]},
        {"bounds": [[200, 120], [260, 190]], "viewIndex": "0",
         "entries": [[210, 130, "[机器审核] 疑似漏标"]]},
    ]
    # 图1：仅 scratch，无反馈
    shapes1 = [{"label": "scratch", "points": [[40, 40], [120, 50], [100, 120]],
                "group_id": None, "shape_type": "polygon", "flags": {}}]
    for p, shapes, feedback in ((paths[0], shapes0, feedback0),
                                (paths[1], shapes1, []),
                                (paths[2], [], [])):
        jp = os.path.splitext(p)[0] + ".json"
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({"version": "5.0.1", "flags": {}, "shapes": shapes,
                       "imagePath": os.path.basename(p), "imageData": None,
                       "imageHeight": 240, "imageWidth": 320,
                       "feedback": feedback}, f, ensure_ascii=False)
    return paths


def main():
    app = QApplication.instance() or QApplication([])
    root = tempfile.mkdtemp(prefix="tl_smoke_")
    try:
        paths = make_dataset(root)
        # make_dataset 写出的原始 JSON 正文：合成图内编辑用例会改写文件（含反馈块 ROI 对齐），
        # 用例结束按此原文写回还原数据
        _pristine = {}
        for _p in paths[:2]:
            _jp = os.path.splitext(_p)[0] + ".json"
            with open(_jp, encoding="utf-8") as f:
                _pristine[_jp] = f.read()
        w = T.LabelReviewWindow()
        # 测试期间不写用户布局快照
        w._save_anno_dock_state = lambda *a, **k: None
        w._periodic_save_anno_dock_state = lambda *a, **k: None
        w._save_audit_dock_state = lambda *a, **k: None
        # 不恢复用户机器上的 dock 布局快照（否则测试结果取决于本机 QSettings）
        w._restore_anno_dock_state = lambda *a, **k: None
        w.resize(1600, 900)
        w.show()
        app.processEvents()
        w.root_folder = root
        w.load_all_data()
        app.processEvents()
        check("目录加载 3 张图", len(w.all_images) == 3)

        # ---- 进入标注模式 ----
        w.enter_label_annotation_mode()
        app.processEvents()
        ctrl = w._label_anno_ctrl
        check("进入标注模式", ctrl is not None and w.label_annotation_mode)
        # 启动默认显示左侧三个 dock（回归：曾在进入标注模式前误存「左侧隐藏」快照并被还原）
        check("启动默认显示标签列表/图片列表/AI标注 dock",
              all(w.__getattribute__(f"_anno_{s}_dock").isVisible() for s in ("left", "left2", "ai")))

        # ---- 切图不叠加：场景图元数随图变化且来回切换回到同一数值（回归：曾漏删 scene.clear） ----
        _n0 = len(ctrl.scene.items())
        ctrl._load_image(1); app.processEvents()
        _n1 = len(ctrl.scene.items())
        ctrl._load_image(0); app.processEvents()
        _n0b = len(ctrl.scene.items())
        ctrl._load_image(0); app.processEvents()
        check("切图不叠加上一张标注", _n0b == _n0 and len(ctrl.scene.items()) == _n0
              and (_n1 != _n0 or len(ctrl.image_paths) < 2))
        check("组合图像面板标题", w._anno_right2_dock.windowTitle() == "组合图像")
        check("反馈窗口面板标题", w._anno_comment_dock.windowTitle() == "反馈窗口")
        check("编辑菜单新建反馈", "新建反馈" in w._create_comment_menu_action.text())
        check("ml dock 默认隐藏", not w._anno_ml_dock.isVisible())
        check("页签栏默认隐藏", not w.label_sheet_tabs.tabBar().isVisible())
        check("反馈芯片行默认隐藏", not w._anno_feedback_row.isVisible())
        check("合成面板默认隐藏", not ctrl._composite_panel.isVisible())
        check("顶层审核态控件已删除",
              not hasattr(w, "view") and not hasattr(w, "ml_group")
              and not hasattr(w, "audit_ml_container_layout"))

        # ---- 切审核子状态 ----
        ctrl._set_review_substate(True)
        app.processEvents()
        check("审核子状态开启", ctrl._review_on)
        check("ml dock 子状态保持隐藏", not w._anno_ml_dock.isVisible())
        check("审核行机器审核为单按钮（▾ 下拉已移到合成图头部）",
              ctrl._btn_review_ml.isVisible() and not hasattr(ctrl, "_btn_review_ml_arrow"))
        check("抽检合并为单下拉", ctrl._btn_review_pick.isVisible()
              and set(ctrl._review_pick_acts) == {"seq", "random"})
        check("抽检菜单随主题配色",
              ctrl._review_pick_menu.styleSheet() == ctrl._review_menu_qss())
        check("机器审核主色色块容器（无分裂箭头）",
              ctrl._btn_review_ml.objectName() == "_reviewMlMain"
              and "#_reviewMlSplit" in ctrl._review_bar.styleSheet()
              and "#_reviewMlArrow" not in ctrl._review_bar.styleSheet())
        check("机器审核与完成审核同高无焦点圈",
              ctrl._btn_review_ml.height() == ctrl._btn_review_done.height()
              and ctrl._btn_review_ml.focusPolicy() == Qt.FocusPolicy.NoFocus)
        _lay = ctrl._review_bar.layout()
        _dot_pix = ctrl._review_verdict_dot.pixmap()
        check("审核行判定为圆点且位于抽检左侧（无合格/不合格文字按钮）",
              ctrl._review_verdict_dot.isVisible()
              and not hasattr(ctrl, "_review_ok_pill") and not hasattr(ctrl, "_review_bad_pill")
              and _lay.indexOf(ctrl._review_verdict_dot) >= 0
              and _lay.indexOf(ctrl._review_verdict_dot) < _lay.indexOf(ctrl._btn_review_pick)
              and _dot_pix is not None and not _dot_pix.isNull())
        # 合成图头部三个标记按钮复用主窗口同名函数（monkeypatch 记录调用）
        _hl = ctrl._cmp_orient_btn.parent().layout()
        check("合成图头部标记按钮在方向校验右侧",
              _hl.indexOf(ctrl._cmp_orient_btn) < _hl.indexOf(ctrl._cmp_ml_lock_btn)
              < _hl.indexOf(ctrl._cmp_ml_clear_btn)
              < _hl.indexOf(ctrl._cmp_ml_clear_all_btn) < _hl.indexOf(ctrl._cmp_color_btn))
        # 机器审核主按钮/抽检下拉复用原有逻辑（monkeypatch 记录调用，不真跑审核）
        _calls = []
        _orig_run = w.run_machine_label_detection
        _orig_lock = w.toggle_lock_machine_comment
        _orig_clr = w.clear_current_machine_comment
        _orig_all = w.clear_all_machine_detection_global
        _orig_pick = ctrl._review_pick_mode
        w.run_machine_label_detection = lambda *a, **k: _calls.append("run")
        w.toggle_lock_machine_comment = lambda *a, **k: _calls.append("lock")
        w.clear_current_machine_comment = lambda *a, **k: _calls.append("clear")
        w.clear_all_machine_detection_global = lambda *a, **k: _calls.append("clear_all")
        ctrl._review_pick_mode = lambda m, *a, **k: _calls.append("pick:" + m)
        ctrl._btn_review_ml.click()
        ctrl._cmp_ml_lock_btn.click()
        ctrl._cmp_ml_clear_btn.click()
        ctrl._cmp_ml_clear_all_btn.click()
        ctrl._review_pick_acts["random"].trigger()
        app.processEvents()
        check("机器审核主点击=开始审核", "run" in _calls)
        check("合成图头部三按钮复用主窗口函数",
              "lock" in _calls and "clear" in _calls and "clear_all" in _calls)
        check("分裂按钮主点击=开始审核", "run" in _calls)
        check("下拉锁定/清除复用原逻辑", "lock" in _calls and "clear" in _calls)
        check("抽检下拉触发抽法", "pick:random" in _calls)
        w.run_machine_label_detection = _orig_run
        w.toggle_lock_machine_comment = _orig_lock
        w.clear_current_machine_comment = _orig_clr
        w.clear_all_machine_detection_global = _orig_all
        ctrl._review_pick_mode = _orig_pick
        check("页签栏显示且含标签总览", w.label_sheet_tabs.tabBar().isVisible()
              and w.label_sheet_tabs.count() >= 2)
        check("反馈芯片行显示", w._anno_feedback_row.isVisible())
        check("反馈芯片行高度充足不裁字",
              w._anno_feedback_row.minimumHeight() >= 34
              and w._anno_fb_btns["all"].height() >= 28)
        check("进入子状态不自动开合成图", not ctrl._composite_panel.isVisible())
        check("进入子状态默认标签列表页", w.label_sheet_tabs.currentIndex() == 0)
        w._refresh_anno_overview_tab()
        app.processEvents()
        check("标签总览聚合 scratch/dent",
              {w._anno_overview_list.item(i).data(Qt.ItemDataRole.UserRole)
               for i in range(w._anno_overview_list.count())} >= {"scratch", "dent"})

        # ---- 合成图双视图 ----
        ctrl._deselect_current()          # 先取消选中，验证开合成图会自动选中首个标注
        app.processEvents()
        ctrl._toggle_composite_panel(True)
        app.processEvents()
        check("合成面板显示", ctrl._composite_panel.isVisible())
        _head = ctrl._composite_panel.findChild(
            type(ctrl._composite_panel), "_annoCompositeHead")
        check("合成图头部高度充足不裁字",
              _head is not None and _head.minimumHeight() >= 34
              and ctrl._cmp_orient_btn.height() >= 28)
        check("开合成图自动选中标注非未选中", ctrl.shape_idx >= 0 and any(
            it.pixmap() is not None and not it.pixmap().isNull()
            for it in ctrl._cmp_scene.items() if hasattr(it, "pixmap")))
        check("二选一：画布隐藏", not ctrl.view.isVisible())
        check("审核行合成图开关勾选", w._btn_review_composite.isChecked()
              if hasattr(w, "_btn_review_composite") else ctrl._btn_review_composite.isChecked())
        ctrl._select_shape(0)
        app.processEvents()
        check("合成场景含 pixmap", any(
            it.pixmap() is not None and not it.pixmap().isNull()
            for it in ctrl._cmp_scene.items() if hasattr(it, "pixmap")))
        check("计数 1/2", ctrl._cmp_count.text() == "1/2")
        check("合成图右键菜单策略", ctrl._cmp_view.contextMenuPolicy()
              == Qt.ContextMenuPolicy.CustomContextMenu)
        from PySide6.QtGui import QGuiApplication
        w._copy_scene_to_clipboard(ctrl._cmp_scene)
        app.processEvents()
        _cb_pix = QGuiApplication.clipboard().pixmap()
        check("复制合成图入剪贴板", _cb_pix is not None and not _cb_pix.isNull())
        ctrl._cmp_step(1)
        app.processEvents()
        check("方向键/A、D 切换标注联动画布", ctrl.shape_idx == 1 and ctrl._cmp_count.text() == "2/2")
        check("合成图头部无 ‹ › 按钮（改用键盘切换）",
              not hasattr(ctrl, "_cmp_prev") and not hasattr(ctrl, "_cmp_next")
              and ctrl._cmp_count.toolTip())
        # 方向校验
        w._apply_composite_orientation(T.COMPOSITE_ORIENTATION_START)
        app.processEvents()
        check("方向校验=起点", w._composite_orientation == T.COMPOSITE_ORIENTATION_START)
        check("面板方向按钮同步", "起点" in ctrl._cmp_orient_btn.text())
        check("方向按钮单倒三角隐藏原生箭头",
              "menu-indicator" in ctrl._cmp_orient_btn.styleSheet()
              and ctrl._cmp_orient_btn.text().count("▾") == 1)
        check("视图菜单方向校验启用", w._composite_orient_menu.isEnabled())
        # 渲染参数联动
        w.outline_render_mode = True
        w.on_outline_width_changed(5)
        app.processEvents()
        check("粗细按钮同步", ctrl._cmp_width_btn.text() == "5")
        ctrl._cmp_toggle_render()
        app.processEvents()
        check("轮廓/填充切换", not w.outline_render_mode
              and ctrl._cmp_render_btn.text() == "填充")

        # ---- 标签总览点击：直接浏览该标签合成图（跨图，按该标签的样本池） ----
        item = next(w._anno_overview_list.item(i)
                    for i in range(w._anno_overview_list.count())
                    if w._anno_overview_list.item(i).data(Qt.ItemDataRole.UserRole) == "scratch")
        w._on_anno_overview_label_clicked(item)
        app.processEvents()
        check("标签浏览：scratch 样本2张", len(ctrl._anno_cmp_samples or []) == 2)
        check("标签浏览：计数1/2", ctrl._cmp_count.text() == "1/2")
        check("标签浏览：首样本在IMG0", ctrl._current_image_path.endswith("IMG_0000.png"))
        check("标签浏览：图片列表按标签过滤生效（筛选芯片已去掉）",
              w._anno_overview_label_filter == "scratch"
              and not hasattr(w, "_anno_label_filter_chip"))
        ctrl._cmp_step(1)
        app.processEvents()
        check("标签浏览：A/D 跨图到IMG1", ctrl._current_image_path.endswith("IMG_0001.png")
              and ctrl._cmp_count.text() == "2/2")
        check("标签浏览：画布选中同步", ctrl.shape_idx == 0)
        ctrl._select_shape(0)
        app.processEvents()
        check("改选标注保持浏览会话", ctrl._anno_cmp_samples is not None
              and len(ctrl._anno_cmp_samples) == 2)
        ctrl._toggle_composite_panel(False)
        app.processEvents()
        check("二选一：关闭恢复画布", ctrl.view.isVisible()
              and not ctrl._composite_panel.isVisible())
        check("退出合成图浏览会话保留", ctrl._anno_cmp_samples is not None)
        check("关合成图即清标签筛选（无需手动清除）", w._anno_overview_label_filter is None)
        ctrl._toggle_composite_panel(True)
        app.processEvents()
        check("再入合成图从当前标注续审", ctrl._anno_cmp_pos == 1
              and ctrl._current_image_path.endswith("IMG_0001.png")
              and ctrl._cmp_count.text() == "2/2")

        # ---- 合成图上直接修改标签 / 删除标注（头部按钮 + 右键菜单复用画布同一入口） ----
        def _ov_counts_here():
            return {w._anno_overview_list.item(i).data(Qt.ItemDataRole.UserRole):
                    int(w._anno_overview_list.item(i).text().split()[-1])
                    for i in range(w._anno_overview_list.count())}

        def _shapes_of(path):
            with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
                return json.load(f)["shapes"]

        check("合成图头部修改/删除按钮随主题图标",
              ctrl._cmp_rename_btn.isVisible() and ctrl._cmp_delete_btn.isVisible()
              and not ctrl._cmp_rename_btn.icon().isNull()
              and not ctrl._cmp_delete_btn.icon().isNull())
        _orig_prompt, _orig_dlg = ctrl._prompt_label, T._make_review_delete_dialog

        class _DelDlg:
            def exec(self):
                return T.QDialog.DialogCode.Accepted

            def reason(self):
                return "多标"
        T._make_review_delete_dialog = lambda parent, count: _DelDlg()
        # 普通态：IMG0 有 scratch(0)/dent(1)，在合成图上删掉 0 号 → 自动选中顺移上来的 dent
        w._anno_set_overview_label_filter(None)
        ctrl.goto_image_by_path(ctrl.image_paths[0])
        app.processEvents()
        ctrl._select_shape(0)
        app.processEvents()
        ctrl._delete_current_shape()
        app.processEvents()
        _s0 = _shapes_of(ctrl.image_paths[0])
        check("合成图内删除走画布同一入口（原因卡+落盘）并选中下一个",
              len(_s0) == 1 and _s0[0]["label"] == "dent"
              and ctrl.shape_idx == 0 and ctrl._cmp_count.text() == "1/1")
        # 标注模式落盘只登记延迟同步：审核侧 all_data 的 shape_idx 在同步前可能过期，
        # 机器审核开跑前必须先刷新（否则越界→「机器审核写入失败: list index out of range」）
        check("标注模式落盘只登记延迟同步",
              os.path.normpath(os.path.splitext(ctrl.image_paths[0])[0] + ".json")
              in w._pending_annotation_sync_jsons)
        w._flush_pending_annotation_syncs()
        check("同步后审核侧样本下标与 JSON 一致",
              not w._pending_annotation_sync_jsons
              and all(0 <= s["shape_idx"] < len(_shapes_of(s["json_path"])) for s in w.all_data))
        ctrl._prompt_label = lambda *a, **k: (True, "crack", "", None)
        ctrl._rename_current_shape()
        app.processEvents()
        _s0 = _shapes_of(ctrl.image_paths[0])
        check("合成图内修改标签落盘", _s0[0]["label"] == "crack")
        check("修改标签后标签总览同步", _ov_counts_here().get("crack") == 1
              and "dent" not in _ov_counts_here())
        ctrl._prompt_label = _orig_prompt
        ctrl.perform_undo()
        app.processEvents()
        ctrl.perform_undo()
        app.processEvents()
        _s0 = _shapes_of(ctrl.image_paths[0])
        check("合成图内 Ctrl+Z 两次撤销还原", len(_s0) == 2 and _s0[0]["label"] == "scratch")
        # 合成图头部标记按钮作用于当前标注（IMG0 的 dent(1) 带 [机器审核] 标记）
        ctrl._select_shape(1)
        app.processEvents()
        check("当前标注带机器标记→锁定/取消可用",
              ctrl._cmp_ml_lock_btn.isEnabled() and ctrl._cmp_ml_clear_btn.isEnabled()
              and ctrl._cmp_ml_lock_btn.text() == "锁定标记")
        w.toggle_lock_machine_comment()
        app.processEvents()
        app.processEvents()
        check("合成图头部锁定作用于当前标注",
              w._is_current_ml_locked() and ctrl._cmp_ml_lock_btn.text() == "解锁标记")
        w.clear_current_machine_comment()
        app.processEvents()
        check("合成图头部取消当前标记→按钮置灰",
              not ctrl._cmp_ml_clear_btn.isEnabled() and not ctrl._cmp_ml_lock_btn.isEnabled()
              and not w._is_current_ml_locked())
        # 标签浏览态：改标签后样本不再属于当前标签 → 自动跳到下一张；删到没有样本 → 退出浏览态
        # 标签浏览态：改标签后样本不再属于当前标签 → 自动跳到下一张；删到没有样本 → 退出浏览态
        # （样本顺序以审核侧内存为准：标注模式删改后同步进来可能排在其它图之后，用例不假定首张是哪张图）
        w._anno_browse_label("scratch")
        app.processEvents()
        _first_img = ctrl._current_image_path
        check("浏览态建立 2 张", len(ctrl._anno_cmp_samples) == 2 and ctrl._anno_cmp_pos == 0)
        ctrl._prompt_label = lambda *a, **k: (True, "dent", "", None)
        ctrl._rename_current_shape()
        app.processEvents()
        _other = (ctrl.image_paths[1] if _first_img.endswith("IMG_0000.png")
                  else ctrl.image_paths[0])
        check("浏览态改标签后重算样本并跳到下一张",
              len(ctrl._anno_cmp_samples) == 1 and ctrl._anno_cmp_pos == 0
              and os.path.normpath(ctrl._current_image_path) == os.path.normpath(_other)
              and ctrl._cmp_count.text() == "1/1"
              and _ov_counts_here().get("scratch") == 1
              and _shapes_of(_first_img)[0]["label"] == "dent")
        ctrl._prompt_label = _orig_prompt
        ctrl._delete_current_shape()
        app.processEvents()
        check("浏览态删到无样本退出浏览态（合成图保持打开）",
              ctrl._anno_cmp_samples is None and ctrl._composite_panel.isVisible()
              and all(s["label"] != "scratch" for s in _shapes_of(_other))
              and "scratch" not in _ov_counts_here())
        T._make_review_delete_dialog = _orig_dlg
        # 还原数据与后续用例状态：按原始正文写回 JSON → 重载 → 样本按文件顺序排回 → 浏览 scratch 停在第 2 张
        for _jp, _raw in _pristine.items():
            with open(_jp, "w", encoding="utf-8") as f:
                f.write(_raw)
            # 审核侧按 json mtime 缓存筛选元信息；快速连写可能落在同一时钟刻内，
            # 显式把 mtime 推后 2 秒，保证缓存按还原后的内容重建
            _t = os.path.getmtime(_jp) + 2
            os.utime(_jp, (_t, _t))
        ctrl._invalidate_json_cache()
        for _jp in _pristine:
            w._reload_json_file(_jp, file_missing=False, refresh_ui=False)
        # 重载过程中应用会按旧快照对齐反馈块 ROI；再按原文写回一次并同步 mtime，
        # 保证盘上内容与 make_dataset 一致（机器标记块对齐到所属标注）
        for _jp, _raw in _pristine.items():
            with open(_jp, "w", encoding="utf-8") as f:
                f.write(_raw)
            _t = os.path.getmtime(_jp) + 2
            os.utime(_jp, (_t, _t))
            w._sync_json_mtime_cache(_jp)
        _key = lambda s: (os.path.normpath(s.get("json_path", "")), int(s.get("shape_idx", 0)))
        w.all_data.sort(key=_key)
        for _lbl in w.label_samples:
            w.label_samples[_lbl].sort(key=_key)
        w._refresh_anno_overview_tab()
        w._anno_browse_label("scratch")
        app.processEvents()
        ctrl._cmp_step(1)
        app.processEvents()
        check("合成图内编辑用例后状态还原", len(ctrl._anno_cmp_samples) == 2
              and ctrl._anno_cmp_pos == 1
              and os.path.normpath(ctrl._current_image_path) == os.path.normpath(ctrl.image_paths[1])
              and len(_shapes_of(ctrl.image_paths[0])) == 2
              and len(_shapes_of(ctrl.image_paths[1])) == 1)

        # ---- 合成图热区相机（复用主窗口「抽」预览） ----
        check("合成图含相机图标层", getattr(ctrl, "_cmp_hotspot_layer", None) is not None)
        check("合成图开启时相机层可见", ctrl._cmp_hotspot_layer.isVisible())
        _hr = ctrl._cmp_hotspot_rect()
        check("相机热区在视口右上角", _hr.isValid()
              and _hr.right() <= ctrl._cmp_view.viewport().width()
              and _hr.top() >= 0)
        # 经 eventFilter 的真实悬停路径驱动（MouseMove 落入热区→进入，Leave→离开）
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtCore import QPointF, QEvent
        _vp = ctrl._cmp_view.viewport()
        _c = QPointF(_hr.center())
        _mv = QMouseEvent(QEvent.Type.MouseMove, _c, QPointF(_vp.mapToGlobal(_hr.center())),
                          Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                          Qt.KeyboardModifier.NoModifier)
        ctrl.eventFilter(_vp, _mv)
        app.processEvents()
        check("eventFilter悬停热区进入预览", ctrl._cmp_hotspot_active)
        ctrl.eventFilter(_vp, QEvent(QEvent.Type.Leave))
        app.processEvents()
        check("eventFilter离开热区收起预览", not ctrl._cmp_hotspot_active)
        ctrl._cmp_hotspot_enter()
        app.processEvents()
        check("进入热区激活预览", ctrl._cmp_hotspot_active and w._preview_hotspot_active)
        check("预览池标签覆盖=浏览标签scratch", w._preview_label_override == "scratch")
        check("预览池为scratch未标记样本", len(w._preview_sample_pool) > 0
              and all(s.get("label") == "scratch" for s in w._preview_sample_pool))
        ctrl._cmp_hotspot_leave()
        app.processEvents()
        check("离开热区清标签覆盖与激活态", w._preview_label_override is None
              and not w._preview_hotspot_active and not ctrl._cmp_hotspot_active)
        check("离开热区收浮动预览", not w._sample_preview_label.isVisible())
        ctrl._toggle_composite_panel(False)
        app.processEvents()
        check("关合成图相机层隐藏", not ctrl._cmp_hotspot_layer.isVisible())
        ctrl._toggle_composite_panel(True)
        app.processEvents()
        check("再开合成图相机层恢复可见", ctrl._cmp_hotspot_layer.isVisible())

        # ---- 工具栏式切图（非面板‹›）：合成图必须跟随刷新 ----
        w._anno_browse_label("scratch")
        app.processEvents()
        pix_before = next(it.pixmap().cacheKey() for it in ctrl._cmp_scene.items()
                          if hasattr(it, "pixmap") and not it.pixmap().isNull())
        ctrl.goto_image_by_path(os.path.join(root, "IMG_0001.png"))
        app.processEvents()
        pix_after = next(it.pixmap().cacheKey() for it in ctrl._cmp_scene.items()
                         if hasattr(it, "pixmap") and not it.pixmap().isNull())
        check("切图后合成图刷新", pix_before != pix_after)
        check("列表切图保持标签浏览并重定位", ctrl._anno_cmp_samples is not None
              and ctrl._cmp_count.text() == "2/2")
        check("切图选中该标签标注", ctrl.shape_idx == 0)
        # 工具栏上一张/下一张：限定在该标签样本内，到边界不回绕（不跳全量图片列表）
        _toasts = []
        _orig_toast = w.show_floating_toast
        w.show_floating_toast = lambda msg, *a, **k: _toasts.append(msg)
        ctrl.request_next()   # 当前 pos=1 为末张 → 抖动提示并停留
        app.processEvents()
        check("末张下一张停留不回绕", ctrl._current_image_path.endswith("IMG_0001.png")
              and ctrl._cmp_count.text() == "2/2")
        check("末张复用审核抖动提示", "已经是最后一张" in _toasts)
        ctrl.request_prev()   # pos1 → pos0 IMG0
        app.processEvents()
        check("上一张回到IMG0", ctrl._current_image_path.endswith("IMG_0000.png")
              and ctrl._cmp_count.text() == "1/2")
        # 切换/重点击标签总览标签：一律从该标签第一张开始浏览
        ctrl._cmp_step(1)   # 走到 scratch 第2张 IMG1
        app.processEvents()
        w._anno_browse_label("scratch")   # 重点击同一标签也回到第一张
        app.processEvents()
        check("重点击标签回到第一张", ctrl._anno_cmp_pos == 0
              and ctrl._current_image_path.endswith("IMG_0000.png")
              and ctrl._cmp_count.text() == "1/2")
        ctrl._cmp_step(1)   # 再到 IMG1
        app.processEvents()
        w._anno_browse_label("dent")      # 切换标签从 dent 第一张开始
        app.processEvents()
        check("切换标签从第一张浏览", ctrl._anno_cmp_pos == 0
              and ctrl._current_image_path.endswith("IMG_0000.png")
              and ctrl._cmp_count.text() == "1/1")
        w._anno_browse_label("scratch")   # 切回 scratch 仍从第一张
        app.processEvents()
        check("切回标签仍从第一张", ctrl._anno_cmp_pos == 0
              and ctrl._cmp_count.text() == "1/2")
        ctrl.request_prev()   # pos0 为首张 → 静默停留
        app.processEvents()
        check("首张上一张静默停留", ctrl._cmp_count.text() == "1/2"
              and _toasts.count("已经是最后一张") == 1)
        w.show_floating_toast = _orig_toast
        # 底图缓存：同样本二次取底图命中同一 QPixmap；矢量标注独立叠加在场景里
        s0 = ctrl._anno_cmp_samples[0]
        pa, _ov_a, _m_a = w._composite_base_pixmap(s0)
        pb, _ov_b, _m_b = w._composite_base_pixmap(s0)
        check("底图缓存命中同一pixmap", pa is not None and pa is pb)
        check("合成面板含矢量叠加项", any(
            isinstance(it, T.QGraphicsPathItem) for it in ctrl._cmp_scene.items()))
        ctrl.goto_image_by_path(os.path.join(root, "IMG_0002.png"))
        app.processEvents()
        check("切到无该标签的图退出浏览", ctrl._anno_cmp_samples is None)

        # ---- 反馈筛选 / 标签总览筛选 ----
        def _ov_counts():
            d = {}
            for i in range(w._anno_overview_list.count()):
                it = w._anno_overview_list.item(i)
                d[it.data(Qt.ItemDataRole.UserRole)] = int(it.text().split()[-1])
            return d
        w._anno_set_feedback_filter("ml")
        app.processEvents()
        dp = w._anno_display_paths()
        check("机器反馈筛选=1张", len(dp) == 1 and dp[0].endswith("IMG_0000.png"))
        ov = _ov_counts()
        check("机器反馈总览只列问题标签dent",
              set(ov) == {"dent"} and ov.get("dent") == 1)
        w._anno_set_feedback_filter("human")
        app.processEvents()
        check("人工反馈筛选=1张", len(w._anno_display_paths()) == 1)
        ovh = _ov_counts()
        check("人工反馈总览只列问题标签scratch",
              set(ovh) == {"scratch"} and ovh.get("scratch") == 1)
        w._anno_set_feedback_filter("all")
        app.processEvents()
        ova = _ov_counts()
        check("全部反馈总览恢复全量计数",
              ova.get("scratch") == 2 and ova.get("dent") == 1)
        w._anno_set_overview_label_filter("dent")
        app.processEvents()
        dp = w._anno_display_paths()
        check("标签总览 dent 筛选=1张", len(dp) == 1 and dp[0].endswith("IMG_0000.png"))
        check("筛选芯片已去掉", not hasattr(w, "_anno_label_filter_chip"))
        w._populate_anno_overview_list()   # 选中 dent 后重填总览不应塌缩成只剩 dent
        check("选中总览标签不塌缩总览", set(_ov_counts()) == {"scratch", "dent"})
        w._anno_set_overview_label_filter(None)
        app.processEvents()
        check("清除标签筛选恢复3张", len(w._anno_display_paths()) == 3)

        # ---- 反馈筛选下点标签只浏览被标记的样本（核查更快） ----
        w._anno_set_feedback_filter("human")
        app.processEvents()
        w._anno_browse_label("scratch")
        app.processEvents()
        check("人工反馈浏览scratch仅标记样本",
              len(ctrl._anno_cmp_samples or []) == 1
              and ctrl._anno_cmp_samples[0]["img_path"].endswith("IMG_0000.png")
              and ctrl._cmp_count.text() == "1/1")
        w._anno_set_feedback_filter("ml")
        app.processEvents()
        w._anno_browse_label("dent")
        app.processEvents()
        check("机器反馈浏览dent仅标记样本",
              len(ctrl._anno_cmp_samples or []) == 1
              and ctrl._cmp_count.text() == "1/1")
        prev_samples = ctrl._anno_cmp_samples
        w._anno_browse_label("scratch")   # scratch 无机器标记 → 不进入浏览
        app.processEvents()
        check("机器反馈下无标记标签不浏览", ctrl._anno_cmp_samples is prev_samples)
        w._anno_set_feedback_filter("all")
        app.processEvents()
        w._anno_browse_label("scratch")
        app.processEvents()
        check("退出反馈筛选浏览全部scratch样本",
              len(ctrl._anno_cmp_samples or []) == 2
              and ctrl._cmp_count.text() == "1/2")

        # ---- 退出合成图：保留选中标注并居中放大，便于快速定位 ----
        check("退出合成图前选中scratch标注", ctrl.shape_idx == 0)
        ctrl._toggle_composite_panel(False)
        app.processEvents()
        zoomed = ctrl.view.transform().m11()
        check("退出合成图保留选中标注", ctrl.shape_idx == 0)
        ctrl._fit_view_to_image()
        app.processEvents()
        base_scale = ctrl.view.transform().m11()
        check("退出合成图居中放大该标注", zoomed > base_scale * 1.2)
        ctrl._toggle_composite_panel(True)
        app.processEvents()

        # ---- 合成图 ⇔ 标签总览页签 双向同步（同一工作状态） ----
        tabs = w.label_sheet_tabs
        ctrl._toggle_composite_panel(False)
        app.processEvents()
        check("关合成图切回标签列表页", tabs.currentIndex() == 0
              and not ctrl._composite_panel.isVisible())
        ctrl._toggle_composite_panel(True)
        app.processEvents()
        check("开合成图切到标签总览页", tabs.currentIndex() == 1
              and ctrl._composite_panel.isVisible())
        tabs.setCurrentIndex(0)   # 模拟用户点「标签列表」页
        app.processEvents()
        check("切标签列表页关合成图恢复画布",
              not ctrl._composite_panel.isVisible() and ctrl.view.isVisible())
        tabs.setCurrentIndex(1)   # 模拟用户点「标签总览」页
        app.processEvents()
        check("切标签总览页开合成图",
              ctrl._composite_panel.isVisible() and not ctrl.view.isVisible())

        # ---- 机器审核跨线程修复：桥接对象必须把回调排队回主线程 ----
        # （worker 信号直连闭包会在 worker 线程执行 GUI 操作而闪退；
        #  修复经 _MLGuiBridge 排队回主线程。此处确定性验证该机制。）
        import time
        import threading
        from PySide6.QtCore import QThread
        bridge = T._MLGuiBridge(w)
        bridged = {}

        def _gui_handler(x):
            bridged["thread"] = QThread.currentThread()
            bridged["x"] = x

        def _emit_from_worker():
            bridge._call.emit(_gui_handler, (42,))

        th = threading.Thread(target=_emit_from_worker)
        th.start(); th.join()
        for _ in range(100):
            app.processEvents()
            if "thread" in bridged:
                break
            time.sleep(0.005)
        check("机器审核桥接回调在主线程", bridged.get("thread") is app.thread())
        check("机器审核桥接参数正确", bridged.get("x") == 42)

        # ---- 换目录：标签总览必须按新数据刷新（回归：旧目录标签残留） ----
        root2 = tempfile.mkdtemp(prefix="tl_smoke2_")
        try:
            from PIL import Image
            for i in range(2):
                p = os.path.join(root2, f"NEW_{i:04d}.png")
                Image.new("RGB", (320, 240), (90, 60, 70)).save(p)
                shapes = ([{"label": "crack", "points": [[50, 50], [150, 60], [120, 140]],
                            "group_id": None, "shape_type": "polygon", "flags": {}}]
                          if i == 0 else [])
                with open(os.path.splitext(p)[0] + ".json", "w", encoding="utf-8") as f:
                    json.dump({"version": "5.0.1", "flags": {}, "shapes": shapes,
                               "imagePath": os.path.basename(p), "imageData": None,
                               "imageHeight": 240, "imageWidth": 320, "feedback": []},
                              f, ensure_ascii=False)
            w._anno_browse_label("scratch")   # 建立旧目录浏览态 + 标签筛选
            app.processEvents()
            check("换目录前浏览态建立", ctrl._anno_cmp_samples is not None
                  and w._anno_overview_label_filter == "scratch")
            # 模拟「打开目录」的标注模式分支
            w.root_folder = root2
            w.load_all_data()
            w._sync_annotation_after_folder_open()
            app.processEvents()
            labels2 = {w._anno_overview_list.item(i).data(Qt.ItemDataRole.UserRole)
                       for i in range(w._anno_overview_list.count())}
            check("换目录后总览=新标签crack", labels2 == {"crack"})
            check("换目录后清旧标签筛选", w._anno_overview_label_filter is None)
            check("换目录后清旧浏览态", ctrl._anno_cmp_samples is None)
            check("换目录后图片列表=2张新图", len(ctrl.image_paths) == 2
                  and all("NEW_" in os.path.basename(p) for p in ctrl.image_paths))
        finally:
            shutil.rmtree(root2, ignore_errors=True)

        # ---- 退出子状态：零侵入还原 ----
        ctrl._set_review_substate(False)
        app.processEvents()
        check("退出后 ml dock 隐藏", not w._anno_ml_dock.isVisible())
        check("退出后页签栏隐藏", not w.label_sheet_tabs.tabBar().isVisible())
        check("退出后反馈行隐藏", not w._anno_feedback_row.isVisible())
        check("退出后合成面板隐藏", not ctrl._composite_panel.isVisible())
        check("退出后方向菜单置灰", not w._composite_orient_menu.isEnabled())

        # ---- 顶层审核模式已移除：标注模式常驻，不再有「退出标注模式」路径 ----
        check("顶层审核模式入口已移除",
              not hasattr(w, "exit_label_annotation_mode")
              and not hasattr(w, "toggle_label_annotation_mode")
              and not hasattr(w, "btn_annotation_mode"))
        check("fromReview 模式源只剩审核子状态",
              T._ANNO_REVIEW_STATE == {"on": False}
              and T._anno_is_review_mode() is False)
        check("视图菜单无「审核：」dock 开关",
              all(not a.text().startswith("审核：")
                  for a in w._view_menu.actions()))
        w.close()
        app.processEvents()
        print("\n%d 项失败" % len(FAILS) if FAILS else "\n全部通过")
    finally:
        try:
            from PySide6.QtCore import QSettings
            QSettings("TurboLabel", "TurboLabelReview").setValue(
                "anno_composite_panel_on", False)
        except Exception:
            pass
        shutil.rmtree(root, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
