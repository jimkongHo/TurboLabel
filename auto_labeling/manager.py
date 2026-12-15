# -*- coding: utf-8 -*-
"""自动标注模型管理器（独立实现）。

职责：模型配置加载（内置 JSON + 自定义）、权重下载、模型加载/卸载、
单图推理与批量推理的线程调度。全部重活都在 QThread 工作线程中执行，
主线程只做信号槽接线；重依赖（numpy/cv2/onnxruntime）只在工作线程内懒导入。

线程模型：
- 加载/下载线程：同一时刻只允许一个；
- 推理线程：同一时刻只允许一个（单图与批量共用）；
- 取消：threading.Event，下载分块与批量图间检查。
"""

import json
import os
import re
import sys
import time
from threading import Event, Lock

from PySide6.QtCore import QObject, QThread, QSettings, Signal

from . import MODEL_GROUPS, SEG_TYPES, default_models_dir
from .registry import get_model_class
from .worker import GenericWorker
from .downloader import download_file, DownloadCancelled

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_SETTINGS_ORG = "TurboLabel"
_SETTINGS_APP = "TurboLabelReview"
_CUSTOM_KEY = "auto_label_custom_models"
_MAX_CUSTOM = 5
_HIDDEN_KEY = "auto_label_hidden_models"   # 内置模型「从列表移除」名单（JSON id 列表）
_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")
_MIN_WEIGHT_BYTES = 1024   # 小于此尺寸的「权重」视为损坏残file（错误页/中断下载）


def _data_roots():
    """内置数据（auto_labeling/configs、catalog.json）可能的根目录，按优先级。

    源码运行：`auto_labeling/` 的父目录；
    打包（PyInstaller）运行：`_MEIPASS`、exe 同级、exe/_internal —— 既覆盖 spec 里
    datas 的落地位置（缺少 datas 时前两项为空，不会因此丢配置），也允许用户把
    自定义 configs 直接放到 exe 旁边的 `auto_labeling/configs` 里，不必重新打包。
    """
    roots = [os.path.dirname(_PKG_DIR)]
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            roots.append(meipass)
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        roots.append(exe_dir)
        roots.append(os.path.join(exe_dir, "_internal"))
    out, seen = [], set()
    for r in roots:
        n = os.path.normcase(os.path.abspath(r))
        if n in seen:
            continue
        seen.add(n)
        out.append(r)
    return out


def _data_dirs(name):
    """各候选根目录下 `auto_labeling/<name>` 中真实存在的目录（去重保序）。"""
    dirs, seen = [], set()
    for root in _data_roots():
        d = os.path.join(root, "auto_labeling", name)
        if not os.path.isdir(d):
            continue
        n = os.path.normcase(d)
        if n in seen:
            continue
        seen.add(n)
        dirs.append(d)
    return dirs


def _data_files(name):
    """各候选根目录下 `auto_labeling/<name>` 中真实存在的文件（去重保序）。"""
    files, seen = [], set()
    for root in _data_roots():
        p = os.path.join(root, "auto_labeling", name)
        if os.path.isfile(p):
            n = os.path.normcase(p)
            if n not in seen:
                seen.add(n)
                files.append(p)
    return files


def _weights_present(cfg):
    """判断配置中所有权重文件是否已就位。"""
    weights = cfg.get("weights", {}) or {}
    if not weights:
        return False
    model_dir = cfg.get("model_dir", "")
    for raw in weights.values():
        if not raw:
            return False
        if os.path.isabs(raw):
            if not os.path.isfile(raw) or os.path.getsize(raw) < _MIN_WEIGHT_BYTES:
                return False
        else:
            p = os.path.join(model_dir, raw) if model_dir else ""
            if not (p and os.path.isfile(p)
                    and os.path.getsize(p) >= _MIN_WEIGHT_BYTES):
                return False
    return True


class AutoLabelManager(QObject):
    model_configs_changed = Signal(list)       # 模型列表刷新
    new_model_status = Signal(str)             # 状态文字
    model_loading_started = Signal(str)        # 开始加载（标题）→ 面板立即进入加载态
    model_loaded = Signal(dict)                # 加载完成（失败发 {}）
    new_auto_labeling_result = Signal(object)  # AutoLabelingResult
    prediction_started = Signal()
    prediction_finished = Signal()
    seg_model_selected = Signal()              # 分割模型就绪 → F1/F3 可用
    seg_model_unselected = Signal()
    download_progress = Signal(int, int)       # 已下载字节 / 总字节
    batch_progress = Signal(int, int, str)     # 已完成 / 总数 / 当前文件名
    batch_finished = Signal(dict)              # 批量结果汇总

    def __init__(self, base_dir, parent=None):
        super().__init__(parent)
        self.base_dir = os.path.abspath(base_dir)
        # 模型根目录与程序目录解耦：默认 <当前用户>/turbolabel_data/models
        self.models_dir = default_models_dir()
        self.model_configs = []
        self.hidden_configs = []        # 被用户从列表移除的内置模型
        self.loaded_config = None          # dict，含 "model" 实例
        self._lock = Lock()
        self._sam2_factory = None          # 主程序注入 SAM2InteractiveModel 类
        self._sam2_provider = None         # 主程序注入：交互标注共享 SAM2 获取链路
        self._sam2_keepalive = None        # 切到组合模型时转移持有的 SAM2 适配器
        self._sam2_override = None         # 组合配置指定 sam_encoder/sam_decoder 时的专用实例
        self._sam2_override_paths = ("", "")
        self._load_thread = None
        self._load_worker = None
        self._infer_thread = None
        self._infer_worker = None
        self._cancel_download = Event()
        self._cancel_batch = Event()
        self._catalog = {}
        self._load_catalog()
        self.reload_model_configs()

    # ================= 配置加载 =================
    def _load_catalog(self):
        """合并各候选目录的 catalog.json（同 id 先命中优先）。"""
        merged = {}
        for path in _data_files("catalog.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            for m in (data.get("models", []) or []):
                mid = m.get("id") if isinstance(m, dict) else ""
                if mid and mid not in merged:
                    merged[mid] = m
        self._catalog = merged

    def _custom_config_files(self):
        s = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        raw = s.value(_CUSTOM_KEY, "", type=str)
        try:
            entries = json.loads(raw) if raw else []
        except Exception:
            entries = []
        return [e for e in entries if isinstance(e, dict) and e.get("config_file")]

    def _save_custom_entries(self, entries):
        QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue(
            _CUSTOM_KEY, json.dumps(entries, ensure_ascii=False))

    def reload_model_configs(self):
        """内置 configs/*.json（多目录合并）+ 自定义模型（QSettings 登记）→ model_configs。"""
        configs = []
        seen_ids = set()
        for cfg_dir in _data_dirs("configs"):
            for name in sorted(os.listdir(cfg_dir)):
                if not name.lower().endswith(".json"):
                    continue
                path = os.path.join(cfg_dir, name)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                except Exception:
                    continue
                if not cfg.get("id") or not cfg.get("model_type"):
                    continue
                if cfg["id"] in seen_ids:
                    continue          # 同 id 先命中优先（包内 → exe 同级）
                seen_ids.add(cfg["id"])
                cfg["config_file"] = path
                cfg["is_custom"] = False
                cfg["model_dir"] = os.path.join(self.models_dir, cfg["id"])
                cfg["last_used"] = 0
                configs.append(cfg)
        for entry in self._custom_config_files():
            path = entry.get("config_file", "")
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:
                continue
            if not cfg.get("id") or not cfg.get("model_type"):
                continue
            cfg["config_file"] = path
            cfg["is_custom"] = True
            cfg["model_dir"] = os.path.dirname(os.path.abspath(path))
            cfg["last_used"] = float(entry.get("last_used", 0))
            configs.append(cfg)
        # 自定义按最近使用置顶；内置保持文件序
        configs.sort(key=lambda c: (0 if c.get("is_custom") else 1,
                                    -float(c.get("last_used", 0))))
        for cfg in configs:
            cfg["weights_present"] = _weights_present(cfg)
            cfg["group"] = MODEL_GROUPS.get(cfg.get("model_type"), "其他")
        # 内置模型被用户从列表移除（垃圾桶）→ 记入隐藏名单，不进列表；
        # 自定义模型不隐藏（移除即取消登记）
        hidden_ids = self._hidden_ids()
        self.hidden_configs = [c for c in configs
                               if not c.get("is_custom")
                               and c.get("id") in hidden_ids]
        self.model_configs = [c for c in configs if c not in self.hidden_configs]
        self.model_configs_changed.emit(list(self.model_configs))

    # ================= 从列表移除 / 恢复（内置模型隐藏名单） =================
    @staticmethod
    def _hidden_ids():
        raw = QSettings(_SETTINGS_ORG, _SETTINGS_APP).value(
            _HIDDEN_KEY, "", type=str)
        try:
            ids = json.loads(raw) if raw else []
        except Exception:
            ids = []
        return {str(i) for i in ids if isinstance(i, str) and i}

    def hidden_models(self):
        """已从列表移除的内置模型配置（供「恢复已移除的模型」菜单）。"""
        return list(getattr(self, "hidden_configs", []) or [])

    def set_model_hidden(self, config_file, hidden):
        """把内置模型移出/放回模型列表（QSettings 持久化）。返回是否成功。"""
        cfg = next((c for c in self.model_configs + self.hidden_models()
                    if c.get("config_file") == config_file), None)
        if cfg is None or cfg.get("is_custom"):
            return False
        ids = self._hidden_ids()
        if hidden:
            ids.add(cfg.get("id"))
        else:
            ids.discard(cfg.get("id"))
        QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue(
            _HIDDEN_KEY, json.dumps(sorted(ids), ensure_ascii=False))
        self.reload_model_configs()
        return True

    def find_config(self, config_file):
        for cfg in self.model_configs:
            if cfg.get("config_file") == config_file:
                return cfg
        return None

    # ================= SAM2 工厂注入 / 旧目录迁移 =================
    def set_sam2_factory(self, factory):
        self._sam2_factory = factory

    def set_sam2_provider(self, provider):
        """注入共享 SAM2 获取函数（返回模型实例或 None）。

        组合模型（yolo_sam2）加载时调用：优先复用已加载 SAM2，
        未加载时由主程序走交互标注的模型加载链路。
        """
        self._sam2_provider = provider

    def _resolve_sam2_for_combo(self):
        if self._sam2_override is not None:
            return self._sam2_override
        m, _d = self.get_loaded_sam2()
        if m is not None:
            return m
        if self._sam2_provider is not None:
            return self._sam2_provider()
        return None

    def _setup_sam2_override(self, cfg):
        """组合配置带 sam_encoder/sam_decoder 时建立专用 SAM2（同路径复用）。"""
        w = cfg.get("weights", {}) or {}
        enc, dec = w.get("sam_encoder"), w.get("sam_decoder")
        if not enc or not dec:
            self._release_sam2_override()
            return
        enc, dec = os.path.abspath(enc), os.path.abspath(dec)
        if (self._sam2_override is not None
                and self._sam2_override_paths == (enc, dec)):
            return
        self._release_sam2_override()
        if self._sam2_factory is None:
            raise RuntimeError("SAM2 模型工厂未注入（需主程序调用 set_sam2_factory）")
        try:
            self._sam2_override = self._sam2_factory(enc, dec)
        except Exception as e:
            raise RuntimeError(
                f"SAM2 覆盖实例创建失败（请检查 encoder/decoder 文件完整性）: {e}") from e
        self._sam2_override_paths = (enc, dec)

    def _release_sam2_override(self):
        ov = self._sam2_override
        self._sam2_override = None
        self._sam2_override_paths = ("", "")
        if ov is not None:
            try:
                ov.close()
            except Exception:
                pass

    def register_legacy_sam(self):
        """旧 sam/ 目录或 QSettings sam_model_dir 有效时，注册为自定义模型。"""
        candidates = [os.path.join(self.base_dir, "sam")]
        saved = QSettings(_SETTINGS_ORG, _SETTINGS_APP).value(
            "sam_model_dir", "", type=str)
        if saved:
            candidates.append(saved)
        for base in candidates:
            if not base or not os.path.isdir(base):
                continue
            enc = dec = None
            for f in os.listdir(base):
                fl = f.lower()
                if fl.endswith(".onnx") and "encoder" in fl:
                    enc = os.path.join(base, f)
                elif fl.endswith(".onnx") and "decoder" in fl:
                    dec = os.path.join(base, f)
            if not enc or not dec:
                continue
            legacy_id = "_custom_legacy_sam"
            if any(c.get("id") == legacy_id for c in self.model_configs):
                return
            cfg = {
                "schema": "turbolabel/model@1",
                "model_type": "sam2",
                "id": legacy_id,
                "title": "SAM2（本地已有模型）",
                "vendor": "Meta",
                "weights": {"encoder": enc, "decoder": dec},
                "params": {"mask_epsilon": 0.001},
                "runtime": {"device": "cpu", "num_threads": 0},
            }
            self.save_custom_config(cfg)
            return

    # ================= 自定义模型管理 =================
    def save_custom_config(self, cfg):
        """写入 models/_custom_<id>/model.json 并登记到 QSettings（最多5个）。"""
        cid = str(cfg.get("id", ""))
        if not cid.startswith("_custom_"):
            cid = "_custom_" + cid
        if not _ID_PATTERN.fullmatch(cid):
            raise ValueError("模型 id 只能包含字母、数字、点、下划线和连字符")
        cfg["id"] = cid
        model_dir = os.path.join(self.models_dir, cid)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        entries = [e for e in self._custom_config_files()
                   if os.path.normpath(e.get("config_file", ""))
                   != os.path.normpath(path)]
        entries.insert(0, {"config_file": path, "last_used": time.time()})
        if len(entries) > _MAX_CUSTOM:
            entries.sort(key=lambda e: e.get("last_used", 0), reverse=True)
            entries = entries[:_MAX_CUSTOM]
        self._save_custom_entries(entries)
        self.reload_model_configs()
        return path

    def remove_custom_model(self, config_file):
        """移除自定义模型登记（不删除权重文件）。"""
        if self.is_busy():
            self.new_model_status.emit("模型加载或推理进行中，请稍候再操作")
            return False
        with self._lock:
            loaded = self.loaded_config
        if loaded and loaded.get("config_file") == config_file:
            self.unload_model()
        entries = [e for e in self._custom_config_files()
                   if os.path.normpath(e.get("config_file", ""))
                   != os.path.normpath(config_file)]
        self._save_custom_entries(entries)
        self.reload_model_configs()
        return True

    def delete_weights(self, config_file):
        """删除已下载的权重（仅限 models/ 目录内的文件，不动用户自有文件）。"""
        if self.is_busy():
            self.new_model_status.emit("模型加载或推理进行中，请稍候再操作")
            return False
        cfg = self.find_config(config_file)
        if cfg is None:
            return False
        with self._lock:
            loaded = self.loaded_config
        if loaded and loaded.get("config_file") == config_file:
            self.unload_model()
        removed = 0
        model_dir = cfg.get("model_dir", "")
        for raw in (cfg.get("weights", {}) or {}).values():
            if not raw or os.path.isabs(raw):
                continue
            p = os.path.join(model_dir, raw)
            if os.path.isfile(p) and os.path.normpath(p).startswith(
                    os.path.normpath(self.models_dir)):
                try:
                    os.remove(p)
                    removed += 1
                except OSError:
                    pass
        self.reload_model_configs()
        self.new_model_status.emit(f"已删除 {removed} 个权重文件")
        return True

    # ================= 加载 / 卸载 =================
    def is_busy(self):
        for t in (self._load_thread, self._infer_thread):
            try:
                if t is not None and t.isRunning():
                    return True
            except RuntimeError:
                pass
        return False

    def load_model(self, config_file):
        if not config_file:
            self.unload_model()
            return
        try:
            if self._load_thread is not None and self._load_thread.isRunning():
                self.new_model_status.emit("已有模型正在加载，请稍候")
                return
            if self._infer_thread is not None and self._infer_thread.isRunning():
                self.new_model_status.emit("推理进行中，请稍候再切换模型")
                return
        except RuntimeError:
            self._load_thread = None
            self._infer_thread = None
        cfg = self.find_config(config_file)
        if cfg is None:
            self.new_model_status.emit("模型配置不存在")
            self.model_loaded.emit({})
            return
        self._cancel_download.clear()
        # 立即通知面板进入加载态：清除旧模型控件，避免「旧模型已卸载但面板仍显示其参数」的错乱
        self.model_loading_started.emit(str(cfg.get("title", cfg.get("id"))))
        self.new_model_status.emit(f"正在加载模型: {cfg.get('title', cfg.get('id'))} …")
        self._load_thread = QThread()
        self._load_worker = GenericWorker(self._load_model_sync, dict(cfg))
        self._load_worker.error.connect(self._on_load_error)
        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_thread.finished.connect(self._on_load_thread_finished)
        self._load_thread.finished.connect(self._load_thread.deleteLater)
        self._load_worker.moveToThread(self._load_thread)
        self._load_thread.started.connect(self._load_worker.run)
        self._load_thread.start()

    def _on_load_error(self, msg):
        self.new_model_status.emit(f"模型加载失败: {msg}")
        self.model_loaded.emit({})

    def _on_load_thread_finished(self):
        self._load_thread = None
        self._load_worker = None

    def _ensure_weights(self, cfg):
        """权重缺失时按 catalog 下载（在工作线程内调用）。"""
        weights = cfg.get("weights", {}) or {}
        model_dir = cfg.get("model_dir", "")
        entry = self._catalog.get(cfg.get("id"), {})
        files = {f.get("name"): f for f in entry.get("files", [])}
        for key, raw in weights.items():
            if not raw:
                raise ValueError(f"配置 weights.{key} 为空")
            if os.path.isabs(raw):
                if not os.path.isfile(raw):
                    raise FileNotFoundError(f"权重文件不存在: {raw}")
                continue
            target = os.path.join(model_dir, raw)
            if os.path.isfile(target):
                if os.path.getsize(target) >= _MIN_WEIGHT_BYTES:
                    continue
                # 损坏残file（错误页/中断下载）：清掉重下
                try:
                    os.remove(target)
                except OSError:
                    pass
            info = files.get(raw) or files.get(os.path.basename(raw))
            if not info or not info.get("urls"):
                if entry.get("local_export"):
                    raise FileNotFoundError(
                        f"本地导出资产缺失: {raw}。{entry.get('note', '')}")
                raise FileNotFoundError(
                    f"权重缺失且无下载地址: {raw}（请在面板「加载自定义模型」手动指定）")
            os.makedirs(model_dir, exist_ok=True)
            download_file(
                info["urls"], target,
                sha256=info.get("sha256", ""),
                on_progress=lambda d, t: self.download_progress.emit(d, t),
                cancel_event=self._cancel_download,
                on_status=lambda s: self.new_model_status.emit(s))

    def _load_model_sync(self, cfg):
        # 先卸载旧模型（SAM2 → 组合模型时转移持有，不卸载）
        with self._lock:
            old = self.loaded_config
            self.loaded_config = None
        new_type = cfg.get("model_type")
        if old is not None:
            if old.get("model_type") == "sam2" and new_type == "yolo_sam2":
                self._sam2_keepalive = old["model"]
            else:
                try:
                    old["model"].unload()
                except Exception:
                    pass
                if old.get("model_type") in SEG_TYPES:
                    self.seg_model_unselected.emit()
        ka = self._sam2_keepalive
        if ka is not None and new_type != "yolo_sam2":
            # 离开组合模型且无新 SAM2 接管：释放转移持有的实例
            self._sam2_keepalive = None
            try:
                ka.unload()
            except Exception:
                pass
            self.seg_model_unselected.emit()
        try:
            self._ensure_weights(cfg)
            if cfg.get("model_type") == "yolo_sam2":
                self._setup_sam2_override(cfg)
            else:
                self._release_sam2_override()
            if cfg.get("model_type") == "sam2":
                cfg["_sam2_factory"] = self._sam2_factory
            if cfg.get("model_type") == "yolo_sam2":
                cfg["_sam2_provider"] = self._resolve_sam2_for_combo
            cls = get_model_class(cfg["model_type"])
            instance = cls(cfg, on_message=self.new_model_status.emit)
        except DownloadCancelled:
            self.new_model_status.emit("下载已取消")
            self.model_loaded.emit({})
            return
        except Exception as e:
            self.new_model_status.emit(f"模型加载失败: {e}")
            self.model_loaded.emit({})
            return
        # 内置模型：把配置复制进模型目录，形成自包含目录
        if not cfg.get("is_custom") and cfg.get("model_dir"):
            try:
                os.makedirs(cfg["model_dir"], exist_ok=True)
                with open(os.path.join(cfg["model_dir"], "model.json"),
                          "w", encoding="utf-8") as f:
                    json.dump({k: v for k, v in cfg.items()
                               if k not in ("model", "weights_present", "group",
                                            "config_file", "model_dir", "last_used")
                               and not k.startswith("_")},
                              f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        meta = instance.Meta
        payload = {
            "id": cfg.get("id"),
            "title": cfg.get("title", cfg.get("id")),
            "model_type": cfg.get("model_type"),
            "config_file": cfg.get("config_file"),
            "is_custom": cfg.get("is_custom", False),
            "widgets": list(getattr(meta, "widgets", [])),
            "output_modes": dict(getattr(instance, "output_modes",
                                         meta.output_modes)),
            "default_output_mode": getattr(instance, "output_mode",
                                           meta.default_output_mode),
            "interactive": bool(getattr(meta, "interactive", False)),
            "labels": list(cfg.get("labels", []) or []),
            "params": dict(cfg.get("params", {}) or {}),
        }
        with self._lock:
            cfg["model"] = instance
            self.loaded_config = cfg
        if cfg.get("is_custom"):
            entries = self._custom_config_files()
            for e in entries:
                if os.path.normpath(e.get("config_file", "")) == \
                        os.path.normpath(cfg.get("config_file", "")):
                    e["last_used"] = time.time()
            self._save_custom_entries(entries)
        if payload["interactive"]:
            self.seg_model_selected.emit()
        self.new_model_status.emit("模型就绪")
        self.model_loaded.emit(payload)
        # 下载可能改变了权重就位状态：刷新列表（面板下拉角标同步）
        self.reload_model_configs()

    def unload_model(self):
        try:
            if self._infer_thread is not None and self._infer_thread.isRunning():
                self.new_model_status.emit("推理进行中，请稍候再卸载模型")
                return
        except RuntimeError:
            self._infer_thread = None
        with self._lock:
            loaded = self.loaded_config
            self.loaded_config = None
        if loaded is not None:
            try:
                loaded["model"].unload()
            except Exception:
                pass
            if loaded.get("model_type") in SEG_TYPES:
                self.seg_model_unselected.emit()
        ka = self._sam2_keepalive
        if ka is not None:
            self._sam2_keepalive = None
            try:
                ka.unload()
            except Exception:
                pass
            self.seg_model_unselected.emit()
        self._release_sam2_override()
        self.new_model_status.emit("未选择模型")
        self.model_loaded.emit({})

    def get_loaded_sam2(self):
        """供 F1/F3 画布获取当前 SAM2 实例：返回 (model, norm_dir) 或 (None, None)。

        组合模型（yolo_sam2）加载期间，转移持有的 SAM2 同样可供 F1/F3 复用。
        """
        with self._lock:
            loaded = self.loaded_config
        if self._sam2_override is not None:
            return self._sam2_override, os.path.dirname(
                self._sam2_override_paths[0])
        if (loaded is not None and loaded.get("model_type") == "sam2"
                and loaded.get("model") is not None):
            adapter = loaded["model"]
            inner = getattr(adapter, "inner", None)
            if inner is not None:
                return inner, adapter.model_dir_abs
        ka = self._sam2_keepalive
        if ka is not None:
            inner = getattr(ka, "inner", None)
            if inner is not None:
                return inner, ka.model_dir_abs
        return None, None

    def loaded_model_info(self):
        with self._lock:
            loaded = self.loaded_config
        if loaded is None:
            return None
        return {k: loaded.get(k) for k in
                ("id", "title", "model_type", "config_file", "is_custom")}

    # ================= 参数转发 =================
    def _loaded_model(self):
        with self._lock:
            loaded = self.loaded_config
        return loaded.get("model") if loaded else None

    def set_conf(self, v):
        m = self._loaded_model()
        if m is not None:
            m.set_conf(v)

    def set_iou(self, v):
        m = self._loaded_model()
        if m is not None:
            m.set_iou(v)

    def set_output_mode(self, mode):
        m = self._loaded_model()
        if m is not None:
            m.set_output_mode(mode)

    def set_filter_classes(self, names):
        m = self._loaded_model()
        if m is not None:
            m.set_filter_classes(names)

    def set_mask_epsilon(self, v):
        m = self._loaded_model()
        if m is not None:
            m.set_mask_epsilon(v)

    def set_prompt_mode(self, mode):
        m = self._loaded_model()
        if m is not None:
            m.set_prompt_mode(mode)

    # ================= 单图推理 =================
    def predict_shapes_threading(self, image_path, replace=False):
        model = self._loaded_model()
        if model is None:
            self.new_model_status.emit("尚未加载模型，请先在面板选择模型")
            return
        if getattr(model.Meta, "interactive", False):
            self.new_model_status.emit("SAM2 为交互分割模型：请按 F1 点选分割，或 F3 悬停预测")
            return
        try:
            if self._infer_thread is not None and self._infer_thread.isRunning():
                self.new_model_status.emit("推理进行中，请稍候")
                return
        except RuntimeError:
            self._infer_thread = None
        self.prediction_started.emit()
        self.new_model_status.emit("正在推理…")
        self._infer_thread = QThread()
        self._infer_worker = GenericWorker(
            self._predict_sync, model, image_path, replace)
        self._infer_worker.finished.connect(self._infer_thread.quit)
        self._infer_thread.finished.connect(self._on_infer_thread_finished)
        self._infer_thread.finished.connect(self._infer_thread.deleteLater)
        self._infer_worker.moveToThread(self._infer_thread)
        self._infer_thread.started.connect(self._infer_worker.run)
        self._infer_thread.start()

    def _on_infer_thread_finished(self):
        self._infer_thread = None
        self._infer_worker = None

    def _predict_sync(self, model, image_path, replace):
        try:
            img = model.load_cv_image(image_path)
            result = model.predict_shapes(img, image_path)
            result.replace = bool(replace)
            self.new_auto_labeling_result.emit(result)
            self.new_model_status.emit(
                f"推理完成：{len(result.shapes)} 个标注（{result.elapsed_ms:.0f} ms）")
        except Exception as e:
            self.new_model_status.emit(f"推理失败: {e}")
        finally:
            self.prediction_finished.emit()

    # ================= 批量推理 =================
    def cancel_batch(self):
        self._cancel_batch.set()

    def cancel_download(self):
        self._cancel_download.set()

    def run_batch(self, items, options):
        """items: [{"img": 图片路径, "json": JSON路径}, ...]；options 见面板。"""
        model = self._loaded_model()
        if model is None:
            self.new_model_status.emit("尚未加载模型")
            return
        if getattr(model.Meta, "interactive", False):
            self.new_model_status.emit("SAM2 为交互模型，不支持批量自动标注")
            return
        try:
            if self._infer_thread is not None and self._infer_thread.isRunning():
                self.new_model_status.emit("推理进行中，请稍候")
                return
        except RuntimeError:
            self._infer_thread = None
        # 参数在启动前应用（面板此时已锁定，无并发写）
        if "confidence" in options:
            model.set_conf(options["confidence"])
        if "nms_iou" in options:
            model.set_iou(options["nms_iou"])
        if "output_mode" in options:
            model.set_output_mode(options["output_mode"])
        if "enabled_labels" in options:
            model.set_filter_classes(options["enabled_labels"])
        self._cancel_batch.clear()
        self.prediction_started.emit()
        self._infer_thread = QThread()
        self._infer_worker = GenericWorker(
            self._batch_sync, model, list(items), dict(options))
        self._infer_worker.finished.connect(self._infer_thread.quit)
        self._infer_thread.finished.connect(self._on_infer_thread_finished)
        self._infer_thread.finished.connect(self._infer_thread.deleteLater)
        self._infer_worker.moveToThread(self._infer_thread)
        self._infer_thread.started.connect(self._infer_worker.run)
        self._infer_thread.start()

    def _batch_sync(self, model, items, options):
        total = len(items)
        ok = fail = skipped = 0
        failures = []
        replace = bool(options.get("replace", False))
        only_unlabeled = bool(options.get("only_unlabeled", False))
        cancelled = False
        try:
            for i, item in enumerate(items):
                if self._cancel_batch.is_set():
                    cancelled = True
                    break
                img_path = item.get("img", "")
                json_path = item.get("json", "")
                name = os.path.basename(img_path)
                self.batch_progress.emit(i, total, name)
                try:
                    existing = None
                    if json_path and os.path.isfile(json_path):
                        try:
                            with open(json_path, "r", encoding="utf-8") as f:
                                existing = json.load(f)
                        except Exception:
                            existing = None
                    if only_unlabeled and existing and existing.get("shapes"):
                        skipped += 1
                        continue
                    img = model.load_cv_image(img_path)
                    result = model.predict_shapes(img, img_path)
                    h, w = img.shape[:2]
                    if existing is None:
                        existing = {
                            "version": "5.0.1", "flags": {}, "shapes": [],
                            "imagePath": name, "imageData": None,
                            "imageHeight": h, "imageWidth": w,
                        }
                    new_shapes = [s.to_labelme_dict(image_name=name)
                                  for s in result.shapes]
                    if replace:
                        existing["shapes"] = new_shapes
                    else:
                        shapes = existing.get("shapes", [])
                        if not isinstance(shapes, list):
                            shapes = []
                        shapes.extend(new_shapes)
                        existing["shapes"] = shapes
                    existing.setdefault("imagePath", name)
                    existing.setdefault("imageData", None)
                    existing["imageHeight"] = h
                    existing["imageWidth"] = w
                    # 原子写回：临时文件 + 替换，防写半截
                    tmp = json_path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(existing, f, ensure_ascii=False, indent=2)
                    os.replace(tmp, json_path)
                    ok += 1
                except Exception as e:
                    fail += 1
                    failures.append({"file": name, "error": str(e)})
            self.batch_progress.emit(total, total, "")
        finally:
            self.batch_finished.emit({
                "total": total, "ok": ok, "fail": fail, "skipped": skipped,
                "cancelled": cancelled, "failures": failures,
            })
            tag = "批量已取消；" if cancelled else "批量完成："
            self.new_model_status.emit(
                f"{tag}成功 {ok} · 失败 {fail} · 跳过 {skipped}（共 {total} 张）")
            self.prediction_finished.emit()

    # ================= 退出清理 =================
    def shutdown(self):
        """应用退出/退出标注模式时调用：取消任务并等待线程收尾。"""
        self._cancel_download.set()
        self._cancel_batch.set()
        for attr in ("_load_thread", "_infer_thread"):
            t = getattr(self, attr, None)
            try:
                if t is not None and t.isRunning():
                    t.quit()
                    t.wait(3000)
            except RuntimeError:
                pass
            setattr(self, attr, None)
        self.unload_model()