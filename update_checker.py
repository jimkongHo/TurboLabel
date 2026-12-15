# -*- coding: utf-8 -*-
"""版本更新检查：默认读取 GitHub Releases，也可读取发版方维护的 version.json。

更新地址不写死公司或内网地址，按以下优先级解析更新源：
1. 环境变量 TURBOLABEL_UPDATE_MANIFEST（version.json 的本地路径 / UNC 共享盘 / https 地址）；
2. 程序目录下的 update_manifest.txt（一行一个路径，便于内网批量部署）；
3. 以上都没有时走 GitHub Releases（仓库地址见 GITHUB_REPO）。
GitHub 仓库也未配置时视为「未配置更新源」：静默检查直接跳过，手动「检查更新」给出提示。

GitHub 模式把「最新 Release」映射为更新清单：version = tag（如 v1.00.02），
changelog = Release 正文，package_url = 第一个安装包附件（.zip / .exe / .7z / .msi），
没有附件时仍可在对话框中打开发布页面手动下载。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, Optional, Tuple

from PySide6.QtCore import QObject, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QProgressDialog,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
# 提示弹窗统一走 AppMessageBox（app_dialog），本文件里的 QMessageBox 即它
from app_dialog import AppMessageBox as QMessageBox

try:
    from label_agent_panel import _apply_theme_dialog_theme
except Exception:
    _UPDATE_DIALOG_STYLE = """
    QDialog, QMessageBox {
        background-color: #ffffff;
        color: #000000;
    }
    QLabel {
        color: #000000;
        background-color: transparent;
    }
    QTextEdit {
        color: #000000;
        background-color: #ffffff;
        border: 1px solid #cccccc;
        border-radius: 4px;
        padding: 4px;
    }
    QPushButton, QDialogButtonBox QPushButton {
        color: #000000;
        background-color: #f0f0f0;
        border: 1px solid #cccccc;
        border-radius: 4px;
        padding: 5px 10px;
        min-width: 72px;
    }
    QPushButton:hover, QDialogButtonBox QPushButton:hover {
        background-color: #e6e6e6;
    }
    """

    def _apply_theme_dialog_theme(widget):
        widget.setStyleSheet(_UPDATE_DIALOG_STYLE)

APP_VERSION = "v1.00.01"

# GitHub 仓库（形式 "用户名/仓库名"）。没有配置 version.json 时从这里检查 / 下载更新。
# 可用环境变量 TURBOLABEL_GITHUB_REPO 覆盖（fork 或自建镜像仓库）。
GITHUB_REPO = os.environ.get("TURBOLABEL_GITHUB_REPO", "jimkongHo/TurboLabel").strip()

_UPDATE_MANIFEST_UNC = ""   # 模块默认值留空：不随源码分发任何内网地址

_ENV_MANIFEST = "TURBOLABEL_UPDATE_MANIFEST"
_LOCAL_MANIFEST_FILE = "update_manifest.txt"
_GITHUB_SCHEME = "github://"
_PACKAGE_EXTS = (".zip", ".exe", ".7z", ".msi")


def resolve_update_manifest() -> str:
    """解析更新清单路径：显式参数 > 环境变量 > 程序目录配置文件 > 模块默认值。"""
    val = (os.environ.get(_ENV_MANIFEST, "") or "").strip()
    if val:
        return val
    try:
        cands = [os.path.dirname(os.path.abspath(__file__))]
        if getattr(sys, "frozen", False):
            cands.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
            base = getattr(sys, "_MEIPASS", "")
            if base:
                cands.append(base)
        for base in cands:
            local = os.path.join(base, _LOCAL_MANIFEST_FILE)
            if not os.path.isfile(local):
                continue
            with open(local, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        return line
    except OSError:
        pass
    return _UPDATE_MANIFEST_UNC


def is_github_source(source: str) -> bool:
    return (source or "").lower().startswith(_GITHUB_SCHEME)


def _github_source() -> str:
    """未配置 version.json 时的 GitHub 更新源；仓库未配置时返回空串。"""
    repo = GITHUB_REPO
    if repo and not is_github_source(repo):
        repo = repo.removeprefix("https://github.com/").strip("/")
        return _GITHUB_SCHEME + repo
    return repo


def resolve_update_source() -> str:
    """最终更新源：version.json 路径 > GitHub Releases > 空（未配置）。"""
    manifest = resolve_update_manifest()
    return manifest or _github_source()


def _prefs_path() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    folder = os.path.join(base, "TurboLabel")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "update_prefs.json")


def load_update_prefs() -> Dict[str, Any]:
    path = _prefs_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}

def save_update_prefs(prefs: Dict[str, Any]) -> None:
    path = _prefs_path()
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(prefs or {}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def save_dismissed_version(remote_version: str) -> None:
    path = _prefs_path()
    data = load_update_prefs()
    data["dismissed_version"] = str(remote_version).strip()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _desktop_dir() -> str:
    """用户桌面目录（兼容中文「桌面」路径）。"""
    if sys.platform == "win32":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            # CSIDL_DESKTOPDIRECTORY：桌面上的文件实际存放目录
            ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf)
            if buf.value and os.path.isdir(buf.value):
                return buf.value
        except Exception:
            pass
    home = os.path.expanduser("~")
    for name in ("Desktop", "桌面"):
        path = os.path.join(home, name)
        if os.path.isdir(path):
            return path
    return home


def _default_download_dir(prefs: Optional[Dict[str, Any]] = None) -> str:
    prefs = prefs or {}
    last = str(prefs.get("last_download_dir", "")).strip()
    if last and os.path.isdir(last):
        return last
    return _desktop_dir()


def _parse_version(version: str) -> Tuple[int, ...]:
    text = str(version or "").strip().lstrip("vV")
    parts = []
    for piece in re.split(r"[.\-_]+", text):
        piece = piece.strip()
        if not piece:
            continue
        if piece.isdigit():
            parts.append(int(piece))
            continue
        match = re.match(r"(\d+)", piece)
        if match:
            parts.append(int(match.group(1)))
    return tuple(parts) if parts else (0,)


def compare_version(left: str, right: str) -> int:
    """返回负数表示 left < right，0 相等，正数 left > right。"""
    a = _parse_version(left)
    b = _parse_version(right)
    length = max(len(a), len(b))
    for i in range(length):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        if va < vb:
            return -1
        if va > vb:
            return 1
    return 0


def _is_http_url(path: str) -> bool:
    return (path or "").lower().startswith(("http://", "https://"))


def _http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url, headers={"User-Agent": "TurboLabel", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("远程数据格式无效")
    return data


def _fetch_github_release_manifest(repo: str) -> Dict[str, Any]:
    """把 GitHub 最新 Release 映射为更新清单（字段与 version.json 兼容）。"""
    repo = repo.removeprefix(_GITHUB_SCHEME).strip("/")
    if not repo or "/" not in repo:
        raise ValueError(f"GitHub 仓库地址无效：{repo}（应为 用户名/仓库名）")
    rel = _http_get_json(f"https://api.github.com/repos/{repo}/releases/latest")
    tag = str(rel.get("tag_name", "")).strip()
    if not tag:
        raise ValueError("GitHub Release 缺少 tag")
    assets = rel.get("assets") or []
    package_url = ""
    for want in _PACKAGE_EXTS:
        for asset in assets:
            name = str(asset.get("name", "")).lower()
            if name.endswith(want):
                package_url = str(asset.get("browser_download_url", "")).strip()
                break
        if package_url:
            break
    published = str(rel.get("published_at", "") or "")[:10]
    return {
        "version": tag,
        "release_date": published,
        "changelog": str(rel.get("body", "") or "").strip(),
        "package_url": package_url,
        "release_url": str(rel.get("html_url", "") or "").strip(),
    }


def read_remote_manifest(unc_path: str) -> Dict[str, Any]:
    unc_path = (unc_path or "").strip()
    if not unc_path:
        raise FileNotFoundError("未配置更新源（环境变量 "
                                f"{_ENV_MANIFEST}、程序目录 {_LOCAL_MANIFEST_FILE} "
                                "或 GitHub 仓库）")
    if is_github_source(unc_path):
        return _fetch_github_release_manifest(unc_path)
    if _is_http_url(unc_path):
        data = _http_get_json(unc_path, timeout=20.0)
    else:
        # 兼容 Windows 记事本保存的 UTF-8 BOM（utf-8-sig 会自动剥离 BOM）
        # 以及少量环境里可能出现的 ANSI/GBK。
        last_err: Optional[Exception] = None
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                with open(unc_path, "r", encoding=enc) as f:
                    data = json.load(f)
                break
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
                last_err = e
                data = None
        else:
            raise last_err or ValueError("version.json 读取失败")
    if not isinstance(data, dict):
        raise ValueError("version.json 格式无效")
    version = str(data.get("version", "")).strip()
    if not version:
        raise ValueError("version.json 缺少 version 字段")
    return data


def should_prompt_update(
    local_version: str,
    manifest: Dict[str, Any],
    prefs: Optional[Dict[str, Any]] = None,
) -> bool:
    prefs = prefs or {}
    remote_version = str(manifest.get("version", "")).strip()
    if compare_version(local_version, remote_version) >= 0:
        return False
    if prefs.get("dismissed_version") == remote_version:
        return False
    return True


def _manifest_folder(manifest: Dict[str, Any]) -> str:
    folder = str(manifest.get("folder_unc", "")).strip()
    if folder:
        return folder
    package = str(manifest.get("package_unc", "")).strip()
    if package:
        return os.path.dirname(package)
    return ""


def _manifest_package(manifest: Dict[str, Any]) -> str:
    """安装包来源：version.json 的 package_unc / GitHub 模式的 package_url（https）。"""
    return (str(manifest.get("package_url", "")).strip()
            or str(manifest.get("package_unc", "")).strip())

def _manifest_changelog_text(manifest: Dict[str, Any]) -> str:
    """兼容 changelog 为字符串或字符串数组。"""
    v = manifest.get("changelog", "")
    if isinstance(v, list):
        lines = []
        for it in v:
            s = str(it).strip()
            if s:
                lines.append(s)
        return "\n".join(lines)
    return str(v).strip()


def _reveal_file_in_explorer(file_path: str) -> None:
    """在资源管理器中打开并选中指定文件。"""
    file_path = os.path.normpath((file_path or "").strip())
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在：{file_path}")
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", file_path])
        return
    parent = os.path.dirname(file_path)
    if parent and os.path.isdir(parent):
        os.startfile(parent)
        return
    raise FileNotFoundError(f"无法打开：{file_path}")


def _open_unc_path(path: str) -> None:
    path = (path or "").strip()
    if not path:
        raise FileNotFoundError("未配置路径")
    if os.path.isfile(path):
        _reveal_file_in_explorer(path)
        return
    if os.path.isdir(path):
        os.startfile(path)
        return
    parent = os.path.dirname(path.rstrip("\\/"))
    if parent and os.path.isdir(parent):
        os.startfile(parent)
        return
    raise FileNotFoundError(f"路径不存在或无法访问：{path}")

def _safe_dest_path(dest_dir: str, src_path: str) -> str:
    base = ""
    if _is_http_url(src_path):
        try:
            from urllib.parse import urlparse
            base = os.path.basename(urlparse(src_path).path.rstrip("/"))
        except Exception:
            base = ""
    if not base:
        base = os.path.basename(src_path.rstrip("\\/"))
    if not base:
        base = f"TurboLabel-update-{int(time.time())}.zip"
    return os.path.join(dest_dir, base)


def _open_download_source(src: str):
    """打开安装包来源，返回 (文件对象, 总字节数)；本地路径与 https 地址统一处理。"""
    if _is_http_url(src):
        req = urllib.request.Request(src, headers={"User-Agent": "TurboLabel"})
        resp = urllib.request.urlopen(req, timeout=60)
        total = int(resp.headers.get("Content-Length") or 0)
        return resp, total
    return open(src, "rb"), os.path.getsize(src)


class _CopyFileWorker(QObject):
    progress = Signal(int)  # 0..100
    finished = Signal(object, object)  # dest_path, error

    def __init__(self, src_path: str, dest_path: str):
        super().__init__()
        self.src_path = src_path
        self.dest_path = dest_path
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        src = self.src_path
        dst = self.dest_path
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            fobj, total = _open_download_source(src)
            copied = 0
            chunk = 4 * 1024 * 1024
            with open(dst, "wb") as wf:
                while True:
                    if self._cancel:
                        raise RuntimeError("已取消下载")
                    buf = fobj.read(chunk)
                    if not buf:
                        break
                    wf.write(buf)
                    copied += len(buf)
                    if total > 0:
                        self.progress.emit(int(copied * 100 / total))
            fobj.close()
            if not _is_http_url(src):
                try:
                    shutil.copystat(src, dst)
                except Exception:
                    pass
            self.progress.emit(100)
            self.finished.emit(dst, None)
        except Exception as e:
            try:
                if os.path.isfile(self.dest_path):
                    os.remove(self.dest_path)
            except Exception:
                pass
            self.finished.emit(None, e)


def _release_thread_after_exit(thread) -> None:
    """线程对象的安全释放点：等线程完全退出后再 deleteLater。

    finished 信号发出后，工作线程还要再执行 worker 的 DeferredDelete 才真正退出；
    主线程若在此时丢掉 worker / 线程的 Python 引用，会和另一线程的析构竞争
    （实测触发过 Aborted）。wait() 在 finished 之后几乎立即返回。
    """
    if thread is None:
        return
    try:
        thread.wait()
    except Exception:
        pass
    thread.deleteLater()


class UpdateAvailableDialog(QDialog):
    """发现新版本时的提示对话框（样式对齐 Agent 面板弹窗）。"""

    def __init__(self, parent: QWidget, local_version: str, manifest: Dict[str, Any]):
        super().__init__(parent)
        self._manifest = manifest
        self._remote_version = str(manifest.get("version", "")).strip()
        self._download_ctx = None   # 下载中的 worker / progress 引用
        self.setWindowTitle("发现新版本")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        release_date = str(manifest.get("release_date", "")).strip()
        date_line = f"（{release_date}）" if release_date else ""
        summary = QLabel(
            f"当前版本：{local_version}\n"
            f"最新版本：{self._remote_version}{date_line}\n"
        )
        summary.setWordWrap(True)
        from app_theme import AppTheme

        summary.setStyleSheet(
            f"color: {AppTheme.safe_color('text', '#000000')}; background: transparent;"
        )
        summary.setTextInteractionFlags(
            summary.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(summary)

        changelog = _manifest_changelog_text(manifest)
        if changelog:
            changelog_title = QLabel("更新说明：")
            from app_theme import AppTheme

            changelog_title.setStyleSheet(
                f"color: {AppTheme.safe_color('text', '#000000')}; background: transparent;"
            )
            layout.addWidget(changelog_title)
            box = QTextEdit()
            box.setReadOnly(True)
            box.setPlainText(changelog)
            box.setMaximumHeight(100)
            layout.addWidget(box)

        buttons = QDialogButtonBox()
        release_url = str(manifest.get("release_url", "")).strip()
        if release_url:
            btn_release = buttons.addButton("打开发布页面", QDialogButtonBox.ButtonRole.ActionRole)
            btn_release.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(release_url)))
        btn_open = buttons.addButton("下载…", QDialogButtonBox.ButtonRole.ActionRole)
        btn_open.setEnabled(bool(_manifest_package(manifest)))
        if not btn_open.isEnabled():
            btn_open.setToolTip("该 Release 没有附件，请打开发布页面下载")
        btn_later = buttons.addButton("稍后提醒", QDialogButtonBox.ButtonRole.RejectRole)
        # btn_dismiss = buttons.addButton("不再提示此版本", QDialogButtonBox.ButtonRole.AcceptRole)
        btn_open.clicked.connect(self._on_download)
        btn_later.clicked.connect(self.reject)
        # btn_dismiss.clicked.connect(self._on_dismiss)
        layout.addWidget(buttons)

        _apply_theme_dialog_theme(self)

    def _on_download(self):
        src = _manifest_package(self._manifest)
        if not src:
            QMessageBox.warning(self, "下载失败", "未配置安装包")
            return
        if not _is_http_url(src) and not os.path.isfile(src):
            QMessageBox.warning(self, "下载失败", "安装包不可用")
            return

        prefs = load_update_prefs()
        default_dir = _default_download_dir(prefs)
        dest_dir = QFileDialog.getExistingDirectory(self, "选择保存目录", default_dir)
        if not dest_dir:
            return

        prefs["last_download_dir"] = dest_dir
        save_update_prefs(prefs)

        dest_path = _safe_dest_path(dest_dir, src)
        if os.path.exists(dest_path):
            choice = QMessageBox.question(
                self,
                "文件已存在",
                f"目标文件已存在：\n{dest_path}\n\n是否覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.No,
            )
            if choice == QMessageBox.StandardButton.Cancel:
                return
            if choice == QMessageBox.StandardButton.No:
                name, ext = os.path.splitext(dest_path)
                dest_path = f"{name}_{time.strftime('%Y%m%d-%H%M%S')}{ext}"

        progress = QProgressDialog("正在下载更新包…", "取消", 0, 100, self)
        progress.setWindowTitle("下载更新")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)

        # 下载放到普通 Python 线程：worker 对象留在主线程、只负责发信号，Qt 自动把
        # progress / finished 排队回主线程的 @Slot（PySide6 把信号连到普通函数时会在
        # 发射线程直接调用，进度条 / 提示框在工作线程里执行会闪退）。不用 QThread：
        # 它在对话框关闭前后要 quit / wait / deleteLater，实测约 5% 的概率 Aborted。
        worker = _CopyFileWorker(src, dest_path)
        worker.progress.connect(self._on_dl_progress)
        worker.finished.connect(self._on_dl_finished)
        progress.canceled.connect(worker.cancel)
        self._download_ctx = {"worker": worker, "progress": progress}
        threading.Thread(target=worker.run, daemon=True).start()

    @Slot(int)
    def _on_dl_progress(self, pct):
        ctx = self._download_ctx or {}
        progress = ctx.get("progress")
        if progress is not None:
            progress.setValue(max(0, min(100, int(pct))))

    @Slot(object, object)
    def _on_dl_finished(self, dst, err):
        ctx = self._download_ctx or {}
        progress = ctx.get("progress")
        self._download_ctx = None
        if progress is not None:
            progress.close()
            progress.deleteLater()
        if err is not None or not dst:
            QMessageBox.warning(self, "下载失败", str(err) if err else "下载失败")
            return
        msg = f"已下载到：\n{dst}\n"
        open_now = QMessageBox.question(
            self,
            "下载完成",
            msg + "\n\n是否在文件夹中定位到该安装包？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if open_now == QMessageBox.StandardButton.Yes:
            try:
                _reveal_file_in_explorer(dst)
            except Exception as e:
                QMessageBox.warning(self, "打开失败", str(e))
        self.accept()

    def _on_dismiss(self):
        save_dismissed_version(self._remote_version)
        self.accept()


class _ManifestLoader(QObject):
    finished = Signal(object, object)

    def __init__(self, unc_path: str):
        super().__init__()
        self.unc_path = unc_path

    def load(self):
        try:
            self.finished.emit(read_remote_manifest(self.unc_path), None)
        except Exception as e:
            self.finished.emit(None, e)


def _handle_update_check_result(
    parent: QWidget,
    manifest: Optional[Dict[str, Any]],
    error: Optional[BaseException],
    *,
    silent_fail: bool,
    manual: bool,
) -> None:
    if error is not None or manifest is None:
        if manual:
            msg = ("无法检查更新：未配置更新源。\n"
                   "默认从 GitHub Releases 检查更新（见 update_checker.py 的 GITHUB_REPO）；"
                   "也可通过环境变量 TURBOLABEL_UPDATE_MANIFEST 或程序目录下的 "
                   "update_manifest.txt 指定 version.json 的路径。") \
                if not resolve_update_source() else f"无法检查更新（更新源不可用）：{error}"
            QMessageBox.warning(parent, "检查更新", msg)
        return

    prefs = load_update_prefs()
    remote_version = str(manifest.get("version", "")).strip()
    cmp = compare_version(APP_VERSION, remote_version)

    if manual:
        if cmp >= 0:
            QMessageBox.information(
                parent,
                "检查更新",
                f"当前已是最新版本（{APP_VERSION}）。",
            )
            return
        if prefs.get("dismissed_version") == remote_version:
            QMessageBox.information(
                parent,
                "检查更新",
                f"发现新版本 {remote_version}，您已选择不再提示此版本。\n"
                f"如需安装，请自行下载安装包。",
            )
            return

    if not should_prompt_update(APP_VERSION, manifest, prefs):
        return

    dlg = UpdateAvailableDialog(parent, APP_VERSION, manifest)
    dlg.exec()


class _UpdateCheckBridge(QObject):
    """启动检查更新的主线程中转对象。

    worker 在子线程里发 finished；PySide6 把信号连到普通函数时会在**发射线程**里直接调用，
    弹窗于是在工作线程里 exec，关闭后程序闪退（实测 access violation）。
    因此结果一律连到本对象（主线程、parent 为窗口）的 @Slot，由 Qt 排回主线程处理。
    """

    def __init__(self, parent: QWidget, *, silent_fail: bool, manual: bool):
        super().__init__(parent)
        self._silent_fail = silent_fail
        self._manual = manual
        self._thread = None
        self._worker = None

    def start(self):
        thread = QThread(self)
        worker = _ManifestLoader(resolve_update_source())
        worker.moveToThread(thread)
        thread.started.connect(worker.load)
        worker.finished.connect(self._on_result)
        # 线程 finished 后再删 worker / 线程对象（运行中销毁 QThread 会崩）
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        thread.start()

    @Slot(object, object)
    def _on_result(self, manifest, error):
        # 主线程：先弹窗（阻塞直到关闭），关闭后再退出线程事件循环
        _handle_update_check_result(self.parent(), manifest, error,
                                    silent_fail=self._silent_fail, manual=self._manual)
        if self._thread is not None:
            self._thread.quit()

    @Slot()
    def _on_thread_finished(self):
        _release_thread_after_exit(self._thread)
        self._thread = None
        self._worker = None   # 线程完全退出后 worker 的析构已在工作线程完成，此时丢弃包装才安全
        self.deleteLater()


def start_update_check(parent: QWidget, *, silent_fail: bool = True, manual: bool = False) -> None:
    bridge = _UpdateCheckBridge(parent, silent_fail=silent_fail, manual=manual)
    bridge.start()


def attach_update_checker(window: QWidget) -> None:
    manifest = resolve_update_source()
    if not manifest:
        return          # 未配置更新源：不做启动检查（手动「检查更新」仍会给出提示）
    QTimer.singleShot(500, lambda: start_update_check(window, silent_fail=True, manual=False))
