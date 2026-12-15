# -*- coding: utf-8 -*-
"""多镜像模型权重下载器（独立实现，仅用标准库）。

特性：
- 多 URL 顺序回退（单源连接/读超时即切下一源）；
- 断点续传：临时文件 <name>.part + HTTP Range；
- sha256 完整性校验（配置为空则跳过），失败删 part 换源重下（最多 2 轮）；
- 分块进度回调 + 取消 Event；
- 校验通过后原子改名落盘。
"""

import hashlib
import os
import socket
import urllib.request

_CHUNK = 64 * 1024
_CONNECT_TIMEOUT = 15
_READ_TIMEOUT = 30
_MAX_ROUNDS = 2
_MIN_BYTES = 1024   # 小于此尺寸视为错误页/残file，不接受（ONNX 权重不可能这么小）


class DownloadCancelled(Exception):
    """用户取消下载。"""


def _sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower()


def _try_one_url(url, part_path, on_progress, cancel_event, on_status):
    """单源下载（支持续传）。返回 True 表示 part 文件完整下载完毕。"""
    downloaded = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    headers = {"User-Agent": "TurboLabel-AutoLabel/1.0"}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
    req = urllib.request.Request(url, headers=headers)
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(_READ_TIMEOUT)
    try:
        resp = urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT)
    except Exception as e:
        if on_status:
            on_status(f"镜像不可用，切换下一源（{type(e).__name__}）")
        return False
    try:
        status = getattr(resp, "status", 200)
        total = 0
        clen = resp.headers.get("Content-Length")
        if status == 206:
            # 续传成功：Content-Range: bytes start-end/total
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                try:
                    total = int(cr.rsplit("/", 1)[-1])
                except ValueError:
                    total = 0
            mode = "ab"
        else:
            # 服务器不支持 Range 或返回完整文件：从头写
            downloaded = 0
            total = int(clen) if clen else 0
            mode = "wb"
        with open(part_path, mode) as f:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled()
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if on_progress:
                    on_progress(downloaded, total)
        size = os.path.getsize(part_path)
        if size < _MIN_BYTES or (total and size != total):
            if on_status:
                on_status("下载内容尺寸异常（错误页/截断），换源重试")
            try:
                os.remove(part_path)
            except OSError:
                pass
            return False
        return True
    except DownloadCancelled:
        raise
    except Exception as e:
        if on_status:
            on_status(f"下载中断，切换下一源（{type(e).__name__}）")
        return False
    finally:
        try:
            resp.close()
        except Exception:
            pass
        socket.setdefaulttimeout(old_timeout)


def download_file(urls, dest_path, sha256="", on_progress=None,
                  cancel_event=None, on_status=None):
    """把 urls 中任一可用源的文件下载到 dest_path。

    sha256 为空字符串时跳过校验。失败抛 RuntimeError，取消抛 DownloadCancelled。
    """
    if not urls:
        raise RuntimeError("没有可用的下载地址")
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    if os.path.isfile(dest_path):
        if os.path.getsize(dest_path) >= _MIN_BYTES and (
                not sha256 or _sha256_of(dest_path) == sha256.lower()):
            return dest_path
        # 已存在但尺寸异常/校验不过：视为损坏，重新下载
        try:
            os.remove(dest_path)
        except OSError:
            pass
    part_path = dest_path + ".part"
    last_err = "所有镜像均不可用"
    for _round in range(_MAX_ROUNDS):
        for url in urls:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled()
            if on_status:
                on_status(f"正在下载: {os.path.basename(dest_path)}")
            try:
                ok = _try_one_url(url, part_path, on_progress, cancel_event, on_status)
            except DownloadCancelled:
                raise
            if not ok:
                continue
            if sha256:
                if on_status:
                    on_status("校验文件完整性…")
                actual = _sha256_of(part_path)
                if actual != sha256.lower():
                    last_err = "sha256 校验失败"
                    if on_status:
                        on_status("校验失败，删除后换源重试")
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                    continue
            os.replace(part_path, dest_path)
            return dest_path
        # 一轮全失败：清掉可能不完整的 part，下一轮从零开始
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
    raise RuntimeError(f"下载失败: {os.path.basename(dest_path)}（{last_err}）")