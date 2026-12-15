# -*- coding: utf-8 -*-
"""视频摄入：抽帧 / fps 探测 / 缓存管理（独立实现，cv2 懒 import）。

视频文件 → <视频名>_frames/ 缓存目录（jpg + frames_meta.json），之后与帧目录
同管线。缓存命中条件：meta 中源路径/stride/视频 mtime/size 全一致。
"""

import os
import json

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}


def is_video(path):
    return os.path.splitext(str(path))[1].lower() in VIDEO_EXTS


def probe_video(path):
    """返回 {fps, frame_count, width, height}；打不开抛 ValueError。"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {os.path.basename(str(path))}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return {"fps": fps, "frame_count": n, "width": w, "height": h}


def cache_dir_for(video_path):
    base = os.path.splitext(os.path.basename(str(video_path)))[0]
    return os.path.join(os.path.dirname(os.path.abspath(str(video_path))),
                        f"{base}_frames")


def sanitize_prefix(prefix):
    """文件名前缀清洗：去首尾空白与非法字符 \\/:*?"<>|，空则回退 "frame"。"""
    s = "".join(c for c in str(prefix or "").strip() if c not in '\\/:*?"<>|')
    return s.strip() or "frame"


def frame_filename(prefix, naming, saved, idx, fps, digits=6, fmt="jpg"):
    """帧文件命名（对话框示例与抽帧共用同一口径）。

    组合：前缀_编号.格式。naming: "seq"=输出序号（0 起）；"src"=源帧号
    （原视频第 idx 帧，stride>1 时可回溯）；"time"=毫秒时间戳（字典序即时间序；
    fps 未知时退化为输出序号）。digits=编号零填充位数（1..12，默认 6；
    时间戳至少 7 位，保证长视频下按名排序仍是时间序）。
    fmt=保存格式/文件后缀（jpg/png/bmp，默认 jpg）。
    """
    d = max(1, min(12, int(digits or 6)))
    fmt = fmt if fmt in ("jpg", "png", "bmp") else "jpg"
    if naming == "src":
        return f"{prefix}_{idx:0{d}d}.{fmt}"
    if naming == "time" and fps > 0:
        return f"{prefix}_{int(round(idx * 1000.0 / fps)):0{max(7, d)}d}ms.{fmt}"
    return f"{prefix}_{saved:0{d}d}.{fmt}"


def extract_frames(video_path, stride=1, on_progress=None, cancel=None, out_dir=None,
                   prefix="frame", naming="seq", fmt="jpg", digits=6):
    """抽帧（jpg q95，Unicode 安全写盘）。返回 (frame_paths, meta)。

    out_dir=None（旧缓存模式）：写视频旁 <视频名>_frames/；缓存命中（meta 匹配
    且 jpg 存在）直接复用不重抽；目录已存在但**非本工具缓存**（无 frames_meta.json）
    → 抛 ValueError，不动用户文件；重抽前仅清理本缓存目录内旧 jpg。
    缓存模式固定默认命名（frame_%06d.jpg），prefix/naming 参数被忽略。

    out_dir 指定（[打开视频] 对话框模式）：**不走缓存**，每次重新抽帧直接保存到
    该目录（不存在则创建）；只覆盖同名帧文件，不清理目录内其它文件；
    命名=前缀_编号.格式，编号由 naming 决定（seq=输出序号 / src=源帧号 /
    time=毫秒时间戳），digits 为编号零填充位数（时间戳至少 7 位），
    fmt 为保存格式/文件后缀（jpg 有损 q95 / png 无损 / bmp 无压缩，默认 jpg），
    meta 带 out_dir/prefix/naming/fmt/digits，调用方应直接使用
    返回的帧列表（不要重扫目录，避免把目录里其它图片混进帧序列）。
    """
    import cv2
    video_path = os.path.abspath(str(video_path))
    st = os.stat(video_path)
    meta = {"source": video_path, "stride": int(stride),
            "video_mtime": st.st_mtime, "video_size": st.st_size}
    if out_dir is not None:
        out_dir = os.path.abspath(str(out_dir))
        os.makedirs(out_dir, exist_ok=True)
        prefix = sanitize_prefix(prefix)
        naming = naming if naming in ("seq", "src", "time") else "seq"
        fmt = fmt if fmt in ("jpg", "png", "bmp") else "jpg"
        digits = max(1, min(12, int(digits or 6)))
        meta["out_dir"] = out_dir
        meta["prefix"] = prefix
        meta["naming"] = naming
        meta["fmt"] = fmt
        meta["digits"] = digits
    else:
        prefix, naming, fmt, digits = "frame", "seq", "jpg", 6   # 缓存按默认命名口径
        out_dir = cache_dir_for(video_path)
        meta_path = os.path.join(out_dir, "frames_meta.json")
        if os.path.isdir(out_dir):
            if not os.path.isfile(meta_path):
                raise ValueError(
                    f"目录已存在且非抽帧缓存，拒绝写入: {out_dir}")
            try:
                with open(meta_path, encoding="utf-8") as f:
                    old = json.load(f)
                if all(old.get(k) == v for k, v in meta.items()):
                    paths = [os.path.join(out_dir, f)
                             for f in sorted(os.listdir(out_dir))
                             if f.lower().endswith(".jpg")]
                    if paths:
                        meta["fps"] = old.get("fps", 0.0)
                        meta["frame_count"] = old.get("frame_count", len(paths))
                        return paths, meta
            except Exception:
                pass
            for f in os.listdir(out_dir):
                if f.lower().endswith(".jpg"):
                    os.remove(os.path.join(out_dir, f))
        else:
            os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {os.path.basename(video_path)}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    paths = []
    used = set()
    idx = 0
    saved = 0
    step = max(1, int(stride))
    try:
        while True:
            if cancel is not None and cancel():
                break
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                name = frame_filename(prefix, naming, saved, idx, fps, digits, fmt)
                if name in used:   # 极高帧率下毫秒撞名：附源帧号消歧
                    name = f"{prefix}_{idx:06d}_{saved:06d}.{fmt}"
                used.add(name)
                p = os.path.join(out_dir, name)
                if fmt == "png":
                    ok2, buf = cv2.imencode(".png", frame,
                                            [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
                elif fmt == "bmp":
                    ok2, buf = cv2.imencode(".bmp", frame)
                else:
                    ok2, buf = cv2.imencode(".jpg", frame,
                                            [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok2:
                    buf.tofile(p)
                    paths.append(p)
                    saved += 1
            idx += 1
            # 进度口径：已读帧数/总帧数（每帧都报，与 stride 无关）；
            # 总帧数未知（total=0）时由调用方转忙碌态。旧口径 saved/idx 恒等于
            # 1/stride，进度条会卡在 1/stride 处直到完成，已废弃。
            if on_progress is not None:
                on_progress(idx, total)
    finally:
        cap.release()
    meta["fps"] = fps
    meta["frame_count"] = saved
    with open(os.path.join(out_dir, "frames_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return paths, meta