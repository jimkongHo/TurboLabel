# -*- coding: utf-8 -*-
"""跟踪落盘：tracks.json sidecar + 逐帧 LabelMe JSON 的 group_id 形状写入。

口径：同 track 形状 group_id=track ID；粒度 both = rectangle+polygon 两形状；
不写额外 description/AI 标记字段；重传播时仅替换同 track 旧形状，保留人工其他形状。
"""

import os
import json

SIDECAR_NAME = "tracks.json"
SCHEMA = "turbolabel/tracks@1"


def sidecar_path(frames_dir):
    return os.path.join(str(frames_dir), SIDECAR_NAME)


def load_sidecar(frames_dir):
    p = sidecar_path(frames_dir)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if d.get("schema") == SCHEMA else None
    except Exception:
        return None


def save_sidecar(frames_dir, session_dict):
    p = sidecar_path(frames_dir)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(session_dict, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def shapes_for_track(track, frame_idx, granularity=None):
    """track 在 frame_idx 的结果 → LabelMe shape dict 列表（按粒度档）。"""
    g = granularity or track.granularity
    rec = track.frames.get(int(frame_idx))
    if rec is None:
        return []
    out = []
    box = rec["box"]
    poly = rec["poly"]
    if g in ("rect", "both"):
        out.append({"label": track.label,
                    "points": [[float(box[0]), float(box[1])],
                               [float(box[2]), float(box[3])]],
                    "group_id": track.id, "shape_type": "rectangle",
                    "flags": {}})
    if g in ("polygon", "both") and poly:
        out.append({"label": track.label,
                    "points": [[float(x), float(y)] for x, y in poly],
                    "group_id": track.id, "shape_type": "polygon",
                    "flags": {}})
    return out


def write_frame_shapes(json_path, shapes, track_ids, image_path=None,
                       image_height=None, image_width=None):
    """把 shapes 写入逐帧 JSON：先移除 group_id ∈ track_ids 的旧形状再追加。

    JSON 不存在时按 LabelMe 骨架新建（imageData=None，与主程序新建口径一致）。
    返回写入后的 shape 总数。"""
    track_ids = {int(t) for t in track_ids}
    if os.path.isfile(json_path):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"version": "5.0.1", "flags": {}, "shapes": [],
                "imagePath": os.path.basename(str(image_path or json_path)),
                "imageData": None,
                "imageHeight": int(image_height or 0),
                "imageWidth": int(image_width or 0)}
    kept = [s for s in data.get("shapes", [])
            if s.get("group_id") not in track_ids]
    data["shapes"] = kept + list(shapes)
    if image_path:
        data["imagePath"] = os.path.basename(str(image_path))
    if image_height:
        data["imageHeight"] = int(image_height)
    if image_width:
        data["imageWidth"] = int(image_width)
    tmp = str(json_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, json_path)
    return len(data["shapes"])


def flush_session(frames_dir, frame_paths, session, granularity=None):
    """批量落盘脏帧 + sidecar。frame_paths: idx→图片路径（或列表按序）。
    返回落盘帧数。"""
    if isinstance(frame_paths, (list, tuple)):
        paths = {i: p for i, p in enumerate(frame_paths)}
    else:
        paths = dict(frame_paths)
    n = 0
    for idx in sorted(session.touched):
        p = paths.get(idx)
        if not p:
            continue
        jp = os.path.splitext(p)[0] + ".json"
        shapes = []
        for t in session.tracks:
            shapes.extend(shapes_for_track(t, idx, granularity))
        # 已删除 track 的旧形状也要清掉：现存 id + 会话期内删除过的 id
        ids = {t.id for t in session.tracks} | set(
            getattr(session, "removed_ids", ()) or ())
        write_frame_shapes(jp, shapes, ids, image_path=p)
        n += 1
    save_sidecar(frames_dir, session.to_dict())
    session.touched.clear()
    if hasattr(session, "removed_ids"):
        session.removed_ids.clear()
    session.dirty = False
    return n