# -*- coding: utf-8 -*-
"""SAM2 视频版（记忆链四模块）ONNX 导出的收尾工具。

Aimol-l/SAM2Export 的 export_onnx.py 只导出 4 个 onnx；本脚本在其输出目录上补齐
TurboLabel 跟踪后端所需的另外两样东西：
  1. mem_aux.npz —— 从同一份 .pt 权重取出 no_mem_embed（首帧无记忆时的占位嵌入）；
  2. manifest.json —— 记录各文件的字节数与 sha256，程序加载时据此校验资产完整性。

完整流程见 docs/SAM2视频模型导出.md。用法：
  python tools/sam2_video_postprocess.py --checkpoint sam2_hiera_tiny.pt --outdir <导出目录>
"""
import argparse
import hashlib
import json
import os
import sys

ONNX_FILES = ("image_encoder", "memory_attention", "image_decoder", "memory_encoder")


def _sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="补齐 SAM2 视频版导出目录的 mem_aux.npz 与 manifest.json")
    ap.add_argument("--checkpoint", required=True, help="导出用的 sam2_hiera_tiny.pt")
    ap.add_argument("--outdir", required=True, help="export_onnx.py 的输出目录")
    args = ap.parse_args()

    try:
        import numpy as np
        import torch
    except ImportError:
        print("需要 numpy 与 torch：pip install numpy torch")
        return 2

    for n in ONNX_FILES:
        if not os.path.isfile(os.path.join(args.outdir, n + ".onnx")):
            print(f"缺少 {n}.onnx，请先运行 export_onnx.py")
            return 2

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if "no_mem_embed" not in sd:
        print(f"权重里找不到 no_mem_embed（可用键示例：{list(sd)[:5]}）")
        return 2
    no_mem_embed = sd["no_mem_embed"].detach().cpu().float().numpy()
    np.savez(os.path.join(args.outdir, "mem_aux.npz"), no_mem_embed=no_mem_embed)

    manifest = {}
    for n in ONNX_FILES:
        p = os.path.join(args.outdir, n + ".onnx")
        manifest[n] = {"bytes": os.path.getsize(p), "sha256": _sha256_of(p)}
    aux = np.load(os.path.join(args.outdir, "mem_aux.npz"))
    manifest["mem_aux.npz"] = {"bytes": os.path.getsize(os.path.join(args.outdir, "mem_aux.npz")),
                               "keys": list(aux.files)}
    with open(os.path.join(args.outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("已生成：mem_aux.npz、manifest.json")
    print("请把以下 6 个文件放到模型目录下的 sam2_video_tiny-r20261122 文件夹：")
    for n in ONNX_FILES:
        print(f"  {n}.onnx  {manifest[n]['sha256']}")
    print("  mem_aux.npz, manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
