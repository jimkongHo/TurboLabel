# -*- coding: utf-8 -*-
"""为 auto_labeling/catalog.json 补全各权重的 sha256 与字节数。

逐个按目录里的下载地址实际下载文件（GitHub 直连，可断点续传），计算后写回目录；
已有 sha256 的条目跳过。哈希以实际下载到的内容为准，保证用户下载后能通过校验。
大文件（近 1 GB）在慢速网络下需要分多次运行，脚本每次最多运行约 5 分钟后退出，
重复运行即可续传。

用法：
  python tools/fill_catalog_hashes.py            # 下载并写回
  python tools/fill_catalog_hashes.py --check    # 只列出尚未填写 sha256 的条目
  python tools/fill_catalog_hashes.py --sizes    # 只补字节数：从 GitHub Release API 读取资产 size（不下载文件）
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "..", "auto_labeling", "catalog.json")
TMP = os.path.join(os.environ.get("TEMP") or ".", "turbolabel_catalog_hash")
ROUND_SECONDS = 270  # 单次运行的时间预算（秒）
_GH_ASSET = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/([^?#]+)")
_SIZE_CACHE = {}


def _github_asset_size(url):
    """GitHub Release 资产的字节数（按 release 聚合缓存，一次 API 请求拿整组）。"""
    m = _GH_ASSET.match(url)
    if not m:
        return None
    owner, repo, tag, name = m.groups()
    key = (owner, repo, tag)
    if key not in _SIZE_CACHE:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "TurboLabel"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            _SIZE_CACHE[key] = {a["name"]: a.get("size") for a in data.get("assets", [])}
        except Exception:  # 网络失败：该组记为空，下次再试
            _SIZE_CACHE[key] = {}
    return _SIZE_CACHE[key].get(name)


def _fill_sizes(cat):
    """给 size 为 0 的 GitHub 资产补字节数；返回修改条数。"""
    changed = 0
    for m in cat["models"]:
        for f in m["files"]:
            if f.get("size") or not f.get("urls"):
                continue
            for u in f["urls"]:
                size = _github_asset_size(u)
                if size:
                    f["size"] = int(size)
                    changed += 1
                    print(f"size {m['id']}/{f['name']} = {size}")
                    break
    return changed


def _sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curl(url, dest, limit):
    cmd = ["curl", "-sS", "-L", "--max-time", str(int(limit)), "-C", "-", "-o", dest, url]
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description="补全 catalog.json 中权重的 sha256 / size")
    ap.add_argument("--check", action="store_true", help="只列出未填写的条目")
    ap.add_argument("--sizes", action="store_true", help="只从 GitHub API 补字节数，不下载文件")
    args = ap.parse_args()

    with open(CATALOG, encoding="utf-8") as f:
        cat = json.load(f)
    if args.sizes:
        changed = _fill_sizes(cat)
        if changed:
            _save(cat)
        print(f"已补 {changed} 条字节数")
        return 0
    items = [(m, f) for m in cat["models"] for f in m["files"]]
    todo = [(m, f) for m, f in items if f.get("urls") and not f.get("sha256")]
    for m, f in todo:
        print("  待补全:", f"{m['id']}/{f['name']}")
    if args.check or not todo:
        print(f"共 {len(todo)} 个待补全")
        return 0

    os.makedirs(TMP, exist_ok=True)
    t_start = time.time()
    changed = 0
    for m, f in todo:
        remaining = ROUND_SECONDS - (time.time() - t_start)
        if remaining < 30:
            print("本次时间用完，再次运行可续传")
            break
        dest = os.path.join(TMP, f["name"])
        rc = _curl(f["urls"][-1], dest, remaining)
        size = os.path.getsize(dest) if os.path.isfile(dest) else 0
        if rc == 0 and size > 0:
            f["sha256"] = _sha256_of(dest)
            f["size"] = size
            os.remove(dest)
            changed += 1
            print(f"OK {m['id']}/{f['name']} {size} 字节 {f['sha256']}")
        else:
            print(f"未完成 {m['id']}/{f['name']}（已下载 {size / 1048576:.1f} MB，再次运行续传）")

    if changed:
        _save(cat)
        print(f"已写回 {changed} 条；剩余 {len(todo) - changed} 条")
    return 0


def _save(cat):
    with open(CATALOG, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(cat, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
