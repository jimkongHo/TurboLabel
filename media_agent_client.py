"""
图像生成 API 客户端（Label Agent「创作」模式）。

仅依赖标准库。通义千问（百炼 OpenAI 兼容模式）/ 智谱 的图像接口都是
`POST {base}/images/generations`、JSON 请求体、同步返回 `data[].url` 或 `data[].b64_json`，
差别只在个别参数的写法上。这里按提供商地址的域名识别服务商（dialect），
在请求前把统一的（比例 / 数量 / 参考图）翻译成对应的参数：

=================  ==========================  =====================  ==================
服务商             尺寸                        参考图                  数量
=================  ==========================  =====================  ==================
qwen               宽x高（面积约 1MP）          顶层 image             n
zhipu              固定推荐值，32 的整数倍      不支持                  逐次请求
其他（openai）     宽x高                       顶层 image（扩展写法）   n
=================  ==========================  =====================  ==================

返回的图片地址有时效（通义为 24 小时），所以生成后立即下载到本地。

视频生成是异步长任务（通常 1–5 分钟）：创建任务 → 轮询进度 → 取结果地址 → 下载。
各家的创建 / 查询接口完全不同，这里同样按域名识别后翻译：

=================  ==========================================  ==========================================
服务商             创建任务                                    查询任务
=================  ==========================================  ==========================================
qwen               POST {api}/…/video-synthesis（DashScope）    GET {api}/tasks/{task_id}
zhipu              POST {base}/videos/generations               GET {base}/async-result/{id}
其他（openai）     POST {base}/videos                          GET {base}/videos/{id}
=================  ==========================================  ==========================================

参考图在视频生成里只取第一张，作为首帧（各家写法不同：first_frame / img_url / image_url）。
"""

from __future__ import annotations

import base64
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_TIMEOUT = 360          # 图像生成是同步长请求：几秒到数十秒不等
DOWNLOAD_TIMEOUT = 120
MAX_COUNT = 4                  # 界面一次最多生成的张数

# 视频生成：时长档位（三家都支持 5 / 10 秒）、轮询间隔、最长等待
DURATIONS: Tuple[int, ...] = (5, 10)
DEFAULT_DURATION = 5
VIDEO_CREATE_TIMEOUT = 120
VIDEO_POLL_INTERVAL = 3
VIDEO_TIMEOUT = 1800
VIDEO_POLL_RETRY = 6           # 轮询时连续网络失败的容忍次数（长任务里网络抖动很常见）
VIDEO_EXTS: Tuple[str, ...] = (".mp4", ".webm", ".mov", ".m4v")

# 界面可选的画面比例；各家按自己的规则换算成具体尺寸
RATIOS: Tuple[str, ...] = ("1:1", "3:4", "4:3", "16:9", "9:16", "2:3", "3:2")
DEFAULT_RATIO = "1:1"

# 智谱 GLM-Image：提示词上限 1000 字符；尺寸须在 512–2048 且为 32 的整数倍
ZHIPU_MAX_PROMPT = 1000
_ZHIPU_SIZES = {
    "1:1": "1280x1280", "3:4": "1056x1568", "4:3": "1568x1056",
    "16:9": "1728x960", "9:16": "960x1728", "2:3": "1056x1568", "3:2": "1568x1056",
}

# 图片文件头 → 扩展名（用来识别下载内容确实是图片，而不是过期地址返回的错误页）
_IMAGE_SIGNATURES: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"),
    (b"GIF8", ".gif"), (b"RIFF", ".webp"), (b"BM", ".bmp"),
)


class MediaCancelledError(Exception):
    """用户在生成过程中点击了停止。"""


class MediaError(RuntimeError):
    """生成失败（参数、鉴权、服务端错误、下载失败等），message 可直接展示给用户。"""


# ---------------------------------------------------------------------------
# 服务商识别与能力
# ---------------------------------------------------------------------------

def detect_dialect(base_url: str) -> str:
    """按提供商地址的域名识别服务商：qwen / zhipu；无法识别时按 OpenAI 标准写法。"""
    host = (base_url or "").lower().split("//")[-1].split("/")[0].split(":")[0]
    if "aliyuncs.com" in host or "dashscope" in host:
        return "qwen"
    if "bigmodel.cn" in host or "zhipu" in host:
        return "zhipu"
    return "openai"


def supports_refs(dialect: str) -> bool:
    """该服务商的图像接口是否接受参考图（图生图）。"""
    return dialect != "zhipu"


def images_url(base_url: str) -> str:
    """图像生成接口地址：{base}/images/generations（已带该路径时原样返回）。"""
    u = (base_url or "").strip().rstrip("/")
    if not u:
        return ""
    if u.endswith("/images/generations"):
        return u
    # 末尾若是其他接口路径（/chat/completions、/models …），先还原为基础地址
    for suffix in ("/chat/completions", "/models", "/images/edits"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u + "/images/generations"


def _ratio_wh(ratio: str) -> Tuple[int, int]:
    a, b = 1, 1
    try:
        parts = [int(x) for x in str(ratio).split(":")]
        if len(parts) == 2 and parts[0] > 0 and parts[1] > 0:
            a, b = parts
    except ValueError:
        pass
    return a, b


def _round16(v: float) -> int:
    return max(16, int(round(v / 16.0)) * 16)


def size_for(dialect: str, ratio: str) -> str:
    """把画面比例换算成该服务商接受的 size 取值。"""
    ratio = ratio if ratio in RATIOS else DEFAULT_RATIO
    if dialect == "zhipu":
        return _ZHIPU_SIZES.get(ratio, _ZHIPU_SIZES[DEFAULT_RATIO])
    # 通义（及 OpenAI 标准写法）：宽x高，总像素约 100 万，边长取 16 的整数倍
    a, b = _ratio_wh(ratio)
    area = 1024 * 1024
    w = _round16((area * a / float(b)) ** 0.5)
    h = _round16(w * b / float(a))
    return f"{w}x{h}"


# ---------------------------------------------------------------------------
# 视频：地址 / 参数换算
# ---------------------------------------------------------------------------

def _api_root(base_url: str) -> str:
    """去掉末尾的接口路径，得到提供商基础地址（…/v1、…/api/paas/v4）。"""
    u = (base_url or "").strip().rstrip("/")
    changed = True
    while changed:
        changed = False
        for suffix in ("/chat/completions", "/models", "/images/generations", "/images/edits"):
            if u.endswith(suffix):
                u = u[: -len(suffix)].rstrip("/")
                changed = True
    return u


def is_video_path(path: str) -> bool:
    return str(path or "").lower().endswith(VIDEO_EXTS)


def video_supports_refs(dialect: str) -> bool:
    """视频接口是否接受首帧参考图（图生视频）。"""
    return True


def dashscope_api_base(base_url: str) -> str:
    """通义千问：视频走 DashScope 原生异步接口，地址是 {域名}/api/v1。

    提供商里保存的是 OpenAI 兼容地址（…/compatible-mode/v1），这里换算成原生接口的根地址。
    """
    u = _api_root(base_url)
    low = u.lower()
    # 依次识别：OpenAI 兼容地址 / 已是原生根地址 / 通用版本后缀
    for suffix in ("/compatible-mode/v1", "/compatible-mode", "/api/v1", "/v1"):
        if low.endswith(suffix):
            return u[: -len(suffix)] + "/api/v1"
    return u + "/api/v1"


def video_endpoints(dialect: str, base_url: str, model: str = "") -> Dict[str, str]:
    """视频接口地址：create / poll（含 {id} 占位）/ cancel（不支持时为空串）。"""
    base = _api_root(base_url)
    if dialect == "zhipu":
        return {"create": base + "/videos/generations", "poll": base + "/async-result/{id}", "cancel": ""}
    if dialect == "qwen":
        api = dashscope_api_base(base_url)
        return {"create": api + "/services/aigc/video-generation/video-synthesis",
                "poll": api + "/tasks/{id}", "cancel": ""}
    return {"create": base + "/videos", "poll": base + "/videos/{id}", "cancel": base + "/videos/{id}"}


# 视频接口各家的比例取值有限，界面的比例按最接近的一档下发；带首帧参考图时不下发比例（跟随原图）
_ZHIPU_VIDEO_SIZE = {"16:9": "1920x1080", "3:2": "1920x1080", "4:3": "1920x1080", "1:1": "1024x1024",
                     "3:4": "1080x1920", "2:3": "1080x1920", "9:16": "1080x1920"}
_QWEN_VIDEO_RATIO = ("16:9", "9:16", "1:1", "4:3", "3:4")


def build_video_payload(dialect: str, model: str, prompt: str, ratio: str, duration: int,
                        ref_urls: Optional[Sequence[str]] = None) -> dict:
    """按服务商的写法组装视频创建请求的请求体（一次一个视频）。"""
    model = model.strip()
    ratio = ratio if ratio in RATIOS else DEFAULT_RATIO
    duration = int(duration)
    refs = [u for u in (ref_urls or []) if u]
    first = refs[0] if refs else ""
    if dialect == "zhipu":
        body = {"model": model, "prompt": prompt, "duration": 5 if duration < 8 else 10}
        if first:
            body["image_url"] = first          # 首帧图（支持 URL 或 data URL）
        else:
            body["size"] = _ZHIPU_VIDEO_SIZE.get(ratio, "1920x1080")
        return body
    if dialect == "qwen":
        params: dict = {"duration": max(2, min(30, duration))}
        if not first:
            params["resolution"] = "720P"
            params["ratio"] = ratio if ratio in _QWEN_VIDEO_RATIO else "16:9"
        body = {"model": model, "input": {"prompt": prompt}, "parameters": params}
        if first:
            body["input"]["img_url"] = first
        return body
    # OpenAI Videos 标准写法
    body = {"model": model, "prompt": prompt, "seconds": str(duration)}
    if first:
        body["input_reference"] = first
    else:
        body["size"] = "1280x720" if ratio != "9:16" else "720x1280"
    return body


def describe_video_request(dialect: str, model: str, ratio: str, duration: int, ref_count: int) -> str:
    """这次视频生成实际发出的参数摘要（展示在结果卡上）。"""
    parts = [model, f"{duration} 秒"]
    if ref_count:
        parts.append(f"首帧参考图 1 张" + ("（其余已忽略）" if ref_count > 1 else ""))
    else:
        parts.append(f"比例 {ratio}")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# 请求
# ---------------------------------------------------------------------------

def _encode_ref(path: str) -> Optional[str]:
    """本地参考图 → data URL（长边超过 1600 时缩放）。读取失败返回 None。"""
    from llm_agent_client import image_to_data_url
    try:
        return image_to_data_url(path)
    except Exception:
        return None


def _ref_pixels(path: str) -> Optional[Tuple[int, int]]:
    """参考图的像素尺寸（需要 Pillow；不可用时返回 None）。"""
    try:
        from PIL import Image  # 延迟导入：Pillow 为可选依赖
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None


def collect_refs(ref_paths: Optional[Sequence[str]], dialect: str,
                 on_notice: Optional[Callable[[str], None]] = None) -> List[str]:
    """整理参考图：转成 data URL，并把「没按预期生效」的情况明确告知（不再悄悄跳过）。

    - 文件不存在：跳过并提示；
    - 无法读取 / 格式不支持：直接报错（用户明确附了图，不能当成纯文字生成）；
    - 尺寸极小（最短边 < 32px）：多半是误附的图标或空白图，提示；
    - 当前服务商的图像接口不支持参考图：全部丢弃并提示，按纯文字生成。
    """
    def _notice(text: str) -> None:
        if on_notice:
            try:
                on_notice(text)
            except Exception:
                pass

    out: List[str] = []
    for p in ref_paths or []:
        if not p:
            continue
        if not os.path.isfile(p):
            _notice(f"参考图不存在，已跳过：{os.path.basename(p)}")
            continue
        encoded = _encode_ref(p)
        if not encoded:
            raise MediaError(f"参考图无法读取（请换成 png / jpg 等常见图片格式）：{os.path.basename(p)}")
        size = _ref_pixels(p)
        if size and min(size) < 32:
            _notice(f"参考图「{os.path.basename(p)}」只有 {size[0]}×{size[1]} 像素，可能不是你想引用的那张图")
        out.append(encoded)
    if out and not supports_refs(dialect):
        _notice("当前图像模型不支持参考图，已忽略参考图、按文字描述生成。"
                "需要图生图请换用支持参考图的图像模型（如通义千问）。")
        return []
    return out


def build_payload(dialect: str, model: str, prompt: str, ratio: str,
                  ref_urls: Optional[Sequence[str]] = None) -> dict:
    """按服务商的写法组装单次生成请求的请求体（数量为 1）。"""
    body: dict = {"model": model.strip(), "prompt": prompt}
    refs = [u for u in (ref_urls or []) if u]
    if refs and not supports_refs(dialect):
        refs = []   # 单独调用本函数时也保证不带参考图；正常流程由 collect_refs 提前处理并提示
    body["size"] = size_for(dialect, ratio)
    if refs:
        body["image"] = list(refs)
    return body


def describe_request(dialect: str, model: str, ratio: str, count: int, ref_count: int) -> str:
    """这次生成实际发出的参数摘要（展示在结果卡上，便于核对参考图有没有带上）。"""
    parts = [model, f"比例 {ratio}", f"{count} 张"]
    parts.append(f"参考图 {ref_count} 张" if ref_count else "未使用参考图")
    if ref_count and not supports_refs(dialect):
        parts[-1] = f"参考图 {ref_count} 张（该模型不支持，已忽略）"
    return " · ".join(parts)


def _error_text(status: int, detail: str) -> str:
    """把服务端错误响应整理成一行可读文本（优先取 JSON 里的 message）。"""
    text = (detail or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            msg = err.get("message") or err.get("msg") or err.get("code")
            if msg:
                return f"HTTP {status}: {msg}"
        elif err:
            return f"HTTP {status}: {err}"
    if len(text) > 300:
        text = text[:300] + "..."
    return f"HTTP {status}: {text}" if text else f"HTTP {status}"


def _post_json(url: str, api_key: str, payload: dict, timeout: int,
               extra_headers: Optional[Dict[str, str]] = None) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    headers.update(extra_headers or {})
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    return _open_json(req, timeout)


def _get_json(url: str, api_key: str, timeout: int) -> dict:
    req = urllib.request.Request(
        url, method="GET",
        headers={"Authorization": f"Bearer {api_key.strip()}", "Accept": "application/json"},
    )
    return _open_json(req, timeout)


def _open_json(req, timeout: int) -> dict:
    """发出请求并解析 JSON 响应；HTTP / 网络 / 格式错误统一转成 MediaError。"""
    ctx = ssl.create_default_context()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise MediaError(_error_text(e.code, detail)) from e
    except urllib.error.URLError as e:
        raise MediaError(f"网络错误: {e.reason}") from e
    except OSError as e:
        raise MediaError(f"网络错误: {e}") from e
    try:
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        resp.close()
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise MediaError(f"响应不是合法 JSON: {raw[:200]}") from e
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        raise MediaError(err.get("message") if isinstance(err, dict) else str(err))
    return data if isinstance(data, dict) else {}


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    ctx = ssl.create_default_context()
    try:
        resp = urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT, context=ctx)
    except urllib.error.HTTPError as e:
        raise MediaError(f"下载生成结果失败（HTTP {e.code}）") from e
    except (urllib.error.URLError, OSError) as e:
        raise MediaError(f"下载生成结果失败: {getattr(e, 'reason', e)}") from e
    try:
        data = resp.read()
    finally:
        resp.close()
    if not image_ext(data):
        raise MediaError("下载到的内容不是图片（结果地址可能已过期）")
    return data


def image_ext(data: bytes) -> str:
    """按文件头判断图片格式，返回扩展名；不是常见图片格式时返回空串。"""
    for sig, ext in _IMAGE_SIGNATURES:
        if data.startswith(sig):
            # RIFF 容器还可能是音频等，只认 WEBP
            if ext == ".webp" and data[8:12] != b"WEBP":
                continue
            return ext
    return ""


def _extract_item(item) -> Tuple[Optional[str], Optional[bytes]]:
    """响应里的一条结果：(图片地址, 图片字节)，二者至多一个非空。"""
    if not isinstance(item, dict):
        return None, None
    url = item.get("url")
    if isinstance(url, str) and url.strip():
        return url.strip(), None
    b64 = item.get("b64_json") or item.get("b64")
    if isinstance(b64, str) and b64.strip():
        raw = b64.strip()
        if "," in raw[:64]:
            raw = raw.split(",", 1)[1]
        try:
            return None, base64.b64decode(raw)
        except Exception:
            return None, None
    return None, None


def generate_image(*, api_key: str, base_url: str, model: str, prompt: str,
                   ratio: str = DEFAULT_RATIO, count: int = 1,
                   ref_paths: Optional[Sequence[str]] = None,
                   on_progress: Optional[Callable[[str], None], None] = None,
                   should_stop: Optional[Callable[[], bool]] = None,
                   on_notice: Optional[Callable[[str], None]] = None,
                   timeout: int = DEFAULT_TIMEOUT) -> List[bytes]:
    """生成图片并下载，返回每张图片的字节内容（顺序与生成顺序一致）。

    count 大于 1 时：支持 n 参数的服务商用一次请求，其余服务商逐次请求。
    on_notice：参考图被跳过 / 被忽略等「没有按预期生效」的情况（展示给用户）。
    should_stop 只能在两次网络请求之间生效（单次 HTTP 请求发出后无法中断），
    停止时抛出 MediaCancelledError，已生成的结果不再返回。
    """
    if not (api_key or "").strip():
        raise MediaError("API Key 不能为空")
    url = images_url(base_url)
    if not url:
        raise MediaError("API 地址不能为空")
    model = (model or "").strip()
    if not model:
        raise MediaError("未选择图像模型")
    prompt = (prompt or "").strip()
    if not prompt:
        raise MediaError("请输入画面描述")

    dialect = detect_dialect(base_url)
    ratio = ratio if ratio in RATIOS else DEFAULT_RATIO
    count = max(1, min(MAX_COUNT, int(count or 1)))
    refs = collect_refs(ref_paths, dialect, on_notice)
    if dialect == "zhipu" and len(prompt) > ZHIPU_MAX_PROMPT:
        raise MediaError(f"该模型（{model}）的画面描述最多 {ZHIPU_MAX_PROMPT} 个字符，请精简后重试")

    def _check_cancelled() -> None:
        if should_stop and should_stop():
            raise MediaCancelledError()

    def _report(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass

    batches = [count] if dialect in ("qwen", "openai") else [1] * count
    out: List[bytes] = []
    done = 0
    for n in batches:
        _check_cancelled()
        total = done + n
        _report("正在生成…" if count == 1 else f"正在生成 {done + 1}–{total} / {count}…")
        payload = build_payload(dialect, model, prompt, ratio, refs)
        if n > 1:
            payload["n"] = n
        try:
            data = _post_json(url, api_key, payload, timeout)
        except MediaError:
            raise
        except Exception as e:   # 兜底：线程里任何异常都要变成可展示的文字
            raise MediaError(str(e) or e.__class__.__name__) from e
        items = [it for it in (data.get("data") or []) if isinstance(it, dict)]
        if not items:
            raise MediaError("服务端未返回图片")
        _check_cancelled()
        for item in items[:n]:
            src, raw = _extract_item(item)
            if raw is None:
                if not src:
                    continue
                _report("正在下载…" if count == 1 else f"正在下载 {done + 1} / {count}…")
                raw = _download(src)
            if not image_ext(raw):
                raise MediaError("返回的数据不是图片")
            out.append(raw)
            done += 1
    if not out:
        raise MediaError("服务端未返回图片")
    return out


# ---------------------------------------------------------------------------
# 视频生成
# ---------------------------------------------------------------------------

def _video_task_id(dialect: str, data: dict) -> str:
    """创建响应里的任务编号：通义在 output.task_id；其余用 id。"""
    data = data if isinstance(data, dict) else {}
    if dialect == "qwen":
        return str(((data).get("output") or {}).get("task_id") or "")
    return str(data.get("id") or data.get("task_id") or "")


def _parse_video_task(dialect: str, data: dict) -> Tuple[str, Optional[str], str, Optional[int]]:
    """查询结果 → (状态 pending/running/done/failed, 视频地址, 失败说明, 进度 0–100)。"""
    data = data if isinstance(data, dict) else {}
    if dialect == "qwen":
        out = data.get("output") or {}
        status = str(out.get("task_status") or "").upper()
        state = {"SUCCEEDED": "done", "FAILED": "failed", "PENDING": "pending"}.get(status, "running")
        return state, out.get("video_url"), str(out.get("message") or data.get("message") or ""), None
    if dialect == "zhipu":
        status = str(data.get("task_status") or "").upper()
        state = {"SUCCESS": "done", "FAIL": "failed"}.get(status, "running")
        url = None
        for item in data.get("video_result") or []:
            if isinstance(item, dict) and item.get("url"):
                url = item["url"]
                break
        return state, url, "", None
    # openai 标准：status + 顶层 url + error.message + progress
    status = str(data.get("status") or "").lower()
    state = {"completed": "done", "succeeded": "done", "failed": "failed", "cancelled": "failed",
             "queued": "pending"}.get(status, "running")
    err = data.get("error")
    message = ""
    if isinstance(err, dict):
        message = str(err.get("message") or "")
    elif err:
        message = str(err)
    progress = data.get("progress")
    try:
        progress = int(progress) if progress is not None else None
    except (TypeError, ValueError):
        progress = None
    return state, data.get("url"), message, progress


def _cancel_remote_video(endpoints: dict, api_key: str, task_id: str) -> None:
    """用户点停止后尽力取消服务端的任务（能省下这部分费用）；不支持或失败都不影响界面收尾。"""
    tmpl = endpoints.get("cancel") or ""
    if not tmpl or not task_id:
        return
    req = urllib.request.Request(
        tmpl.replace("{id}", urllib.parse.quote(task_id)), method="DELETE",
        headers={"Authorization": f"Bearer {api_key.strip()}"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=15, context=ssl.create_default_context())
        resp.close()
    except Exception:
        pass


def _download_video(url: str, on_progress: Optional[Callable[[str], None]] = None,
                    api_key: str = "") -> bytes:
    """分块下载视频；on_progress 收到「已下载 N MB」的文字。"""
    headers = {"User-Agent": "Mozilla/5.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key.strip()}"      # OpenAI /videos/{id}/content 需要鉴权
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT, context=ssl.create_default_context())
    except urllib.error.HTTPError as e:
        raise MediaError(f"下载生成结果失败（HTTP {e.code}）") from e
    except (urllib.error.URLError, OSError) as e:
        raise MediaError(f"下载生成结果失败: {getattr(e, 'reason', e)}") from e
    total = resp.headers.get("Content-Length")
    chunks: List[bytes] = []
    got = 0
    next_report = 4 << 20
    try:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
            if got >= next_report:
                next_report += 4 << 20
                if on_progress:
                    try:
                        on_progress(f"正在下载视频… {got / 1048576:.1f} MB" +
                                    (f" / {int(total) / 1048576:.1f} MB" if total else ""))
                    except Exception:
                        pass
    finally:
        resp.close()
    data = b"".join(chunks)
    if len(data) < 4096:
        raise MediaError("下载到的视频内容不完整（结果地址可能已过期）")
    return data


def generate_video(*, api_key: str, base_url: str, model: str, prompt: str,
                   ratio: str = DEFAULT_RATIO, duration: int = DEFAULT_DURATION,
                   ref_paths: Optional[Sequence[str]] = None,
                   on_progress: Optional[Callable[[str], None]] = None,
                   should_stop: Optional[Callable[[], bool]] = None,
                   on_notice: Optional[Callable[[str], None]] = None,
                   timeout: int = VIDEO_TIMEOUT) -> List[bytes]:
    """生成一个视频并下载，返回 [视频字节]。

    流程：创建任务 → 每 VIDEO_POLL_INTERVAL 秒查询一次 → 完成后下载。
    进度文字：服务商返回百分比时显示百分比，否则显示已等待时间。
    should_stop 在等待的每一秒都会被检查：停止时尽力取消服务端任务并抛出 MediaCancelledError。
    """
    if not (api_key or "").strip():
        raise MediaError("API Key 不能为空")
    model = (model or "").strip()
    if not model:
        raise MediaError("未选择视频模型")
    prompt = (prompt or "").strip()
    if not prompt:
        raise MediaError("请输入画面描述")
    dialect = detect_dialect(base_url)
    ratio = ratio if ratio in RATIOS else DEFAULT_RATIO
    try:
        duration = int(duration)
    except (TypeError, ValueError):
        duration = DEFAULT_DURATION
    duration = min(DURATIONS, key=lambda d: abs(d - duration))

    def _notice(text: str) -> None:
        if on_notice:
            try:
                on_notice(text)
            except Exception:
                pass

    refs = collect_refs(ref_paths or [], "openai", _notice)     # 视频各家都支持首帧图，这里只做读取检查
    if len(refs) > 1:
        _notice(f"视频生成只支持 1 张首帧参考图，其余 {len(refs) - 1} 张已忽略")
    refs = refs[:1]

    def _check_cancelled() -> None:
        if should_stop and should_stop():
            raise MediaCancelledError()

    def _report(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass

    def _sleep(seconds: float) -> None:
        # 按秒切片睡眠，用户点停止后最多一秒内退出
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            _check_cancelled()
            time.sleep(min(1.0, max(0.05, end - time.monotonic())))

    endpoints = video_endpoints(dialect, base_url, model)
    headers = {"X-DashScope-Async": "enable"} if dialect == "qwen" else None
    payload = build_video_payload(dialect, model, prompt, ratio, duration, refs)
    _check_cancelled()
    _report("正在提交生成任务…")
    task_id = ""
    try:
        try:
            data = _post_json(endpoints["create"], api_key, payload, VIDEO_CREATE_TIMEOUT, headers)
        except MediaError:
            raise
        except Exception as e:
            raise MediaError(str(e) or e.__class__.__name__) from e
        task_id = _video_task_id(dialect, data)
        if not task_id:
            raise MediaError("服务端未返回任务编号")
        started = time.monotonic()
        errors = 0
        url: Optional[str] = None
        while True:
            _sleep(VIDEO_POLL_INTERVAL)
            waited = time.monotonic() - started
            if waited > timeout:
                raise MediaError(f"等待超过 {timeout // 60} 分钟仍未完成，已停止等待（任务可能在服务端继续计费）")
            try:
                data = _get_json(endpoints["poll"].replace("{id}", urllib.parse.quote(task_id)),
                                 api_key, 60)
                errors = 0
            except MediaError as e:
                errors += 1
                if errors >= VIDEO_POLL_RETRY:
                    raise MediaError(f"查询生成进度连续失败：{e}") from e
                _report(f"网络波动，正在重试查询（{errors}/{VIDEO_POLL_RETRY}）…")
                continue
            state, url, message, progress = _parse_video_task(dialect, data)
            if state == "done":
                break
            if state == "failed":
                raise MediaError("生成失败：" + (message or "服务端未说明原因"))
            if progress is not None:
                _report(f"生成中 {max(0, min(100, progress))}%")
            else:
                _report(f"生成中… 已等待 {int(waited) // 60} 分 {int(waited) % 60} 秒")
    except MediaCancelledError:
        _cancel_remote_video(endpoints, api_key, task_id)
        raise

    _check_cancelled()
    if not url and dialect == "openai":
        # OpenAI Videos：完成后不一定带 url，内容要单独取
        _report("正在下载视频…")
        raw = _download_video(
            endpoints["cancel"].replace("{id}", urllib.parse.quote(task_id)) + "/content",
            _report, api_key)
    else:
        if not url:
            raise MediaError("服务端未返回视频地址")
        _report("正在下载视频…")
        raw = _download_video(url, _report)
    return [raw]


def video_ext(data: bytes) -> str:
    """按文件头判断视频容器，返回扩展名；无法判断时按 .mp4 保存。"""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ".mp4"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return ".mp4"


def extract_frame(path: str, position: float = 0.0) -> Optional[bytes]:
    """抽取视频中的一帧，返回 JPEG 字节（用作封面 / 参考图）；没有解码库时返回 None。

    position：0–1，在视频时长中的相对位置（默认首帧）。
    """
    try:
        import cv2  # 延迟导入：OpenCV 为可选依赖
        cap = cv2.VideoCapture(path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if total and position > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(total * position))))
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return buf.tobytes() if ok else None
    except Exception:
        pass
    try:
        import av  # 备选：PyAV
        with av.open(path) as container:
            frame = next((f for f in container.decode(video=0)), None)
            if frame is None:
                return None
            import io
            buf = io.BytesIO()
            frame.to_image().save(buf, "JPEG", quality=92)
            return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 保存
# ---------------------------------------------------------------------------

def default_media_dir(now: Optional[float] = None) -> str:
    """生成结果的默认目录：用户数据根目录（turbolabel_data）/agent_media/日期。

    与标注数据目录解耦：生成的图片不能落进标注目录，否则会被图片列表扫成未标注样本。
    """
    stamp = time.strftime("%Y%m%d", time.localtime(now if now is not None else time.time()))
    from auto_labeling import default_data_root
    return os.path.join(default_data_root(), "agent_media", stamp)


def _save_blobs(blobs: Sequence[bytes], ext_of, out_dir: Optional[str],
                now: Optional[float]) -> List[str]:
    folder = out_dir or default_media_dir(now)
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%H%M%S", time.localtime(now if now is not None else time.time()))
    paths: List[str] = []
    for i, data in enumerate(blobs, 1):
        ext = ext_of(data)
        path = os.path.join(folder, f"{stamp}_{i}{ext}")
        k = 1
        while os.path.exists(path):
            k += 1
            path = os.path.join(folder, f"{stamp}_{i}_{k}{ext}")
        with open(path, "wb") as f:
            f.write(data)
        paths.append(path)
    return paths


def save_images(images: Sequence[bytes], out_dir: Optional[str] = None,
                now: Optional[float] = None) -> List[str]:
    """把图片字节写到 out_dir（默认当日目录），文件名 时间_序号.扩展名；返回写入的路径列表。"""
    return _save_blobs(images, lambda d: image_ext(d) or ".png", out_dir, now)


def save_videos(videos: Sequence[bytes], out_dir: Optional[str] = None,
                now: Optional[float] = None) -> List[str]:
    """把视频字节写到当日目录，文件名 时间_序号.mp4；返回写入的路径列表。"""
    return _save_blobs(videos, video_ext, out_dir, now)


def save_frame_as_image(path: str, out_dir: Optional[str] = None) -> Optional[str]:
    """抽取视频首帧并存成图片（文件名 视频名_首帧.jpg），返回图片路径；无法解码时返回 None。"""
    data = extract_frame(path)
    if not data:
        return None
    folder = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    dest = os.path.splitext(os.path.basename(path))[0] + "_首帧.jpg"
    dest = os.path.join(folder, dest)
    k = 1
    while os.path.exists(dest):
        k += 1
        dest = os.path.join(folder, os.path.splitext(os.path.basename(path))[0] + f"_首帧_{k}.jpg")
    try:
        with open(dest, "wb") as f:
            f.write(data)
    except OSError:
        return None
    return dest
