"""
OpenAI 兼容 Chat Completions API 客户端（用于 Label Agent 调试与调用）。
支持非流式 chat_completion 与流式 chat_completion_stream（SSE）。
"""

from __future__ import annotations

import base64
import json
import os
import ssl
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


class ChatCancelledError(Exception):
    """用户主动停止流式对话。"""

DEFAULT_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_TIMEOUT = 120
TEST_CONNECTION_TIMEOUT = 30

# 多模态图片：OpenAI 兼容格式 content 为 [{type:text},{type:image_url}]，图片走 data URL（base64）。
# 过大的图片请求体可达数 MB，这里按长边缩放并重新编码，兼顾清晰度与上传速度。
IMAGE_MAX_SIDE = 1600
IMAGE_JPEG_QUALITY = 88
IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
}
TEXT_ATTACHMENT_EXT = {".txt", ".csv", ".json", ".md", ".xml", ".yaml", ".yml", ".log", ".py"}
TEXT_ATTACHMENT_MAX_BYTES = 200 * 1024
# 文档类附件：docx 用标准库解包读取正文；pdf 依赖可选的 pypdf / PyPDF2；其余仅告知模型文件名与大小
DOC_ATTACHMENT_EXT = {".docx", ".doc", ".pdf", ".xlsx", ".xls", ".pptx", ".ppt"}
ATTACHMENT_TYPE_LABELS = {
    ".docx": "Word 文档", ".doc": "Word 文档", ".pdf": "PDF 文档",
    ".xlsx": "Excel 表格", ".xls": "Excel 表格", ".pptx": "PowerPoint", ".ppt": "PowerPoint",
}
ATTACHMENT_ICON_STYLES = {   # 后缀 → (角标底色, 角标字母)
    ".docx": ("#2b579a", "W"), ".doc": ("#2b579a", "W"),
    ".xlsx": ("#217346", "X"), ".xls": ("#217346", "X"),
    ".pptx": ("#d24726", "P"), ".ppt": ("#d24726", "P"),
    ".pdf": ("#d93025", "P"),
}


def is_image_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_MIME


def is_text_attachment_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in TEXT_ATTACHMENT_EXT


def is_doc_attachment_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in DOC_ATTACHMENT_EXT


def attachment_type_label(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in ATTACHMENT_TYPE_LABELS:
        return ATTACHMENT_TYPE_LABELS[ext]
    if ext in TEXT_ATTACHMENT_EXT:
        return "文本文件"
    if ext in IMAGE_MIME:
        return "图片"
    return (ext.lstrip(".") or "文件").upper() + " 文件"


def attachment_icon_style(path: str) -> Tuple[str, str]:
    """(角标底色, 角标字母)；未知类型用首字母 + 灰色。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in ATTACHMENT_ICON_STYLES:
        return ATTACHMENT_ICON_STYLES[ext]
    name = os.path.basename(path)
    letter = (ext.lstrip(".") or (name[:1] if name else "F")).upper()
    return ("#5f6672", letter[0])


def image_to_data_url(path: str, max_side: int = IMAGE_MAX_SIDE) -> Optional[str]:
    """读取本地图片并转为 data URL；长边超过 max_side 时缩放。失败返回 None。"""
    if not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    mime = IMAGE_MIME.get(ext)
    if mime is None:
        return None
    data = open(path, "rb").read()
    try:
        from PIL import Image  # 延迟导入：Pillow 为可选依赖
        import io
        img = Image.open(io.BytesIO(data))
        img.load()
        if max(img.size) > max_side:
            ratio = max_side / float(max(img.size))
            img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))))
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGBA")
        buf = io.BytesIO()
        # 透明图保留 PNG，其余统一 JPEG 以减小请求体
        if img.mode == "RGBA" or ext == ".png":
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            img.save(buf, format="JPEG", quality=IMAGE_JPEG_QUALITY)
            mime = "image/jpeg"
        data = buf.getvalue()
    except Exception:
        pass   # 无 Pillow 或解码失败：按原文件发送
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def build_user_content(
    text: str, images: Optional[List[str]] = None
) -> Union[str, List[Dict[str, Any]]]:
    """有图片时返回 OpenAI 多模态 content 数组，否则返回纯文本。"""
    parts: List[Dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for p in images or []:
        url = image_to_data_url(p)
        if url:
            parts.append({"type": "image_url", "image_url": {"url": url}})
    if not parts:
        return text
    if len(parts) == 1 and parts[0]["type"] == "text":
        return text
    return parts


def expand_history_messages(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """历史里的 user 消息若带 images（本地图片路径），展开为多模态 content；其余原样返回。

    面板内部历史用 {"role","content"(纯文本),"images"} 保存，便于按 content 比对/撤销某轮；
    发请求前再转成接口格式。
    """
    out: List[Dict[str, Any]] = []
    for m in history:
        images = m.get("images")
        if m.get("role") == "user" and images:
            out.append({"role": "user", "content": build_user_content(m.get("content", ""), images)})
        else:
            out.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    return out


def read_text_attachment(path: str) -> Optional[str]:
    """小体积文本类附件内容（随消息以文本形式发给模型）；过大或读取失败返回 None。"""
    try:
        if os.path.getsize(path) > TEXT_ATTACHMENT_MAX_BYTES:
            return None
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                with open(path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
    except OSError:
        pass
    return None


def _read_docx_text(path: str) -> Optional[str]:
    """用标准库解包 .docx 读取正文段落（表格单元格按行拼接）；失败返回 None。"""
    try:
        import zipfile
        import xml.etree.ElementTree as ET
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml")
        root = ET.fromstring(xml)
        paras: List[str] = []
        for p in root.iter(ns + "p"):
            buf: List[str] = []
            for node in p.iter():
                tag = node.tag
                if tag == ns + "t" and node.text:
                    buf.append(node.text)
                elif tag == ns + "tab":
                    buf.append("\t")
                elif tag in (ns + "br", ns + "cr"):
                    buf.append("\n")
            text = "".join(buf).strip()
            if text:
                paras.append(text)
        return "\n".join(paras) if paras else None
    except Exception:
        return None


def _read_pdf_text(path: str) -> Optional[str]:
    """PDF 正文：pypdf / PyPDF2 任一已安装则读取，否则返回 None（不强制依赖）。"""
    try:
        reader_mod = None
        for name in ("pypdf", "PyPDF2"):
            try:
                reader_mod = __import__(name)
                break
            except ImportError:
                continue
        if reader_mod is None:
            return None
        reader = reader_mod.PdfReader(path)
        pages = []
        for page in reader.pages[:40]:   # 最多 40 页，避免请求体过大
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                continue
        text = "\n".join(t for t in pages if t).strip()
        return text or None
    except Exception:
        return None


def read_attachment_text(path: str) -> Tuple[Optional[str], str]:
    """读取非图片附件的文本内容：返回 (内容, 说明)。

    内容为 None 时说明给出原因（二进制 / 过大 / 读取失败），由调用方写进发给模型的附件块。
    """
    ext = os.path.splitext(path)[1].lower()
    try:
        size = os.path.getsize(path)
    except OSError:
        return None, "文件不存在或无法访问"
    if ext in TEXT_ATTACHMENT_EXT:
        text = read_text_attachment(path)
        if text is None:
            return None, f"文件过大（{size // 1024} KB），未读取内容"
        return text, ""
    if ext == ".docx":
        text = _read_docx_text(path)
        if text is None:
            return None, "无法解析该 Word 文档（可能已损坏或受保护）"
        if len(text) > TEXT_ATTACHMENT_MAX_BYTES:
            return text[:TEXT_ATTACHMENT_MAX_BYTES], "（内容过长，已截断）"
        return text, ""
    if ext == ".pdf":
        text = _read_pdf_text(path)
        if text is None:
            return None, f"未安装 PDF 解析库（pypdf），无法读取内容（{size // 1024} KB）"
        return text, ""
    if ext in (".doc", ".xls", ".xlsx", ".ppt", ".pptx"):
        return None, f"旧版 / 表格类二进制格式，未解析内容（{size // 1024} KB）"
    return None, f"二进制文件（{size // 1024} KB），无法读取内容"


def _format_http_error(status: int, detail: str) -> str:
    text = detail.strip()
    if len(text) > 300:
        text = text[:300] + "..."
    return f"HTTP {status}: {text}" if text else f"HTTP {status}"


# 常见接口路径：填在「API 地址」末尾时会被去掉，只保留提供商基础地址
_ENDPOINT_SUFFIXES: Tuple[str, ...] = (
    "/chat/completions", "/images/generations", "/images/edits", "/models",
)


def api_base_url(api_url: str) -> str:
    """提供商基础地址：去掉末尾的接口路径（/chat/completions、/images/generations、/models …）。

    用户把某个接口的完整地址填进「API 地址」时（例如 `…/v1/images/generations`），
    各个接口仍然能从同一个基础地址正确拼出来。
    """
    u = (api_url or "").strip().rstrip("/")
    changed = True
    while changed:
        changed = False
        for suffix in _ENDPOINT_SUFFIXES:
            if u.endswith(suffix):
                u = u[: -len(suffix)].rstrip("/")
                changed = True
    return u


def normalize_chat_url(api_url: str) -> str:
    """把提供商基础地址规范化为完整的 chat/completions 地址。

    接受 `https://host/v1`、`https://host/v4`、`https://host/compatible-mode/v1`
    等基础地址（自动补 `/chat/completions`），也接受已完整的地址；
    末尾若是其他接口路径（如 `/images/generations`），先去掉再拼。
    """
    base = api_base_url(api_url)
    return base + "/chat/completions" if base else ""


def _models_url(api_url: str) -> str:
    """GET /models 的地址：由基础地址拼出。"""
    base = api_base_url(api_url)
    return base + "/models" if base else ""


def list_models(*, api_key: str, api_url: str, timeout: int = TEST_CONNECTION_TIMEOUT) -> List[str]:
    """拉取 OpenAI 兼容网关的可用模型列表（GET {base}/models → data[].id，按名称排序）。

    失败抛 RuntimeError（含 HTTP 错误详情），便于界面直接提示。
    """
    if not api_key.strip():
        raise RuntimeError("API Key 不能为空")
    url = _models_url(api_url)
    if not url:
        raise RuntimeError("API 地址不能为空")
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Accept": "application/json",
        },
    )
    ctx = ssl.create_default_context()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(_format_http_error(e.code, detail)) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络错误: {e.reason}") from e
    try:
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        resp.close()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"响应不是合法 JSON: {raw[:200]}") from e
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        raise RuntimeError(err.get("message") if isinstance(err, dict) else str(err))
    items = data.get("data") if isinstance(data, dict) else None
    ids: List[str] = []
    for it in items or []:
        mid = it.get("id") if isinstance(it, dict) else None
        if isinstance(mid, str) and mid.strip():
            ids.append(mid.strip())
    return sorted(set(ids))


def _evaluate_connection_payload(data: Dict[str, Any]) -> Tuple[bool, str]:
    """解析响应 JSON，判断是否连通成功。"""
    if data.get("error"):
        err = data["error"]
        if isinstance(err, dict):
            msg = err.get("message") or str(err)
        else:
            msg = str(err)
        return False, msg
    if data.get("choices") is not None:
        return True, ""
    return False, "响应格式无法识别"


def _eval_sse_connection_payload(payload_str: str) -> Optional[Tuple[bool, str]]:
    if not payload_str or payload_str == "[DONE]":
        return None
    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError:
        return None
    return _evaluate_connection_payload(data)


def _check_connection_response(resp) -> Tuple[bool, str]:
    """收到 HTTP 200 后，读取首段响应即可判定连通性（无需等完整生成）。"""
    first_line = resp.readline()
    if not first_line:
        return False, "响应为空"

    first_text = first_line.decode("utf-8", errors="replace")
    stripped = first_text.lstrip()

    if stripped.startswith("{") and not stripped.startswith("data:"):
        rest = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(first_text + rest)
        except json.JSONDecodeError:
            return False, "响应不是合法 JSON"
        return _evaluate_connection_payload(data)

    result = _eval_sse_connection_payload(first_text[5:].strip() if first_text.strip().startswith("data:") else "")
    if result is not None:
        return result

    saw_done = False
    for _ in range(64):
        line_bytes = resp.readline()
        if not line_bytes:
            break
        line = line_bytes.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            continue
        if line == "data: [DONE]":
            saw_done = True
            break
        if not line.startswith("data:"):
            continue
        result = _eval_sse_connection_payload(line[5:].strip())
        if result is not None:
            return result

    if saw_done:
        return False, "流式响应无有效内容"
    return False, "流式响应为空或格式无法识别"


def test_api_connection(
    *,
    api_key: str,
    model: str,
    api_url: str = DEFAULT_API_URL,
    timeout: int = TEST_CONNECTION_TIMEOUT,
) -> Tuple[bool, str]:
    """
    测试 API 连通性：发送极简流式请求，收到有效响应即判定成功（不等完整生成）。
    返回 (是否成功, 失败原因或空字符串)。
    """
    if not api_key.strip():
        return False, "API Key 不能为空"
    if not model.strip():
        return False, "模型名称不能为空"
    if not api_url.strip():
        return False, "API 地址不能为空"

    payload: Dict[str, Any] = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }
    req = _build_request(api_key, payload, api_url.strip())
    ctx = ssl.create_default_context()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        return False, _format_http_error(e.code, detail)
    except urllib.error.URLError as e:
        return False, f"网络错误: {e.reason}"

    try:
        return _check_connection_response(resp)
    finally:
        resp.close()


def _validate_messages(api_key: str, model: str, messages: List[Dict[str, str]]) -> None:
    if not api_key.strip():
        raise ValueError("API Key 不能为空")
    if not model.strip():
        raise ValueError("模型名称不能为空")
    if not messages:
        raise ValueError("messages 不能为空")


def _build_request(
    api_key: str,
    payload: Dict[str, Any],
    api_url: str,
) -> urllib.request.Request:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return urllib.request.Request(
        normalize_chat_url(api_url),
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        },
    )


def _extract_stream_content(data: Dict[str, Any]) -> str:
    if data.get("error"):
        err = data["error"]
        if isinstance(err, dict):
            raise RuntimeError(err.get("message") or str(err))
        raise RuntimeError(str(err))
    choices = data.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    delta = choice.get("delta") or {}
    content = delta.get("content")
    if content:
        return content
    message = choice.get("message") or {}
    content = message.get("content")
    return content or ""


def _extract_message_content(data: Dict[str, Any]) -> str:
    if data.get("error"):
        err = data["error"]
        if isinstance(err, dict):
            raise RuntimeError(err.get("message") or str(err))
        raise RuntimeError(str(err))
    return data["choices"][0]["message"]["content"]


def _parse_sse_line(line: str, on_chunk: Callable[[str], None], parts: List[str]) -> bool:
    """解析单行 SSE，返回 True 表示收到 [DONE]。"""
    line = line.strip()
    if not line or line.startswith(":"):
        return False
    if line == "data: [DONE]":
        return True
    if not line.startswith("data:"):
        return False
    payload_str = line[5:].strip()
    if not payload_str or payload_str == "[DONE]":
        return True
    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError:
        return False
    piece = _extract_stream_content(data)
    if piece:
        parts.append(piece)
        on_chunk(piece)
    return False


def chat_completion_stream(
    *,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    on_chunk: Callable[[str], None],
    api_url: str = DEFAULT_API_URL,
    temperature: Optional[float] = None,
    timeout: int = DEFAULT_TIMEOUT,
    should_stop: Optional[Callable[[], bool]] = None,
) -> str:
    """流式调用 Chat Completions API（stream: true），逐块回调 on_chunk，返回完整文本。"""
    _validate_messages(api_key, model, messages)

    payload: Dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
        "stream": True,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    req = _build_request(api_key, payload, api_url)
    ctx = ssl.create_default_context()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络错误: {e.reason}") from e

    def _check_cancelled() -> None:
        if should_stop and should_stop():
            try:
                resp.close()
            except Exception:
                pass
            raise ChatCancelledError()

    parts: List[str] = []
    try:
        _check_cancelled()
        first_line = resp.readline()
        if not first_line:
            raise RuntimeError("流式响应为空")

        first_text = first_line.decode("utf-8", errors="replace")
        stripped = first_text.lstrip()

        # 网关忽略 stream 时返回整包 JSON
        if stripped.startswith("{") and not stripped.startswith("data:"):
            rest = resp.read().decode("utf-8", errors="replace")
            raw = first_text + rest
            data = json.loads(raw)
            text = _extract_message_content(data)
            if text:
                on_chunk(text)
            return text or ""

        if _parse_sse_line(first_text, on_chunk, parts):
            return "".join(parts)

        while True:
            _check_cancelled()
            line_bytes = resp.readline()
            if not line_bytes:
                break
            if _parse_sse_line(line_bytes.decode("utf-8", errors="replace"), on_chunk, parts):
                break
    finally:
        resp.close()

    text = "".join(parts)
    if not text:
        raise RuntimeError("流式响应为空或格式无法识别")
    return text


def chat_completion(
    *,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    api_url: str = DEFAULT_API_URL,
    temperature: Optional[float] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """非流式调用 Chat Completions API，返回 assistant 文本内容。"""
    _validate_messages(api_key, model, messages)

    payload: Dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    req = _build_request(api_key, payload, api_url)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络错误: {e.reason}") from e

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"响应不是合法 JSON: {raw[:500]}") from e

    try:
        return _extract_message_content(data)
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"无法解析响应: {raw[:500]}") from e


def build_debug_request_snippet(
    *,
    api_key: str = "YOUR_API_KEY",
    model: str = "gpt-4o-mini",
    user_content: str = "Hello!",
    api_url: str = DEFAULT_API_URL,
    stream: bool = False,
) -> str:
    """生成可复制的 Python 调试脚本。"""
    stream_line = ',\n    "stream": True' if stream else ""
    if stream:
        read_block = '''
for raw_line in resp:
    line = raw_line.decode("utf-8").strip()
    if not line.startswith("data:"):
        continue
    payload_str = line[5:].strip()
    if payload_str in ("", "[DONE]"):
        continue
    chunk = json.loads(payload_str)
    piece = chunk["choices"][0]["delta"].get("content") or ""
    if piece:
        print(piece, end="", flush=True)
print()
'''
    else:
        read_block = '''
    result = json.loads(resp.read().decode("utf-8"))
print(result["choices"][0]["message"]["content"])
'''
    return f'''import json
import urllib.request

API_URL = "{api_url}"
API_KEY = "{api_key}"
MODEL = "{model}"

payload = {{
    "model": MODEL,
    "messages": [
        {{"role": "user", "content": {json.dumps(user_content, ensure_ascii=False)}}}
    ]{stream_line}
}}

req = urllib.request.Request(
    API_URL,
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    method="POST",
    headers={{
        "Authorization": f"Bearer {{API_KEY}}",
        "Content-Type": "application/json",
    }},
)

with urllib.request.urlopen(req, timeout=120) as resp:
{read_block}
'''


if __name__ == "__main__":
    import os
    import sys

    key = os.environ.get("OPENAI_API_KEY", "YOUR_API_KEY")
    if key == "YOUR_API_KEY":
        print("提示: 设置环境变量 OPENAI_API_KEY 后可直接测试")
        print()
        print(build_debug_request_snippet(api_key=key, stream=True))
        sys.exit(0)

    def _print_chunk(s: str) -> None:
        print(s, end="", flush=True)

    text = chat_completion_stream(
        api_key=key,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello!"}],
        on_chunk=_print_chunk,
    )
    print()
    print("--- full length:", len(text))
