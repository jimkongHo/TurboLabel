"""
Agent API 凭据存储：Windows 注册表 + DPAPI（仅当前用户可解密，不落本地文件）。

多提供商模型：
- 提供商列表（标识 / 显示名称 / API 地址 / 协议 / 模型目录）以 JSON 存于注册表 `providers`；
- 每个提供商的 API Key 单独 DPAPI 加密，存于 `provider_keys/<id>/api_key_enc`；
- `active_provider` + `active_model` 记录当前生效的提供商与模型；
- 旧版单套配置（api_url / model / api_key_enc）在首次读取时自动迁移为一个
  「自定义模型 API」提供商，并一并写入 DeepSeek / 通义千问 / 智谱 预置模板。
"""

from __future__ import annotations

import base64
import json
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSettings

_ORG = "TurboLabel"
_APP = "LabelAgent"

# ---- 多提供商键 ----
_KEY_PROVIDERS = "providers"
_KEY_ACTIVE_PROVIDER = "active_provider"
_KEY_ACTIVE_MODEL = "active_model"
_KEY_PROVIDER_KEY_ENC = "provider_keys/{pid}/api_key_enc"

PROTOCOL_OPENAI_CHAT = "openai_chat"
# (协议值, 界面显示名)：目前只实现 OpenAI Chat Completions（DeepSeek / 通义 / 智谱 /
# Moonshot / OpenRouter / Ollama 等均兼容），下拉框保留以便后续扩展。
PROTOCOLS: Tuple[Tuple[str, str], ...] = (
    (PROTOCOL_OPENAI_CHAT, "OpenAI Chat Completions"),
)

_CHAT_SUFFIX = "/chat/completions"

# 模型类型：对话（Chat Completions）/ 图像生成 / 视频生成（视频为预留，第二期接入）
KIND_CHAT = "chat"
KIND_IMAGE = "image"
KIND_VIDEO = "video"
KINDS: Tuple[Tuple[str, str], ...] = (
    (KIND_CHAT, "对话"), (KIND_IMAGE, "图像"), (KIND_VIDEO, "视频"),
)
_KIND_SET = {k for k, _ in KINDS}
_KIND_LABELS = dict(KINDS)

# 「创作」模式当前使用的图像模型（与对话模式的 active_provider / active_model 分开记忆）
_KEY_MEDIA_ACTIVE_PROVIDER = "media_active_provider"
_KEY_MEDIA_ACTIVE_MODEL = "media_active_model"


def _model(mid: str, name: str = "", kind: str = KIND_CHAT) -> Dict[str, str]:
    return {"id": mid, "name": name or "", "kind": kind}


def model_kind(model: dict) -> str:
    """模型类型；旧记录没有 kind 字段时视为对话模型。"""
    k = str((model or {}).get("kind", KIND_CHAT) or KIND_CHAT)
    return k if k in _KIND_SET else KIND_CHAT


def models_of(provider: Optional[dict], kind: str) -> List[Dict[str, str]]:
    """某提供商下指定类型的模型（保持目录顺序）。"""
    return [m for m in ((provider or {}).get("models") or []) if model_kind(m) == kind]


# 预置提供商模板（用户只需填 Key 即可使用；可删除）
PRESET_PROVIDERS: List[Dict] = [
    {
        "id": "deepseek", "name": "DeepSeek", "base_url": "https://api.deepseek.com/v1",
        "protocol": PROTOCOL_OPENAI_CHAT,
        "models": [
            _model("deepseek-chat", "DeepSeek-V3"), _model("deepseek-reasoner", "DeepSeek-R1"),
        ],
    },
    {
        "id": "agnes", "name": "Agnes",
        "base_url": "https://apihub.agnes-ai.com/v1",
        "protocol": PROTOCOL_OPENAI_CHAT,
        "models": [
            _model("agnes-3.0-pro", "Agnes 3.0 Pro"), _model("agnes-3.0-flash", "Agnes 3.0 Flash"),
            _model("agnes-2.5-flash", "Agnes 2.5 Flash"), _model("agnes-2.0-flash", "Agnes 2.0 Flash"),
        ],
    },
    {
        "id": "qwen", "name": "通义千问",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "protocol": PROTOCOL_OPENAI_CHAT,
        "models": [
            _model("qwen-plus", "通义千问-Plus"), _model("qwen-max", "通义千问-Max"),
            _model("qwen-turbo", "通义千问-Turbo"),
            _model("qwen-image-2.1-turbo", "千问图像 2.1 Turbo", KIND_IMAGE),
            _model("wan3.0-video", "通义万相 3.0 视频", KIND_VIDEO),
        ],
    },
    {
        "id": "zhipu", "name": "智谱", "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "protocol": PROTOCOL_OPENAI_CHAT,
        "models": [
            _model("glm-4.5", "GLM-4.5"), _model("glm-4.5-air", "GLM-4.5-Air"),
            _model("glm-4-flash", "GLM-4-Flash"),
            _model("glm-image", "GLM-Image", KIND_IMAGE),
            _model("cogvideox-3", "CogVideoX-3", KIND_VIDEO),
        ],
    },
    {
        # OpenRouter 聚合了多家厂商的模型，模型 ID 形如「厂商/模型名」；完整列表可用「获取可用模型」拉取
        "id": "openrouter", "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
        "protocol": PROTOCOL_OPENAI_CHAT,
        "models": [
            _model("openrouter/auto", "自动路由"), _model("openai/gpt-4.1-mini", "GPT-4.1 Mini"),
            _model("openai/gpt-4", "GPT-4"),
        ],
    },
]
_PRESET_IDS = {p["id"] for p in PRESET_PROVIDERS}


def _settings() -> QSettings:
    return QSettings(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, _ORG, _APP)


def _dpapi_available() -> bool:
    return sys.platform == "win32"


def _encrypt(plain: str) -> str:
    if not plain:
        return ""
    if not _dpapi_available():
        raise RuntimeError("当前系统不支持 DPAPI，无法安全保存 API Key")
    import ctypes
    import ctypes.wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", ctypes.wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_byte)),
        ]

    raw = plain.encode("utf-8")
    blob_in = DATA_BLOB(
        len(raw),
        ctypes.cast(ctypes.create_string_buffer(raw), ctypes.POINTER(ctypes.c_byte)),
    )
    blob_out = DATA_BLOB()
    if not ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
    ):
        raise OSError("CryptProtectData 失败")
    try:
        protected = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)
    return base64.b64encode(protected).decode("ascii")


def _decrypt(token: str) -> str:
    if not token:
        return ""
    if not _dpapi_available():
        raise RuntimeError("当前系统不支持 DPAPI，无法读取 API Key")
    import ctypes
    import ctypes.wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", ctypes.wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_byte)),
        ]

    protected = base64.b64decode(token.encode("ascii"))
    blob_in = DATA_BLOB(
        len(protected),
        ctypes.cast(ctypes.create_string_buffer(protected), ctypes.POINTER(ctypes.c_byte)),
    )
    blob_out = DATA_BLOB()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
    ):
        raise OSError("CryptUnprotectData 失败")
    try:
        raw = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)
    return raw.decode("utf-8")


# ---------------------------------------------------------------------------
# 提供商数据
# ---------------------------------------------------------------------------

def make_provider_id(name: str, existing_ids: Sequence[str] = ()) -> str:
    """由显示名称派生标识：小写字母开头，仅含小写字母/数字/下划线，自动去重。"""
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)
    if not slug or not slug[0].isalpha():
        slug = "prov_" + slug if slug else "provider"
    ids = set(existing_ids or ())
    cand, n = slug, 2
    while cand in ids:
        cand = f"{slug}_{n}"
        n += 1
    return cand


def is_valid_provider_id(pid: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9_]*", pid or ""))


def normalize_provider(p: dict) -> Optional[dict]:
    """清洗单个提供商记录（来自注册表 JSON / UI），不合法返回 None。"""
    if not isinstance(p, dict):
        return None
    pid = str(p.get("id", "")).strip()
    if not is_valid_provider_id(pid):
        return None
    models: List[Dict[str, str]] = []
    seen = set()
    for m in (p.get("models") or []):
        if isinstance(m, dict):
            mid = str(m.get("id", "")).strip()
            name = str(m.get("name", "")).strip()
            kind = model_kind(m)
        else:
            mid, name, kind = str(m).strip(), "", KIND_CHAT
        if mid and mid not in seen:
            seen.add(mid)
            models.append(_model(mid, name, kind))
    protocol = str(p.get("protocol", PROTOCOL_OPENAI_CHAT))
    if protocol not in {k for k, _ in PROTOCOLS}:
        protocol = PROTOCOL_OPENAI_CHAT
    return {
        "id": pid,
        "name": str(p.get("name", "")).strip() or pid,
        "base_url": str(p.get("base_url", "")).strip(),
        "protocol": protocol,
        "models": models,
        # 不存在「内置不可删」提供商：预置模板创建的提供商同样是普通记录（可编辑/可删除）
        "builtin": False,
        "preset": bool(p.get("preset", False)) or pid in _PRESET_IDS,   # 由内置目录（第三方）创建
    }


def base_url_from_chat_url(url: str) -> str:
    """把完整的接口地址还原为提供商基础地址（…/v1）。

    除了 /chat/completions，也去掉 /images/generations、/models 等接口路径：
    用户把某个接口的完整地址填进「API 地址」时，对话、模型列表、图像生成仍能各自拼对。
    """
    from llm_agent_client import api_base_url   # 延迟导入：避免与网络客户端互相依赖
    return api_base_url(url)


def load_providers() -> List[dict]:
    """返回清洗后的提供商列表；尚未初始化时返回空列表（由 ensure_providers 负责）。"""
    s = _settings()
    raw = s.value(_KEY_PROVIDERS, "")
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        try:
            items = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            items = []
    out: List[dict] = []
    for p in items if isinstance(items, list) else []:
        n = normalize_provider(p)
        if n is not None:
            out.append(n)
    return out


def save_providers(providers: Sequence[dict]) -> List[dict]:
    """整表保存提供商列表，返回清洗后的列表。"""
    cleaned: List[dict] = []
    for p in providers or []:
        n = normalize_provider(p)
        if n is not None and all(c["id"] != n["id"] for c in cleaned):
            cleaned.append(n)
    s = _settings()
    s.setValue(_KEY_PROVIDERS, json.dumps(cleaned, ensure_ascii=False))
    s.sync()
    return cleaned


def find_provider(providers: Sequence[dict], pid: str) -> Optional[dict]:
    for p in providers or []:
        if p.get("id") == pid:
            return p
    return None


# ---------------------------------------------------------------------------
# 提供商 API Key（DPAPI）
# ---------------------------------------------------------------------------

def provider_key_exists(pid: str) -> bool:
    s = _settings()
    return bool(s.value(_KEY_PROVIDER_KEY_ENC.format(pid=pid), ""))


def load_provider_key(pid: str) -> str:
    """解密某提供商的 API Key；未保存或解密失败返回空串。"""
    s = _settings()
    enc = s.value(_KEY_PROVIDER_KEY_ENC.format(pid=pid), "") or ""
    if not enc:
        return ""
    try:
        return _decrypt(enc)
    except Exception:
        return ""


def save_provider_key(pid: str, api_key: Optional[str]) -> None:
    """api_key 为 None 保留原 Key；空串删除；非空则加密覆盖。"""
    if not pid:
        return
    s = _settings()
    key = _KEY_PROVIDER_KEY_ENC.format(pid=pid)
    if api_key is None:
        return
    token = (api_key or "").strip()
    if token:
        s.setValue(key, _encrypt(token))
    else:
        s.remove(key)
    s.sync()


def delete_provider_key(pid: str) -> None:
    s = _settings()
    s.remove(_KEY_PROVIDER_KEY_ENC.format(pid=pid))
    s.sync()


# ---------------------------------------------------------------------------
# 当前生效的提供商 / 模型
# ---------------------------------------------------------------------------

def load_active(providers: Optional[Sequence[dict]] = None) -> Tuple[str, str]:
    """返回 (provider_id, model_id)。记录失效时回退到第一个已配置（有 Key）且有模型的提供商。"""
    s = _settings()
    providers = list(providers) if providers is not None else load_providers()
    pid = str(s.value(_KEY_ACTIVE_PROVIDER, "") or "")
    mid = str(s.value(_KEY_ACTIVE_MODEL, "") or "")
    p = find_provider(providers, pid)
    if p is None:
        p = next((c for c in providers if models_of(c, KIND_CHAT) and provider_key_exists(c["id"])), None) \
            or next((c for c in providers if models_of(c, KIND_CHAT)), None)
        pid = p["id"] if p else ""
        mid = ""
    if p is not None:
        # 对话只在对话模型之间选择：图像 / 视频模型不会成为对话的生效模型
        ids = [m["id"] for m in models_of(p, KIND_CHAT)]
        if mid not in ids:
            mid = ids[0] if ids else ""
    return pid, mid


def save_active(pid: str, mid: str) -> None:
    s = _settings()
    s.setValue(_KEY_ACTIVE_PROVIDER, pid or "")
    s.setValue(_KEY_ACTIVE_MODEL, mid or "")
    s.sync()


def active_credentials(providers: Optional[Sequence[dict]] = None) -> Tuple[str, str, str]:
    """返回当前生效的 (api_url, model, api_key)；未配置时三项均为空。

    api_url 为完整的 chat/completions 地址。
    """
    providers = list(providers) if providers is not None else load_providers()
    pid, mid = load_active(providers)
    p = find_provider(providers, pid)
    if p is None or not mid:
        return "", "", ""
    base = base_url_from_chat_url(p.get("base_url") or "")
    if not base:
        return "", "", ""
    return base + _CHAT_SUFFIX, mid, load_provider_key(pid)


# ---------------------------------------------------------------------------
# 「创作」模式：当前使用的图像模型
# ---------------------------------------------------------------------------

def load_media_active(providers: Optional[Sequence[dict]] = None,
                      kinds: Sequence[str] = (KIND_IMAGE, KIND_VIDEO)) -> Tuple[str, str]:
    """返回「创作」模式当前生效的 (provider_id, model_id)，只在指定类型的模型中选择。

    默认在图像与视频模型之间选择（选中的是哪一类由 model_kind 决定）。
    记录失效时回退到第一个已配置（有 Key）且有该类型模型的提供商。
    """
    providers = list(providers) if providers is not None else load_providers()

    def _media_models(p: dict) -> List[Dict[str, str]]:
        return [m for m in ((p or {}).get("models") or []) if model_kind(m) in set(kinds)]

    s = _settings()
    pid = str(s.value(_KEY_MEDIA_ACTIVE_PROVIDER, "") or "")
    mid = str(s.value(_KEY_MEDIA_ACTIVE_MODEL, "") or "")
    p = find_provider(providers, pid)
    if p is None or not _media_models(p):
        p = next((c for c in providers if _media_models(c) and provider_key_exists(c["id"])), None) \
            or next((c for c in providers if _media_models(c)), None)
        pid, mid = (p["id"] if p else ""), ""
    if p is not None:
        ids = [m["id"] for m in _media_models(p)]
        if mid not in ids:
            mid = ids[0] if ids else ""
    return pid, mid


def save_media_active(pid: str, mid: str) -> None:
    s = _settings()
    s.setValue(_KEY_MEDIA_ACTIVE_PROVIDER, pid or "")
    s.setValue(_KEY_MEDIA_ACTIVE_MODEL, mid or "")
    s.sync()


def media_credentials(providers: Optional[Sequence[dict]] = None,
                      pid: str = "", mid: str = "") -> Tuple[str, str, str, str, str]:
    """返回「创作」模式发起生成所需的 (提供商基础地址, 模型 ID, API Key, 提供商 ID, 提供商名称)。

    未指定 (pid, mid) 时取当前生效的图像 / 视频模型；未配置时各项为空。
    基础地址不拼接口路径：图像接口路径由 media_agent_client 按服务商补全。
    """
    providers = list(providers) if providers is not None else load_providers()
    if not pid or not mid:
        pid, mid = load_media_active(providers)
    p = find_provider(providers, pid)
    if p is None or not mid:
        return "", "", "", "", ""
    base = base_url_from_chat_url(p.get("base_url") or "")
    if not base:
        return "", "", "", "", ""
    return base, mid, load_provider_key(pid), pid, p.get("name") or pid


# ---------------------------------------------------------------------------
# 提供商初始化
# ---------------------------------------------------------------------------

def ensure_providers() -> List[dict]:
    """返回提供商列表；首次运行（尚未初始化）时写入空列表并返回。

    预置模板**不会**写入提供商列表：它们只是
    「添加模型提供商 → 第三方」下拉里的内置目录，用户填写密钥保存后才成为卡片。
    """
    s = _settings()
    if s.contains(_KEY_PROVIDERS):
        return load_providers()
    return save_providers([])


# ---------------------------------------------------------------------------
# 兼容入口（按「当前提供商」读写）
# ---------------------------------------------------------------------------

def has_saved_api_key() -> bool:
    pid, _ = load_active()
    return bool(pid) and provider_key_exists(pid)


def is_profile_configured() -> bool:
    """是否已完成 Agent API 配置（以当前提供商是否保存过 API Key 为准）。"""
    return has_saved_api_key()


def load_credentials() -> Tuple[str, str, str]:
    """返回当前生效的 (api_url, model, api_key)。未完成配置时三项均为空。"""
    return active_credentials(ensure_providers())


def save_credentials(api_url: str, model: str, api_key: Optional[str] = None) -> None:
    """兼容旧调用：把地址 / 模型写回当前提供商；api_key 为 None 时保留原 Key。"""
    providers = ensure_providers()
    pid, _ = load_active(providers)
    p = find_provider(providers, pid)
    if p is None:
        return
    base = base_url_from_chat_url(api_url)
    if base:
        p["base_url"] = base
    mid = (model or "").strip()
    if mid and all(m["id"] != mid for m in p["models"]):
        p["models"].append(_model(mid))
    save_providers(providers)
    if mid:
        save_active(pid, mid)
    if api_key is not None:
        save_provider_key(pid, api_key)


def clear_api_key() -> None:
    pid, _ = load_active()
    if pid:
        delete_provider_key(pid)
