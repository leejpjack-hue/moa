"""Protocol-aware model registry for the three providers.

Two wire protocols are spoken here:
  - OpenAI Chat Completions  -> z.ai (GLM), opencode Zen
  - Anthropic Messages       -> MiniMax  (POST {base}/v1/messages)

Tokens, endpoints and upstream model ids all come from `.env` (auto-loaded).
Edit `.env`, never this file, to fix a key / URL / model id.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from contextvars import ContextVar
from typing import AsyncIterator, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError

# Transient connection failures worth retrying (stale keep-alive, drops, etc.).
_RETRY_EXC = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError,
              httpx.WriteError, httpx.PoolTimeout, httpx.ConnectTimeout)

# OpenCode Go (and some other gateways) reject any temperature except 1 for
# these reasoning models. Sending 0.3 / 0.7 surfaces:
#   invalid_request_error invalid temperature: only 1 is allowed for this model
_TEMP_FIXED_ONE_PREFIXES = ("kimi-k3", "gpt-5.6-luna")

# Per-model output caps (OpenCode Go rejects over-cap max_tokens with HTTP 400).
_MAX_OUTPUT_TOKENS = {
    "claude-haiku-5-5": 128_000,
}

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

TIMEOUT = float(os.getenv("MOA_TIMEOUT", "120"))

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
PROVIDERS: Dict[str, dict] = {
    "minimax": {
        "protocol": "anthropic",
        "base_url": os.getenv("MINIMAX_BASE_URL", "https://api.minimaxi.com/anthropic"),
        "token": os.getenv("MINIMAX_API_KEY", ""),
    },
    "minimax-oai": {
        "protocol": "openai",
        # MiniMax's OpenAI-compatible endpoint (same key as the Anthropic one) —
        # supports tool calls, so M3 can drive the tool loop here.
        "base_url": os.getenv("MINIMAX_OAI_BASE_URL", "https://api.minimaxi.com/v1"),
        "token": os.getenv("MINIMAX_API_KEY", ""),
    },
    "zai": {
        "protocol": "openai",
        # z.ai *Coding Plan* endpoint (subscription quota), not the general /api/paas/v4.
        "base_url": os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/coding/paas/v4"),
        "token": os.getenv("ZAI_API_KEY", ""),
    },
    "opencode": {
        "protocol": "openai",
        # OpenCode *Go* subscription endpoint (note the /go/), not pay-per-token /zen/v1.
        "base_url": os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/zen/go/v1"),
        "token": os.getenv("OPENCODE_API_KEY", ""),
    },
}

# ---------------------------------------------------------------------------
# Models: logical key -> (provider, upstream model id)
# Ids confirmed against the live catalogs on 2026-06-20: z.ai Coding Plan
# (/api/coding/paas/v4) and OpenCode Go (/zen/go/v1). All six are available.
# ---------------------------------------------------------------------------
MODELS: Dict[str, Tuple[str, str]] = {
    "minimax-m3":        ("minimax",  os.getenv("MINIMAX_MODEL",        "MiniMax-M3")),
    # MiniMax M3 via MiniMax's OpenAI-compatible endpoint (OpenAI protocol) — used
    # as the tool-driving M3 in m3judge mode; same key as the Anthropic entry above.
    "minimax-m3-oai":    ("minimax-oai", os.getenv("MINIMAX_OAI_MODEL", "MiniMax-M3")),
    # Lower/faster MiniMax model — fallback when M3 stalls (same MiniMax key).
    "minimax-m2.7":      ("minimax-oai", os.getenv("MINIMAX_M27_MODEL", "MiniMax-M2.7")),
    "minimax-m3.1-flash": ("minimax", os.getenv("MINIMAX_M31_FLASH_MODEL", "MiniMax-M3.1-flash")),
    "minimax-m3.1-flash-oai": ("minimax-oai", os.getenv("MINIMAX_M31_FLASH_OAI_MODEL", "MiniMax-M3.1-flash")),
    "glm-5.2":           ("zai",      os.getenv("GLM_MODEL",            "glm-5.2")),
    "glm-5.3":           ("zai",      os.getenv("GLM_53_MODEL",         "glm-5.3")),
    "glm-5.3-flash":     ("zai",      os.getenv("GLM_53_FLASH_MODEL",   "glm-5.3-flash")),
    "deepseek-v4-pro":   ("opencode", os.getenv("DEEPSEEK_PRO_MODEL",   "deepseek-v4-pro")),
    # OpenCode Go dropped deepseek-v4-flash ("Model is unavailable"); alias to v4.1.
    "deepseek-v4-flash": ("opencode", os.getenv("DEEPSEEK_FLASH_MODEL", "deepseek-v4.1-flash")),
    "deepseek-v4.1-flash": ("opencode", os.getenv("DEEPSEEK_V41_FLASH_MODEL", "deepseek-v4.1-flash")),
    # mimo-v2.5 is deprecated on Go (410); default upstream is mimo-v2.6-flash.
    "mimo-v2.5":         ("opencode", os.getenv("MIMO_MODEL",           "mimo-v2.6-flash")),
    "mimo-v2.6-flash":   ("opencode", os.getenv("MIMO_V26_FLASH_MODEL", "mimo-v2.6-flash")),
    "gpt-5.6-luna":      ("opencode", os.getenv("GPT_LUNA_MODEL",       "gpt-5.6-luna")),
    "claude-haiku-5-5":  ("opencode", os.getenv("CLAUDE_HAIKU_MODEL",   "claude-haiku-5-5")),
    "mimo-v2.5-pro":     ("opencode", os.getenv("MIMO_PRO_MODEL",       "mimo-v2.5-pro")),
    "kimi-k2.7-code":    ("opencode", os.getenv("KIMI_CODE_MODEL",      "kimi-k2.7-code")),
    "kimi-k3":           ("opencode", os.getenv("KIMI_K3_MODEL",        "kimi-k3")),
    "qwen3.7-plus":      ("opencode", os.getenv("QWEN_MODEL",           "qwen3.7-plus")),
    "gemini-4-argon":    ("opencode", os.getenv("GEMINI_4_ARGON_MODEL", "gemini-4-argon")),
}


def provider_of(model_key: str) -> str:
    return MODELS[model_key][0]


def _upstream_id(model_key: str) -> str:
    return MODELS[model_key][1] if model_key in MODELS else model_key


def _temperature_locked_to_one(model_key: str) -> bool:
    ident = f"{model_key} {_upstream_id(model_key)}".lower()
    return any(p in ident for p in _TEMP_FIXED_ONE_PREFIXES)


def _coerce_temperature(model_key: str, temperature: Optional[float]) -> Optional[float]:
    if temperature is None:
        return 1.0 if _temperature_locked_to_one(model_key) else None
    if _temperature_locked_to_one(model_key):
        return 1.0
    return temperature


def _clamp_max_tokens(model_key: str, max_tokens: int) -> int:
    ident = f"{model_key} {_upstream_id(model_key)}".lower()
    for prefix, cap in _MAX_OUTPUT_TOKENS.items():
        if prefix in ident:
            return min(int(max_tokens), cap)
    return int(max_tokens)


def _is_temp_rejected(err: Exception) -> bool:
    msg = str(err).lower()
    return "temperature" in msg and ("only 1" in msg or "invalid temperature" in msg)


def _apply_locked_temperature(model_key: str, payload: dict) -> dict:
    """Force temperature=1 on request bodies for models that require it."""
    if not _temperature_locked_to_one(model_key):
        return payload
    out = dict(payload)
    out["temperature"] = 1
    return out


# ---------------------------------------------------------------------------
# OpenCode Go session affinity
# ---------------------------------------------------------------------------
# Go returns HTTP 400 MissingSessionID unless every request carries
# x-opencode-session. Docs also ask for a non-generic User-Agent.
# https://opencode.ai/v2/docs/console/go/#where-can-i-use-it
OPENCODE_SESSION_HEADER = "x-opencode-session"
_OPENCODE_UA = os.getenv("OPENCODE_USER_AGENT", "moa-proxy/1.0")
_opencode_session: ContextVar[Optional[str]] = ContextVar("opencode_session", default=None)


def set_opencode_session(session_id: Optional[str]) -> None:
    """Bind the session id for this inbound request (and its auxiliary calls)."""
    _opencode_session.set((session_id or "").strip() or None)


def session_id_from_messages(messages: List[dict]) -> str:
    """Stable opaque id from the conversation seed (first system + first user)."""
    parts: List[str] = []
    for role in ("system", "user"):
        for m in messages:
            if m.get("role") != role:
                continue
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(
                    str(b.get("text", "")) if isinstance(b, dict) else str(b)
                    for b in content
                )
            parts.append(f"{role}:{content or ''}")
            break
    seed = "\n".join(parts) if parts else uuid.uuid4().hex
    digest = hashlib.sha256(seed.encode("utf-8", errors="replace")).hexdigest()[:32]
    return f"ses_{digest}"


def resolve_opencode_session(request_headers: Optional[dict] = None,
                             messages: Optional[List[dict]] = None) -> str:
    """Prefer a client-supplied session header, else hash the conversation seed."""
    if request_headers:
        for key in (OPENCODE_SESSION_HEADER, "x-session-id", "x-conversation-id"):
            for hk, hv in request_headers.items():
                if hk.lower() == key and hv and str(hv).strip():
                    return str(hv).strip()
    if messages:
        return session_id_from_messages(messages)
    return f"oneshot-{uuid.uuid4().hex[:16]}"


def _opencode_session_id() -> str:
    current = _opencode_session.get()
    if current:
        return current
    # Standalone callers (bench, smoke) with no inbound bind — ephemeral oneshot.
    return f"oneshot-{uuid.uuid4().hex[:16]}"


def _provider_headers(provider: str) -> Dict[str, str]:
    """Auth + OpenCode-required affinity / UA headers for raw httpx calls."""
    p = PROVIDERS[provider]
    headers = {
        "Authorization": f"Bearer {p['token']}",
        "Content-Type": "application/json",
    }
    if provider == "opencode":
        headers[OPENCODE_SESSION_HEADER] = _opencode_session_id()
        headers["User-Agent"] = _OPENCODE_UA
    return headers


def _openai_extra_headers(provider: str) -> Optional[Dict[str, str]]:
    if provider != "opencode":
        return None
    return {
        OPENCODE_SESSION_HEADER: _opencode_session_id(),
        "User-Agent": _OPENCODE_UA,
    }


# ---------------------------------------------------------------------------
# Clients (lazy)
# ---------------------------------------------------------------------------
_openai_clients: Dict[str, AsyncOpenAI] = {}
_http: Optional[httpx.AsyncClient] = None


def _openai_client(provider: str) -> AsyncOpenAI:
    if provider not in _openai_clients:
        p = PROVIDERS[provider]
        kwargs: dict = dict(
            base_url=p["base_url"],
            api_key=p["token"] or "sk-noauth",
            timeout=TIMEOUT,
            max_retries=2,
        )
        if provider == "opencode":
            # Static UA on the client; session id still goes per-request via
            # extra_headers because it must stay stable per conversation.
            kwargs["default_headers"] = {"User-Agent": _OPENCODE_UA}
        _openai_clients[provider] = AsyncOpenAI(**kwargs)
    return _openai_clients[provider]


def _http_client() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=TIMEOUT)
    return _http


# ---------------------------------------------------------------------------
# Anthropic (MiniMax) helpers
# ---------------------------------------------------------------------------
# Reasoning-effort control. OpenCode Go / z.ai honor `thinking` on/off. Graded
# APIs also accept `reasoning_effort`. We send both when the level is medium /
# high / max so gateways that only honor one still get a signal.
# "minimal"/"low"/"off" => think OFF; "medium"/"high"/"max" => think ON + effort.
#
# Exception: some OpenCode Go models reject bare `thinking` on chat/completions
# (openai-responses for gpt-*-luna; anthropic-messages for claude-haiku-*;
# gemini-4-argon returns a fast 503 "Endpoint is unavailable" instead of 400).
# Those accept `reasoning_effort` only: none|low|medium|high|xhigh|max.
_THINK_OFF = {"minimal", "low", "off", "none", "disabled", "false"}
_THINK_ON = {"medium", "high", "max", "xhigh", "on", "enabled", "true"}
_GRADED_EFFORT = {"medium", "high", "max", "xhigh"}
_EFFORT_ONLY_REASONING_PREFIXES = (
    "gpt-5.6-luna", "gpt-6-luna", "claude-haiku-5-5", "claude-haiku",
    # Go maps bare `thinking` on Argon to a fast 503 "Endpoint is unavailable".
    "gemini-4-argon",
)
_EFFORT_ONLY_OFF = {"minimal", "off", "none", "disabled", "false"}


def _uses_effort_only_reasoning(model_key: str) -> bool:
    ident = f"{model_key} {_upstream_id(model_key)}".lower()
    return any(p in ident for p in _EFFORT_ONLY_REASONING_PREFIXES)


# Back-compat alias used by older tests / call sites.
_uses_responses_reasoning = _uses_effort_only_reasoning


def _openai_reasoning_extra(reasoning: Optional[str],
                            model_key: Optional[str] = None) -> Optional[dict]:
    if not reasoning:
        return None
    r = reasoning.lower()
    if model_key and _uses_effort_only_reasoning(model_key):
        # Never send `thinking` (400s). Map levels to effort.
        if r in _EFFORT_ONLY_OFF:
            return {"reasoning_effort": "none"}
        if r == "low":
            return {"reasoning_effort": "low"}
        if r in _GRADED_EFFORT:
            return {"reasoning_effort": r}
        if r in _THINK_ON:
            return {"reasoning_effort": "medium"}
        return None
    if r in _THINK_OFF:
        return {"thinking": {"type": "disabled"}}
    if r in _THINK_ON:
        extra: dict = {"thinking": {"type": "enabled"}}
        if r in _GRADED_EFFORT:
            extra["reasoning_effort"] = r
        return extra
    return None


def _merge_reasoning(payload: dict, reasoning: Optional[str],
                     model_key: Optional[str] = None) -> dict:
    """Attach thinking / reasoning_effort unless the body already set them."""
    out = dict(payload)
    if model_key and _uses_effort_only_reasoning(model_key):
        # Drop incompatible thinking / nested reasoning blobs clients may send.
        out.pop("thinking", None)
        if isinstance(out.get("reasoning"), dict):
            out.pop("reasoning", None)
    extra = _openai_reasoning_extra(reasoning, model_key)
    if not extra:
        return out
    for key, value in extra.items():
        out.setdefault(key, value)
    return out


def _textify_content(content) -> str:
    """Flatten multimodal content blocks to plain text for text-only upstreams.

    z.ai GLM and MiniMax Anthropic reject image_url / non-text parts with HTTP 400.
    OpenCode Haiku also frequently fails image decode. complete()/stream() always
    textify; forward_chat_* keep the original body for vision-capable drivers.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype in ("text", "input_text") or ("text" in block and btype is None):
                parts.append(str(block.get("text") or ""))
            elif btype in ("image_url", "image", "input_image"):
                parts.append("[image]")
            elif btype == "input_file":
                parts.append("[file]")
            elif "text" in block:
                parts.append(str(block.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _text_only_messages(messages: List[dict]) -> List[dict]:
    out: List[dict] = []
    for m in messages:
        nm = dict(m)
        if "content" in nm:
            nm["content"] = _textify_content(nm.get("content"))
        out.append(nm)
    return out


def _split_system(messages: List[dict]) -> Tuple[str, List[dict]]:
    system = "\n\n".join(
        _textify_content(m["content"])
        for m in messages if m.get("role") == "system" and m.get("content")
    )
    conv = [
        {"role": m["role"], "content": _textify_content(m.get("content"))}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    return system, conv


async def _anthropic_complete(provider: str, model_id: str, messages: List[dict],
                              temperature: float, max_tokens: int,
                              reasoning: Optional[str] = None) -> str:
    p = PROVIDERS[provider]
    system, conv = _split_system(messages)
    payload: dict = {
        "model": model_id,
        "messages": conv,
        "max_tokens": max_tokens,
    }
    level = (reasoning or "").lower()
    if level in _THINK_ON and max_tokens > 1280:
        # Anthropic extended thinking requires temperature to be left at default.
        if level == "max":
            budget = min(max_tokens - 256, 16384)
        elif level == "high":
            budget = min(max_tokens - 256, 8192)
        else:
            budget = min(max_tokens - 256, 4096)
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
    else:
        payload["temperature"] = temperature
    if system:
        payload["system"] = system
    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "x-api-key": p["token"],                       # Anthropic-style auth
        "authorization": f"Bearer {p['token']}",       # MiniMax also accepts bearer; ignored if unused
    }
    r = await _http_client().post(f"{p['base_url']}/v1/messages", json=payload, headers=headers)
    r.raise_for_status()
    data = r.json()
    return "".join(
        b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
    ).strip()


# ---------------------------------------------------------------------------
# TypeSafe / Jev — typed decisions, not chat completions.
# POST {TYPESAFE_BASE_URL}/v1/systemone
# ---------------------------------------------------------------------------
async def jev_systemone(state, questions: dict, model: Optional[str] = None) -> dict:
    """Evaluate `state` with Jev. Returns the raw systemone JSON body.

    Retries 429 / 529 and transient connection errors. Raises if the key is
    missing or the request still fails — callers decide the fail-open policy.
    """
    key = os.getenv("TYPESAFE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    base = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai").rstrip("/")
    model_id = model or os.getenv("JEV_MODEL", "jev-latest")
    payload = {"state": state, "model": model_id, "questions": questions}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    client = _http_client()
    delay = 0.4
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            r = await client.post(
                f"{base}/v1/systemone", json=payload, headers=headers, timeout=30.0,
            )
        except _RETRY_EXC as e:
            last_exc = e
            await asyncio.sleep(delay)
            delay *= 2
            continue
        if r.status_code in (429, 529) and attempt < 2:
            wait = delay
            retry_after = r.headers.get("retry-after")
            if retry_after:
                try:
                    wait = min(float(retry_after), 8.0)
                except ValueError:
                    pass
            await asyncio.sleep(wait)
            delay *= 2
            continue
        r.raise_for_status()
        return r.json()
    raise last_exc or RuntimeError("Jev request failed")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def complete(model_key: str, messages: List[dict], temperature: float,
                   max_tokens: int, reasoning: Optional[str] = None) -> str:
    """One non-streaming completion, regardless of the upstream protocol.
    `reasoning` sets thinking effort (see _openai_reasoning_extra)."""
    provider, model_id = MODELS[model_key]
    temperature = _coerce_temperature(model_key, temperature)
    max_tokens = _clamp_max_tokens(model_key, max_tokens)
    messages = _text_only_messages(messages)
    if PROVIDERS[provider]["protocol"] == "anthropic":
        return await _anthropic_complete(provider, model_id, messages, temperature, max_tokens, reasoning)
    client = _openai_client(provider)
    extra = _openai_reasoning_extra(reasoning, model_key)
    hdr = _openai_extra_headers(provider)
    kwargs = dict(model=model_id, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if hdr:
        kwargs["extra_headers"] = hdr
    try:
        resp = await client.chat.completions.create(
            **kwargs, **({"extra_body": extra} if extra else {}),
        )
    except BadRequestError as e:
        if _is_temp_rejected(e) and temperature != 1.0:
            kwargs["temperature"] = 1.0
            resp = await client.chat.completions.create(
                **kwargs, **({"extra_body": extra} if extra else {}),
            )
        elif extra:
            # provider rejected the thinking flag — retry plain
            resp = await client.chat.completions.create(**kwargs)
        else:
            raise
    return (resp.choices[0].message.content or "").strip()


async def stream(model_key: str, messages: List[dict], temperature: float,
                 max_tokens: int, reasoning: Optional[str] = None) -> AsyncIterator[str]:
    """Stream content deltas. Anthropic upstreams fall back to one full chunk."""
    provider, model_id = MODELS[model_key]
    temperature = _coerce_temperature(model_key, temperature)
    max_tokens = _clamp_max_tokens(model_key, max_tokens)
    messages = _text_only_messages(messages)
    if PROVIDERS[provider]["protocol"] == "anthropic":
        yield await _anthropic_complete(provider, model_id, messages, temperature, max_tokens, reasoning)
        return
    client = _openai_client(provider)
    extra = _openai_reasoning_extra(reasoning, model_key)
    hdr = _openai_extra_headers(provider)
    kwargs = dict(model=model_id, messages=messages, temperature=temperature,
                  max_tokens=max_tokens, stream=True)
    if hdr:
        kwargs["extra_headers"] = hdr
    try:
        s = await client.chat.completions.create(
            **kwargs, **({"extra_body": extra} if extra else {}),
        )
    except BadRequestError as e:
        if _is_temp_rejected(e) and temperature != 1.0:
            kwargs["temperature"] = 1.0
            s = await client.chat.completions.create(
                **kwargs, **({"extra_body": extra} if extra else {}),
            )
        elif extra:
            s = await client.chat.completions.create(**kwargs)
        else:
            raise
    async for chunk in s:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def supports_passthrough(model_key: str) -> bool:
    """Raw chat-completions pass-through is only meaningful for OpenAI-protocol
    upstreams (where tools / tool_calls map 1:1)."""
    return PROVIDERS[provider_of(model_key)]["protocol"] == "openai"


async def forward_chat_json(model_key: str, body: dict, timeout: Optional[float] = None,
                            reasoning: Optional[str] = None) -> dict:
    """Transparent (non-stream) pass-through of a full chat-completions request —
    preserves tools / tool_choice and returns the upstream response verbatim
    (including structured tool_calls). Used for agentic/tool turns.
    `timeout` overrides the per-request read timeout (e.g. fail fast to a fallback).
    `reasoning` sets thinking / reasoning_effort when the body did not already."""
    provider, model_id = MODELS[model_key]
    p = PROVIDERS[provider]
    payload = _apply_locked_temperature(model_key, {**body, "model": model_id, "stream": False})
    if "max_tokens" in payload and payload["max_tokens"] is not None:
        payload["max_tokens"] = _clamp_max_tokens(model_key, int(payload["max_tokens"]))
    payload = _merge_reasoning(payload, reasoning, model_key)
    payload.pop("stream_options", None)  # only valid with stream=true; we force stream off here
    headers = _provider_headers(provider)
    url = f"{p['base_url']}/chat/completions"
    last_exc = None
    for attempt in range(3):
        try:
            r = await _http_client().post(url, json=payload, headers=headers,
                                          timeout=timeout if timeout else httpx.USE_CLIENT_DEFAULT)
            if r.is_error:
                raise httpx.HTTPStatusError(
                    f"{r.status_code} from {model_id}: {r.text[:1000]}", request=r.request, response=r)
            return r.json()
        except _RETRY_EXC as e:  # reconnect on transient drops
            last_exc = e
            await asyncio.sleep(0.6 * (attempt + 1))
    raise last_exc


async def forward_chat_stream(model_key: str, body: dict,
                              reasoning: Optional[str] = None) -> AsyncIterator[bytes]:
    """Transparent streaming pass-through — relays the upstream SSE bytes as-is so
    tool_call deltas reach the client intact.
    `reasoning` sets thinking / reasoning_effort when the body did not already."""
    provider, model_id = MODELS[model_key]
    p = PROVIDERS[provider]
    payload = _apply_locked_temperature(model_key, {**body, "model": model_id, "stream": True})
    if "max_tokens" in payload and payload["max_tokens"] is not None:
        payload["max_tokens"] = _clamp_max_tokens(model_key, int(payload["max_tokens"]))
    payload = _merge_reasoning(payload, reasoning, model_key)
    headers = _provider_headers(provider)
    url = f"{p['base_url']}/chat/completions"
    last_exc = None
    for attempt in range(3):
        yielded = False
        try:
            async with _http_client().stream("POST", url, json=payload, headers=headers) as r:
                if r.is_error:
                    await r.aread()
                    raise httpx.HTTPStatusError(
                        f"{r.status_code} from {model_id}: {r.text[:1000]}", request=r.request, response=r)
                async for chunk in r.aiter_bytes():
                    yielded = True
                    yield chunk
            return
        except _RETRY_EXC as e:
            last_exc = e
            if yielded:  # already streamed bytes — can't safely restart
                raise
            await asyncio.sleep(0.6 * (attempt + 1))
    raise last_exc


async def list_provider_models(provider: str) -> List[str]:
    """Best-effort model discovery via the OpenAI-style /models endpoint."""
    if PROVIDERS[provider]["protocol"] != "openai":
        return []  # Anthropic-style endpoint has no standard list route here
    try:
        resp = await _openai_client(provider).models.list()
        return [m.id for m in resp.data]
    except Exception as e:  # noqa: BLE001
        return [f"<error listing {provider}: {e}>"]
