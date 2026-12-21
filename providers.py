"""Protocol-aware model registry for the three providers.

Two wire protocols are spoken here:
  - OpenAI Chat Completions  -> z.ai (GLM), opencode Zen
  - Anthropic Messages       -> MiniMax  (POST {base}/v1/messages)

Tokens, endpoints and upstream model ids all come from `.env` (auto-loaded).
Edit `.env`, never this file, to fix a key / URL / model id.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import hmac
import logging
import os
import re
import secrets
import time
import urllib.parse
import uuid
from typing import AsyncIterator, Dict, Iterator, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError

log = logging.getLogger("providers")
_PROCESS_SESSION_SECRET = secrets.token_bytes(32)
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Transient connection failures worth retrying (stale keep-alive, drops, etc.).
_RETRY_EXC = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError,
              httpx.WriteError, httpx.PoolTimeout, httpx.ConnectTimeout)

# OpenCode Go (and some other gateways) reject any temperature except 1 for
# these reasoning models. Sending 0.3 / 0.7 surfaces:
#   invalid_request_error invalid temperature: only 1 is allowed for this model
_TEMP_FIXED_ONE_PREFIXES = ("kimi-k3", "gpt-5.6-luna", "gpt-6-luna")

# Models disallowed on OpenCode Go in coding benchmarks (burn quota too fast).
# GLM 5.3 and GLM 5.3 Flash on OpenCode Go are explicitly allowed.
OPENCODE_BLOCKED_PATTERNS = ("argon", "kimi", "glm-4", "glm4", "glm-5.4", "glm5.4")

_POLICY_ENFORCED_VAR: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "moa_enforce_opencode_policy", default=None
)
_USAGE_LEDGER_VAR: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "moa_usage_ledger", default=None
)
_SESSION_ID_VAR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "moa_opencode_session", default=None
)
_CALL_TIMEOUT_VAR: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "moa_call_timeout", default=None
)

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
    # Local llama.cpp / llama-server (OpenAI-compatible). Default: Qwen4-35B-A3B-Lite on :8080.
    "local": {
        "protocol": "openai",
        "base_url": os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
        "token": os.getenv("LOCAL_LLM_API_KEY", "local"),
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
    "minimax-m4":        ("minimax",  os.getenv("MINIMAX_M4_MODEL",     "MiniMax-M4")),
    "minimax-m4-oai":    ("minimax-oai", os.getenv("MINIMAX_M4_OAI_MODEL", "MiniMax-M4")),
    "glm-5.2":           ("zai",      os.getenv("GLM_MODEL",            "glm-5.2")),
    "glm-5.3":           ("zai",      os.getenv("GLM_53_MODEL",         "glm-5.3")),
    "glm-5.3-flash":     ("zai",      os.getenv("GLM_53_FLASH_MODEL",   "glm-5.3-flash")),
    # GLM 5.3 / 5.3 Flash routed via OpenCode Go (explicitly allowed in coding benchmarks).
    "glm-5.3-go":        ("opencode", os.getenv("OPENCODE_GLM_53_MODEL", "glm-5.3")),
    "glm-5.3-flash-go":  ("opencode", os.getenv("OPENCODE_GLM_53_FLASH_MODEL", "glm-5.3-flash")),
    "deepseek-v4-pro":   ("opencode", os.getenv("DEEPSEEK_PRO_MODEL",   "deepseek-v4-pro")),
    "deepseek-v4-flash": ("opencode", os.getenv("DEEPSEEK_FLASH_MODEL", "deepseek-v4-flash")),
    "deepseek-v4.1-flash": ("opencode", os.getenv("DEEPSEEK_V41_FLASH_MODEL", "deepseek-v4.1-flash")),
    "deepseek-v4.1-flash-fast": ("opencode", os.getenv("DEEPSEEK_V41_FLASH_FAST_MODEL", "deepseek-v4.1-flash-fast")),
    "mimo-v2.5":         ("opencode", os.getenv("MIMO_MODEL",           "mimo-v2.5")),
    "gpt-5.6-luna":      ("opencode", os.getenv("GPT_LUNA_MODEL",       "gpt-5.6-luna")),
    "gpt-6-luna":        ("opencode", os.getenv("GPT_6_LUNA_MODEL",     "gpt-6-luna")),
    "mimo-v2.5-pro":     ("opencode", os.getenv("MIMO_PRO_MODEL",       "mimo-v2.5-pro")),
    "mimo-v2.6-flash":   ("opencode", os.getenv("MIMO_26_FLASH_MODEL",  "mimo-v2.6-flash")),
    "mimo-v2.6-pro":     ("opencode", os.getenv("MIMO_26_PRO_MODEL",    "mimo-v2.6-pro")),
    "kimi-k2.7-code":    ("opencode", os.getenv("KIMI_CODE_MODEL",      "kimi-k2.7-code")),
    "kimi-k3":           ("opencode", os.getenv("KIMI_K3_MODEL",        "kimi-k3")),
    "kimi-k3.1-pro":     ("opencode", os.getenv("KIMI_K31_PRO_MODEL",   "kimi-k3.1-pro")),
    "qwen3.7-plus":      ("opencode", os.getenv("QWEN_MODEL",           "qwen3.7-plus")),
    "qwen3.8-flash":     ("opencode", os.getenv("QWEN_38_FLASH_MODEL",  "qwen3.8-flash")),
    "qwen3.8-max":       ("opencode", os.getenv("QWEN_38_MAX_MODEL",    "qwen3.8-max")),
    "qwen4-max":         ("opencode", os.getenv("QWEN4_MAX_MODEL",      "qwen4-max")),
    "claude-haiku-5.5":  ("opencode", os.getenv("CLAUDE_HAIKU_55_MODEL", "claude-haiku-5-5")),
    "gemini-4-argon":    ("opencode", os.getenv("GEMINI_4_ARGON_MODEL", "gemini-4-argon")),
    # Local Qwen4 Lite via llama-server (--alias Qwen4-35B-A3B-Lite). Use as MOA_DRIVER.
    "qwen4-35b-a3b-lite": ("local", os.getenv("QWEN4_LITE_MODEL", "Qwen4-35B-A3B-Lite")),
}


def provider_of(model_key: str) -> str:
    return MODELS[model_key][0]


def _upstream_id(model_key: str) -> str:
    return MODELS[model_key][1] if model_key in MODELS else model_key


# ---------------------------------------------------------------------------
# OpenCode Go token-burn policy guard & per-scope usage telemetry
# ---------------------------------------------------------------------------
def is_opencode_blocked(model_key: str, upstream_id: Optional[str] = None) -> Optional[str]:
    """Return a non-empty reason if `model_key` violates the OpenCode Go blocklist.

    Blocked on OpenCode Go: Argon, Kimi, GLM-4 / GLM-5.4 (burn quota too fast).
    Allowed on OpenCode Go: GLM-5.3, GLM-5.3-Flash, DeepSeek, Qwen, MiMo, GPT-Luna, etc.
    """
    if model_key in MODELS:
        prov, uid = MODELS[model_key]
        if prov != "opencode":
            return None
        ident = f"{model_key} {upstream_id or uid}".lower()
    else:
        ident = f"{model_key} {upstream_id or ''}".lower()

    for pat in OPENCODE_BLOCKED_PATTERNS:
        if pat in ident:
            return (
                f"Model {model_key!r} (matches {pat!r}) is blocked on OpenCode Go "
                f"by the token-burn policy (disallowed: argon, kimi, glm-4 / glm-5.4; "
                f"glm-5.3 and glm-5.3-flash are allowed)."
            )
    return None


def assert_model_allowed(model_key: str) -> None:
    """Raise PermissionError if `model_key` is blocked on OpenCode Go."""
    reason = is_opencode_blocked(model_key)
    if reason:
        raise PermissionError(reason)


def _policy_is_enforced() -> bool:
    scoped = _POLICY_ENFORCED_VAR.get()
    if scoped is not None:
        return bool(scoped)
    raw = os.getenv("MOA_ENFORCE_OPENCODE_POLICY")
    if raw is None or not raw.strip():
        return True  # enforced by default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def validate_provider_urls() -> None:
    """Ensure all non-loopback upstream provider base URLs use HTTPS."""
    urls = {name: p.get("base_url", "") for name, p in PROVIDERS.items()}
    urls["typesafe"] = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai").rstrip("/")
    for name, url in urls.items():
        if not url:
            continue
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "https":
            continue
        if parsed.scheme == "http" and host in _LOOPBACK_HOSTS:
            continue
        raise ValueError(
            f"Insecure upstream base URL for provider {name!r}: {url!r} "
            f"(non-loopback providers must use https://)"
        )


def _check_policy(model_key: str) -> None:
    if _policy_is_enforced():
        assert_model_allowed(model_key)


@contextlib.contextmanager
def policy_enforced_scope(enabled: bool = True) -> Iterator[None]:
    """Temporarily enforce the OpenCode Go blocklist inside this async/sync scope."""
    token = _POLICY_ENFORCED_VAR.set(enabled)
    try:
        yield
    finally:
        _POLICY_ENFORCED_VAR.reset(token)


def _new_usage_ledger() -> dict:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "latency_s": 0.0,
        "by_provider": {},
        "by_model": {},
        "jev": {
            "calls": 0,
            "est_input_tokens": 0,
            "latency_s": 0.0,
        },
    }


def current_session_id() -> Optional[str]:
    """Return the active OpenCode session ID bound to the current task context."""
    return _SESSION_ID_VAR.get()


def sanitize_and_scope_session(
    raw_session: Optional[str],
    principal_tag: str = "default",
    secret: str = "",
) -> str:
    """Validate an optional client-supplied session ID and HMAC-scope it to the caller.

    Prevents header abuse and cross-tenant prompt-cache/session collisions on OpenCode Go.
    Raises ValueError if `raw_session` contains invalid characters or exceeds 128 chars.
    """
    if raw_session is None or not raw_session.strip():
        raw_clean = f"req-{uuid.uuid4().hex}"
    else:
        raw_clean = raw_session.strip()
        if not _SESSION_ID_RE.match(raw_clean):
            raise ValueError(
                "Invalid x-opencode-session header (must match ^[A-Za-z0-9._-]{1,128}$)"
            )
    key_bytes = secret.encode("utf-8") if secret else _PROCESS_SESSION_SECRET
    digest = hmac.new(
        key_bytes,
        f"{principal_tag}:{raw_clean}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]
    return f"moa-{digest}"


@contextlib.contextmanager
def session_scope(session_id: Optional[str] = None) -> Iterator[str]:
    """Bind a stable per-conversation `x-opencode-session` header for prompt caching."""
    sid = session_id or f"moa-{uuid.uuid4().hex}"
    token = _SESSION_ID_VAR.set(sid)
    try:
        yield sid
    finally:
        _SESSION_ID_VAR.reset(token)


@contextlib.contextmanager
def call_timeout_scope(timeout_s: Optional[float]) -> Iterator[None]:
    """Override per-call HTTP timeout for upstream OpenAI/Anthropic completions in this scope."""
    val = float(timeout_s) if (timeout_s is not None and float(timeout_s) > 0) else None
    token = _CALL_TIMEOUT_VAR.set(val)
    try:
        yield
    finally:
        _CALL_TIMEOUT_VAR.reset(token)


def _opencode_headers(provider: str) -> Dict[str, str]:
    """Required per-conversation routing header for OpenCode Go."""
    if provider != "opencode":
        return {}
    sid = _SESSION_ID_VAR.get() or f"moa-{uuid.uuid4().hex}"
    return {"x-opencode-session": sid}


@contextlib.contextmanager
def usage_scope() -> Iterator[dict]:
    """Collect upstream LLM + Jev token/call telemetry within a logical task or request."""
    ledger = _new_usage_ledger()
    token = _USAGE_LEDGER_VAR.set(ledger)
    try:
        yield ledger
    finally:
        _USAGE_LEDGER_VAR.reset(token)


def record_llm_usage(
    model_key: str,
    provider: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    latency_s: float = 0.0,
) -> None:
    ledger = _USAGE_LEDGER_VAR.get()
    if ledger is None:
        return
    p = max(0, int(prompt_tokens or 0))
    c = max(0, int(completion_tokens or 0))
    t = max(0, int(total_tokens or (p + c)))
    if t == 0 and (p or c):
        t = p + c
    ledger["prompt_tokens"] += p
    ledger["completion_tokens"] += c
    ledger["total_tokens"] += t
    ledger["calls"] += 1
    ledger["latency_s"] = round(ledger["latency_s"] + max(0.0, float(latency_s)), 4)

    for bucket_name, key in (("by_provider", provider), ("by_model", model_key)):
        b = ledger[bucket_name].setdefault(
            key,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "latency_s": 0.0},
        )
        b["prompt_tokens"] += p
        b["completion_tokens"] += c
        b["total_tokens"] += t
        b["calls"] += 1
        b["latency_s"] = round(b["latency_s"] + max(0.0, float(latency_s)), 4)


def record_jev_usage(input_chars: int = 0, latency_s: float = 0.0) -> None:
    ledger = _USAGE_LEDGER_VAR.get()
    if ledger is None:
        return
    est_tokens = max(1, int(input_chars // 4)) if input_chars else 0
    j = ledger["jev"]
    j["calls"] += 1
    j["est_input_tokens"] += est_tokens
    j["latency_s"] = round(j["latency_s"] + max(0.0, float(latency_s)), 4)
    b = ledger["by_provider"].setdefault(
        "typesafe",
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "latency_s": 0.0},
    )
    b["prompt_tokens"] += est_tokens
    b["total_tokens"] += est_tokens
    b["calls"] += 1
    b["latency_s"] = round(b["latency_s"] + max(0.0, float(latency_s)), 4)


def _extract_openai_usage(usage_obj) -> Tuple[int, int, int]:
    if not usage_obj:
        return 0, 0, 0
    if isinstance(usage_obj, dict):
        p = int(usage_obj.get("prompt_tokens") or usage_obj.get("input_tokens") or 0)
        c = int(usage_obj.get("completion_tokens") or usage_obj.get("output_tokens") or 0)
        t = int(usage_obj.get("total_tokens") or (p + c))
        return p, c, t
    p = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    c = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    t = int(getattr(usage_obj, "total_tokens", 0) or (p + c))
    return p, c, t


def _temperature_locked_to_one(model_key: str) -> bool:
    ident = f"{model_key} {_upstream_id(model_key)}".lower()
    return any(p in ident for p in _TEMP_FIXED_ONE_PREFIXES)


def _coerce_temperature(model_key: str, temperature: Optional[float]) -> Optional[float]:
    if temperature is None:
        return 1.0 if _temperature_locked_to_one(model_key) else None
    if _temperature_locked_to_one(model_key):
        return 1.0
    return temperature


def _is_temp_rejected(err: Exception) -> bool:
    msg = str(err).lower()
    return "temperature" in msg and ("only 1" in msg or "invalid temperature" in msg)


def _is_max_tokens_rejected(err: Exception) -> bool:
    msg = str(err).lower()
    return ("max_tokens" in msg or "max_completion_tokens" in msg) and any(
        k in msg for k in ("exceed", "maximum", "limit", "too large", "invalid", "must be", "range")
    )


def _apply_locked_temperature(model_key: str, payload: dict) -> dict:
    """Force temperature=1 on request bodies for models that require it."""
    if not _temperature_locked_to_one(model_key):
        return payload
    out = dict(payload)
    out["temperature"] = 1
    return out


# ---------------------------------------------------------------------------
# Clients (lazy)
# ---------------------------------------------------------------------------
_openai_clients: Dict[str, AsyncOpenAI] = {}
_http: Optional[httpx.AsyncClient] = None


def _openai_client(provider: str) -> AsyncOpenAI:
    if provider not in _openai_clients:
        p = PROVIDERS[provider]
        token = (p.get("token") or "").strip()
        if not token and provider != "local":
            raise RuntimeError(f"API key is not configured for provider {provider!r}")
        _openai_clients[provider] = AsyncOpenAI(
            base_url=p["base_url"],
            api_key=token or "local",
            timeout=TIMEOUT,
            max_retries=2,
        )
    return _openai_clients[provider]


def _http_client() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(
            timeout=TIMEOUT,
            follow_redirects=False,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
    return _http


async def close_clients() -> None:
    """Close shared httpx and AsyncOpenAI clients cleanly on server shutdown."""
    global _http
    if _http is not None:
        await _http.aclose()
        _http = None
    for client in list(_openai_clients.values()):
        try:
            await client.close()
        except Exception:  # noqa: BLE001
            pass
    _openai_clients.clear()


# ---------------------------------------------------------------------------
# Anthropic (MiniMax) helpers
# ---------------------------------------------------------------------------
# Reasoning-effort control. OpenCode Go / z.ai honor `thinking` on/off. Graded
# APIs also accept `reasoning_effort`. We send both when the level is medium /
# high / max so gateways that only honor one still get a signal.
# "minimal"/"low"/"off" => think OFF; "medium"/"high"/"max" => think ON + effort.
_THINK_OFF = {"minimal", "low", "off", "none", "disabled", "false"}
_THINK_ON = {"medium", "high", "max", "on", "enabled", "true"}
_GRADED_EFFORT = {"medium", "high", "max"}


def _openai_reasoning_extra(reasoning: Optional[str]) -> Optional[dict]:
    if not reasoning:
        return None
    r = reasoning.lower()
    if r in _THINK_OFF:
        return {"thinking": {"type": "disabled"}}
    if r in _THINK_ON:
        extra: dict = {"thinking": {"type": "enabled"}}
        if r in _GRADED_EFFORT:
            extra["reasoning_effort"] = r
        return extra
    return None


def _merge_reasoning(payload: dict, reasoning: Optional[str]) -> dict:
    """Attach thinking / reasoning_effort unless the body already set them."""
    extra = _openai_reasoning_extra(reasoning)
    if not extra:
        return payload
    out = dict(payload)
    for key, value in extra.items():
        out.setdefault(key, value)
    return out


def _split_system(messages: List[dict]) -> Tuple[str, List[dict]]:
    system = "\n\n".join(
        m["content"] for m in messages if m.get("role") == "system" and m.get("content")
    )
    conv = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    return system, conv


async def _anthropic_complete(provider: str, model_id: str, messages: List[dict],
                              temperature: float, max_tokens: int,
                              reasoning: Optional[str] = None,
                              *, model_key: Optional[str] = None) -> str:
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
        # Reserve generous room for actual answer/code tokens so thinking cannot starve output.
        reserve = 8192 if max_tokens >= 65536 else (4096 if max_tokens >= 8192 else 1024)
        if level == "max":
            cap = 24576 if max_tokens >= 65536 else 12288
            budget = min(max_tokens - reserve, cap)
        elif level == "high":
            cap = 16384 if max_tokens >= 65536 else 6144
            budget = min(max_tokens - reserve, cap)
        else:
            cap = 8192 if max_tokens >= 65536 else 3072
            budget = min(max_tokens - reserve, cap)
        payload["thinking"] = {"type": "enabled", "budget_tokens": max(1024, budget)}
    else:
        payload["temperature"] = temperature
    if system:
        payload["system"] = system
    token = (p.get("token") or "").strip()
    if not token:
        raise RuntimeError(f"API key is not configured for provider {provider!r}")
    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "x-api-key": token,  # single Anthropic-standard auth header
    }
    t0 = time.perf_counter()
    eff_timeout = _CALL_TIMEOUT_VAR.get()
    post_kwargs = {"json": payload, "headers": headers}
    if eff_timeout is not None:
        post_kwargs["timeout"] = eff_timeout
    r = await _http_client().post(f"{p['base_url']}/v1/messages", **post_kwargs)
    r.raise_for_status()
    data = r.json()
    u = data.get("usage") or {}
    in_tok = int(u.get("input_tokens") or 0)
    out_tok = int(u.get("output_tokens") or 0)
    record_llm_usage(
        model_key or model_id, provider, in_tok, out_tok, in_tok + out_tok,
        time.perf_counter() - t0,
    )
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
    model_id = model or os.getenv("JEV_MODEL", "jev-1.16.0")
    payload = {"state": state, "model": model_id, "questions": questions}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    client = _http_client()
    delay = 0.4
    last_exc: Optional[Exception] = None
    t0 = time.perf_counter()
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
        import json as _json
        input_chars = len(_json.dumps(payload, ensure_ascii=False))
        record_jev_usage(input_chars=input_chars, latency_s=time.perf_counter() - t0)
        return r.json()
    raise last_exc or RuntimeError("Jev request failed")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def complete(model_key: str, messages: List[dict], temperature: float,
                   max_tokens: int, reasoning: Optional[str] = None) -> str:
    """One non-streaming completion, regardless of the upstream protocol.
    `reasoning` sets thinking effort (see _openai_reasoning_extra)."""
    _check_policy(model_key)
    provider, model_id = MODELS[model_key]
    temperature = _coerce_temperature(model_key, temperature)
    if PROVIDERS[provider]["protocol"] == "anthropic":
        return await _anthropic_complete(
            provider, model_id, messages, temperature, max_tokens, reasoning, model_key=model_key,
        )
    client = _openai_client(provider)
    extra = _openai_reasoning_extra(reasoning)
    extra_headers = _opencode_headers(provider)
    kwargs = dict(model=model_id, messages=messages, temperature=temperature, max_tokens=max_tokens)
    eff_timeout = _CALL_TIMEOUT_VAR.get()
    if eff_timeout is not None:
        kwargs["timeout"] = eff_timeout
    if extra_headers:
        kwargs["extra_headers"] = extra_headers
    t0 = time.perf_counter()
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
        elif _is_max_tokens_rejected(e) and max_tokens > 16384:
            fallback_mt = min(max_tokens // 2, 65536) if max_tokens > 65536 else min(max_tokens // 2, 32768)
            log.warning("model %s rejected max_tokens=%d; retrying with %d", model_key, max_tokens, fallback_mt)
            kwargs["max_tokens"] = fallback_mt
            resp = await client.chat.completions.create(
                **kwargs, **({"extra_body": extra} if extra else {}),
            )
        elif extra:
            # provider rejected the thinking flag — retry plain
            resp = await client.chat.completions.create(**kwargs)
        else:
            raise
    pt, ct, tt = _extract_openai_usage(getattr(resp, "usage", None))
    record_llm_usage(model_key, provider, pt, ct, tt, time.perf_counter() - t0)
    choice0 = resp.choices[0]
    content = (choice0.message.content or "").strip()
    finish_reason = getattr(choice0, "finish_reason", None)
    if not content and finish_reason == "length":
        log.warning(
            "max_tokens truncation with empty content: model=%s max_tokens=%d completion_tokens=%d",
            model_key, kwargs.get("max_tokens", max_tokens), ct,
        )
    return content


async def stream(model_key: str, messages: List[dict], temperature: float,
                 max_tokens: int, reasoning: Optional[str] = None) -> AsyncIterator[str]:
    """Stream content deltas. Anthropic upstreams fall back to one full chunk."""
    _check_policy(model_key)
    provider, model_id = MODELS[model_key]
    temperature = _coerce_temperature(model_key, temperature)
    if PROVIDERS[provider]["protocol"] == "anthropic":
        yield await _anthropic_complete(
            provider, model_id, messages, temperature, max_tokens, reasoning, model_key=model_key,
        )
        return
    client = _openai_client(provider)
    extra = _openai_reasoning_extra(reasoning)
    extra_headers = _opencode_headers(provider)
    kwargs = dict(model=model_id, messages=messages, temperature=temperature,
                  max_tokens=max_tokens, stream=True)
    if extra_headers:
        kwargs["extra_headers"] = extra_headers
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
    _check_policy(model_key)
    provider, model_id = MODELS[model_key]
    p = PROVIDERS[provider]
    payload = _apply_locked_temperature(model_key, {**body, "model": model_id, "stream": False})
    payload = _merge_reasoning(payload, reasoning)
    payload.pop("stream_options", None)  # only valid with stream=true; we force stream off here
    headers = {"Authorization": f"Bearer {p['token']}", "Content-Type": "application/json", **_opencode_headers(provider)}
    url = f"{p['base_url']}/chat/completions"
    last_exc = None
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            r = await _http_client().post(url, json=payload, headers=headers,
                                          timeout=timeout if timeout else httpx.USE_CLIENT_DEFAULT)
            if r.status_code == 400 and ("thinking" in payload or "reasoning_effort" in payload):
                low = r.text.lower()
                if "thinking" in low or "reasoning_effort" in low or "provider_options" in low:
                    payload = {k: v for k, v in payload.items() if k not in ("thinking", "reasoning_effort")}
                    r = await _http_client().post(url, json=payload, headers=headers,
                                                  timeout=timeout if timeout else httpx.USE_CLIENT_DEFAULT)
            if r.is_error:
                log.warning("upstream error status=%d provider=%s model=%s body=%r",
                            r.status_code, provider, model_id, r.text[:400])
                raise httpx.HTTPStatusError(
                    f"Upstream provider returned HTTP {r.status_code}",
                    request=r.request,
                    response=r,
                )
            data = r.json()
            pt, ct, tt = _extract_openai_usage(data.get("usage"))
            record_llm_usage(model_key, provider, pt, ct, tt, time.perf_counter() - t0)
            return data
        except _RETRY_EXC as e:  # reconnect on transient drops
            last_exc = e
            await asyncio.sleep(0.6 * (attempt + 1))
    raise last_exc


async def forward_chat_stream(model_key: str, body: dict,
                              reasoning: Optional[str] = None) -> AsyncIterator[bytes]:
    """Transparent streaming pass-through — relays the upstream SSE bytes as-is so
    tool_call deltas reach the client intact.
    `reasoning` sets thinking / reasoning_effort when the body did not already."""
    _check_policy(model_key)
    provider, model_id = MODELS[model_key]
    p = PROVIDERS[provider]
    payload = _apply_locked_temperature(model_key, {**body, "model": model_id, "stream": True})
    payload = _merge_reasoning(payload, reasoning)
    headers = {"Authorization": f"Bearer {p['token']}", "Content-Type": "application/json", **_opencode_headers(provider)}
    url = f"{p['base_url']}/chat/completions"
    last_exc = None
    for attempt in range(3):
        yielded = False
        try:
            async with _http_client().stream("POST", url, json=payload, headers=headers) as r:
                if r.is_error:
                    await r.aread()
                    log.warning("upstream stream error status=%d provider=%s model=%s body=%r",
                                r.status_code, provider, model_id, r.text[:400])
                    raise httpx.HTTPStatusError(
                        f"Upstream provider returned HTTP {r.status_code}",
                        request=r.request,
                        response=r,
                    )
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
