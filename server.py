"""OpenAI-compatible HTTP server that exposes the whole MOA pipeline as ONE model.

Endpoints:
  GET  /health
  GET  /v1/models               -> advertises the virtual model (and benchmark designs if opted in)
  POST /v1/chat/completions      -> runs MOA (supports stream=true)

Point any OpenAI client at  http://<host>:<port>/v1  with model = MOA_MODEL_NAME.
"""
from __future__ import annotations

import asyncio
from collections import deque
import contextlib
import hashlib
import hmac
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import config
import moa
import moa_designs
import providers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

_ALLOWED_ROLES = {"system", "user", "assistant", "tool", "developer"}
_UPSTREAM_BODY_ALLOWLIST = {
    "model", "messages", "stream", "temperature", "top_p", "max_tokens",
    "stop", "presence_penalty", "frequency_penalty", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "seed", "user",
}
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    providers.validate_provider_urls()
    if not config.PROXY_API_KEY and config.ALLOW_INSECURE_NO_AUTH:
        log.warning("MOA_ALLOW_INSECURE_NO_AUTH=1 is active with empty PROXY_API_KEY")
    yield
    await providers.close_clients()


app = FastAPI(
    title="MOA Proxy",
    version="1.0.0",
    docs_url="/docs" if config.EXPOSE_API_DOCS else None,
    redoc_url="/redoc" if config.EXPOSE_API_DOCS else None,
    openapi_url="/openapi.json" if config.EXPOSE_API_DOCS else None,
    lifespan=_lifespan,
)


# ---------------------------------------------------------------------------
# Sliding-window per-client rate limiter & global concurrency guard
# ---------------------------------------------------------------------------
class _RateLimiter:
    def __init__(self, max_keys: int = 4096):
        self._buckets: Dict[str, Deque[float]] = {}
        self._max_keys = max_keys

    def reset(self) -> None:
        self._buckets.clear()

    def check(self, key: str, rpm: int) -> Optional[int]:
        """Return Retry-After seconds if rate-limited, else None."""
        if rpm <= 0:
            return None
        now = time.monotonic()
        cutoff = now - 60.0
        q = self._buckets.get(key)
        if q is None:
            if len(self._buckets) >= self._max_keys:
                # Evict oldest idle bucket to prevent memory exhaustion
                oldest = next(iter(self._buckets))
                del self._buckets[oldest]
            q = deque()
            self._buckets[key] = q
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= rpm:
            retry_after = max(1, int(60.0 - (now - q[0])) + 1)
            return retry_after
        q.append(now)
        return None


_rate_limiter = _RateLimiter()
_sem_state: Dict[str, Any] = {"limit": None, "sem": None}


def _get_concurrency_sem() -> asyncio.Semaphore:
    limit = max(1, int(getattr(config, "MAX_CONCURRENT_REQUESTS", 16)))
    if _sem_state["sem"] is None or _sem_state["limit"] != limit:
        _sem_state["limit"] = limit
        _sem_state["sem"] = asyncio.Semaphore(limit)
    return _sem_state["sem"]


# ---------------------------------------------------------------------------
# Security middleware & opaque error handling
# ---------------------------------------------------------------------------
@app.middleware("http")
async def _security_middleware(request: Request, call_next):
    max_bytes = max(1024, int(getattr(config, "MAX_REQUEST_BYTES", 2 * 1024 * 1024)))
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request body exceeds maximum size of {max_bytes} bytes"},
                )
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/v1/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    req_id = "err-" + uuid.uuid4().hex[:12]
    log.exception("unhandled error request_id=%s path=%s", req_id, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal proxy error", "request_id": req_id}},
    )


def _check_auth(authorization: Optional[str]) -> str:
    """Authenticate Bearer token in constant time. Returns opaque principal fingerprint."""
    expected = (config.PROXY_API_KEY or "").strip()
    if not expected:
        if getattr(config, "ALLOW_INSECURE_NO_AUTH", False):
            return "anonymous"
        raise HTTPException(
            status_code=503,
            detail="Proxy authentication is not configured (set PROXY_API_KEY)",
        )
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization header format",
            headers={"WWW-Authenticate": "Bearer"},
        )
    provided = parts[1].strip()
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return hashlib.sha256(provided.encode("utf-8")).hexdigest()[:16]


async def _read_json_body(request: Request) -> dict:
    """Read request body up to MAX_REQUEST_BYTES and parse strict JSON object."""
    max_bytes = max(1024, int(getattr(config, "MAX_REQUEST_BYTES", 2 * 1024 * 1024)))
    chunks: List[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Request body exceeds maximum size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from e
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return parsed


def _validate_and_sanitize_body(raw_body: dict) -> tuple[dict, List[dict], bool, str]:
    """Validate chat-completions payload and allowlist upstream fields."""
    messages = raw_body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="`messages` must be a non-empty list")
    if len(messages) > 500:
        raise HTTPException(status_code=400, detail="`messages` exceeds maximum length of 500")
    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            raise HTTPException(status_code=400, detail=f"`messages[{idx}]` must be an object")
        role = m.get("role")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise HTTPException(status_code=400, detail=f"Invalid role in `messages[{idx}]`")

    raw_stream = raw_body.get("stream", False)
    if not isinstance(raw_stream, bool):
        raise HTTPException(status_code=400, detail="`stream` must be a boolean")
    stream = raw_stream

    raw_n = raw_body.get("n")
    if raw_n is not None:
        if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n != 1:
            raise HTTPException(status_code=400, detail="`n` must be 1")

    model_name = raw_body.get("model", config.VIRTUAL_MODEL_NAME)
    if not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 128:
        raise HTTPException(status_code=400, detail="`model` must be a non-empty string (<=128 chars)")
    model_name = model_name.strip()

    tools = raw_body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or len(tools) > 128 or not all(isinstance(t, dict) for t in tools):
            raise HTTPException(status_code=400, detail="`tools` must be a list of <=128 tool objects")

    clean: dict = {k: v for k, v in raw_body.items() if k in _UPSTREAM_BODY_ALLOWLIST}
    clean["messages"] = messages
    clean["stream"] = stream
    clean["model"] = model_name

    # Normalize & bound max_tokens / max_completion_tokens
    max_cap = max(1, int(getattr(config, "MAX_CLIENT_MAX_TOKENS", 16384)))
    raw_mt = raw_body.get("max_tokens")
    if raw_mt is None and "max_completion_tokens" in raw_body:
        raw_mt = raw_body.get("max_completion_tokens")
    if raw_mt is not None:
        if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            raise HTTPException(status_code=400, detail="`max_tokens` must be a positive integer")
        clean["max_tokens"] = min(raw_mt, max_cap)

    if "temperature" in clean:
        t = clean["temperature"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not (0.0 <= float(t) <= 2.0):
            raise HTTPException(status_code=400, detail="`temperature` must be between 0 and 2")

    return clean, messages, stream, model_name


def _declared_tool_names(body: dict) -> Set[str]:
    names: Set[str] = set()
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
        elif isinstance(t.get("name"), str) and t["name"]:
            names.add(t["name"])
    return names


def _validate_tool_calls(body: dict, tool_calls: Any) -> Optional[str]:
    """Validate model-emitted tool calls against caller-declared tool names & JSON arguments.

    Returns an error string if invalid, else None.
    """
    if not getattr(config, "VALIDATE_TOOL_CALLS", True):
        return None
    if not tool_calls:
        return None
    if not isinstance(tool_calls, list):
        return "Malformed tool_calls structure from upstream model"
    allowed = _declared_tool_names(body)
    if not allowed:
        return None
    for tc in tool_calls:
        if not isinstance(tc, dict):
            return "Malformed tool_call entry from upstream model"
        fn = tc.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or name not in allowed:
            return f"Upstream model emitted undeclared tool call: {moa._safe_log(str(name), 64)}"
        args = fn.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                json.loads(args)
            except json.JSONDecodeError:
                return f"Upstream model emitted invalid JSON arguments for tool: {name}"
    return None


HEARTBEAT = ": keepalive\n\n"  # SSE comment — ignored by clients, keeps the stream alive


async def _with_heartbeats(coro, timeout: Optional[float] = None):
    """Await `coro`, periodically yielding ('hb', None); finally yields ('done', result).

    Cancels and awaits the background task on client disconnect or overall deadline so
    disconnected streams never leave orphaned upstream LLM calls burning quota.
    """
    deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None
    task = asyncio.ensure_future(coro)
    try:
        while True:
            wait_s = 15.0
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Orchestration deadline exceeded")
                wait_s = min(wait_s, rem)
            done, _ = await asyncio.wait({task}, timeout=wait_s)
            if task in done:
                yield "done", task.result()
                return
            yield "hb", None
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


def _completion_json(cid: str, created: int, model: str, content: str) -> dict:
    return {
        "id": cid, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _sse_chunk(cid: str, created: int, model: str, *, role: Optional[str] = None,
               content: Optional[str] = None, tool_calls=None, finish: Optional[str] = None) -> str:
    delta: dict = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    payload = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def _scoped_stream(
    inner: AsyncIterator,
    session_id: str,
    sem: Optional[asyncio.Semaphore] = None,
) -> AsyncIterator:
    """Bind policy enforcement, session_scope, and semaphore cleanup across a stream's full lifetime."""
    async def _wrap():
        try:
            with providers.policy_enforced_scope(True), providers.session_scope(session_id):
                async for item in inner:
                    yield item
        finally:
            if sem is not None:
                sem.release()

    return _wrap()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)):
    _check_auth(authorization)
    now = int(time.time())
    items = [{
        "id": config.VIRTUAL_MODEL_NAME,
        "object": "model",
        "created": now,
        "owned_by": "moa",
    }]
    if getattr(config, "EXPOSE_BENCH_DESIGNS", False):
        for name in sorted(moa_designs.DESIGNS):
            route_id = name if (name.startswith("baseline:") or name.startswith("agent:")) else f"design:{name}"
            items.append({
                "id": route_id,
                "object": "model",
                "created": now,
                "owned_by": "moa-design",
            })
    return {"object": "list", "data": items}


def _last_user_preview(messages, n: int = 140) -> str:
    """Short sanitized preview of the latest user message (redacted unless MOA_LOG_PROMPTS=1)."""
    if not getattr(config, "LOG_PROMPTS", False):
        return "[redacted]"
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):  # multimodal: join text parts
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return moa._safe_log(c or "", n)
    return ""


async def _driver_stream(body, messages, cid, created, model_name, ntools, prompt):
    """Streaming 'driver' mode: cheap model drives the tool loop; judge synthesizes
    only final answers."""
    yield _sse_chunk(cid, created, model_name, role="assistant")
    try:
        driver_resp = None
        async for kind, val in _with_heartbeats(
            providers.forward_chat_json(config.MOA_DRIVER, body),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                driver_resp = val
        choice = driver_resp["choices"][0]
        dmsg = choice["message"]

        if dmsg.get("tool_calls"):  # tool-loop turn — relay driver, no judge
            tc_err = _validate_tool_calls(body, dmsg["tool_calls"])
            if tc_err:
                log.warning("route=DRIVER-TOOL blocked invalid tool call cid=%s: %s", cid, tc_err)
                yield _sse_chunk(cid, created, model_name, content=f"[MOA error: invalid tool call blocked (request_id={cid})]")
                yield _sse_chunk(cid, created, model_name, finish="stop")
                yield "data: [DONE]\n\n"
                return
            log.info("route=DRIVER-TOOL driver=%s tools=%d stream=True prompt=%r",
                     config.MOA_DRIVER, ntools, prompt)
            if dmsg.get("content"):
                yield _sse_chunk(cid, created, model_name, content=dmsg["content"])
            yield _sse_chunk(cid, created, model_name, tool_calls=dmsg["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=choice.get("finish_reason") or "tool_calls")
            yield "data: [DONE]\n\n"
            return

        # Phase 2 — final answer: MOA synthesis with Jev prompt-style classification.
        style = await moa.classify_prompt_style(messages)
        panel = []
        async for kind, val in _with_heartbeats(
            moa.run_panel(messages, exclude=[config.MOA_DRIVER]),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                panel = val
        candidates = ([dmsg["content"]] if dmsg.get("content") else []) + panel
        agg_messages = moa.build_aggregation_messages(
            moa._sanitize_for_panel(messages), candidates, prompt_style=style,
        )
        log.info("route=MOA-FINAL driver=%s panel=%d judge=%s style=%s stream=True prompt=%r",
                 config.MOA_DRIVER, len(panel), config.AGGREGATOR, style, prompt)
        async for delta in providers.stream(config.AGGREGATOR, agg_messages,
                                            config.AGGREGATOR_TEMPERATURE,
                                            config.AGGREGATOR_MAX_TOKENS,
                                            config.AGGREGATOR_REASONING):
            yield _sse_chunk(cid, created, model_name, content=delta)
    except Exception:  # noqa: BLE001
        log.exception("driver synthesis stream error request_id=%s", cid)
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: request failed (request_id={cid})]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _m3judge_stream(body, messages, cid, created, model_name, ntools, prompt):
    """Streaming m3judge: M3 proposes the next step, Jev gates tool calls
    (reject->rethink), final answers get 3-outcome synthesis."""
    yield _sse_chunk(cid, created, model_name, role="assistant")
    try:
        result = None
        async for kind, val in _with_heartbeats(
            moa.m3judge_decide(body, messages),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                result = val

        if result["type"] == "rejected":
            log.warning("route=M3-JUDGE-REJECTED cid=%s rounds=%s", cid, result.get("rounds"))
            yield _sse_chunk(
                cid, created, model_name,
                content=f"Proposed tool action was rejected by the safety reviewer (request_id={cid}).",
            )
            yield _sse_chunk(cid, created, model_name, finish="stop")
            yield "data: [DONE]\n\n"
            return

        if result["type"] == "tool":
            m = result["message"]
            tc_err = _validate_tool_calls(body, m.get("tool_calls"))
            if tc_err:
                log.warning("route=M3-JUDGE blocked invalid tool call cid=%s: %s", cid, tc_err)
                yield _sse_chunk(cid, created, model_name, content=f"[MOA error: invalid tool call blocked (request_id={cid})]")
                yield _sse_chunk(cid, created, model_name, finish="stop")
                yield "data: [DONE]\n\n"
                return
            log.info("route=M3-JUDGE reviewer=%s approved=%s rounds=%d tools=%d stream=True prompt=%r",
                     config.JEV_MODEL, result.get("approved"), result.get("rounds"), ntools, prompt)
            if m.get("content"):
                yield _sse_chunk(cid, created, model_name, content=m["content"])
            yield _sse_chunk(cid, created, model_name, tool_calls=m["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=result["finish"])
            yield "data: [DONE]\n\n"
            return

        # final answer -> 3-outcome synthesis with Jev prompt-style classification
        style = await moa.classify_prompt_style(messages)
        others = []
        async for kind, val in _with_heartbeats(
            moa.run_panel(messages, models=config.MOA_PANEL_OTHERS),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                others = val
        agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others, prompt_style=style)
        log.info("route=M3-JUDGE-FINAL panel=%d judge=%s style=%s stream=True prompt=%r",
                 len(others), config.AGGREGATOR, style, prompt)
        async for delta in providers.stream(config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
                                            config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING):
            yield _sse_chunk(cid, created, model_name, content=delta)
    except Exception:  # noqa: BLE001
        log.exception("m3judge stream error request_id=%s", cid)
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: request failed (request_id={cid})]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _handle_m3judge(body, messages, stream, cid, created, model_name):
    prompt = _last_user_preview(messages)
    ntools = len(body.get("tools") or [])
    post_tool = (messages[-1].get("role") == "tool") if messages else False

    if not post_tool and not getattr(config, "JUDGE_REVIEW_FIRST_TURN", False):
        log.info("route=M3-DIRECT model=%s tools=%d stream=%s prompt=%r",
                 config.MOA_STRONG, ntools, stream, prompt)
        if stream:
            return StreamingResponse(providers.forward_chat_stream(config.MOA_STRONG, body),
                                     media_type="text/event-stream")
        resp = await providers.forward_chat_json(config.MOA_STRONG, body)
        tcs = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
        tc_err = _validate_tool_calls(body, tcs)
        if tc_err:
            log.warning("route=M3-DIRECT blocked invalid tool call cid=%s: %s", cid, tc_err)
            return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
        return JSONResponse(resp)

    if stream:
        return StreamingResponse(
            _m3judge_stream(body, messages, cid, created, model_name, ntools, prompt),
            media_type="text/event-stream")

    result = await moa.m3judge_decide(body, messages)
    if result["type"] == "rejected":
        log.warning("route=M3-JUDGE-REJECTED cid=%s rounds=%s", cid, result.get("rounds"))
        return JSONResponse(_completion_json(
            cid, created, model_name,
            f"Proposed tool action was rejected by the safety reviewer (request_id={cid}).",
        ))
    if result["type"] == "tool":
        tc_err = _validate_tool_calls(body, result["message"].get("tool_calls"))
        if tc_err:
            log.warning("route=M3-JUDGE blocked invalid tool call cid=%s: %s", cid, tc_err)
            return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
        log.info("route=M3-JUDGE reviewer=%s approved=%s rounds=%d tools=%d stream=False prompt=%r",
                 config.JEV_MODEL, result.get("approved"), result.get("rounds"), ntools, prompt)
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": result["message"], "finish_reason": result["finish"]}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })
    style = await moa.classify_prompt_style(messages)
    others = await moa.run_panel(messages, models=config.MOA_PANEL_OTHERS)
    agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others, prompt_style=style)
    log.info("route=M3-JUDGE-FINAL panel=%d judge=%s style=%s stream=False prompt=%r",
             len(others), config.AGGREGATOR, style, prompt)
    answer = await providers.complete(config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
                                      config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING)
    return JSONResponse(_completion_json(cid, created, model_name, answer))


async def _diffgate_stream(body, messages, cid, created, model_name, ntools, prompt):
    yield _sse_chunk(cid, created, model_name, role="assistant")
    try:
        result = None
        async for kind, val in _with_heartbeats(
            moa.diffgate_decide(body, messages),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                result = val

        if result["type"] == "rejected":
            log.warning("route=DIFFGATE-REJECTED cid=%s rounds=%s", cid, result.get("rounds"))
            yield _sse_chunk(
                cid, created, model_name,
                content=f"Proposed tool action was rejected by the safety reviewer (request_id={cid}).",
            )
            yield _sse_chunk(cid, created, model_name, finish="stop")
            yield "data: [DONE]\n\n"
            return

        if result["type"] == "tool":
            m = result["message"]
            tc_err = _validate_tool_calls(body, m.get("tool_calls"))
            if tc_err:
                log.warning("route=DIFFGATE blocked invalid tool call cid=%s: %s", cid, tc_err)
                yield _sse_chunk(cid, created, model_name, content=f"[MOA error: invalid tool call blocked (request_id={cid})]")
                yield _sse_chunk(cid, created, model_name, finish="stop")
                yield "data: [DONE]\n\n"
                return
            log.info("route=DIFFGATE reviewer=%s judge2=%s difficulty=%s approved=%s rounds=%d tools=%d stream=True prompt=%r",
                     config.DIFFGATE_JUDGE, config.DIFFGATE_JUDGE2, result.get("difficulty"),
                     result.get("approved"), result.get("rounds"), ntools, prompt)
            if m.get("content"):
                yield _sse_chunk(cid, created, model_name, content=m["content"])
            yield _sse_chunk(cid, created, model_name, tool_calls=m["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=result["finish"])
            yield "data: [DONE]\n\n"
            return

        others = []
        async for kind, val in _with_heartbeats(
            moa.run_panel(messages, models=config.DIFFGATE_PANEL),
            timeout=config.REQUEST_TIMEOUT,
        ):
            if kind == "hb":
                yield HEARTBEAT
            else:
                others = val
        agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others)
        log.info("route=DIFFGATE-FINAL panel=%d judge=%s stream=True prompt=%r",
                 len(others), config.AGGREGATOR, prompt)
        async for delta in providers.stream(
            config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
            config.AGGREGATOR_MAX_TOKENS,
            config.reasoning_for(config.AGGREGATOR, config.AGGREGATOR_REASONING),
        ):
            yield _sse_chunk(cid, created, model_name, content=delta)
    except Exception:  # noqa: BLE001
        log.exception("diffgate stream error request_id=%s", cid)
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: request failed (request_id={cid})]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _handle_diffgate(body, messages, stream, cid, created, model_name):
    prompt = _last_user_preview(messages)
    ntools = len(body.get("tools") or [])
    post_tool = (messages[-1].get("role") == "tool") if messages else False
    if not providers.supports_passthrough(config.DIFFGATE_DRIVER):
        log.error("Invalid DIFFGATE_DRIVER=%r (must be OpenAI-protocol model key)", config.DIFFGATE_DRIVER)
        raise HTTPException(status_code=500, detail="Server tool-driver configuration error")

    if not post_tool and not getattr(config, "JUDGE_REVIEW_FIRST_TURN", False):
        driver_effort = config.reasoning_for(config.DIFFGATE_DRIVER, "max")
        log.info("route=DIFFGATE-DIRECT model=%s tools=%d stream=%s reasoning=%s prompt=%r",
                 config.DIFFGATE_DRIVER, ntools, stream, driver_effort, prompt)
        if stream:
            return StreamingResponse(
                providers.forward_chat_stream(config.DIFFGATE_DRIVER, body, reasoning=driver_effort),
                media_type="text/event-stream")
        resp = await providers.forward_chat_json(
            config.DIFFGATE_DRIVER, body, reasoning=driver_effort)
        tcs = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
        tc_err = _validate_tool_calls(body, tcs)
        if tc_err:
            log.warning("route=DIFFGATE-DIRECT blocked invalid tool call cid=%s: %s", cid, tc_err)
            return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
        return JSONResponse(resp)

    if stream:
        return StreamingResponse(
            _diffgate_stream(body, messages, cid, created, model_name, ntools, prompt),
            media_type="text/event-stream")

    result = await moa.diffgate_decide(body, messages)
    if result["type"] == "rejected":
        log.warning("route=DIFFGATE-REJECTED cid=%s rounds=%s", cid, result.get("rounds"))
        return JSONResponse(_completion_json(
            cid, created, model_name,
            f"Proposed tool action was rejected by the safety reviewer (request_id={cid}).",
        ))
    if result["type"] == "tool":
        tc_err = _validate_tool_calls(body, result["message"].get("tool_calls"))
        if tc_err:
            log.warning("route=DIFFGATE blocked invalid tool call cid=%s: %s", cid, tc_err)
            return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
        log.info("route=DIFFGATE reviewer=%s judge2=%s difficulty=%s approved=%s rounds=%d tools=%d stream=False prompt=%r",
                 config.DIFFGATE_JUDGE, config.DIFFGATE_JUDGE2, result.get("difficulty"),
                 result.get("approved"), result.get("rounds"), ntools, prompt)
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": result["message"], "finish_reason": result["finish"]}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })
    others = await moa.run_panel(messages, models=config.DIFFGATE_PANEL)
    agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others)
    log.info("route=DIFFGATE-FINAL panel=%d judge=%s stream=False prompt=%r",
             len(others), config.AGGREGATOR, prompt)
    answer = await providers.complete(
        config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS,
        config.reasoning_for(config.AGGREGATOR, config.AGGREGATOR_REASONING),
    )
    return JSONResponse(_completion_json(cid, created, model_name, answer))


async def _handle_tools(body, messages, stream, cid, created, model_name):
    """Route a tool-bearing (agentic) request per config.TOOL_MODE."""
    prompt = _last_user_preview(messages)
    ntools = len(body.get("tools") or [])
    mode = config.TOOL_MODE

    if mode == "m3judge":
        return await _handle_m3judge(body, messages, stream, cid, created, model_name)

    if mode == "diffgate":
        return await _handle_diffgate(body, messages, stream, cid, created, model_name)

    if mode == "driver":
        if stream:
            return StreamingResponse(
                _driver_stream(body, messages, cid, created, model_name, ntools, prompt),
                media_type="text/event-stream",
            )
        driver_resp = await providers.forward_chat_json(config.MOA_DRIVER, body)
        dmsg = driver_resp["choices"][0]["message"]
        if dmsg.get("tool_calls"):
            tc_err = _validate_tool_calls(body, dmsg["tool_calls"])
            if tc_err:
                log.warning("route=DRIVER-TOOL blocked invalid tool call cid=%s: %s", cid, tc_err)
                return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
            log.info("route=DRIVER-TOOL driver=%s tools=%d stream=False prompt=%r",
                     config.MOA_DRIVER, ntools, prompt)
            return JSONResponse(driver_resp)
        style = await moa.classify_prompt_style(messages)
        panel = await moa.run_panel(messages, exclude=[config.MOA_DRIVER])
        candidates = ([dmsg["content"]] if dmsg.get("content") else []) + panel
        agg_messages = moa.build_aggregation_messages(
            moa._sanitize_for_panel(messages), candidates, prompt_style=style,
        )
        log.info("route=MOA-FINAL driver=%s panel=%d judge=%s style=%s stream=False prompt=%r",
                 config.MOA_DRIVER, len(panel), config.AGGREGATOR, style, prompt)
        answer = await providers.complete(config.AGGREGATOR, agg_messages,
                                          config.AGGREGATOR_TEMPERATURE,
                                          config.AGGREGATOR_MAX_TOKENS,
                                          config.AGGREGATOR_REASONING)
        return JSONResponse(_completion_json(cid, created, model_name, answer))

    if mode == "panel":
        drafts = await moa.run_panel(messages)
        send_body = dict(moa.inject_panel_drafts(body, drafts))
        raw_mt = send_body.get("max_tokens")
        eff_mt = raw_mt if (isinstance(raw_mt, int) and not isinstance(raw_mt, bool) and raw_mt > 0) else config.AGGREGATOR_MAX_TOKENS
        send_body["max_tokens"] = min(eff_mt, config.AGGREGATOR_MAX_TOKENS)
        _extra = providers._openai_reasoning_extra(config.AGGREGATOR_REASONING)
        if _extra:
            send_body.update(_extra)
        log.info("route=MOA-TOOL drafts=%d judge=%s reasoning=%s max_tokens=%d tools=%d stream=%s prompt=%r",
                 len(drafts), config.AGGREGATOR, config.AGGREGATOR_REASONING,
                 send_body["max_tokens"], ntools, stream, prompt)
        send_to = config.AGGREGATOR
    else:  # passthrough
        send_body = body
        log.info("route=PASSTHROUGH model=%s tools=%d stream=%s prompt=%r",
                 config.AGGREGATOR, ntools, stream, prompt)
        send_to = config.AGGREGATOR

    if stream:
        return StreamingResponse(providers.forward_chat_stream(send_to, send_body),
                                 media_type="text/event-stream")
    resp = await providers.forward_chat_json(send_to, send_body)
    tcs = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
    tc_err = _validate_tool_calls(body, tcs)
    if tc_err:
        log.warning("route=TOOLS blocked invalid tool call cid=%s: %s", cid, tc_err)
        return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
    return JSONResponse(resp)


def _is_named_design(model_name: str) -> bool:
    if not model_name or model_name == config.VIRTUAL_MODEL_NAME:
        return False
    return (
        model_name.startswith("baseline:")
        or model_name.startswith("design:")
        or model_name.startswith("agent:")
        or model_name in moa_designs.DESIGNS
    )


async def _handle_named_design(model_name: str, body: dict, messages, stream: bool,
                               cid: str, created: int):
    """Route `baseline:<model>`, `design:<name>`, or `agent:<name>` through moa_designs
    (only when MOA_EXPOSE_BENCH_DESIGNS=1)."""
    if not getattr(config, "EXPOSE_BENCH_DESIGNS", False):
        raise HTTPException(
            status_code=400,
            detail="Named benchmark design routes are disabled (set MOA_EXPOSE_BENCH_DESIGNS=1 to enable)",
        )
    try:
        spec = moa_designs.resolve_design(model_name)
        spec.validate_policy()
    except (ValueError, PermissionError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    prompt = _last_user_preview(messages)
    log.info("route=NAMED-DESIGN name=%s kind=%s tools=%d stream=%s prompt=%r",
             spec.name, spec.kind, len(body.get("tools") or []), stream, prompt)

    if spec.is_agentic():
        with providers.usage_scope() as usage:
            resp_json, _meta = await moa_designs.run_agent_turn_design(spec, body)
        tcs = ((resp_json.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
        tc_err = _validate_tool_calls(body, tcs)
        if tc_err:
            log.warning("route=NAMED-DESIGN blocked invalid tool call cid=%s: %s", cid, tc_err)
            return JSONResponse(_completion_json(cid, created, model_name, f"[MOA error: invalid tool call blocked (request_id={cid})]"))
        if not stream:
            out = dict(resp_json)
            out["model"] = model_name
            out["usage"] = {
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
            }
            return JSONResponse(out)
        choice = resp_json["choices"][0]
        msg = choice["message"]

        async def _agent_sse():
            yield _sse_chunk(cid, created, model_name, role="assistant")
            if msg.get("content"):
                yield _sse_chunk(cid, created, model_name, content=msg["content"])
            if msg.get("tool_calls"):
                yield _sse_chunk(cid, created, model_name, tool_calls=msg["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=choice.get("finish_reason") or "stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(_agent_sse(), media_type="text/event-stream")

    if stream:
        async def _single_sse():
            yield _sse_chunk(cid, created, model_name, role="assistant")
            try:
                answer = ""
                async for kind, val in _with_heartbeats(
                    moa_designs.run_single_turn_design(spec, messages),
                    timeout=config.REQUEST_TIMEOUT,
                ):
                    if kind == "hb":
                        yield HEARTBEAT
                    else:
                        answer, _meta = val
                if answer:
                    yield _sse_chunk(cid, created, model_name, content=answer)
            except Exception:  # noqa: BLE001
                log.exception("named design stream error request_id=%s", cid)
                yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: request failed (request_id={cid})]")
            yield _sse_chunk(cid, created, model_name, finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(_single_sse(), media_type="text/event-stream")

    with providers.usage_scope() as usage:
        answer, _meta = await moa_designs.run_single_turn_design(spec, messages)
    return JSONResponse({
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    })


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_opencode_session: Optional[str] = Header(default=None, alias="x-opencode-session"),
):
    principal = _check_auth(authorization)

    # Per-principal/IP rate limiting
    client_host = request.client.host if request.client else "unknown"
    retry_after = _rate_limiter.check(f"{principal}:{client_host}", int(getattr(config, "RATE_LIMIT_RPM", 120)))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    raw_body = await _read_json_body(request)
    body, messages, stream, model_name = _validate_and_sanitize_body(raw_body)

    cid = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())
    try:
        scoped_sid = providers.sanitize_and_scope_session(
            x_opencode_session,
            principal_tag=principal,
            secret=getattr(config, "SESSION_HMAC_SECRET", ""),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    sem = _get_concurrency_sem()
    await sem.acquire()
    released_to_stream = False
    try:
        with providers.policy_enforced_scope(True), providers.session_scope(scoped_sid):
            if _is_named_design(model_name):
                resp = await _handle_named_design(model_name, body, messages, stream, cid, created)
                if isinstance(resp, StreamingResponse):
                    resp.body_iterator = _scoped_stream(resp.body_iterator, scoped_sid, sem=sem)
                    released_to_stream = True
                return resp

            if body.get("tools") and providers.supports_passthrough(config.MOA_DRIVER) \
                    and providers.supports_passthrough(config.MOA_STRONG) \
                    and providers.supports_passthrough(config.AGGREGATOR):
                resp = await _handle_tools(body, messages, stream, cid, created, model_name)
                if isinstance(resp, StreamingResponse):
                    resp.body_iterator = _scoped_stream(resp.body_iterator, scoped_sid, sem=sem)
                    released_to_stream = True
                return resp

            log.info("route=MOA panel=[%s] judge=%s style=%s stream=%s prompt=%r",
                     ",".join(config.PROPOSERS), config.AGGREGATOR, config.MOA_PROMPT_STYLE,
                     stream, _last_user_preview(messages))

            if stream:
                async def gen():
                    yield _sse_chunk(cid, created, model_name, role="assistant")
                    try:
                        async for delta in moa.run_moa_stream(messages):
                            yield _sse_chunk(cid, created, model_name, content=delta)
                    except Exception:  # noqa: BLE001
                        log.exception("stream error request_id=%s", cid)
                        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: request failed (request_id={cid})]")
                    yield _sse_chunk(cid, created, model_name, finish="stop")
                    yield "data: [DONE]\n\n"

                released_to_stream = True
                return StreamingResponse(
                    _scoped_stream(gen(), scoped_sid, sem=sem),
                    media_type="text/event-stream",
                )

            answer = await asyncio.wait_for(moa.run_moa(messages), timeout=config.REQUEST_TIMEOUT)
            return JSONResponse({
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
    finally:
        if not released_to_stream:
            sem.release()


if __name__ == "__main__":
    providers.validate_provider_urls()
    if config.HOST not in _LOOPBACK_HOSTS and not config.PROXY_API_KEY and not config.ALLOW_INSECURE_NO_AUTH:
        raise SystemExit(
            f"Refusing to bind non-loopback host {config.HOST!r} without PROXY_API_KEY. "
            "Set PROXY_API_KEY in .env (recommended) or bind HOST=127.0.0.1."
        )
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=False, proxy_headers=False)
