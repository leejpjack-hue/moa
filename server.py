"""OpenAI-compatible HTTP server that exposes the whole MOA pipeline as ONE model.

Endpoints:
  GET  /health
  GET  /v1/models               -> advertises the single virtual model
  POST /v1/chat/completions      -> runs MOA (supports stream=true)

Point any OpenAI client at  http://<host>:<port>/v1  with model = MOA_MODEL_NAME.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import config
import moa
import providers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="MOA Proxy", version="1.0.0")


def _check_auth(authorization: Optional[str]) -> None:
    if not config.PROXY_API_KEY:
        return  # auth disabled
    if authorization != f"Bearer {config.PROXY_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def _sse_chunk(cid: str, created: int, model: str, *, role: Optional[str] = None,
               content: Optional[str] = None, finish: Optional[str] = None) -> str:
    delta: dict = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    payload = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/health")
async def health():
    return {"status": "ok", "model": config.VIRTUAL_MODEL_NAME}


@app.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(default=None)):
    _check_auth(authorization)
    return {
        "object": "list",
        "data": [{
            "id": config.VIRTUAL_MODEL_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "moa",
        }],
    }


def _last_user_preview(messages, n: int = 140) -> str:
    """Short preview of the latest user message, for routing logs."""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):  # multimodal: join text parts
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return (c or "").replace("\n", " ").strip()[:n]
    return ""


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(default=None)):
    _check_auth(authorization)

    body = await request.json()
    messages = body.get("messages")
    if not messages:
        raise HTTPException(status_code=400, detail="`messages` is required")

    stream = bool(body.get("stream", False))
    model_name = body.get("model", config.VIRTUAL_MODEL_NAME)
    cid = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    # Agentic / tool-calling turns: MOA can't synthesize structured tool_calls,
    # so pass the request straight through to the judge model with tools intact
    # and relay its native response (tool_calls included). MOA is only for plain
    # synthesis turns. (Fusion playbook: skip the panel for single-step tool calls.)
    if body.get("tools") and providers.supports_passthrough(config.AGGREGATOR):
        send_body = body
        route = "PASSTHROUGH"
        if config.TOOL_MODE == "panel":
            drafts = await moa.run_panel(messages)   # panel (no tools), MOA-informs the judge
            send_body = moa.inject_panel_drafts(body, drafts)
            route = "MOA-TOOL drafts=%d" % len(drafts)
        log.info("route=%s model=%s tools=%d stream=%s prompt=%r",
                 route, config.AGGREGATOR, len(body.get("tools") or []), stream, _last_user_preview(messages))
        if stream:
            return StreamingResponse(
                providers.forward_chat_stream(config.AGGREGATOR, send_body),
                media_type="text/event-stream",
            )
        return JSONResponse(await providers.forward_chat_json(config.AGGREGATOR, send_body))

    log.info("route=MOA panel=[%s] judge=%s stream=%s prompt=%r",
             ",".join(config.PROPOSERS), config.AGGREGATOR, stream, _last_user_preview(messages))

    if stream:
        async def gen():
            yield _sse_chunk(cid, created, model_name, role="assistant")
            try:
                async for delta in moa.run_moa_stream(messages):
                    yield _sse_chunk(cid, created, model_name, content=delta)
            except Exception as e:  # noqa: BLE001
                log.exception("stream error")
                yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: {e}]")
            yield _sse_chunk(cid, created, model_name, finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    answer = await moa.run_moa(messages)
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
        # Upstream token counts are not summed here; populate if you need billing.
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })


if __name__ == "__main__":
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=False)
