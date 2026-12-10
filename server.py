"""OpenAI-compatible HTTP server that exposes the whole MOA pipeline as ONE model.

Endpoints:
  GET  /health
  GET  /v1/models               -> advertises the single virtual model
  POST /v1/chat/completions      -> runs MOA (supports stream=true)

Point any OpenAI client at  http://<host>:<port>/v1  with model = MOA_MODEL_NAME.
"""
from __future__ import annotations

import asyncio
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
import moa_designs
import providers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="MOA Proxy", version="1.0.0")


def _check_auth(authorization: Optional[str]) -> None:
    if not config.PROXY_API_KEY:
        return  # auth disabled
    if authorization != f"Bearer {config.PROXY_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


HEARTBEAT = ": keepalive\n\n"  # SSE comment — ignored by clients, keeps the stream alive


async def _with_heartbeats(coro):
    """Await `coro`, periodically yielding ('hb', None); finally yields ('done', result).
    Lets a streaming generator keep the connection alive during buffered work."""
    task = asyncio.ensure_future(coro)
    while True:
        done, _ = await asyncio.wait({task}, timeout=15)
        if task in done:
            yield "done", task.result()
            return
        yield "hb", None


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


@app.get("/health")
async def health():
    return {"status": "ok", "model": config.VIRTUAL_MODEL_NAME}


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
    """Short preview of the latest user message, for routing logs."""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):  # multimodal: join text parts
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return (c or "").replace("\n", " ").strip()[:n]
    return ""


async def _driver_stream(body, messages, cid, created, model_name, ntools, prompt):
    """Streaming 'driver' mode: cheap model drives the tool loop; judge synthesizes
    only final answers."""
    yield _sse_chunk(cid, created, model_name, role="assistant")

    # Phase 1 — driver classifies (tool call vs final answer), buffered w/ heartbeats.
    driver_resp = None
    async for kind, val in _with_heartbeats(providers.forward_chat_json(config.MOA_DRIVER, body)):
        if kind == "hb":
            yield HEARTBEAT
        else:
            driver_resp = val
    choice = driver_resp["choices"][0]
    dmsg = choice["message"]

    if dmsg.get("tool_calls"):  # tool-loop turn — relay driver, no judge
        log.info("route=DRIVER-TOOL driver=%s tools=%d stream=True prompt=%r",
                 config.MOA_DRIVER, ntools, prompt)
        if dmsg.get("content"):
            yield _sse_chunk(cid, created, model_name, content=dmsg["content"])
        yield _sse_chunk(cid, created, model_name, tool_calls=dmsg["tool_calls"])
        yield _sse_chunk(cid, created, model_name, finish=choice.get("finish_reason") or "tool_calls")
        yield "data: [DONE]\n\n"
        return

    # Phase 2 — final answer: MOA synthesis (the "end"). Panel w/ heartbeats, judge streams.
    panel = []
    async for kind, val in _with_heartbeats(moa.run_panel(messages, exclude=[config.MOA_DRIVER])):
        if kind == "hb":
            yield HEARTBEAT
        else:
            panel = val
    candidates = ([dmsg["content"]] if dmsg.get("content") else []) + panel
    agg_messages = moa.build_aggregation_messages(moa._sanitize_for_panel(messages), candidates)
    log.info("route=MOA-FINAL driver=%s panel=%d judge=%s stream=True prompt=%r",
             config.MOA_DRIVER, len(panel), config.AGGREGATOR, prompt)
    try:
        async for delta in providers.stream(config.AGGREGATOR, agg_messages,
                                            config.AGGREGATOR_TEMPERATURE,
                                            config.AGGREGATOR_MAX_TOKENS,
                                            config.AGGREGATOR_REASONING):
            yield _sse_chunk(cid, created, model_name, content=delta)
    except Exception as e:  # noqa: BLE001
        log.exception("synthesis stream error")
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: {e}]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _m3judge_stream(body, messages, cid, created, model_name, ntools, prompt):
    """Streaming m3judge: M3 proposes the next step, Jev gates tool calls
    (reject->rethink), final answers get 3-outcome synthesis."""
    yield _sse_chunk(cid, created, model_name, role="assistant")
    try:
        result = None
        async for kind, val in _with_heartbeats(moa.m3judge_decide(body, messages)):
            if kind == "hb":
                yield HEARTBEAT
            else:
                result = val

        if result["type"] == "tool":
            log.info("route=M3-JUDGE reviewer=%s approved=%s rounds=%d tools=%d stream=True prompt=%r",
                     config.JEV_MODEL, result.get("approved"), result.get("rounds"), ntools, prompt)
            m = result["message"]
            if m.get("content"):
                yield _sse_chunk(cid, created, model_name, content=m["content"])
            yield _sse_chunk(cid, created, model_name, tool_calls=m["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=result["finish"])
            yield "data: [DONE]\n\n"
            return

        # final answer -> 3-outcome synthesis
        others = []
        async for kind, val in _with_heartbeats(moa.run_panel(messages, models=config.MOA_PANEL_OTHERS)):
            if kind == "hb":
                yield HEARTBEAT
            else:
                others = val
        agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others)
        log.info("route=M3-JUDGE-FINAL panel=%d judge=%s stream=True prompt=%r",
                 len(others), config.AGGREGATOR, prompt)
        async for delta in providers.stream(config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
                                            config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING):
            yield _sse_chunk(cid, created, model_name, content=delta)
    except Exception as e:  # noqa: BLE001
        log.exception("m3judge stream error")
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: {e}]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _handle_m3judge(body, messages, stream, cid, created, model_name):
    prompt = _last_user_preview(messages)
    ntools = len(body.get("tools") or [])
    post_tool = (messages[-1].get("role") == "tool") if messages else False

    if not post_tool:
        # first step of a turn: M3 (strongest) acts alone — "for tool use, just use M3"
        log.info("route=M3-DIRECT model=%s tools=%d stream=%s prompt=%r",
                 config.MOA_STRONG, ntools, stream, prompt)
        if stream:
            return StreamingResponse(providers.forward_chat_stream(config.MOA_STRONG, body),
                                     media_type="text/event-stream")
        return JSONResponse(await providers.forward_chat_json(config.MOA_STRONG, body))

    if stream:
        return StreamingResponse(
            _m3judge_stream(body, messages, cid, created, model_name, ntools, prompt),
            media_type="text/event-stream")

    result = await moa.m3judge_decide(body, messages)
    if result["type"] == "tool":
        log.info("route=M3-JUDGE reviewer=%s approved=%s rounds=%d tools=%d stream=False prompt=%r",
                 config.JEV_MODEL, result.get("approved"), result.get("rounds"), ntools, prompt)
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": result["message"], "finish_reason": result["finish"]}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })
    others = await moa.run_panel(messages, models=config.MOA_PANEL_OTHERS)
    agg = moa.build_3outcome_messages(result["summary"], result["m3_answer"], others)
    log.info("route=M3-JUDGE-FINAL panel=%d judge=%s stream=False prompt=%r",
             len(others), config.AGGREGATOR, prompt)
    answer = await providers.complete(config.AGGREGATOR, agg, config.AGGREGATOR_TEMPERATURE,
                                      config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING)
    return JSONResponse(_completion_json(cid, created, model_name, answer))


async def _diffgate_stream(body, messages, cid, created, model_name, ntools, prompt):
    yield _sse_chunk(cid, created, model_name, role="assistant")
    try:
        result = None
        async for kind, val in _with_heartbeats(moa.diffgate_decide(body, messages)):
            if kind == "hb":
                yield HEARTBEAT
            else:
                result = val

        if result["type"] == "tool":
            log.info("route=DIFFGATE reviewer=%s judge2=%s difficulty=%s approved=%s rounds=%d tools=%d stream=True prompt=%r",
                     config.DIFFGATE_JUDGE, config.DIFFGATE_JUDGE2, result.get("difficulty"),
                     result.get("approved"), result.get("rounds"), ntools, prompt)
            m = result["message"]
            if m.get("content"):
                yield _sse_chunk(cid, created, model_name, content=m["content"])
            yield _sse_chunk(cid, created, model_name, tool_calls=m["tool_calls"])
            yield _sse_chunk(cid, created, model_name, finish=result["finish"])
            yield "data: [DONE]\n\n"
            return

        others = []
        async for kind, val in _with_heartbeats(moa.run_panel(messages, models=config.DIFFGATE_PANEL)):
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
    except Exception as e:
        log.exception("diffgate stream error")
        yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: {e}]")
    yield _sse_chunk(cid, created, model_name, finish="stop")
    yield "data: [DONE]\n\n"


async def _handle_diffgate(body, messages, stream, cid, created, model_name):
    prompt = _last_user_preview(messages)
    ntools = len(body.get("tools") or [])
    post_tool = (messages[-1].get("role") == "tool") if messages else False
    if not providers.supports_passthrough(config.DIFFGATE_DRIVER):
        raise HTTPException(
            status_code=500,
            detail=f"DIFFGATE_DRIVER={config.DIFFGATE_DRIVER!r} must be an OpenAI-protocol model key",
        )

    if not post_tool:
        driver_effort = config.reasoning_for(config.DIFFGATE_DRIVER, "max")
        log.info("route=DIFFGATE-DIRECT model=%s tools=%d stream=%s reasoning=%s prompt=%r",
                 config.DIFFGATE_DRIVER, ntools, stream, driver_effort, prompt)
        if stream:
            return StreamingResponse(
                providers.forward_chat_stream(config.DIFFGATE_DRIVER, body, reasoning=driver_effort),
                media_type="text/event-stream")
        return JSONResponse(await providers.forward_chat_json(
            config.DIFFGATE_DRIVER, body, reasoning=driver_effort))

    if stream:
        return StreamingResponse(
            _diffgate_stream(body, messages, cid, created, model_name, ntools, prompt),
            media_type="text/event-stream")

    result = await moa.diffgate_decide(body, messages)
    if result["type"] == "tool":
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
            log.info("route=DRIVER-TOOL driver=%s tools=%d stream=False prompt=%r",
                     config.MOA_DRIVER, ntools, prompt)
            return JSONResponse(driver_resp)
        panel = await moa.run_panel(messages, exclude=[config.MOA_DRIVER])
        candidates = ([dmsg["content"]] if dmsg.get("content") else []) + panel
        agg_messages = moa.build_aggregation_messages(moa._sanitize_for_panel(messages), candidates)
        log.info("route=MOA-FINAL driver=%s panel=%d judge=%s stream=False prompt=%r",
                 config.MOA_DRIVER, len(panel), config.AGGREGATOR, prompt)
        answer = await providers.complete(config.AGGREGATOR, agg_messages,
                                          config.AGGREGATOR_TEMPERATURE,
                                          config.AGGREGATOR_MAX_TOKENS,
                                          config.AGGREGATOR_REASONING)
        return JSONResponse(_completion_json(cid, created, model_name, answer))

    if mode == "panel":
        drafts = await moa.run_panel(messages)
        send_body = dict(moa.inject_panel_drafts(body, drafts))
        # Apply the configured judge reasoning + output cap, which OpenCode's body
        # would otherwise override (this is the per-turn judge cost control).
        send_body["max_tokens"] = min(
            int(send_body.get("max_tokens") or config.AGGREGATOR_MAX_TOKENS),
            config.AGGREGATOR_MAX_TOKENS,
        )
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
    return JSONResponse(await providers.forward_chat_json(send_to, send_body))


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
    """Route `baseline:<model>`, `design:<name>`, or `agent:<name>` through moa_designs.

    Allows any external OpenAI-compatible coding benchmark tool (EvalPlus, BigCodeBench,
    LiveCodeBench, Aider, Inspect AI, mini-SWE-agent) to evaluate different single models
    and MoA topologies against one server instance while enforcing OpenCode Go policy.
    """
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
                async for kind, val in _with_heartbeats(moa_designs.run_single_turn_design(spec, messages)):
                    if kind == "hb":
                        yield HEARTBEAT
                    else:
                        answer, _meta = val
                if answer:
                    yield _sse_chunk(cid, created, model_name, content=answer)
            except Exception as e:  # noqa: BLE001
                log.exception("named design stream error")
                yield _sse_chunk(cid, created, model_name, content=f"\n\n[MOA error: {e}]")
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
    _check_auth(authorization)

    body = await request.json()
    messages = body.get("messages")
    if not messages:
        raise HTTPException(status_code=400, detail="`messages` is required")

    stream = bool(body.get("stream", False))
    model_name = body.get("model", config.VIRTUAL_MODEL_NAME)
    cid = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    with providers.session_scope(x_opencode_session or f"moa-proxy-{cid}"):
        if _is_named_design(model_name):
            return await _handle_named_design(model_name, body, messages, stream, cid, created)

        # Agentic / tool-calling turns. Routed per config.TOOL_MODE — "driver" keeps
        # the judge OUT of the tool loop (Fusion-style), using it only to synthesize
        # final answers.
        if body.get("tools") and providers.supports_passthrough(config.MOA_DRIVER) \
                and providers.supports_passthrough(config.MOA_STRONG) \
                and providers.supports_passthrough(config.AGGREGATOR):
            return await _handle_tools(body, messages, stream, cid, created, model_name)

        log.info("route=MOA panel=[%s] judge=%s stream=%s prompt=%r",
                 ",".join(config.PROPOSERS), config.AGGREGATOR, stream, _last_user_preview(messages))

        if stream:
            async def gen():
                with providers.session_scope(x_opencode_session or f"moa-proxy-{cid}"):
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
