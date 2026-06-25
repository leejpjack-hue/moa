"""Mixture-of-Agents orchestration. Protocol details live in `providers.py`."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import AsyncIterator, List, Optional, Tuple

import config
import providers

log = logging.getLogger("moa")


def build_aggregation_messages(messages: List[dict], proposals: List[str]) -> List[dict]:
    """Combine the original conversation with candidate responses into the
    message list given to the aggregator (or to the next proposer layer).
    Shared with `bench.py`."""
    refs = "\n\n".join(f"[Candidate {i + 1}]\n{c}" for i, c in enumerate(proposals))
    agg_block = f"{config.AGGREGATOR_SYSTEM_PROMPT}\n\n{refs}"

    system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    rest = [m for m in messages if m.get("role") != "system"]
    combined_system = ("\n\n".join(system_parts) + "\n\n" + agg_block) if system_parts else agg_block

    return [{"role": "system", "content": combined_system}, *rest]


def _sanitize_for_panel(messages: List[dict]) -> List[dict]:
    """Flatten tool_calls / tool results to plain text so panel members (which run
    WITHOUT tools) get a valid, clean conversation no API will reject."""
    out: List[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            out.append({"role": "user", "content": f"[tool result] {m.get('content', '')}"})
        elif role == "assistant":
            content = m.get("content") or ""
            tcs = m.get("tool_calls") or []
            if tcs:
                calls = "; ".join(
                    f"{tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '')})"
                    for tc in tcs
                )
                content = (content + f"\n[called tools: {calls}]").strip()
            out.append({"role": "assistant", "content": content or "(no content)"})
        elif role in ("system", "user"):
            c = m.get("content")
            if isinstance(c, list):  # multimodal -> text only
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            out.append({"role": role, "content": c or ""})
    return out


async def run_panel(messages: List[dict], exclude: Optional[List[str]] = None,
                    models: Optional[List[str]] = None) -> List[str]:
    """Panel drafts for a (possibly tool-laden) conversation, with tools stripped.
    `models` overrides the default PROPOSERS; `exclude` skips models already used
    (e.g. the tool-loop driver). Single round."""
    skip = set(exclude or [])
    base = models if models is not None else config.PROPOSERS
    sanitized = _sanitize_for_panel(messages)
    members = [p for p in base if p in providers.MODELS and p not in skip]
    if not members:
        return []
    results = await asyncio.gather(*[_propose(k, sanitized) for k in members])
    return [t for _, t in results if t]


def inject_panel_drafts(body: dict, drafts: List[str]) -> dict:
    """Insert panel drafts as an advisory system message into a chat-completions
    body, preserving tools / tool_choice / messages / stream."""
    if not drafts:
        return body
    cap = config.PANEL_DRAFT_MAX_CHARS
    parts = []
    for i, d in enumerate(drafts):
        if cap and len(d) > cap:
            d = d[:cap].rstrip() + " …[truncated]"
        parts.append(f"[Draft {i + 1}]\n{d}")
    refs = "\n\n".join(parts)
    hint = {"role": "system", "content": f"{config.PANEL_TOOL_HINT}\n\n{refs}"}
    msgs = list(body.get("messages") or [])
    i = 0
    while i < len(msgs) and msgs[i].get("role") == "system":
        i += 1
    return {**body, "messages": msgs[:i] + [hint] + msgs[i:]}


async def _propose(model_key: str, messages: List[dict]) -> Tuple[str, Optional[str]]:
    """Run one proposer; a failure returns None so a dead upstream is skipped."""
    try:
        text = await providers.complete(
            model_key, messages, config.PROPOSER_TEMPERATURE,
            config.PROPOSER_MAX_TOKENS, config.PROPOSER_REASONING,
        )
        return model_key, (text or None)
    except Exception as e:  # noqa: BLE001
        log.warning("proposer %s failed: %s", model_key, e)
        return model_key, None


async def _run_proposer_layers(messages: List[dict]) -> List[str]:
    proposers = [p for p in config.PROPOSERS if p in providers.MODELS]
    if not proposers:
        return []

    current_inputs = messages
    proposals: List[str] = []
    for layer in range(max(1, config.LAYERS)):
        results = await asyncio.gather(*[_propose(k, current_inputs) for k in proposers])
        proposals = [text for _, text in results if text]
        log.info("layer %d/%d: %d/%d proposers responded", layer + 1, config.LAYERS, len(proposals), len(proposers))
        if not proposals:
            break
        current_inputs = build_aggregation_messages(messages, proposals)

    return proposals


async def run_moa(messages: List[dict]) -> str:
    """Non-streaming: returns the final synthesized answer."""
    proposals = await _run_proposer_layers(messages)
    if not proposals:
        log.warning("all proposers failed; falling back to a direct aggregator call")
        return await providers.complete(
            config.AGGREGATOR, messages, config.AGGREGATOR_TEMPERATURE,
            config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
        )
    agg_messages = build_aggregation_messages(messages, proposals)
    return await providers.complete(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
    )


async def run_moa_stream(messages: List[dict]) -> AsyncIterator[str]:
    """Streaming: proposer layers run first, then the aggregator answer streams."""
    proposals = await _run_proposer_layers(messages)
    agg_messages = build_aggregation_messages(messages, proposals) if proposals else messages
    async for delta in providers.stream(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS, config.AGGREGATOR_REASONING,
    ):
        yield delta


# --------------------------------------------------------------------------- #
# "m3judge" mode: M3 drives tools, judge gates each next-step, 3-outcome finals
# --------------------------------------------------------------------------- #
def _last_tool_result(messages: List[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "tool":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return c or ""
    return ""


def _calls_desc(tool_calls: list) -> str:
    return "; ".join(
        f"{tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '')})"
        for tc in (tool_calls or [])
    )


async def summarize_request(messages: List[dict]) -> str:
    """≤100-word summary of the task, used as compact judge input."""
    try:
        msgs = [{"role": "system", "content": config.SUMMARY_SYSTEM}, *_sanitize_for_panel(messages)]
        return (await providers.complete(config.MOA_SUMMARIZER, msgs, 0.3, 400, "minimal")).strip()
    except Exception as e:  # noqa: BLE001
        log.warning("summary failed: %s", e)
        return ""


async def judge_review(summary: str, messages: List[dict], tool_calls: list) -> Tuple[bool, str]:
    """Judge confirms M3's next tool call, given the FULL conversation for context.
    Returns (approve, reason). Defaults to approve on any failure so it never blocks."""
    sys_msg = {"role": "system", "content": config.JUDGE_REVIEW_SYSTEM.format(summary=summary or "(none)")}
    ask = {"role": "user", "content": (
        f"The agent now proposes this NEXT tool call: {_calls_desc(tool_calls)}\n"
        "Respond with the JSON verdict now.")}
    try:
        raw = await providers.complete(
            config.AGGREGATOR, [sys_msg, *_sanitize_for_panel(messages), ask], 0.0, 800, "minimal")
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            return bool(obj.get("approve", True)), str(obj.get("reason", ""))[:300]
    except Exception as e:  # noqa: BLE001
        log.warning("judge_review failed (defaulting approve): %s", e)
    return True, ""


def inject_rejection(body: dict, tool_calls: list, reason: str) -> dict:
    note = {"role": "user", "content": (
        f"[Reviewer feedback] Your proposed next action — {_calls_desc(tool_calls)} — was rejected. "
        f"Reason: {reason}. Reconsider and choose a better next step.")}
    msgs = list(body.get("messages") or [])
    return {**body, "messages": msgs + [note]}


def build_3outcome_messages(summary: str, m3_answer: str, others: List[str]) -> List[dict]:
    blocks = [f"[Candidate A — strongest model]\n{m3_answer}"]
    for i, o in enumerate(others):
        blocks.append(f"[Candidate {chr(66 + i)}]\n{o}")
    sys = (f"{config.SYNTH_3OUTCOME_SYSTEM}\n\nTask summary:\n{summary or '(none)'}\n\n"
           + "\n\n".join(blocks))
    return [{"role": "system", "content": sys},
            {"role": "user", "content": "Produce the final answer for the task."}]


async def _propose_with_fallback(body: dict) -> dict:
    """M3 proposes the next step; if it stalls (timeout) or fails, fall back to the
    lower/faster MiniMax model so the agent never hangs/crashes."""
    try:
        return await providers.forward_chat_json(config.MOA_STRONG, body, timeout=config.M3_PROPOSE_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        log.warning("M3 (%s) propose failed (%s); falling back to %s",
                    config.MOA_STRONG, type(e).__name__, config.MOA_M3_FALLBACK)
        return await providers.forward_chat_json(config.MOA_M3_FALLBACK, body, timeout=config.M3_PROPOSE_TIMEOUT)


async def m3judge_decide(body: dict, messages: List[dict]) -> dict:
    """M3 proposes the next step; judge gates tool calls (reject->rethink loop).
    Returns {"type":"tool", message, finish} or {"type":"final", summary, m3_answer}."""
    summary = await summarize_request(messages)
    cur_body = body
    for rnd in range(config.MOA_JUDGE_ROUNDS + 1):
        proposal = await _propose_with_fallback(cur_body)
        choice = proposal["choices"][0]
        msg = choice["message"]
        if not msg.get("tool_calls"):
            return {"type": "final", "summary": summary, "m3_answer": msg.get("content") or "", "rounds": rnd}
        approve, reason = await judge_review(summary, messages, msg["tool_calls"])
        if approve or rnd >= config.MOA_JUDGE_ROUNDS:
            return {"type": "tool", "message": msg, "finish": choice.get("finish_reason") or "tool_calls",
                    "approved": approve, "rounds": rnd}
        log.info("m3judge: rejected M3 step (round %d): %s", rnd + 1, reason)
        cur_body = inject_rejection(body, msg["tool_calls"], reason)
    return {"type": "final", "summary": summary, "m3_answer": "", "rounds": config.MOA_JUDGE_ROUNDS}
