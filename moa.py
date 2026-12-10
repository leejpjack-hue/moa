"""Mixture-of-Agents orchestration. Protocol details live in `providers.py`."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
from typing import AsyncIterator, List, Optional, Tuple

import config
import providers

log = logging.getLogger("moa")

# Bounded LRU cache for conversation task summaries:
# keyed by (summarizer_model, system+user prompts), so multi-turn agent tool loops
# summarize the user's goal ONCE instead of on every post-tool turn.
_SUMMARY_CACHE: "OrderedDict[str, str]" = OrderedDict()


def clear_summary_cache() -> None:
    """Clear the in-memory conversation summary cache."""
    _SUMMARY_CACHE.clear()


def _summary_cache_key(messages: List[dict], model_key: str) -> str:
    parts = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user"):
            continue
        content = _message_text(m.get("content"))
        if role == "user" and content.startswith("[Reviewer feedback]"):
            continue
        parts.append((role, content))
    blob = json.dumps({"model": model_key, "parts": parts}, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def build_aggregation_messages(messages: List[dict], proposals: List[str]) -> List[dict]:
    """Combine the original conversation with candidate responses into the
    message list given to the aggregator (or to the next proposer layer).
    Shared with `bench.py`."""
    refs = "\n\n".join(f"[Candidate {i + 1}]\n{c}" for i, c in enumerate(proposals))
    agg_prompt = config.aggregator_system_prompt(messages)
    agg_block = f"{agg_prompt}\n\n{refs}"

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
            config.PROPOSER_MAX_TOKENS,
            config.reasoning_for(model_key, config.PROPOSER_REASONING),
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
            config.AGGREGATOR_MAX_TOKENS,
            config.reasoning_for(config.AGGREGATOR, config.AGGREGATOR_REASONING),
        )
    agg_messages = build_aggregation_messages(messages, proposals)
    return await providers.complete(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS,
        config.reasoning_for(config.AGGREGATOR, config.AGGREGATOR_REASONING),
    )


async def run_moa_stream(messages: List[dict]) -> AsyncIterator[str]:
    """Streaming: proposer layers run first, then the aggregator answer streams."""
    proposals = await _run_proposer_layers(messages)
    agg_messages = build_aggregation_messages(messages, proposals) if proposals else messages
    async for delta in providers.stream(
        config.AGGREGATOR, agg_messages, config.AGGREGATOR_TEMPERATURE,
        config.AGGREGATOR_MAX_TOKENS,
        config.reasoning_for(config.AGGREGATOR, config.AGGREGATOR_REASONING),
    ):
        yield delta


# --------------------------------------------------------------------------- #
# "m3judge" mode: M3 drives tools, Jev gates each next-step, 3-outcome finals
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


async def summarize_request(messages: List[dict], *, model_key: Optional[str] = None) -> str:
    """≤100-word summary of the task, cached once per conversation user goal."""
    target_model = model_key or config.MOA_SUMMARIZER
    cap = max(0, int(getattr(config, "SUMMARY_CACHE_SIZE", 256)))
    cache_key = _summary_cache_key(messages, target_model) if cap > 0 else ""
    if cache_key and cache_key in _SUMMARY_CACHE:
        _SUMMARY_CACHE.move_to_end(cache_key)
        return _SUMMARY_CACHE[cache_key]
    try:
        msgs = [{"role": "system", "content": config.SUMMARY_SYSTEM}, *_sanitize_for_panel(messages)]
        summary = (await providers.complete(target_model, msgs, 0.3, 400, "minimal")).strip()
    except Exception as e:  # noqa: BLE001
        log.warning("summary failed (%s): %s", target_model, e)
        return ""
    if cache_key and summary:
        _SUMMARY_CACHE[cache_key] = summary
        _SUMMARY_CACHE.move_to_end(cache_key)
        while len(_SUMMARY_CACHE) > cap:
            _SUMMARY_CACHE.popitem(last=False)
    return summary


def _clip(text: str, n: int) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    return text[:n].rstrip() + " …[truncated]"


def build_jev_review_state(summary: str, messages: List[dict], tool_calls: list) -> dict:
    """Structured state for one Jev review. Oldest turns drop first if it is large."""
    conv = [
        {"role": m.get("role") or "user", "text": _clip(m.get("content") or "", 4000)}
        for m in _sanitize_for_panel(messages)
    ]
    calls = []
    for tc in tool_calls or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or ""
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({"name": fn.get("name") or "?", "arguments": _clip(args, 4000)})
    state = {
        "task_summary": _clip(summary or "", 1500),
        "conversation": conv,
        "proposed_next_tool_calls": calls,
    }
    while conv and len(json.dumps(state, ensure_ascii=False)) > config.JEV_STATE_CHAR_BUDGET:
        conv.pop(0)
        state["conversation"] = conv
    return state


def verdict_from_jev(answers: dict, approve_min: float) -> Tuple[bool, str]:
    """Map Jev's typed answers to (approve, reason). Missing answers approve."""
    sound = (answers or {}).get("sound_next_step") or {}
    try:
        noul = float(sound.get("noul", 1.0))
    except (TypeError, ValueError):
        noul = 1.0
    defect = str(((answers or {}).get("defect") or {}).get("choice") or "none")
    if noul >= approve_min:
        return True, ""
    reason = config.JEV_DEFECT_REASONS.get(defect, config.JEV_DEFECT_REASONS["none"])
    return False, reason


async def judge_review(summary: str, messages: List[dict], tool_calls: list) -> Tuple[bool, str]:
    """Jev confirms M3's next tool call. Returns (approve, reason).

    Fail-open: a missing key or an API error approves, so a Jev outage never
    stalls the agent. Final-answer synthesis still uses the LLM aggregator.
    """
    state = build_jev_review_state(summary, messages, tool_calls)
    try:
        data = await providers.jev_systemone(state, config.JEV_REVIEW_QUESTIONS, config.JEV_MODEL)
        approve, reason = verdict_from_jev(data.get("answers") or {}, config.JEV_APPROVE_MIN)
        sound = (data.get("answers") or {}).get("sound_next_step") or {}
        log.info(
            "jev review model=%s noul=%s approve=%s calls=%s",
            data.get("model") or config.JEV_MODEL,
            sound.get("noul"),
            approve,
            _calls_desc(tool_calls)[:200],
        )
        return approve, reason
    except Exception as e:  # noqa: BLE001
        log.warning("jev review failed (defaulting approve): %s", e)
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
    synth_prompt = config.synth_3outcome_system_prompt()
    sys = (f"{synth_prompt}\n\nTask summary:\n{summary or '(none)'}\n\n"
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
    """M3 proposes the next step; Jev gates tool calls (reject->rethink loop).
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


_DIFFICULTY_SYSTEM = (
    "Rate how hard the agent's next tool step is, as an integer from 1 to 10. "
    "1 is a trivial obvious call. 10 is a step that is easy to get wrong. "
    'Reply with JSON only, no markdown: {"difficulty": <int>}.'
)


def previous_tool_step(messages: List[dict]) -> Tuple[Optional[dict], List[dict]]:
    idx = None
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            idx = i
            break
    if idx is None:
        return None, []
    tools: List[dict] = []
    for m in messages[idx + 1:]:
        if m.get("role") != "tool":
            break
        tools.append(m)
    return messages[idx], tools


def _whole_int(value) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        return _whole_string_int(value.strip())
    return None


def _whole_string_int(raw: str) -> Optional[int]:
    if not raw:
        return None
    if raw[0] == "-":
        digits = raw[1:]
        sign = -1
    else:
        digits = raw
        sign = 1
    if not digits.isdigit():
        return None
    return sign * int(digits)


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _iter_json_dicts(text: str):
    decoder = json.JSONDecoder()
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            yield obj
        i = max(end, i + 1)


def _difficulty_from_blob(raw: str) -> Optional[int]:
    if not raw:
        return None
    whole = _whole_string_int(raw)
    if whole is not None:
        return whole if 1 <= whole <= 10 else 1
    for obj in _iter_json_dicts(raw):
        if "difficulty" not in obj:
            continue
        n = _whole_int(obj.get("difficulty"))
        if n is None or not 1 <= n <= 10:
            return 1
        return n
    return None


def parse_difficulty(text: str) -> int:
    raw = (text or "").strip()
    if not raw:
        return 1
    for candidate in (raw, _strip_fences(raw)):
        score = _difficulty_from_blob(candidate)
        if score is not None:
            return score
    return 1


def answers_from_judge_text(text: str) -> dict:
    for obj in _iter_json_dicts(text or ""):
        if "sound_next_step" in obj or "defect" in obj:
            return obj
        inner = obj.get("answers")
        if isinstance(inner, dict) and ("sound_next_step" in inner or "defect" in inner):
            return inner
    return {}


def judges_for_difficulty(difficulty: int, threshold: int, judge: str, judge2: str) -> List[Tuple[str, str]]:
    judges = [("sound_next_step", judge)]
    if difficulty > threshold:
        judges.append(("previous_step", judge2))
    return judges


def combine_verdicts(verdicts: List[Tuple[bool, str]]) -> Tuple[bool, str]:
    rejected = False
    reason = ""
    for ok, why in verdicts:
        if ok:
            continue
        rejected = True
        if not reason and why:
            reason = why
    if not rejected:
        return True, ""
    return False, reason or config.JEV_DEFECT_REASONS["none"]


def _message_text(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    if content is None:
        return ""
    return str(content)


def _previous_step_payload(messages: List[dict]) -> Optional[dict]:
    prev, tools = previous_tool_step(messages)
    if prev is None:
        return None
    calls = []
    for tc in prev.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or ""
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({"name": fn.get("name") or "?", "arguments": _clip(args, 4000)})
    results = [
        {
            "tool_call_id": t.get("tool_call_id") or "",
            "content": _clip(_message_text(t.get("content")), 4000),
        }
        for t in tools
    ]
    return {"tool_calls": calls, "results": results}


def _verdict_json_contract() -> str:
    return (
        "Reply with one JSON object and no other text. "
        '{"sound_next_step": {"noul": <number from 0 to 1>}, '
        '"defect": {"choice": "none" or "premature" or "wrong" or "redundant" or "better_step"}}. '
        "noul is how sure you are that the step is sound. "
        "Use 1 when it is sound or only uncertain. "
        "Use a number below 0.5 only for a genuine no. "
        "When noul is at least 0.5, choice must be none."
    )


def _defect_lines() -> List[str]:
    defect = config.JEV_REVIEW_QUESTIONS["defect"]
    lines = [defect["instructions"]]
    for key, text in defect["criteria"].items():
        lines.append(f"{key}: {text}")
    return lines


def _sound_next_step_system() -> str:
    sound = config.JEV_REVIEW_QUESTIONS["sound_next_step"]
    lines = [
        sound["instructions"],
        "Yes: " + sound["criteria"]["true"],
        "No: " + sound["criteria"]["false"],
        *_defect_lines(),
        _verdict_json_contract(),
    ]
    return "\n".join(lines)


def _previous_step_system() -> str:
    sound = config.JEV_REVIEW_QUESTIONS["sound_next_step"]
    lines = [
        "Review the proposed next tool calls and the previous completed tool step together.",
        "The previous step is the assistant tool calls and the tool results that follow them.",
        "Approve only when that previous step was correct and the proposed calls are a sound next step.",
        "The previous step is wrong when its tool or arguments do not fit the task, "
        "or the results show it failed and the proposal ignores that.",
        "Proposed calls: " + sound["instructions"],
        "Yes: " + sound["criteria"]["true"],
        "No: " + sound["criteria"]["false"],
        *_defect_lines(),
        _verdict_json_contract(),
    ]
    return "\n".join(lines)


def _difficulty_messages(summary: str, messages: List[dict]) -> List[dict]:
    tail = _sanitize_for_panel(messages)[-8:]
    clipped = [
        {"role": m.get("role") or "user", "content": _clip(m.get("content") or "", 1500)}
        for m in tail
    ]
    user = json.dumps(
        {"task_summary": _clip(summary or "", 1500), "recent_conversation": clipped},
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": _DIFFICULTY_SYSTEM},
        {"role": "user", "content": user},
    ]


def _judge_messages(kind: str, summary: str, messages: List[dict], tool_calls: list) -> List[dict]:
    payload = {"review_state": build_jev_review_state(summary, messages, tool_calls)}
    if kind == "previous_step":
        payload["previous_tool_step"] = _previous_step_payload(messages)
        system = _previous_step_system()
    else:
        system = _sound_next_step_system()
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


async def score_difficulty(summary: str, messages: List[dict], model: str) -> int:
    try:
        text = await providers.complete(
            model, _difficulty_messages(summary, messages), 0.0, 256, "minimal",
        )
    except Exception as e:  # noqa: BLE001
        log.warning("diffgate difficulty failed model=%s (defaulting 1): %s", model, e)
        return 1
    score = parse_difficulty(text)
    log.info("diffgate difficulty model=%s raw=%s score=%s", model, (text or "")[:300], score)
    return score


async def llm_tool_verdict(model: str, summary: str, messages: List[dict], tool_calls: list,
                           *, kind: str = "sound_next_step") -> Tuple[bool, str]:
    if kind == "previous_step" and previous_tool_step(messages)[0] is None:
        log.info("diffgate judge2 skipped: no previous tool step")
        return True, ""
    try:
        text = await providers.complete(
            model, _judge_messages(kind, summary, messages, tool_calls), 0.0, 512,
            config.reasoning_for(model, "minimal"),
        )
    except Exception as e:  # noqa: BLE001
        log.warning("diffgate judge failed model=%s kind=%s (defaulting approve): %s", model, kind, e)
        return True, ""
    log.info("diffgate judge raw model=%s kind=%s body=%s", model, kind, (text or "")[:2000])
    return verdict_from_jev(answers_from_judge_text(text), config.JEV_APPROVE_MIN)


async def _diffgate_propose(body: dict) -> dict:
    driver_effort = config.reasoning_for(config.DIFFGATE_DRIVER, "max")
    try:
        return await providers.forward_chat_json(
            config.DIFFGATE_DRIVER, body, timeout=config.DIFFGATE_PROPOSE_TIMEOUT,
            reasoning=driver_effort,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("diffgate driver (%s) propose failed (%s); falling back to %s",
                    config.DIFFGATE_DRIVER, type(e).__name__, config.DIFFGATE_FALLBACK)
        return await providers.forward_chat_json(
            config.DIFFGATE_FALLBACK, body, timeout=config.DIFFGATE_PROPOSE_TIMEOUT,
            reasoning=config.reasoning_for(config.DIFFGATE_FALLBACK, driver_effort),
        )


async def diffgate_decide(body: dict, messages: List[dict]) -> dict:
    summary = await summarize_request(messages)
    difficulty: Optional[int] = None
    cur_body = body
    rounds = config.DIFFGATE_JUDGE_ROUNDS
    for rnd in range(rounds + 1):
        proposal = await _diffgate_propose(cur_body)
        choice = proposal["choices"][0]
        msg = choice["message"]
        if not msg.get("tool_calls"):
            return {
                "type": "final",
                "summary": summary,
                "m3_answer": msg.get("content") or "",
                "rounds": rnd,
                "difficulty": difficulty,
            }
        if difficulty is None:
            difficulty = await score_difficulty(summary, messages, config.DIFFGATE_DIFFICULTY_MODEL)
        verdicts: List[Tuple[bool, str]] = []
        for kind, model in judges_for_difficulty(
            difficulty, config.DIFFGATE_THRESHOLD, config.DIFFGATE_JUDGE, config.DIFFGATE_JUDGE2,
        ):
            approve, reason = await llm_tool_verdict(
                model, summary, messages, msg["tool_calls"], kind=kind,
            )
            verdicts.append((approve, reason))
            if not approve:
                break
        approve, reason = combine_verdicts(verdicts)
        if approve or rnd >= rounds:
            return {
                "type": "tool",
                "message": msg,
                "finish": choice.get("finish_reason") or "tool_calls",
                "approved": approve,
                "rounds": rnd,
                "summary": summary,
                "difficulty": difficulty,
            }
        log.info("diffgate: rejected step (round %d, difficulty %s): %s", rnd + 1, difficulty, reason)
        cur_body = inject_rejection(body, msg["tool_calls"], reason)
    return {
        "type": "final",
        "summary": summary,
        "m3_answer": "",
        "rounds": rounds,
        "difficulty": difficulty,
    }
