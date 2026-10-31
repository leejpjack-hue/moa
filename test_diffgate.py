from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys

import pytest

import config
import moa
import providers
import server

ROOT = os.path.dirname(os.path.abspath(__file__))


def _verdict(noul: float, choice: str = "none") -> str:
    return json.dumps({"sound_next_step": {"noul": noul}, "defect": {"choice": choice}})


def _tool_response(name: str, content: str = "") -> dict:
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": content,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }],
            },
        }]
    }


def _final_response(text: str) -> dict:
    return {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": text},
        }]
    }


def _history() -> list:
    return [
        {"role": "user", "content": "list the files"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "prev",
                "type": "function",
                "function": {"name": "list_dir", "arguments": '{"path": "."}'},
            }],
        },
        {"role": "tool", "tool_call_id": "prev", "content": "readme.md"},
    ]


def _pin(monkeypatch, *, rounds: int = 2, threshold: int = 6) -> None:
    monkeypatch.setattr(config, "DIFFGATE_THRESHOLD", threshold)
    monkeypatch.setattr(config, "DIFFGATE_JUDGE", "glm-5.3-flash")
    monkeypatch.setattr(config, "DIFFGATE_JUDGE2", "gemini-4-argon")
    monkeypatch.setattr(config, "DIFFGATE_DIFFICULTY_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(config, "DIFFGATE_JUDGE_ROUNDS", rounds)
    monkeypatch.setattr(config, "DIFFGATE_DRIVER", "minimax-m3.1-flash-oai")
    monkeypatch.setattr(config, "DIFFGATE_FALLBACK", "minimax-m3-oai")
    monkeypatch.setattr(config, "DIFFGATE_PANEL", ["deepseek-v4.1-flash"])
    monkeypatch.setattr(config, "AGGREGATOR", "deepseek-v4-pro")
    monkeypatch.setattr(config, "JEV_APPROVE_MIN", 0.5)
    monkeypatch.setattr(config, "MOA_STRONG", "minimax-m3-oai")
    monkeypatch.setattr(config, "MOA_DRIVER", "deepseek-v4-flash")

    async def summary(_messages):
        return "list the files"

    async def boom(*_args, **_kwargs):
        raise AssertionError("jev was called")

    monkeypatch.setattr(moa, "summarize_request", summary)
    monkeypatch.setattr(providers, "jev_systemone", boom)
    monkeypatch.setattr(moa, "judge_review", boom)


def _run_decide(monkeypatch, proposals, complete, messages=None, *, rounds=2, threshold=6):
    _pin(monkeypatch, rounds=rounds, threshold=threshold)
    messages = _history() if messages is None else messages
    seen = {"complete": [], "bodies": []}

    async def fake_forward(model, body, timeout=None, reasoning=None):
        seen["bodies"].append((model, json.loads(json.dumps(body))))
        item = proposals.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def fake_complete(model, msgs, *_args, **_kwargs):
        seen["complete"].append((model, msgs))
        result = complete(model, msgs)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(providers, "forward_chat_json", fake_forward)
    monkeypatch.setattr(providers, "complete", fake_complete)
    body = {"messages": [dict(m) for m in messages], "tools": [{"type": "function"}]}
    result = asyncio.run(moa.diffgate_decide(body, messages))
    return result, seen


def _models(seen, *, skip_score=True):
    models = [model for model, _msgs in seen["complete"]]
    if skip_score:
        return [model for model in models if model != "deepseek-v4-flash"]
    return models


@pytest.mark.parametrize("text,want", [
    ('{"difficulty": 1}', 1),
    ('{"difficulty": 6}', 6),
    ('{"difficulty": 7}', 7),
    ('{"difficulty": 10}', 10),
    ('{"difficulty": 0}', 1),
    ('{"difficulty": 11}', 1),
    ('{"difficulty": 100}', 1),
    ('{"difficulty": -3}', 1),
    ('{"difficulty": 7.5}', 1),
    ('{"difficulty": 7.0}', 7),
    ('{"difficulty": "8"}', 8),
    ('{"difficulty": "8.5"}', 1),
    ('{"difficulty": true}', 1),
    ('{"difficulty": null}', 1),
    ("", 1),
    ("nope", 1),
    ("7", 7),
    (" 9 ", 9),
    ("100", 1),
    ('```json\n{"difficulty": 4}\n```', 4),
    ("```\n7\n```", 7),
    ('the score is {"difficulty": 3}', 3),
    ('{"difficulty": 100}\n{"difficulty": 3}', 1),
    ('{"note": 1, "difficulty": 4}', 4),
    ('{\n  "difficulty": 2\n}', 2),
])
def test_parse_difficulty(text, want):
    assert moa.parse_difficulty(text) == want


def test_score_difficulty_uses_parse_and_fails_open(monkeypatch):
    replies = iter(['```json\n{"difficulty": 8}\n```', '{"difficulty": 100}'])

    async def fake_complete(_model, _msgs, *_args, **_kwargs):
        return next(replies)

    monkeypatch.setattr(providers, "complete", fake_complete)
    assert asyncio.run(moa.score_difficulty("task", [{"role": "user", "content": "x"}], "deepseek-v4-flash")) == 8
    assert asyncio.run(moa.score_difficulty("task", [], "deepseek-v4-flash")) == 1

    async def down(_model, _msgs, *_args, **_kwargs):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(providers, "complete", down)
    assert asyncio.run(moa.score_difficulty("task", [], "missing-model")) == 1


def test_previous_tool_step_is_the_nearest_completed_call():
    msgs = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "tool", "content": "a.txt"},
        {"role": "assistant", "content": "thinking"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "cat", "arguments": "{}"}}]},
        {"role": "tool", "content": "hello"},
        {"role": "tool", "content": "world"},
    ]
    prev, tools = moa.previous_tool_step(msgs)
    assert prev["tool_calls"][0]["function"]["name"] == "cat"
    assert [t["content"] for t in tools] == ["hello", "world"]


def test_previous_tool_step_stops_at_the_next_non_tool():
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ls"}}]},
        {"role": "tool", "content": "only-this"},
        {"role": "user", "content": "[Reviewer feedback] ignore me"},
    ]
    _prev, tools = moa.previous_tool_step(msgs)
    assert [t["content"] for t in tools] == ["only-this"]


def test_previous_tool_step_missing():
    assert moa.previous_tool_step([]) == (None, [])
    assert moa.previous_tool_step([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "just text"},
    ]) == (None, [])
    assert moa.previous_tool_step([
        {"role": "tool", "content": "orphan"},
        {"role": "assistant", "content": "", "tool_calls": []},
    ]) == (None, [])


def test_previous_tool_step_allows_calls_with_no_results_yet():
    msgs = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ls"}}]}]
    prev, tools = moa.previous_tool_step(msgs)
    assert prev["tool_calls"][0]["function"]["name"] == "ls"
    assert tools == []


def test_judges_list_follows_exclusive_threshold():
    assert moa.judges_for_difficulty(6, 6, "glm-5.3-flash", "gemini-4-argon") == [
        ("sound_next_step", "glm-5.3-flash"),
    ]
    assert moa.judges_for_difficulty(7, 6, "glm-5.3-flash", "gemini-4-argon") == [
        ("sound_next_step", "glm-5.3-flash"),
        ("previous_step", "gemini-4-argon"),
    ]
    assert moa.judges_for_difficulty(1, 6, "glm", "gem") == [("sound_next_step", "glm")]
    assert moa.judges_for_difficulty(10, 6, "glm", "gem")[-1] == ("previous_step", "gem")


def test_combine_verdicts_requires_every_approval_and_keeps_the_first_reason():
    assert moa.combine_verdicts([(True, ""), (True, "ignored")]) == (True, "")
    assert moa.combine_verdicts([(True, ""), (False, "second")]) == (False, "second")
    assert moa.combine_verdicts([(False, "first"), (False, "second")]) == (False, "first")
    assert moa.combine_verdicts([(False, ""), (False, "later")]) == (False, "later")
    assert moa.combine_verdicts([]) == (True, "")
    ok, reason = moa.combine_verdicts([(False, "")])
    assert ok is False
    assert reason == config.JEV_DEFECT_REASONS["none"]


def test_judge_json_reuses_the_jev_approve_bar():
    low = moa.answers_from_judge_text(
        'note {"sound_next_step": {"noul": 0.4}, "defect": {"choice": "wrong"}}'
    )
    ok, reason = moa.verdict_from_jev(low, 0.5)
    assert ok is False
    assert "wrong" in reason.lower()

    border = moa.answers_from_judge_text(
        '{"sound_next_step": {"noul": 0.5}, "defect": {"choice": "none"}}'
    )
    assert moa.verdict_from_jev(border, 0.5) == (True, "")

    wrapped = moa.answers_from_judge_text(
        '{"answers": {"sound_next_step": {"noul": 0.1}, "defect": {"choice": "redundant"}}}'
    )
    ok, reason = moa.verdict_from_jev(wrapped, 0.5)
    assert ok is False
    assert "repeat" in reason.lower()

    assert moa.verdict_from_jev(moa.answers_from_judge_text("I approve"), 0.5)[0] is True
    assert moa.answers_from_judge_text('{"approve": true}') == {}


def test_llm_tool_verdict_maps_json_and_skips_a_missing_previous_step(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="moa")
    seen = []
    raw = _verdict(0.2, "wrong")

    async def fake_complete(model, _msgs, *_args, **_kwargs):
        seen.append(model)
        return raw

    monkeypatch.setattr(providers, "complete", fake_complete)
    calls = [{"id": "1", "function": {"name": "rm", "arguments": "{}"}}]
    ok, reason = asyncio.run(moa.llm_tool_verdict(
        "glm-5.3-flash", "task", _history(), calls,
    ))
    assert ok is False
    assert "wrong" in reason.lower()
    assert raw in caplog.text

    ok, reason = asyncio.run(moa.llm_tool_verdict(
        "gemini-4-argon", "task", [{"role": "user", "content": "hi"}], calls, kind="previous_step",
    ))
    assert (ok, reason) == (True, "")
    assert seen == ["glm-5.3-flash"]


def test_llm_tool_verdict_transport_error_approves(monkeypatch):
    async def down(_model, _msgs, *_args, **_kwargs):
        raise RuntimeError("judge down")

    monkeypatch.setattr(providers, "complete", down)
    ok, reason = asyncio.run(moa.llm_tool_verdict(
        "glm-5.3-flash", "task", _history(), [{"function": {"name": "ls"}}],
    ))
    assert (ok, reason) == (True, "")


def test_judge1_prompt_carries_the_sound_next_step_criteria(monkeypatch):
    captured = {}

    async def fake_complete(_model, msgs, *_args, **_kwargs):
        captured["msgs"] = msgs
        return _verdict(1)

    monkeypatch.setattr(providers, "complete", fake_complete)
    calls = [{"id": "1", "type": "function", "function": {"name": "rm", "arguments": '{"force": true}'}}]
    asyncio.run(moa.llm_tool_verdict("glm-5.3-flash", "task", _history(), calls))
    system = captured["msgs"][0]["content"]
    user = captured["msgs"][1]["content"]
    criteria = config.JEV_REVIEW_QUESTIONS["sound_next_step"]["criteria"]["true"]
    assert criteria in system
    assert "rm" in user
    assert "previous_tool_step" not in user


def test_scores_once_and_second_judge_only_after_the_first_approves(monkeypatch):
    state = {"judges": 0}

    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 8}'
        state["judges"] += 1
        if state["judges"] == 1:
            return _verdict(0.1, "wrong")
        return _verdict(0.9)

    result, seen = _run_decide(
        monkeypatch,
        [_tool_response("bad"), _tool_response("good")],
        complete,
    )
    assert result["type"] == "tool"
    assert result["approved"] is True
    assert result["rounds"] == 1
    assert result["difficulty"] == 8
    assert result["message"]["tool_calls"][0]["function"]["name"] == "good"
    assert _models(seen, skip_score=False).count("deepseek-v4-flash") == 1
    assert _models(seen) == ["glm-5.3-flash", "glm-5.3-flash", "gemini-4-argon"]
    assert "list the files" in seen["complete"][0][1][1]["content"]


def test_score_at_threshold_never_calls_the_second_judge(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 6}'
        return _verdict(1)

    result, seen = _run_decide(monkeypatch, [_tool_response("ls")], complete)
    assert result["approved"] is True
    assert result["difficulty"] == 6
    assert _models(seen) == ["glm-5.3-flash"]


def test_out_of_range_score_stays_on_one_judge(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 100}'
        return _verdict(0.0, "premature")

    result, seen = _run_decide(monkeypatch, [_tool_response("ls")], complete, rounds=0)
    assert result["type"] == "tool"
    assert result["approved"] is False
    assert result["difficulty"] == 1
    assert _models(seen) == ["glm-5.3-flash"]


def test_difficulty_outage_still_runs_judge_one(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            raise RuntimeError("scorer down")
        return _verdict(1)

    result, seen = _run_decide(monkeypatch, [_tool_response("ls")], complete)
    assert result["approved"] is True
    assert result["difficulty"] == 1
    assert _models(seen) == ["glm-5.3-flash"]


def test_final_answer_skips_score_and_judges(monkeypatch):
    def complete(_model, _msgs):
        raise AssertionError("model called")

    result, seen = _run_decide(monkeypatch, [_final_response("done")], complete)
    assert result == {
        "type": "final",
        "summary": "list the files",
        "m3_answer": "done",
        "rounds": 0,
        "difficulty": None,
    }
    assert seen["complete"] == []


def test_second_judge_sees_the_previous_step_and_can_reject(monkeypatch):
    state = {"n": 0}

    def complete(model, msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 9}'
        if model == "gemini-4-argon":
            blob = msgs[1]["content"]
            assert "list_dir" in blob
            assert "readme.md" in blob
            assert "previous_tool_step" in blob
        state["n"] += 1
        if state["n"] == 2:
            return _verdict(0.1, "wrong")
        return _verdict(1)

    result, seen = _run_decide(
        monkeypatch,
        [_tool_response("bad"), _tool_response("good")],
        complete,
    )
    assert result["approved"] is True
    assert result["message"]["tool_calls"][0]["function"]["name"] == "good"
    assert _models(seen) == [
        "glm-5.3-flash", "gemini-4-argon", "glm-5.3-flash", "gemini-4-argon",
    ]
    assert _models(seen, skip_score=False).count("deepseek-v4-flash") == 1


def test_second_judge_reads_list_tool_content(monkeypatch):
    messages = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "p", "content": [{"type": "text", "text": "from-list"}]},
    ]

    def complete(model, msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 8}'
        if model == "gemini-4-argon":
            assert "from-list" in msgs[1]["content"]
        return _verdict(1)

    result, seen = _run_decide(monkeypatch, [_tool_response("next")], complete, messages=messages)
    assert result["approved"] is True
    assert "gemini-4-argon" in _models(seen)


def test_missing_previous_step_does_not_call_judge_two(monkeypatch):
    messages = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "orphan"}]

    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 9}'
        assert model == "glm-5.3-flash"
        return _verdict(1)

    result, seen = _run_decide(monkeypatch, [_tool_response("ls")], complete, messages=messages)
    assert result["approved"] is True
    assert _models(seen) == ["glm-5.3-flash"]


def test_judge_transport_error_ships_the_call(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 3}'
        raise RuntimeError("judge down")

    result, _seen = _run_decide(monkeypatch, [_tool_response("ls")], complete)
    assert result["type"] == "tool"
    assert result["approved"] is True


def test_last_round_force_ships_a_rejected_call(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 4}'
        return _verdict(0, "wrong")

    result, seen = _run_decide(
        monkeypatch,
        [_tool_response("first"), _tool_response("second")],
        complete,
        rounds=1,
    )
    assert result["type"] == "tool"
    assert result["approved"] is False
    assert result["rounds"] == 1
    assert result["message"]["tool_calls"][0]["function"]["name"] == "second"
    assert _models(seen, skip_score=False).count("deepseek-v4-flash") == 1


def test_rethink_note_does_not_stack_and_judges_keep_the_original_transcript(monkeypatch):
    rejects_left = [2]

    def complete_controlled(model, msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 2}'
        assert "Reviewer feedback" not in json.dumps(msgs)
        if rejects_left[0] > 0:
            rejects_left[0] -= 1
            return _verdict(0, "wrong")
        return _verdict(1)

    result, seen = _run_decide(
        monkeypatch,
        [_tool_response("a"), _tool_response("b"), _tool_response("c")],
        complete_controlled,
        rounds=2,
    )
    assert result["message"]["tool_calls"][0]["function"]["name"] == "c"
    assert result["approved"] is True
    lengths = [len(body["messages"]) for _model, body in seen["bodies"]]
    notes = [
        sum(1 for m in body["messages"] if "Reviewer feedback" in str(m.get("content")))
        for _model, body in seen["bodies"]
    ]
    assert lengths[0] == len(_history())
    assert lengths[1:] == [len(_history()) + 1, len(_history()) + 1]
    assert notes == [0, 1, 1]
    assert "a({})" in seen["bodies"][1][1]["messages"][-1]["content"]
    latest = seen["bodies"][2][1]["messages"][-1]["content"]
    assert "b({})" in latest
    assert "a({})" not in latest


def test_a_final_after_one_score_does_not_score_again(monkeypatch):
    def complete(model, _msgs):
        if model == "deepseek-v4-flash":
            return '{"difficulty": 8}'
        return _verdict(0.1, "redundant")

    result, seen = _run_decide(
        monkeypatch,
        [_tool_response("bad"), _final_response("now prose")],
        complete,
    )
    assert result["type"] == "final"
    assert result["m3_answer"] == "now prose"
    assert result["difficulty"] == 8
    assert _models(seen, skip_score=False).count("deepseek-v4-flash") == 1
    assert _models(seen) == ["glm-5.3-flash"]


def test_driver_fallback_is_not_the_m3judge_fallback(monkeypatch):
    def complete(_model, _msgs):
        raise AssertionError("no judge on a final")

    result, seen = _run_decide(
        monkeypatch,
        [RuntimeError("stall"), _final_response("from-fallback")],
        complete,
    )
    assert [model for model, _body in seen["bodies"]] == [
        "minimax-m3.1-flash-oai",
        "minimax-m3-oai",
    ]
    assert result["type"] == "final"
    assert result["m3_answer"] == "from-fallback"
    assert seen["complete"] == []


def _tools_body(messages):
    return {"messages": messages, "tools": [{"type": "function", "function": {"name": "ls"}}]}


def test_diffgate_first_step_forwards_the_driver_and_skips_decide(monkeypatch):
    _pin(monkeypatch)
    monkeypatch.setattr(config, "TOOL_MODE", "diffgate")
    seen = {}

    async def fake_forward(model, body, timeout=None, reasoning=None):
        seen["model"] = model
        return {"id": "up", "choices": [{"message": {"role": "assistant", "content": "hi"}}]}

    async def no_decide(*_args, **_kwargs):
        raise AssertionError("decide on first step")

    monkeypatch.setattr(providers, "forward_chat_json", fake_forward)
    monkeypatch.setattr(moa, "diffgate_decide", no_decide)
    messages = [{"role": "user", "content": "hello"}]
    resp = asyncio.run(server._handle_tools(
        _tools_body(messages), messages, False, "cid", 1, "moa-best",
    ))
    assert seen["model"] == "minimax-m3.1-flash-oai"
    assert json.loads(resp.body)["id"] == "up"


def test_diffgate_first_step_stream_is_a_raw_relay(monkeypatch):
    _pin(monkeypatch)
    monkeypatch.setattr(config, "TOOL_MODE", "diffgate")

    async def fake_stream(model, _body, reasoning=None):
        assert model == "minimax-m3.1-flash-oai"
        assert reasoning == "max"
        yield b"data: hi\n\n"

    monkeypatch.setattr(providers, "forward_chat_stream", fake_stream)
    messages = [{"role": "user", "content": "hello"}]

    async def collect():
        resp = await server._handle_tools(
            _tools_body(messages), messages, True, "cid", 1, "moa-best",
        )
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk)
        return b"".join(chunks)

    assert asyncio.run(collect()) == b"data: hi\n\n"


def test_diffgate_final_uses_three_outcome_synthesis(monkeypatch):
    _pin(monkeypatch)
    monkeypatch.setattr(config, "TOOL_MODE", "diffgate")
    seen = {}

    async def fake_decide(_body, _messages):
        return {
            "type": "final", "summary": "sum", "m3_answer": "candidate-a",
            "rounds": 0, "difficulty": None,
        }

    async def fake_panel(_messages, exclude=None, models=None):
        seen["models"] = models
        return ["supplement"]

    async def fake_complete(model, msgs, *_args, **_kwargs):
        seen["model"] = model
        seen["msgs"] = msgs
        return "synthesized"

    monkeypatch.setattr(moa, "diffgate_decide", fake_decide)
    monkeypatch.setattr(moa, "run_panel", fake_panel)
    monkeypatch.setattr(providers, "complete", fake_complete)
    messages = _history()
    resp = asyncio.run(server._handle_tools(
        _tools_body(messages), messages, False, "cid", 1, "moa-best",
    ))
    payload = json.loads(resp.body)
    assert seen["models"] == ["deepseek-v4.1-flash"]
    assert seen["model"] == "deepseek-v4-pro"
    assert seen["msgs"] == moa.build_3outcome_messages("sum", "candidate-a", ["supplement"])
    assert payload["model"] == "moa-best"
    assert payload["choices"][0]["message"]["content"] == "synthesized"
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"]["total_tokens"] == 0


def test_diffgate_tool_result_is_a_proxy_envelope(monkeypatch):
    _pin(monkeypatch)
    monkeypatch.setattr(config, "TOOL_MODE", "diffgate")

    async def fake_decide(_body, _messages):
        return {
            "type": "tool",
            "message": {
                "role": "assistant",
                "content": "going",
                "tool_calls": [{"id": "1", "function": {"name": "ls", "arguments": "{}"}}],
            },
            "finish": "tool_calls",
            "approved": True,
            "rounds": 0,
            "difficulty": 3,
        }

    async def panel_should_not_run(*_args, **_kwargs):
        raise AssertionError("panel on a tool ship")

    monkeypatch.setattr(moa, "diffgate_decide", fake_decide)
    monkeypatch.setattr(moa, "run_panel", panel_should_not_run)
    messages = _history()
    resp = asyncio.run(server._handle_tools(
        _tools_body(messages), messages, False, "cid", 1, "moa-best",
    ))
    payload = json.loads(resp.body)
    assert payload["model"] == "moa-best"
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    assert payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"
    assert payload["usage"]["total_tokens"] == 0


def _sse_content(blob: str) -> str:
    parts = []
    for line in blob.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        payload = json.loads(line[len("data: "):])
        content = payload["choices"][0]["delta"].get("content")
        if content:
            parts.append(content)
    return "".join(parts)


def test_diffgate_stream_emits_tool_calls_and_final_tokens(monkeypatch):
    _pin(monkeypatch)
    messages = _history()
    body = _tools_body(messages)

    async def tool_decide(_body, _messages):
        return {
            "type": "tool",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "1", "function": {"name": "ls", "arguments": "{}"}}],
            },
            "finish": "tool_calls",
            "approved": True,
            "rounds": 0,
            "difficulty": 3,
        }

    monkeypatch.setattr(moa, "diffgate_decide", tool_decide)

    async def collect_tool():
        chunks = []
        async for chunk in server._diffgate_stream(body, messages, "cid", 1, "moa-best", 1, "p"):
            chunks.append(chunk)
        return "".join(chunks)

    tool_text = asyncio.run(collect_tool())
    assert "ls" in tool_text
    assert "data: [DONE]" in tool_text
    assert tool_text.startswith("data: ")

    async def final_decide(_body, _messages):
        return {"type": "final", "summary": "sum", "m3_answer": "candidate-a", "rounds": 0}

    async def fake_panel(_messages, exclude=None, models=None):
        assert models == ["deepseek-v4.1-flash"]
        return ["supplement"]

    async def fake_stream(model, msgs, *_args, **_kwargs):
        assert model == "deepseek-v4-pro"
        assert any("Candidate A" in (m.get("content") or "") for m in msgs)
        assert any("supplement" in (m.get("content") or "") for m in msgs)
        yield "Hello"
        yield " there"

    monkeypatch.setattr(moa, "diffgate_decide", final_decide)
    monkeypatch.setattr(moa, "run_panel", fake_panel)
    monkeypatch.setattr(providers, "stream", fake_stream)

    async def collect_final():
        chunks = []
        async for chunk in server._diffgate_stream(body, messages, "cid", 1, "moa-best", 1, "p"):
            chunks.append(chunk)
        return "".join(chunks)

    final_text = asyncio.run(collect_final())
    assert _sse_content(final_text) == "Hello there"
    assert "data: [DONE]" in final_text


def test_other_tool_modes_do_not_enter_diffgate(monkeypatch):
    _pin(monkeypatch)

    async def diffgate_should_not_run(*_args, **_kwargs):
        raise AssertionError("diffgate decide")

    monkeypatch.setattr(moa, "diffgate_decide", diffgate_should_not_run)

    async def fake_forward(model, body, timeout=None, reasoning=None):
        return {
            "id": model,
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{"id": "1", "function": {"name": "ls", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
        }

    monkeypatch.setattr(providers, "forward_chat_json", fake_forward)

    async def check(mode, messages):
        monkeypatch.setattr(config, "TOOL_MODE", mode)
        resp = await server._handle_tools(
            _tools_body(messages), messages, False, "cid", 1, "moa-best",
        )
        return json.loads(resp.body)["id"]

    user = [{"role": "user", "content": "hi"}]
    assert asyncio.run(check("driver", user)) == "deepseek-v4-flash"
    assert asyncio.run(check("m3judge", user)) == "minimax-m3-oai"

    async def m3(_body, _messages):
        return {
            "type": "tool",
            "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "ls", "arguments": "{}"}},
            ]},
            "finish": "tool_calls",
            "approved": True,
            "rounds": 0,
        }

    monkeypatch.setattr(moa, "m3judge_decide", m3)
    post = _history()
    monkeypatch.setattr(config, "TOOL_MODE", "m3judge")
    resp = asyncio.run(server._handle_tools(
        _tools_body(post), post, False, "cid", 1, "moa-best",
    ))
    assert json.loads(resp.body)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"

    async def fake_panel(_messages, exclude=None, models=None):
        return ["draft"]

    async def panel_forward(model, body, timeout=None):
        assert model == "deepseek-v4-pro"
        assert any("Draft 1" in str(m.get("content")) for m in body["messages"])
        return {"id": "panel-up", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr(moa, "run_panel", fake_panel)
    monkeypatch.setattr(providers, "forward_chat_json", panel_forward)
    monkeypatch.setattr(config, "TOOL_MODE", "panel")
    resp = asyncio.run(server._handle_tools(
        _tools_body(user), user, False, "cid", 1, "moa-best",
    ))
    assert json.loads(resp.body)["id"] == "panel-up"

    async def pass_forward(model, body, timeout=None):
        assert model == "deepseek-v4-pro"
        assert body["messages"] == user
        return {"id": "pass-up", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr(providers, "forward_chat_json", pass_forward)
    monkeypatch.setattr(config, "TOOL_MODE", "passthrough")
    resp = asyncio.run(server._handle_tools(
        _tools_body(user), user, False, "cid", 1, "moa-best",
    ))
    assert json.loads(resp.body)["id"] == "pass-up"


def test_default_tool_mode_remains_driver():
    text = open(os.path.join(ROOT, "config.py"), encoding="utf-8").read()
    assert 'os.getenv("MOA_TOOL_MODE", "driver")' in text
    env = os.environ.copy()
    env.pop("MOA_TOOL_MODE", None)
    proc = subprocess.run(
        [sys.executable, "-c", "import config; assert config.TOOL_MODE == 'driver'"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_importing_server_in_diffgate_mode_does_not_call_jev():
    script = r"""
import inspect
import os
os.environ["MOA_TOOL_MODE"] = "diffgate"
import providers
called = []

async def boom(*_a, **_k):
    called.append("jev")
    raise AssertionError("jev")

providers.jev_systemone = boom
import server
import moa
assert server.config.TOOL_MODE == "diffgate", server.config.TOOL_MODE
assert called == []
for name in ("diffgate_decide", "llm_tool_verdict", "score_difficulty", "previous_tool_step"):
    text = inspect.getsource(getattr(moa, name))
    assert "jev_systemone" not in text, name
    assert "judge_review" not in text, name
for name in ("_handle_diffgate", "_diffgate_stream"):
    text = inspect.getsource(getattr(server, name))
    assert "jev_systemone" not in text, name
    assert "judge_review" not in text, name
print("ok")
"""
    env = os.environ.copy()
    env["MOA_TOOL_MODE"] = "diffgate"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "ok" in proc.stdout



def test_model_reasoning_defaults():
    assert config.reasoning_for("minimax-m3.1-flash") == "max"
    assert config.reasoning_for("minimax-m3.1-flash-oai") == "max"
    assert config.reasoning_for("deepseek-v4.1-flash") == "max"
    assert config.reasoning_for("glm-5.3-flash") == "max"
    assert config.reasoning_for("gemini-4-argon") == "high"
    assert config.reasoning_for("deepseek-v4-flash", "minimal") == "minimal"
    assert config.reasoning_for("unknown-model", "medium") == "medium"


def test_openai_reasoning_extra_grades_max_and_high():
    assert providers._openai_reasoning_extra("max") == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "max",
    }
    assert providers._openai_reasoning_extra("high") == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    assert providers._openai_reasoning_extra("minimal") == {
        "thinking": {"type": "disabled"},
    }


def test_merge_reasoning_does_not_override_existing_thinking():
    body = {"thinking": {"type": "disabled"}, "messages": []}
    out = providers._merge_reasoning(body, "max")
    assert out["thinking"] == {"type": "disabled"}
    assert out["reasoning_effort"] == "max"


def test_llm_tool_verdict_uses_model_reasoning(monkeypatch):
    _pin(monkeypatch)
    seen = []

    async def fake_complete(model, _msgs, _temp, _max_tokens, reasoning):
        seen.append((model, reasoning))
        return _verdict(0.9)

    monkeypatch.setattr(providers, "complete", fake_complete)
    ok, reason = asyncio.run(moa.llm_tool_verdict(
        "glm-5.3-flash", "task", _history(), [
            {"id": "c", "type": "function", "function": {"name": "x", "arguments": "{}"}},
        ]))
    assert ok and reason == ""
    assert seen == [("glm-5.3-flash", "max")]

    seen.clear()
    ok, _ = asyncio.run(moa.llm_tool_verdict(
        "gemini-4-argon", "task", _history(), [
            {"id": "c", "type": "function", "function": {"name": "x", "arguments": "{}"}},
        ], kind="previous_step"))
    assert ok
    assert seen == [("gemini-4-argon", "high")]


def test_diffgate_propose_forwards_driver_max(monkeypatch):
    _pin(monkeypatch)
    seen = []

    async def fake_forward(model, body, timeout=None, reasoning=None):
        seen.append((model, reasoning))
        return _tool_response("ls")

    monkeypatch.setattr(providers, "forward_chat_json", fake_forward)
    asyncio.run(moa._diffgate_propose({"messages": []}))
    assert seen == [("minimax-m3.1-flash-oai", "max")]
