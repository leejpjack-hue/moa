"""Comprehensive verification tests for the programming benchmark suite & MoA designs."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile

import pytest
from fastapi.testclient import TestClient

import code_bench
import config
import moa_designs
import providers
import server
from benchmarks import agentic_runner, agentic_tasks, datasets, sandbox

ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 1. OpenCode Go token-burn policy tests
# ---------------------------------------------------------------------------
def test_opencode_policy_blocks_argon_kimi_glm4_and_allows_glm53():
    # Disallowed on OpenCode Go
    assert providers.is_opencode_blocked("gemini-4-argon") is not None
    assert providers.is_opencode_blocked("kimi-k3") is not None
    assert providers.is_opencode_blocked("kimi-k2.7-code") is not None
    assert providers.is_opencode_blocked("glm-4-plus", "glm-4-plus") is not None
    assert providers.is_opencode_blocked("glm-5.4", "glm-5.4") is not None

    # Explicitly allowed on OpenCode Go & MiniMax
    for ok_key in (
        "glm-5.3-go",
        "glm-5.3-flash-go",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "gpt-5.6-luna",
        "qwen3.7-plus",
        "mimo-v2.5",
        "minimax-m3",
        "minimax-m3-oai",
        "minimax-m3.1-flash",
        "minimax-m3.1-flash-oai",
    ):
        assert providers.is_opencode_blocked(ok_key) is None, f"unexpected block: {ok_key}"


def test_all_builtin_and_example_designs_pass_policy():
    for spec in moa_designs.DESIGNS.values():
        spec.validate_policy()
    for preset_name, members in moa_designs.EXPERIMENT_PRESETS.items():
        for m in members:
            spec = moa_designs.resolve_design(m)
            spec.validate_policy()
    custom = moa_designs.load_custom_designs(os.path.join(ROOT, "examples", "custom_designs.json"))
    assert len(custom) >= 3
    for spec in custom.values():
        spec.validate_policy()


def test_policy_enforced_scope_rejects_blocked_model_before_network():
    async def run():
        with providers.policy_enforced_scope(True):
            with pytest.raises(PermissionError):
                await providers.complete("gemini-4-argon", [{"role": "user", "content": "hi"}], 0.0, 32)
            with pytest.raises(PermissionError):
                await providers.complete("kimi-k3", [{"role": "user", "content": "hi"}], 0.0, 32)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 2. Code extraction & built-in single-turn tasks
# ---------------------------------------------------------------------------
def test_extract_python_code_handles_think_and_essay_blocks():
    essay = (
        "<think>Let me reason about def solve(x): return x + 999</think>\n"
        "## Approach\nHere is a comparison table.\n"
        "```python\ndef helper():\n    return 1\n```\n"
        "### Final Implementation\n"
        "```python\ndef target_fn(x):\n    return x * 2\n```\n"
        "## Bottom Line\n> Use `target_fn`.\n"
    )
    code = sandbox.extract_python_code(essay, entry_point="target_fn")
    assert "def target_fn(x):" in code
    assert "return x * 2" in code
    assert "Bottom Line" not in code
    assert "<think>" not in code


@pytest.mark.parametrize("task", datasets.BUILTIN_CODE_TASKS, ids=[t["task_id"] for t in datasets.BUILTIN_CODE_TASKS])
def test_builtin_code_canonical_solutions_all_pass(task):
    wrapped = f"```python\n{task['canonical_solution']}\n```"
    res = sandbox.evaluate_task(wrapped, task)
    assert res["passed"] is True, f"{task['task_id']} failed: {res}"

    # Verify a trivial broken implementation fails
    broken = f"def {task['entry_point']}(*args, **kwargs):\n    return None\n"
    res_bad = sandbox.evaluate_task(broken, task)
    assert res_bad["passed"] is False, f"{task['task_id']} unexpectedly passed broken code"


# ---------------------------------------------------------------------------
# 3. Agentic multi-file tasks calibration (every starter fails, every reference passes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task", agentic_tasks.AGENTIC_TASKS, ids=[t["task_id"] for t in agentic_tasks.AGENTIC_TASKS])
def test_agentic_tasks_starter_fails_and_reference_passes(task):
    with tempfile.TemporaryDirectory() as td:
        agentic_runner._write_files(td, task["starter_files"])
        ok_starter, out_starter = agentic_runner.grade_workspace_hidden(td, task)
        assert ok_starter is False, f"{task['task_id']} starter unexpectedly passed hidden tests:\n{out_starter}"

    with tempfile.TemporaryDirectory() as td:
        merged = {**task["starter_files"], **task["reference_files"]}
        agentic_runner._write_files(td, merged)
        rc_smoke, smoke_out = agentic_runner._run_pytest(td, "tests/test_smoke.py")
        assert rc_smoke == 0, f"{task['task_id']} reference failed smoke test:\n{smoke_out}"
        ok_ref, out_ref = agentic_runner.grade_workspace_hidden(td, task)
        assert ok_ref is True, f"{task['task_id']} reference failed hidden tests:\n{out_ref}"


def test_agentic_tool_path_traversal_blocked():
    with tempfile.TemporaryDirectory() as td:
        res = agentic_runner.execute_tool_call(td, "read_file", {"path": "../../etc/passwd"})
        assert "ERROR:" in res and "escapes workspace" in res


# ---------------------------------------------------------------------------
# 4. Single-turn MoA designs, Jev selection/escalation, and DraftCache
# ---------------------------------------------------------------------------
def test_single_turn_designs_and_draft_cache_end_to_end(monkeypatch, tmp_path):
    calls = []

    async def fake_complete(model_key, messages, temp, max_tokens, reasoning=None):
        providers.assert_model_allowed(model_key)
        calls.append((model_key, reasoning))
        providers.record_llm_usage(model_key, providers.provider_of(model_key), 100, 50, 150, 0.1)
        if "adversarial code reviewer" in (messages[0].get("content") or "").lower():
            return "- Off-by-one bug on empty input."
        if model_key == "deepseek-v4-pro":
            return "```python\ndef add(a, b):\n    return a + b\n```"
        return "```python\ndef add(a, b):\n    return a + b + 1  # buggy\n```"

    async def fake_jev(state, questions, model=None):
        providers.record_jev_usage(input_chars=400, latency_s=0.05)
        if "best_candidate" in questions:
            # Pick candidate index 1 (deepseek-v4-pro)
            return {
                "answers": {
                    "best_candidate": {"choice": "cand_1"},
                    "score_0": {"score": 0.2},
                    "score_1": {"score": 0.95},
                    "score_2": {"score": 0.3},
                }
            }
        # Escalation check: flag draft as risky so escalation triggers
        return {
            "answers": {
                "solution_sound": {"noul": 0.3},
                "difficulty": {"score": 3.2},
            }
        }

    monkeypatch.setattr(providers, "complete", fake_complete)
    monkeypatch.setattr(providers, "jev_systemone", fake_jev)

    cache = moa_designs.DraftCache(str(tmp_path / "cache.json"), enabled=True)
    msgs = [{"role": "user", "content": "Write def add(a, b)"}]

    async def run_all():
        # 1. jev-select picks deepseek-v4-pro (cand_1)
        spec_sel = moa_designs.resolve_design("jev-select")
        with providers.usage_scope() as u1:
            ans1, m1 = await moa_designs.run_single_turn_design(spec_sel, msgs, cache=cache)
        assert "return a + b\n" in ans1
        assert m1["jev_selected"] == "deepseek-v4-pro"
        assert u1["jev"]["calls"] == 1
        assert u1["total_tokens"] == 450  # 3 proposers * 150
        n_calls_after_first = len(calls)

        # 2. Running jev-select again hits cache (0 new LLM calls, same fair token accounting!)
        with providers.usage_scope() as u2:
            ans2, m2 = await moa_designs.run_single_turn_design(spec_sel, msgs, cache=cache)
        assert ans2 == ans1
        assert m2["cache_hits"] == 3
        assert len(calls) == n_calls_after_first
        assert u2["total_tokens"] == 450

        # 3. jev-escalate triggers escalation when Jev noul < threshold
        spec_esc = moa_designs.resolve_design("jev-escalate")
        with providers.usage_scope() as u3:
            ans3, m3 = await moa_designs.run_single_turn_design(spec_esc, msgs, cache=cache)
        assert m3["escalated"] is True
        assert "return a + b\n" in ans3
        assert u3["jev"]["calls"] == 1

        # 4. critique-refine runs draft -> critic -> refiner
        spec_cr = moa_designs.resolve_design("critique-refine")
        ans4, m4 = await moa_designs.run_single_turn_design(spec_cr, msgs, cache=cache)
        assert m4["critique_lgtm"] is False
        assert "def add" in ans4

        # 5. classic-code & 3outcome-code
        ans5, _ = await moa_designs.run_single_turn_design(moa_designs.resolve_design("classic-code"), msgs, cache=cache)
        assert "return a + b\n" in ans5
        ans6, _ = await moa_designs.run_single_turn_design(moa_designs.resolve_design("3outcome-code"), msgs, cache=cache)
        assert "def add" in ans6

    asyncio.run(run_all())


# ---------------------------------------------------------------------------
# 5. Agentic MoA designs & runner end-to-end (including Jev tool gating)
# ---------------------------------------------------------------------------
def test_agentic_runner_m3judge_and_diffgate_jev(monkeypatch):
    task = agentic_tasks.AGENTIC_TASKS[0]  # agent/easy-ttl-cache
    fixed_cache = task["reference_files"]["src/cache.py"]

    turn_counter = {"n": 0}
    jev_calls = {"n": 0}

    async def fake_forward(model_key, body, timeout=None, reasoning=None):
        providers.assert_model_allowed(model_key)
        providers.record_llm_usage(model_key, providers.provider_of(model_key), 200, 80, 280, 0.05)
        turn_counter["n"] += 1
        step = turn_counter["n"]
        if step == 1:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "tc1",
                            "type": "function",
                            "function": {"name": "list_files", "arguments": "{}"},
                        }],
                    },
                }]
            }
        if step == 2:
            # First post-tool proposal (will be rejected once by Jev!)
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "tc2",
                            "type": "function",
                            "function": {"name": "list_files", "arguments": "{}"},
                        }],
                    },
                }]
            }
        if step == 3:
            # Reconsidered proposal: write the fixed file!
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "tc3",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "src/cache.py", "content": fixed_cache}),
                            },
                        }],
                    },
                }]
            }
        return {
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Fixed TTL expiry and LRU promotion."},
            }]
        }

    async def fake_complete(model_key, messages, temp, max_tokens, reasoning=None):
        providers.assert_model_allowed(model_key)
        providers.record_llm_usage(model_key, providers.provider_of(model_key), 50, 20, 70, 0.02)
        if "sound_next_step" in (messages[0].get("content") or ""):
            return json.dumps({"sound_next_step": {"noul": 0.9}, "defect": {"choice": "none"}})
        return "Summary / synthesized final answer."

    async def fake_jev(state, questions, model=None):
        providers.record_jev_usage(input_chars=500, latency_s=0.02)
        jev_calls["n"] += 1
        if jev_calls["n"] == 1:
            return {
                "answers": {
                    "sound_next_step": {"noul": 0.2},
                    "defect": {"choice": "redundant"},
                    "step_difficulty": {"score": 1.2},
                }
            }
        return {
            "answers": {
                "sound_next_step": {"noul": 0.92},
                "defect": {"choice": "none"},
                "step_difficulty": {"score": 3.4},  # triggers Judge 2 in diffgate-jev!
            }
        }

    monkeypatch.setattr(providers, "forward_chat_json", fake_forward)
    monkeypatch.setattr(providers, "complete", fake_complete)
    monkeypatch.setattr(providers, "jev_systemone", fake_jev)

    # Test agent:m3judge
    res_m3 = asyncio.run(agentic_runner.run_agentic_task(moa_designs.resolve_design("agent:m3judge"), task, max_turns=6))
    assert res_m3["passed"] is True
    assert res_m3["jev_rejected"] == 1
    assert res_m3["jev_approved"] == 1
    assert res_m3["usage"]["jev"]["calls"] == 2

    # Test agent:diffgate-jev (reset counters)
    turn_counter["n"] = 0
    jev_calls["n"] = 0
    res_dg = asyncio.run(agentic_runner.run_agentic_task(moa_designs.resolve_design("agent:diffgate-jev"), task, max_turns=6))
    assert res_dg["passed"] is True
    assert res_dg["jev_rejected"] == 1
    assert res_dg["jev_approved"] == 1
    assert res_dg["llm_approved"] == 1  # Judge 2 ran because difficulty > 6!


# ---------------------------------------------------------------------------
# 6. Server virtual model routes & summarization metrics
# ---------------------------------------------------------------------------
def test_server_named_design_routes_and_policy_rejection(monkeypatch):
    monkeypatch.setattr(config, "PROXY_API_KEY", "")
    monkeypatch.setattr(config, "ALLOW_INSECURE_NO_AUTH", True)
    monkeypatch.setattr(config, "EXPOSE_BENCH_DESIGNS", True)
    server._rate_limiter.reset()

    async def fake_complete(model_key, messages, temp, max_tokens, reasoning=None):
        providers.assert_model_allowed(model_key)
        providers.record_llm_usage(model_key, providers.provider_of(model_key), 40, 10, 50, 0.01)
        return "print(42)"

    monkeypatch.setattr(providers, "complete", fake_complete)
    client = TestClient(server.app)

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    ids = {m["id"] for m in r_models.json()["data"]}
    assert "moa-best" in ids
    assert "baseline:minimax-m3" in ids
    assert "design:jev-select" in ids
    assert "agent:diffgate-jev" in ids

    r_ok = client.post(
        "/v1/chat/completions",
        json={"model": "baseline:glm-5.3-flash-go", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["choices"][0]["message"]["content"] == "print(42)"
    assert body["usage"]["total_tokens"] == 50

    # Blocked OpenCode Go models must be rejected with HTTP 400
    r_bad_argon = client.post(
        "/v1/chat/completions",
        json={"model": "baseline:gemini-4-argon", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_bad_argon.status_code == 400
    assert "blocked" in r_bad_argon.json()["detail"].lower()

    r_bad_kimi = client.post(
        "/v1/chat/completions",
        json={"model": "baseline:kimi-k3", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_bad_kimi.status_code == 400


def test_summarize_results_delta_and_fixed_broke():
    raw = [
        {
            "name": "baseline:a", "kind": "single", "pass_rate": 50.0, "passed": 2, "total": 4,
            "mean_latency": 2.0, "usage": {"opencode_tokens": 100, "minimax_tokens": 0, "jev_calls": 0},
            "per_task": [
                {"task_id": "t1", "passed": True},
                {"task_id": "t2", "passed": True},
                {"task_id": "t3", "passed": False},
                {"task_id": "t4", "passed": False},
            ],
        },
        {
            "name": "jev-select", "kind": "jev_select", "pass_rate": 75.0, "passed": 3, "total": 4,
            "mean_latency": 3.0, "usage": {"opencode_tokens": 200, "minimax_tokens": 100, "jev_calls": 4},
            "per_task": [
                {"task_id": "t1", "passed": True},
                {"task_id": "t2", "passed": False},  # broke 1
                {"task_id": "t3", "passed": True},   # fixed 1
                {"task_id": "t4", "passed": True},   # fixed 2
            ],
        },
    ]
    summary = code_bench.summarize_results(raw, agentic=False)
    assert summary["best_baseline_name"] == "baseline:a"
    top = summary["results"][0]
    assert top["name"] == "jev-select"
    assert top["delta_vs_best_baseline"] == 25.0
    assert top["vs_best_fixed"] == 2
    assert top["vs_best_broke"] == 1


def test_cli_list_and_plan_commands():
    for cmd in (
        [sys.executable, "code_bench.py", "list-designs"],
        [sys.executable, "code_bench.py", "plan", "--suite", "builtin-code", "--limit", "6", "--preset", "fast-smoke"],
        [sys.executable, "code_bench.py", "plan", "--agentic", "--limit", "6", "--preset", "default-agentic"],
    ):
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout


def test_summarize_request_caches_across_tool_turns_and_invalidates_on_new_user_turn(monkeypatch):
    import moa
    moa.clear_summary_cache()
    monkeypatch.setattr(config, "SUMMARY_CACHE_SIZE", 16)
    calls = []

    async def fake_complete(model_key, msgs, temp, max_tokens, reasoning=None):
        calls.append(model_key)
        return f"summary #{len(calls)}"

    monkeypatch.setattr(providers, "complete", fake_complete)

    turn1 = [
        {"role": "system", "content": "You are an engineer."},
        {"role": "user", "content": "Fix TTL cache bug in src/cache.py"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "list_files", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "src/cache.py"},
    ]
    turn2 = turn1 + [
        {"role": "user", "content": "[Reviewer feedback] Your proposed next action was rejected."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "class TTLCache: ..."},
    ]
    turn3_new_goal = turn2 + [
        {"role": "user", "content": "Also add a stats() method."},
    ]

    s1 = asyncio.run(moa.summarize_request(turn1, model_key="deepseek-v4.1-flash"))
    s2 = asyncio.run(moa.summarize_request(turn2, model_key="deepseek-v4.1-flash"))
    s3 = asyncio.run(moa.summarize_request(turn3_new_goal, model_key="deepseek-v4.1-flash"))
    assert s1 == "summary #1"
    assert s2 == "summary #1"  # cached across tool turns & reviewer feedback!
    assert s3 == "summary #2"  # invalidated when user asks a new follow-up!
    assert len(calls) == 2

    # Empty failure is never cached
    moa.clear_summary_cache()
    fail_calls = []

    async def fail_once(*_a, **_k):
        fail_calls.append(1)
        if len(fail_calls) == 1:
            raise RuntimeError("transient")
        return "recovered"

    monkeypatch.setattr(providers, "complete", fail_once)
    assert asyncio.run(moa.summarize_request(turn1, model_key="deepseek-v4.1-flash")) == ""
    assert asyncio.run(moa.summarize_request(turn1, model_key="deepseek-v4.1-flash")) == "recovered"
    assert len(fail_calls) == 2


def test_prompt_style_defaults_to_code_and_supports_essay_and_auto(monkeypatch):
    import moa
    code_msgs = [{"role": "user", "content": "Implement def solve(nums) in Python"}]
    trivia_msgs = [{"role": "user", "content": "What is the capital of Australia?"}]

    monkeypatch.setattr(config, "MOA_PROMPT_STYLE", "code")
    agg = moa.build_aggregation_messages(code_msgs, ["cand1"])
    assert config.CODE_AGGREGATOR_SYSTEM_PROMPT in agg[0]["content"]
    out3 = moa.build_3outcome_messages("sum", "candA", ["candB"])
    assert config.CODE_3OUTCOME_SYSTEM_PROMPT in out3[0]["content"]

    monkeypatch.setattr(config, "MOA_PROMPT_STYLE", "essay")
    agg_e = moa.build_aggregation_messages(code_msgs, ["cand1"])
    assert config.AGGREGATOR_SYSTEM_PROMPT in agg_e[0]["content"]
    out3_e = moa.build_3outcome_messages("sum", "candA", ["candB"])
    assert config.SYNTH_3OUTCOME_SYSTEM in out3_e[0]["content"]

    monkeypatch.setattr(config, "MOA_PROMPT_STYLE", "auto")
    assert config.CODE_AGGREGATOR_SYSTEM_PROMPT in moa.build_aggregation_messages(code_msgs, ["c"])[0]["content"]
    assert config.AGGREGATOR_SYSTEM_PROMPT in moa.build_aggregation_messages(trivia_msgs, ["c"])[0]["content"]


def test_html_report_generator_renders_valid_editorial_html(tmp_path):
    from scripts.render_html_report import render_to_file

    res_dir = tmp_path / "results"
    res_dir.mkdir()

    def _rec(name, kind, passed, total, diff, oc=1000, mm=0, lat=5.0, jev_ok=0, jev_rej=0):
        per_task = []
        for i in range(total):
            per_task.append({
                "task_id": f"t{i}",
                "difficulty": diff,
                "passed": i < passed,
                "latency_s": lat,
                "usage": {
                    "total_tokens": oc // total + mm // total,
                    "by_provider": {
                        "opencode": {"total_tokens": oc // total},
                        "minimax": {"total_tokens": mm // total},
                    },
                },
            })
        return {
            "name": name, "kind": kind, "passed": passed, "total": total,
            "pass_rate": round(100.0 * passed / total, 2), "mean_latency": lat,
            "delta_vs_best_baseline": 0.0, "vs_best_fixed": 0, "vs_best_broke": 0,
            "jev_approved": jev_ok, "jev_rejected": jev_rej,
            "usage": {"opencode_tokens": oc, "minimax_tokens": mm, "jev_calls": jev_ok + jev_rej},
            "per_task": per_task,
        }

    (res_dir / "code_bench_livecodebench_20261209-154352.json").write_text(json.dumps({
        "suite": "livecodebench", "agentic": False,
        "results": [
            _rec("hard:classic-code-gpt6", "classic_code", 6, 8, "hard", oc=89900, lat=62.4),
            _rec("hard:jev-top2-gpt6", "jev_top2_agg", 6, 8, "hard", oc=193200, lat=47.3),
            _rec("baseline:qwen4-max", "single", 5, 8, "hard", oc=49700, lat=61.7),
            _rec("baseline:gpt-6-luna", "single", 4, 8, "hard", oc=45900, lat=8.6),
            _rec("hard:classic-essay-gpt6", "classic_essay", 4, 8, "hard", oc=90400, lat=35.8),
        ],
    }), encoding="utf-8")

    (res_dir / "agent_bench_20261210-010903.json").write_text(json.dumps({
        "suite": "agentic-multi-file", "agentic": True,
        "results": [
            _rec("exp-agent:passthrough-gpt6-luna", "agent_passthrough", 4, 4, "hard", oc=60000, lat=22.1),
            _rec("exp-agent:m3judge-jev", "agent_m3judge", 4, 4, "hard", oc=161800, mm=273100, lat=84.9, jev_ok=61, jev_rej=37),
            _rec("exp-agent:diffgate-clean", "agent_diffgate", 4, 4, "hard", oc=360500, mm=166800, lat=144.0),
            _rec("exp-agent:passthrough-m3", "agent_passthrough", 1, 4, "hard", oc=0, mm=32700, lat=12.4),
        ],
    }), encoding="utf-8")

    out = tmp_path / "report.html"
    rendered = render_to_file(str(res_dir), str(out))
    text = open(rendered, encoding="utf-8").read()
    assert text.startswith("<!DOCTYPE html>")
    assert "{{" not in text and "}}" not in text
    assert "Single Models vs MoA on LiveCodeBench v6" in text
    assert "Single vs m3judge (Jev) vs diffgate on Multi-File Repos" in text
    assert "Complete Experiment Leaderboards" in text
    assert "75.0%" in text
    assert "61 ok / 37 rej" in text


def test_code_verify_eof_stdin_and_assert_samples_with_dataclass():
    import code_verify

    # EOF stdin sample with no trailing newline after Sample Output 1
    prompt_eof = "Problem\nSample Input 1\n3\n\nSample Output 1\n6"
    samples, multi = code_verify.extract_public_samples(prompt_eof)
    assert len(samples) == 1 and not multi
    assert samples[0].expected_output == "6"

    # Assert-style public examples with Python comments (# ...) + future annotations + dataclass
    prompt_fn = (
        "Implement `Box`.\n\n"
        "### Public Examples\n"
        "```python\n"
        "# comment with hash inside code fence must not truncate section\n"
        "assert Box(3).double() == 6\n"
        "```\n"
    )
    cand = (
        "```python\n"
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Box:\n"
        "    x: int\n"
        "    def double(self) -> int: return self.x * 2\n"
        "```\n"
    )
    sv = code_verify.verify_candidate_on_samples(cand, prompt_fn)
    assert sv.all_passed and sv.samples_total == 1 and sv.samples_passed == 1


def test_extreme_functions_canonical_solutions_and_import_guard():
    import code_verify
    from benchmarks.extreme_functions import EXTREME_FUNCTION_TASKS, evaluate_extreme_function

    assert len(EXTREME_FUNCTION_TASKS) == 4
    for task in EXTREME_FUNCTION_TASKS:
        wrapped = f"```python\n{task.canonical_solution}\n```"
        sv = code_verify.verify_candidate_on_samples(wrapped, task.prompt)
        assert sv.all_passed, f"{task.task_id} failed public example: {sv.summary_line()}"
        res = evaluate_extreme_function(task, wrapped)
        assert res["passed"], f"{task.task_id} failed hidden stress tests: {res['detail']}"

    regex_task = next(t for t in EXTREME_FUNCTION_TASKS if t.task_id == "fn:linear_regex_vm")
    cheat = evaluate_extreme_function(regex_task, "```python\nimport re\ndef regex_search(p, t): return None\n```")
    assert not cheat["passed"] and "forbidden_import" in str(cheat["detail"])


