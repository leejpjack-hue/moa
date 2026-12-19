"""Run a 5-level progressive coding ladder comparing:
  1. Gemini 4 Neon (Direct) — blind single-shot pass@1 solutions from .bench_cache/ladder_gemini_direct.json
  2. Option 1 Tuned MoA     — [gpt-6-luna, glm-5.3-flash-go, deepseek-v4-pro] (minimal) -> gpt-6-luna (medium), code prompt
  3. GPT-6 Luna (Single)    — baseline:gpt-6-luna (medium)
  4. Qwen4-Max (Single)     — baseline:qwen4-max (medium)

Strictly enforces OpenCode Go token-burn policy (blocks argon/kimi/glm-4/glm-5.4)
and grades all 4 contenders blindly with the exact same isolated sandbox evaluator.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Force policy & call timeout before importing providers/moa_designs
os.environ["MOA_ENFORCE_OPENCODE_POLICY"] = "1"
os.environ.setdefault("MOA_BENCH_CALL_TIMEOUT", "140")

import moa_designs
import providers
from benchmarks import datasets, sandbox
from code_bench import _sum_usage

LADDER_PATH = os.path.join(ROOT, ".bench_cache", "ladder_15.json")
GEMINI_DIRECT_PATH = os.path.join(ROOT, ".bench_cache", "ladder_gemini_direct.json")
DRAFT_CACHE_PATH = os.path.join(ROOT, ".bench_cache", "ladder_drafts.json")
RESULTS_DIR = os.path.join(ROOT, "results")

LEVELS = [
    ("L1", "L1 · Easy", "LiveCodeBench Easy (AtCoder ABC / LeetCode Easy)"),
    ("L2", "L2 · Medium", "LiveCodeBench Medium (Grid / Greedy / Strings)"),
    ("L3", "L3 · Hard", "LiveCodeBench Hard (Number Theory / Occlusion / Dual-Heap DP)"),
    ("L4", "L4 · Extreme (ARC)", "AtCoder Regular Contest Div 1 (Combinatorics / Tree Iso / CDQ-NTT)"),
    ("L5", "L5 · Real-World (BCB-Hard)", "BigCodeBench-Hard stdlib (CSV/FS, Subprocess, SSL/TLS Sockets)"),
]


def build_contender_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        moa_designs.DesignSpec(
            name="moa:opt1-tuned",
            kind="classic_code",
            description=(
                "Tuned Option 1 MoA: [gpt-6-luna, glm-5.3-flash-go, deepseek-v4-pro] "
                "(minimal) -> gpt-6-luna (medium) with CODE_AGGREGATOR_SYSTEM_PROMPT"
            ),
            params={
                "proposers": ["gpt-6-luna", "glm-5.3-flash-go", "deepseek-v4-pro"],
                "aggregator": "gpt-6-luna",
                "proposer_reasoning": "minimal",
                "agg_reasoning": "medium",
                "proposer_temp": 0.5,
                "agg_temp": 0.2,
                "proposer_max_tokens": 16384,
                "agg_max_tokens": 16384,
            },
        ),
        moa_designs.DesignSpec(
            name="baseline:gpt-6-luna",
            kind="single",
            description="Single-model control: GPT-6 Luna (medium reasoning)",
            params={
                "model": "gpt-6-luna",
                "reasoning": "medium",
                "temperature": 0.2,
                "max_tokens": 16384,
            },
        ),
        moa_designs.DesignSpec(
            name="baseline:qwen4-max",
            kind="single",
            description="Single-model baseline: Qwen4-Max (medium reasoning)",
            params={
                "model": "qwen4-max",
                "reasoning": "medium",
                "temperature": 0.2,
                "max_tokens": 16384,
            },
        ),
    ]
    for s in specs:
        s.validate_policy()
    return specs


def _summarize_contender(
    name: str,
    kind: str,
    description: str,
    models: List[str],
    per_task: List[dict],
) -> dict:
    n = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    pass_rate = round(100.0 * passed / n, 2) if n else 0.0
    by_level: Dict[str, dict] = {}
    for lv_key, lv_label, _ in LEVELS:
        sub = [r for r in per_task if r["level"] == lv_key]
        p_sub = sum(1 for r in sub if r["passed"])
        sub_usage = _sum_usage([r["usage"] for r in sub])
        by_level[lv_key] = {
            "label": lv_label,
            "passed": p_sub,
            "total": len(sub),
            "pass_rate": round(100.0 * p_sub / len(sub), 2) if sub else 0.0,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in sub), 2) if sub else 0.0,
            "opencode_tokens": sub_usage["opencode_tokens"],
            "total_tokens": sub_usage["total_tokens"],
        }
    return {
        "name": name,
        "kind": kind,
        "description": description,
        "models": models,
        "passed": passed,
        "total": n,
        "pass_rate": pass_rate,
        "by_level": by_level,
        "mean_latency": round(statistics.mean(r["latency_s"] for r in per_task), 2) if per_task else 0.0,
        "errors": sum(1 for r in per_task if r.get("error") and not r["passed"]),
        "usage": _sum_usage([r["usage"] for r in per_task]),
        "per_task": per_task,
    }


async def eval_api_contender(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    cache: moa_designs.DraftCache,
    concurrency: int = 4,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    print(f"\n==> Running {spec.name} ({len(tasks)} tasks, conc={concurrency}) ...", flush=True)

    async def one(task: dict) -> dict:
        async with sem:
            messages = datasets.build_task_messages(task)
            t0 = time.monotonic()
            error = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"ladder-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, messages, cache=cache),
                        timeout=220.0,
                    )
                except Exception as e:  # noqa: BLE001
                    error = f"{type(e).__name__}: {str(e)[:220]}"
            latency = round(time.monotonic() - t0, 2)

        if error and not raw:
            ev = {"passed": False, "error": error, "code": ""}
        else:
            ev = await asyncio.to_thread(sandbox.evaluate_task, raw, task)
        mark = "PASS" if ev.get("passed") else ("ERR " if error else "FAIL")
        print(
            f"  [{task['level']}] {task['task_id']:18s} -> {mark} "
            f"({latency:5.1f}s, OC={usage.get('by_provider', {}).get('opencode', {}).get('total_tokens', 0):6d})"
            + (f" | {str(ev.get('error') or error)[:80]}" if not ev.get("passed") else ""),
            flush=True,
        )
        return {
            "task_id": task["task_id"],
            "level": task["level"],
            "level_label": task.get("level_label", task["level"]),
            "kind": task["kind"],
            "difficulty": task.get("difficulty", "standard"),
            "passed": bool(ev.get("passed")),
            "error": ev.get("error") or error,
            "latency_s": latency,
            "meta": meta,
            "usage": usage,
            "code": ev.get("code", ""),
        }

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    res = _summarize_contender(
        spec.name, spec.kind, spec.description, spec.referenced_models(), per_task
    )
    print(
        f"==> {spec.name}: {res['passed']}/{res['total']} ({res['pass_rate']:.1f}%) | "
        f"OC tok={res['usage']['opencode_tokens']:,} | mean lat={res['mean_latency']:.1f}s",
        flush=True,
    )
    return res


async def eval_gemini_direct(tasks: List[dict]) -> dict:
    with open(GEMINI_DIRECT_PATH, encoding="utf-8") as f:
        solutions: Dict[str, str] = json.load(f)

    print(f"\n==> Blindly grading gemini-4-neon:direct ({len(tasks)} tasks) ...", flush=True)
    per_task: List[dict] = []
    for task in tasks:
        tid = task["task_id"]
        code = solutions.get(tid, "")
        raw = f"```python\n{code}\n```" if code else ""
        t0 = time.monotonic()
        ev = await asyncio.to_thread(sandbox.evaluate_task, raw, task)
        eval_s = round(time.monotonic() - t0, 2)
        mark = "PASS" if ev.get("passed") else "FAIL"
        print(
            f"  [{task['level']}] {tid:18s} -> {mark} (eval={eval_s:4.2f}s)"
            + (f" | {str(ev.get('error'))[:90]}" if not ev.get("passed") else ""),
            flush=True,
        )
        per_task.append({
            "task_id": tid,
            "level": task["level"],
            "level_label": task.get("level_label", task["level"]),
            "kind": task["kind"],
            "difficulty": task.get("difficulty", "standard"),
            "passed": bool(ev.get("passed")),
            "error": ev.get("error"),
            "latency_s": 0.0,  # Direct session synthesis (no external API call)
            "meta": {"direct_blind_pass1": True, "eval_s": eval_s},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "by_provider": {}, "jev": {}},
            "code": ev.get("code", ""),
        })

    res = _summarize_contender(
        "gemini-4-neon:direct",
        "direct",
        "Gemini 4 Neon solving all 15 tasks directly (strict blind pass@1, zero retries)",
        ["gemini-4-neon"],
        per_task,
    )
    print(f"==> gemini-4-neon:direct: {res['passed']}/{res['total']} ({res['pass_rate']:.1f}%)", flush=True)
    return res


def format_markdown(payload: dict) -> str:
    lines = [
        "# 5-Level Progressive Coding Ladder — Tuned Option 1 MoA vs Gemini 4 Neon Direct",
        "",
        f"- **Timestamp:** {payload['timestamp']}",
        f"- **Tasks:** {payload['total_tasks']} unseen tasks across 5 escalating levels (3 per level)",
        "- **Protocol:** Strict blind pass@1, isolated subprocess grading, OpenCode Go policy enforced",
        "",
        "## Overall Summary",
        "",
        "| Contender | Total Passed | Pass@1 | L1 Easy | L2 Med | L3 Hard | L4 ARC | L5 BCB-Hard | OC Tokens | Mean Lat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["results"]:
        bl = r["by_level"]
        oc = f"{r['usage']['opencode_tokens']:,}" if r["usage"]["opencode_tokens"] else "0 (Direct)"
        lat = f"{r['mean_latency']:.1f}s" if r["mean_latency"] > 0 else "Direct"
        lines.append(
            f"| `{r['name']}` | **{r['passed']}/{r['total']}** | **{r['pass_rate']:.1f}%** | "
            f"{bl['L1']['passed']}/{bl['L1']['total']} | "
            f"{bl['L2']['passed']}/{bl['L2']['total']} | "
            f"{bl['L3']['passed']}/{bl['L3']['total']} | "
            f"{bl['L4']['passed']}/{bl['L4']['total']} | "
            f"{bl['L5']['passed']}/{bl['L5']['total']} | {oc} | {lat} |"
        )

    lines += [
        "",
        "## Per-Problem Pass/Fail Matrix",
        "",
        "| Level | Task ID | Gemini 4 Neon | Option 1 MoA | GPT-6 Luna | Qwen4-Max |",
        "|---|---|---:|---:|---:|---:|",
    ]
    by_name = {r["name"]: {t["task_id"]: t for t in r["per_task"]} for r in payload["results"]}
    order = ["gemini-4-neon:direct", "moa:opt1-tuned", "baseline:gpt-6-luna", "baseline:qwen4-max"]
    for t in payload["tasks"]:
        tid = t["task_id"]
        cells = []
        for cname in order:
            rec = by_name[cname][tid]
            cells.append("PASS" if rec["passed"] else "FAIL")
        lines.append(f"| {t['level']} | `{tid}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    with open(LADDER_PATH, encoding="utf-8") as f:
        tasks: List[dict] = json.load(f)

    cache = moa_designs.DraftCache(path=DRAFT_CACHE_PATH, enabled=True)
    specs = build_contender_specs()

    # 1. Grade Gemini 4 Neon direct blind solutions first (instant, local)
    gemini_res = await eval_gemini_direct(tasks)

    # 2. Run API contenders sequentially (4 concurrent tasks per contender)
    api_results = []
    for spec in specs:
        api_results.append(await eval_api_contender(spec, tasks, cache, concurrency=4))

    all_results = [gemini_res] + api_results
    ts = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {
        "timestamp": ts,
        "total_tasks": len(tasks),
        "levels": [{"key": k, "label": l, "subtitle": sub} for k, l, sub in LEVELS],
        "tasks": [
            {
                "task_id": t["task_id"],
                "level": t["level"],
                "level_label": t.get("level_label", t["level"]),
                "kind": t["kind"],
                "difficulty": t.get("difficulty", "standard"),
                "title": t.get("title", t["task_id"]),
            }
            for t in tasks
        ],
        "results": all_results,
    }
    json_path = os.path.join(RESULTS_DIR, f"ladder_5level_{ts}.json")
    md_path = os.path.join(RESULTS_DIR, f"ladder_5level_{ts}.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    md = format_markdown(payload)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + "=" * 72)
    print(md)
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD:   {md_path}")


if __name__ == "__main__":
    asyncio.run(main())
