"""Beyond-Ceiling 4-Tier Hardest Coding Benchmark Runner (16 verified tasks).

Breaks the 11/11 (100%) saturation ceiling of the previous LCB-HARD suite with
four progressively harder, zero-bug, deterministic tiers:
  - T1 · Master–IGM Competitive (4 unseen AtCoder LCB v6 tasks, Elo 2722–2765, 25 tests each)
  - T2 · Grandmaster Competitive (4 unseen AtCoder LCB v6 tasks, Elo 2802–3352, 25 tests each)
  - T3 · Legendary GM Boss (4 verified 2024–2025 Codeforces tasks, Elo 2900–3500, 14–30 official tests)
  - T4 · Frontier Systems Functions (4 pure-Python compiler/DB/NFA/DAG functions with canonical
         verification, differential fuzzing, ReDoS immunity, and incremental perf tests)

Enforces OpenCode Go policy (`argon`, `kimi`, `glm-4*`, `glm-5.4` blocked) and uses a shared
DraftCache for variance-free apples-to-apples comparison across single models and MoA designs.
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

os.environ["MOA_ENFORCE_OPENCODE_POLICY"] = "1"
os.environ.setdefault("MOA_BENCH_CALL_TIMEOUT", "310")

import moa_designs
import providers
from benchmarks import sandbox
from benchmarks.extreme_functions import (
    EXTREME_FUNCTION_TASKS,
    ExtremeFunctionTask,
    evaluate_extreme_function,
)
from code_bench import _sum_usage

T1_T3_CACHE = os.path.join(ROOT, ".bench_cache", "beyond_ceiling_t1_t3.json")
DRAFT_CACHE_PATH = os.path.join(ROOT, ".bench_cache", "beyond_ceiling_drafts.json")
RESULTS_DIR = os.path.join(ROOT, "results")

_EXTREME_FN_BY_ID: Dict[str, ExtremeFunctionTask] = {t.task_id: t for t in EXTREME_FUNCTION_TASKS}


def load_beyond_ceiling_tasks() -> List[dict]:
    if not os.path.exists(T1_T3_CACHE):
        raise FileNotFoundError(
            f"Missing {T1_T3_CACHE}; run the Tier 1-3 cache builder first."
        )
    with open(T1_T3_CACHE, "r", encoding="utf-8") as f:
        t1_t3 = json.load(f)

    t4 = []
    for ft in EXTREME_FUNCTION_TASKS:
        t4.append({
            "task_id": ft.task_id,
            "tier": ft.tier,
            "tier_label": ft.tier_label,
            "platform": "systems_fn",
            "elo": None,
            "title": ft.title,
            "kind": "extreme_fn",
            "entry_point": ft.entry_point,
            "prompt": ft.prompt,
        })
    return t1_t3 + t4


def build_task_messages(task: dict) -> List[dict]:
    return [
        {
            "role": "system",
            "content": (
                "You are an elite competitive programmer and systems software engineer. "
                "Think deeply about algorithmic complexity, invariants, and edge cases, "
                "and return a single clean, self-contained, runnable Python 3 implementation "
                "inside a ```python code block."
            ),
        },
        {"role": "user", "content": task["prompt"]},
    ]


def evaluate_beyond_task(raw: str, task: dict) -> dict:
    if task["kind"] == "extreme_fn":
        ft = _EXTREME_FN_BY_ID[task["task_id"]]
        ev = evaluate_extreme_function(ft, raw)
        return {
            "passed": bool(ev["passed"]),
            "error": None if ev["passed"] else str(ev["detail"]),
            "passed_cases": 1 if ev["passed"] else 0,
            "total_cases": 1,
            "code": str(ev.get("code", "")),
        }

    # Stdin competitive task (Tier 1, 2, 3)
    code = sandbox.extract_python_code(raw or "")
    if not code or not code.strip():
        return {"passed": False, "error": "empty_code", "passed_cases": 0, "total_cases": len(task["test_cases"]), "code": ""}
    tcs = task["test_cases"]
    passed_cases = 0
    first_err = None
    per_case_timeout = 8.0
    for idx, tc in enumerate(tcs):
        rc, out, err, timed_out = sandbox.run_python_script(
            code, stdin_data=tc["input"], timeout=per_case_timeout, mem_mb=1024,
        )
        if timed_out:
            first_err = f"case[{idx}]: TIMEOUT (>{per_case_timeout:.0f}s)"
            break
        if rc != 0:
            last = (err.strip().splitlines() or ["runtime_error"])[-1][:100]
            first_err = f"case[{idx}]: RuntimeError ({last})"
            break
        if sandbox._outputs_match_stdin(out, tc["output"]):
            passed_cases += 1
        else:
            g = out.strip().replace("\n", "\\n")[:50]
            e = tc["output"].strip().replace("\n", "\\n")[:50]
            first_err = f"case[{idx}]: WA (got {g!r}, want {e!r})"
            break
    ok = (passed_cases == len(tcs))
    return {
        "passed": ok,
        "error": None if ok else first_err,
        "passed_cases": passed_cases,
        "total_cases": len(tcs),
        "code": code,
    }


def build_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        moa_designs.DesignSpec(
            name="baseline:gpt-6-luna",
            kind="single",
            description="Single baseline: GPT-6 Luna (medium, 16K)",
            params={"model": "gpt-6-luna", "reasoning": "medium", "temperature": 0.2, "max_tokens": 16384},
        ),
        moa_designs.DesignSpec(
            name="baseline:minimax-m4",
            kind="single",
            description="Single baseline: MiniMax-M4 OAI (medium, 24K)",
            params={"model": "minimax-m4-oai", "reasoning": "medium", "temperature": 0.2, "max_tokens": 24576},
        ),
        moa_designs.DesignSpec(
            name="v2:ds-1214@high-32k",
            kind="single",
            description="Single champion: DeepSeek V4.1 Flash 1214 (high, 32K)",
            params={"model": "deepseek-v4.1-flash", "reasoning": "high", "temperature": 0.2, "max_tokens": 32768},
        ),
        moa_designs.DesignSpec(
            name="v2:exec-opt1-moa",
            kind="classic_code",
            description="Option 1 Exec-MoA: [GPT-6@min, GLM-5.3-Flash@min, DS-1214@high] => GPT-6@med + verify/repair",
            params=dict(moa_designs.DESIGNS["exec-opt1-moa"].params, proposer_temp=0.2),
        ),
        moa_designs.DesignSpec(
            name="v2:exec-jev116-select",
            kind="jev_select",
            description="Jev 1.16.0 Exec-Selector over [GPT-6@med, MiniMax-M4@med, GLM-5.3-Flash@med, DS-1214@high]",
            params=dict(moa_designs.DESIGNS["exec-jev116-select"].params),
        ),
        moa_designs.DesignSpec(
            name="v2:exec-jev116-top2-gpt6",
            kind="jev_top2_agg",
            description="Jev 1.16.0 Top-2 + GPT-6@med Exec-MoA verify/repair over [GPT-6@med, MiniMax-M4@med, GLM-5.3-Flash@med, DS-1214@high]",
            params=dict(moa_designs.DESIGNS["exec-jev116-top2-gpt6"].params),
        ),
    ]
    for s in specs:
        s.validate_policy()
    return specs


async def eval_design(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    cache: moa_designs.DraftCache,
    concurrency: int = 4,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    eval_sem = asyncio.Semaphore(1)  # Serialize local sandbox grading on 2-vCPU host (prevents fake TLEs)
    print(f"\n==> Running {spec.name} ({len(tasks)} Beyond-Ceiling tasks) ...", flush=True)

    async def one(task: dict) -> dict:
        async with sem:
            msgs = build_task_messages(task)
            t0 = time.monotonic()
            err = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"bc-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=360.0,
                    )
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
            lat = round(time.monotonic() - t0, 2)

        if err and not raw:
            ev = {
                "passed": False,
                "error": err,
                "passed_cases": 0,
                "total_cases": len(task.get("test_cases", [1])),
                "code": "",
            }
        else:
            async with eval_sem:
                ev = await asyncio.to_thread(evaluate_beyond_task, raw, task)

        oc = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        mark = "PASS" if ev["passed"] else "FAIL"
        extras = []
        if meta.get("repairs_attempted"):
            extras.append(f"rep={meta['repairs_attempted']}")
        if meta.get("agg_reverted_to_best_proposer"):
            extras.append("rev")
        if meta.get("agg_fallback"):
            extras.append("fb")
        if meta.get("jev_selected"):
            extras.append(f"pick={meta['jev_selected']}")
        if meta.get("agg_sample_summary"):
            s_sum = str(meta["agg_sample_summary"])
            if "PASSED" in s_sum:
                extras.append("pub:" + s_sum.split(" ")[0])
        ext_s = (" [" + ", ".join(extras) + "]") if extras else ""
        err_s = "" if ev["passed"] else f" | {str(ev['error'])[:72]}"
        elo_s = f"Elo{task['elo']}" if task.get("elo") else "SysFn  "
        print(
            f"  [{task['tier']} {elo_s:7s}] {task['task_id']:23s} -> {mark} "
            f"({ev['passed_cases']:2d}/{ev['total_cases']:2d}) ({lat:5.1f}s, OC={oc:6d}){ext_s}{err_s}",
            flush=True,
        )
        return {
            "task_id": task["task_id"],
            "tier": task["tier"],
            "tier_label": task["tier_label"],
            "elo": task.get("elo"),
            "title": task["title"],
            "passed": ev["passed"],
            "error": ev["error"],
            "passed_cases": ev["passed_cases"],
            "total_cases": ev["total_cases"],
            "latency_s": lat,
            "meta": meta,
            "usage": usage,
            "code": ev["code"],
        }

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    total = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    by_tier: Dict[str, Dict[str, Any]] = {}
    for tier in ("T1", "T2", "T3", "T4"):
        sub = [r for r in per_task if r["tier"] == tier]
        tp = sum(1 for r in sub if r["passed"])
        by_tier[tier] = {
            "passed": tp,
            "total": len(sub),
            "rate": round(100.0 * tp / len(sub), 1) if sub else 0.0,
        }
    lats = [r["latency_s"] for r in per_task]
    u_sum = _sum_usage([r["usage"] for r in per_task])
    repairs = sum(int((r.get("meta") or {}).get("repairs_attempted") or 0) for r in per_task)
    reverts = sum(1 for r in per_task if (r.get("meta") or {}).get("agg_reverted_to_best_proposer"))
    fallbacks = sum(1 for r in per_task if (r.get("meta") or {}).get("agg_fallback"))

    summary = {
        "design": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "models": spec.referenced_models(),
        "passed": passed,
        "total": total,
        "pass_rate": round(100.0 * passed / total, 1),
        "by_tier": by_tier,
        "mean_latency_s": round(statistics.mean(lats), 2) if lats else 0.0,
        "p90_latency_s": round(sorted(lats)[int(0.9 * (len(lats) - 1))], 2) if lats else 0.0,
        "repairs_attempted": repairs,
        "agg_reverts": reverts,
        "agg_fallbacks": fallbacks,
        "usage": u_sum,
        "tasks": per_task,
    }
    print(
        f"  ==> {spec.name}: {passed}/{total} ({summary['pass_rate']:.1f}%) | "
        f"T1={by_tier['T1']['passed']}/4 T2={by_tier['T2']['passed']}/4 "
        f"T3={by_tier['T3']['passed']}/4 T4={by_tier['T4']['passed']}/4 | "
        f"mean={summary['mean_latency_s']}s | OC={u_sum['opencode_tokens']:,} tok "
        f"| rep={repairs} rev={reverts} fb={fallbacks}",
        flush=True,
    )
    return summary


async def main() -> None:
    tasks = load_beyond_ceiling_tasks()
    specs = build_specs()
    cache = moa_designs.DraftCache(DRAFT_CACHE_PATH, enabled=True)

    print(f"Loaded {len(tasks)} verified Beyond-Ceiling tasks across 4 tiers:", flush=True)
    for t in tasks:
        elo_s = f"Elo {t['elo']}" if t.get("elo") else "Systems Fn"
        n_tc = len(t["test_cases"]) if "test_cases" in t else "stress"
        print(f"  [{t['tier']}] {t['task_id']:24s} | {elo_s:10s} | tests={str(n_tc):6s} | {t['title']}", flush=True)

    results = []
    # Run singles first so proposer drafts warm the shared DraftCache cleanly!
    for spec in specs:
        # Keep concurrency=3 for DS-1214 / MoA to stay gentle on OpenCode Go
        conc = 3 if "ds-1214" in spec.name or "exec-" in spec.name else 4
        res = await eval_design(spec, tasks, cache=cache, concurrency=conc)
        results.append(res)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_json = os.path.join(RESULTS_DIR, f"beyond_ceiling_{ts}.json")
    out_md = os.path.join(RESULTS_DIR, f"beyond_ceiling_{ts}.md")

    # Compute Oracle Union across all single baselines
    singles = [r for r in results if r["kind"] == "single"]
    oracle_by_task = {}
    for t in tasks:
        tid = t["task_id"]
        solvers = [r["design"] for r in singles if any(x["task_id"] == tid and x["passed"] for x in r["tasks"])]
        oracle_by_task[tid] = solvers
    oracle_pass = sum(1 for v in oracle_by_task.values() if v)

    payload = {
        "timestamp": ts,
        "suite": "beyond_ceiling_v1",
        "task_count": len(tasks),
        "tasks_meta": [
            {
                "task_id": t["task_id"],
                "tier": t["tier"],
                "tier_label": t["tier_label"],
                "platform": t["platform"],
                "elo": t.get("elo"),
                "title": t["title"],
            }
            for t in tasks
        ],
        "single_oracle_union": {
            "passed": oracle_pass,
            "total": len(tasks),
            "rate": round(100.0 * oracle_pass / len(tasks), 1),
            "solvers_by_task": oracle_by_task,
        },
        "results": results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Write Markdown summary
    lines = [
        f"# Beyond-Ceiling 4-Tier Coding Benchmark ({ts})",
        "",
        f"16 zero-bug tasks across 4 escalating tiers (AtCoder Elo 2722–3352, Codeforces Elo 2900–3500, and 4 Frontier Pure-Python Systems Functions).",
        f"Single-model Oracle Union: **{oracle_pass}/{len(tasks)} ({payload['single_oracle_union']['rate']:.1f}%)**",
        "",
        "| Design | Overall | T1 (AC 2722-2765) | T2 (AC 2802-3352) | T3 (CF 2900-3500) | T4 (Systems Fn) | Mean Lat | OC Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: (-x["passed"], x["mean_latency_s"])):
        bt = r["by_tier"]
        lines.append(
            f"| `{r['design']}` | **{r['passed']}/{r['total']} ({r['pass_rate']:.1f}%)** | "
            f"{bt['T1']['passed']}/4 | {bt['T2']['passed']}/4 | {bt['T3']['passed']}/4 | {bt['T4']['passed']}/4 | "
            f"{r['mean_latency_s']:.1f}s | {r['usage']['opencode_tokens']:,} |"
        )
    lines.append("")
    lines.append("## Per-Task Matrix")
    hdr = "| Tier | Task | Elo / Type | " + " | ".join(f"`{r['design']}`" for r in results) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(results)) + "|"
    lines.extend([hdr, sep])
    for t in tasks:
        tid = t["task_id"]
        elo_s = str(t["elo"]) if t.get("elo") else "SysFn"
        cells = []
        for r in results:
            tr = next(x for x in r["tasks"] if x["task_id"] == tid)
            cells.append("PASS" if tr["passed"] else f"FAIL ({(tr['error'] or '')[:22]})")
        lines.append(f"| {t['tier']} | `{tid}` | {elo_s} | " + " | ".join(cells) + " |")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "=" * 78)
    print(f"DONE! Saved JSON -> {out_json}")
    print(f"DONE! Saved MD   -> {out_md}")
    print(f"Single-model Oracle Union: {oracle_pass}/{len(tasks)} ({payload['single_oracle_union']['rate']:.1f}%)")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
