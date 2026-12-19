"""Beyond-Ceiling 4-Tier Benchmark — MiniMax Token Plan + Cross-Provider Exec-MoA Runner.

Calibrated token/timeout budgets from live streaming telemetry:
  - `minimax-m3-oai` (`minimal`, 16K): ~5–15s/task (non-thinking fast baseline & synthesizer)
  - `minimax-m3.1-flash-oai` (`medium`, 28K): ~184 tok/s always-thinking (~60–155s/task)
  - `minimax-m4-oai` (`medium`, 24K): ~83 tok/s deep reasoning flagship (~90–290s/task)
  - `gpt-6-luna` (`medium`, 16K): already completed (6/16 = 37.5%) & cached in DraftCache

Produces a complete, 0-rate-limit 6-contender x 16-task = 96-evaluation Beyond-Ceiling
comparison across OpenAI GPT-6 Luna, MiniMax M4/M3.1-Flash/M3, and TypeSafe Jev 1.16.0
Execution-Guided MoA (0 additional OpenCode Go tokens).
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
os.environ["MOA_BENCH_CALL_TIMEOUT"] = "310"

import moa_designs
import providers
from code_bench import _sum_usage
from scripts.run_beyond_ceiling import (
    DRAFT_CACHE_PATH,
    RESULTS_DIR,
    build_task_messages,
    evaluate_beyond_task,
    load_beyond_ceiling_tasks,
)

PRIOR_GPT6_JSON = os.path.join(RESULTS_DIR, "beyond_ceiling_20261219-110519.json")


def build_minimax_and_cross_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        moa_designs.DesignSpec(
            name="baseline:minimax-m3@min",
            kind="single",
            description="Single fast baseline: MiniMax-M3 OAI (minimal, 16K)",
            params={"model": "minimax-m3-oai", "reasoning": "minimal", "temperature": 0.2, "max_tokens": 16384},
        ),
        moa_designs.DesignSpec(
            name="baseline:minimax-m3.1-flash",
            kind="single",
            description="Single thinking flash: MiniMax-M3.1-Flash OAI (medium, 28K)",
            params={"model": "minimax-m3.1-flash-oai", "reasoning": "medium", "temperature": 0.2, "max_tokens": 28672},
        ),
        moa_designs.DesignSpec(
            name="baseline:minimax-m4",
            kind="single",
            description="Single flagship: MiniMax-M4 OAI (medium, 24K)",
            params={"model": "minimax-m4-oai", "reasoning": "medium", "temperature": 0.2, "max_tokens": 24576},
        ),
        moa_designs.DesignSpec(
            name="v2:exec-cross-jev116-select",
            kind="jev_select",
            description="Cross-Provider Exec-Verified Jev 1.16.0 Selector over [GPT-6, M4, M3.1-Flash, M3]",
            params={
                "proposers": ["gpt-6-luna", "minimax-m4-oai", "minimax-m3.1-flash-oai", "minimax-m3-oai"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "minimax-m4-oai": "medium",
                    "minimax-m3.1-flash-oai": "medium",
                    "minimax-m3-oai": "minimal",
                },
                "per_model_max_tokens": {
                    "gpt-6-luna": 16384,
                    "minimax-m4-oai": 24576,
                    "minimax-m3.1-flash-oai": 28672,
                    "minimax-m3-oai": 16384,
                },
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "jev_model": "jev-1.16.0",
                "exec_verify": True,
                "use_quorum": True,
                "quorum": 2,
                "quorum_grace_s": 25.0,
                "quorum_min_wait_s": 95.0,
            },
        ),
        moa_designs.DesignSpec(
            name="v2:exec-cross-jev116-moa",
            kind="jev_top2_agg",
            description="Cross-Provider Jev 1.16.0 Top-2 + M3-OAI Fast Synthesizer + Verify/Repair over [GPT-6, M4, M3.1-Flash, M3]",
            params={
                "proposers": ["gpt-6-luna", "minimax-m4-oai", "minimax-m3.1-flash-oai", "minimax-m3-oai"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "minimax-m4-oai": "medium",
                    "minimax-m3.1-flash-oai": "medium",
                    "minimax-m3-oai": "minimal",
                },
                "per_model_max_tokens": {
                    "gpt-6-luna": 16384,
                    "minimax-m4-oai": 24576,
                    "minimax-m3.1-flash-oai": 28672,
                    "minimax-m3-oai": 16384,
                },
                "aggregator": "minimax-m3-oai",
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "agg_reasoning": "minimal",
                "agg_max_tokens": 16384,
                "jev_model": "jev-1.16.0",
                "exec_verify": True,
                "repair_rounds": 1,
                "use_quorum": True,
                "quorum": 2,
                "quorum_grace_s": 25.0,
                "quorum_min_wait_s": 95.0,
            },
        ),
    ]
    for s in specs:
        s.validate_policy()
    return specs


async def eval_design_long(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    cache: moa_designs.DraftCache,
    concurrency: int = 3,
    task_timeout: float = 360.0,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    print(f"\n==> Running {spec.name} ({len(tasks)} Beyond-Ceiling tasks) ...", flush=True)

    async def one(task: dict) -> dict:
        async with sem:
            msgs = build_task_messages(task)
            t0 = time.monotonic()
            err = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"bc2-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=task_timeout,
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
            ev = await asyncio.to_thread(evaluate_beyond_task, raw, task)

        tot_tok = usage.get("total_tokens", 0)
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
            f"({ev['passed_cases']:2d}/{ev['total_cases']:2d}) ({lat:5.1f}s, tok={tot_tok:6d}){ext_s}{err_s}",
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
        f"mean={summary['mean_latency_s']}s | tok={u_sum['total_tokens']:,} "
        f"| rep={repairs} rev={reverts} fb={fallbacks}",
        flush=True,
    )
    return summary


async def main() -> None:
    tasks = load_beyond_ceiling_tasks()
    specs = build_minimax_and_cross_specs()
    cache = moa_designs.DraftCache(DRAFT_CACHE_PATH, enabled=True)

    # Load prior complete 16/16 baseline:gpt-6-luna (0 rate limits)
    merged_results = []
    if os.path.exists(PRIOR_GPT6_JSON):
        prior = json.loads(open(PRIOR_GPT6_JSON, encoding="utf-8").read())
        for r in prior.get("results", []):
            if r["design"] == "baseline:gpt-6-luna":
                merged_results.append(r)
                print(
                    f"Loaded completed prior run: {r['design']} -> {r['passed']}/{r['total']} "
                    f"({r['pass_rate']:.1f}%) [T1={r['by_tier']['T1']['passed']}/4 "
                    f"T2={r['by_tier']['T2']['passed']}/4 T3={r['by_tier']['T3']['passed']}/4 "
                    f"T4={r['by_tier']['T4']['passed']}/4]",
                    flush=True,
                )

    for spec in specs:
        conc = 3
        res = await eval_design_long(spec, tasks, cache=cache, concurrency=conc, task_timeout=360.0)
        merged_results.append(res)

    singles = [r for r in merged_results if r["kind"] == "single"]
    oracle_by_task = {}
    for t in tasks:
        tid = t["task_id"]
        solvers = [r["design"] for r in singles if any(x["task_id"] == tid and x["passed"] for x in r["tasks"])]
        oracle_by_task[tid] = solvers
    oracle_pass = sum(1 for v in oracle_by_task.values() if v)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_json = os.path.join(RESULTS_DIR, f"beyond_ceiling_full_{ts}.json")
    out_md = os.path.join(RESULTS_DIR, f"beyond_ceiling_full_{ts}.md")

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
        "results": merged_results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        f"# Beyond-Ceiling 4-Tier Coding Benchmark — Complete 6-Contender Run ({ts})",
        "",
        "16 zero-bug tasks across 4 escalating tiers (AtCoder Elo 2722–3352, Codeforces Elo 2900–3500, and 4 Frontier Pure-Python Systems Functions).",
        f"4-Model Single Oracle Union (`GPT-6 Luna ∪ MiniMax-M4 ∪ MiniMax-M3.1-Flash ∪ MiniMax-M3`): **{oracle_pass}/{len(tasks)} ({payload['single_oracle_union']['rate']:.1f}%)**",
        "",
        "| Design | Overall | T1 (AC 2722-2765) | T2 (AC 2802-3352) | T3 (CF 2900-3500) | T4 (Systems Fn) | Mean Lat | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(merged_results, key=lambda x: (-x["passed"], x["mean_latency_s"])):
        bt = r["by_tier"]
        tot_tok = r["usage"].get("total_tokens", 0)
        lines.append(
            f"| `{r['design']}` | **{r['passed']}/{r['total']} ({r['pass_rate']:.1f}%)** | "
            f"{bt['T1']['passed']}/4 | {bt['T2']['passed']}/4 | {bt['T3']['passed']}/4 | {bt['T4']['passed']}/4 | "
            f"{r['mean_latency_s']:.1f}s | {tot_tok:,} |"
        )
    lines.append("")
    lines.append("## Per-Task Matrix")
    hdr = "| Tier | Task | Elo / Type | " + " | ".join(f"`{r['design']}`" for r in merged_results) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(merged_results)) + "|"
    lines.extend([hdr, sep])
    for t in tasks:
        tid = t["task_id"]
        elo_s = str(t["elo"]) if t.get("elo") else "SysFn"
        cells = []
        for r in merged_results:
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
