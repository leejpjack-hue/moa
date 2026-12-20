"""Beyond-Ceiling 4-Tier Benchmark — MoA v2 vs MoA v3 Head-to-Head Runner.

Apples-to-apples comparison on the 16 verified Beyond-Ceiling tasks (4 tiers):
  1. `baseline:gpt-6-luna`  (prior 16/16 run: 6/16 = 37.5%, loaded + 15 cached drafts)
  2. `v2:ds-1214@high-32k`  (Single flagship: DeepSeek V4.1 Flash 1214, high, 32K)
  3. `v2:exec-opt1-moa`     (v2 Champion: [GPT-6@min, GLM-5.3-Flash@min, DS-1214@high] -> GPT-6@med, 1-round repair)
  4. `v3:exec-opt1-v3`      (v3 Upgrade on EXACT same 3-model panel: v3 complexity+trace prompt, adaptive high-32K
                             rescue when 0 proposers pass, 2-round traceback repair + DS-1214 cross-model rescue,
                             cross-provider 429 failover)
  5. `v3:exec-jev116-v3`    (v3 Cross-Provider Jev 1.16.0 Top-2 over [GPT-6@med, MiniMax-M4@med, GLM-5.3-Flash@med,
                             DS-1214@high] + adaptive rescue + 2-round cross-model rescue + 429 failover)

Strictly enforces OpenCode Go policy (`argon`, `kimi`, `glm-4*`, `glm-5.4` blocked; `qwen4-max` removed).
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
os.environ["MOA_BENCH_CALL_TIMEOUT"] = "215"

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

PRIOR_FULL_JSON = os.path.join(RESULTS_DIR, "beyond_ceiling_full_20261219-121305.json")
CKPT_PATH = os.path.join(ROOT, ".bench_cache", "beyond_ceiling_v3_ckpt.json")


def build_v3_comparison_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        moa_designs.DesignSpec(
            name="v2:ds-1214@high-32k",
            kind="single",
            description="Single flagship: DeepSeek V4.1 Flash 1214 (high, 32K)",
            params={"model": "deepseek-v4.1-flash", "reasoning": "high", "temperature": 0.2, "max_tokens": 32768},
        ),
        moa_designs.DesignSpec(
            name="v2:exec-opt1-moa",
            kind="classic_code",
            description="v2 Option 1 Exec-MoA: [GPT-6@min, GLM-5.3-Flash@min, DS-1214@high] => GPT-6@med + 1-round repair",
            params=dict(moa_designs.DESIGNS["exec-opt1-moa"].params, proposer_temp=0.2),
        ),
        moa_designs.DesignSpec(
            name="v3:exec-opt1-v3",
            kind="classic_code",
            description="v3 Option 1 MoA: same 3-model panel + v3 complexity/trace audit + adaptive high-32K rescue + 2-round DS-1214 cross-model repair + 429 failover",
            params=dict(moa_designs.DESIGNS["exec-opt1-v3"].params, proposer_temp=0.2),
        ),
        moa_designs.DesignSpec(
            name="v3:exec-jev116-v3",
            kind="jev_top2_agg",
            description="v3 Jev 1.16.0 Top-2 over [GPT-6@med, MiniMax-M4@med, GLM-5.3-Flash@med, DS-1214@high] + v3 adaptive rescue + 2-round cross-model repair + 429 failover",
            params=dict(moa_designs.DESIGNS["exec-jev116-v3"].params),
        ),
    ]
    for s in specs:
        s.validate_policy()
    return specs


async def eval_design_v3(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    cache: moa_designs.DraftCache,
    concurrency: int = 2,
    task_timeout: float = 420.0,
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
            with providers.session_scope(f"bcv3-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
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
            async with eval_sem:
                ev = await asyncio.to_thread(evaluate_beyond_task, raw, task)

        oc = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        mark = "PASS" if ev["passed"] else "FAIL"
        extras = []
        if meta.get("adaptive_escalated"):
            extras.append("esc:high")
        if meta.get("repairs_attempted"):
            extras.append(f"rep={meta['repairs_attempted']}")
        if meta.get("rescue_used"):
            extras.append("RESCUE")
        if meta.get("failovers"):
            extras.append(f"fo={meta['failovers'][0]['used']}")
        if meta.get("agg_reverted_to_best_proposer"):
            extras.append("rev")
        if meta.get("agg_fallback"):
            extras.append("fb")
        if meta.get("jev_selected"):
            extras.append(f"pick={meta['jev_selected']}")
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
    rescues = sum(1 for r in per_task if (r.get("meta") or {}).get("rescue_used"))
    escalations = sum(1 for r in per_task if (r.get("meta") or {}).get("adaptive_escalated"))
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
        "rescues_used": rescues,
        "adaptive_escalations": escalations,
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
        f"| esc={escalations} rep={repairs} rescue={rescues} rev={reverts} fb={fallbacks}",
        flush=True,
    )
    return summary


async def main() -> None:
    tasks = load_beyond_ceiling_tasks()
    specs = build_v3_comparison_specs()
    cache = moa_designs.DraftCache(DRAFT_CACHE_PATH, enabled=True)

    # Carry forward completed prior baselines (GPT-6 Luna, MiniMax-M3.1-Flash, v2 Cross-Jev116-Select)
    all_results: List[dict] = []
    if os.path.exists(PRIOR_FULL_JSON):
        prior = json.loads(open(PRIOR_FULL_JSON, encoding="utf-8").read())
        for keep in ("baseline:gpt-6-luna", "baseline:minimax-m3.1-flash", "v2:exec-cross-jev116-select"):
            match = next((r for r in prior.get("results", []) if r["design"] == keep), None)
            if match:
                all_results.append(match)
                print(
                    f"Loaded prior baseline: {match['design']:28s} -> {match['passed']}/{match['total']} ({match['pass_rate']:.1f}%)",
                    flush=True,
                )

    ckpt: Dict[str, dict] = {}
    if os.path.exists(CKPT_PATH):
        try:
            ckpt = json.loads(open(CKPT_PATH, encoding="utf-8").read())
        except Exception:  # noqa: BLE001
            ckpt = {}

    for spec in specs:
        if spec.name in ckpt:
            res = ckpt[spec.name]
            print(
                f"Loaded checkpointed run: {res['design']:28s} -> {res['passed']}/{res['total']} ({res['pass_rate']:.1f}%)",
                flush=True,
            )
        else:
            res = await eval_design_v3(spec, tasks, cache=cache, concurrency=4, task_timeout=360.0)
            ckpt[spec.name] = res
            with open(CKPT_PATH, "w", encoding="utf-8") as cf:
                json.dump(ckpt, cf, indent=2)
        all_results.append(res)

    singles = [r for r in all_results if r["kind"] == "single"]
    oracle_by_task = {}
    for t in tasks:
        tid = t["task_id"]
        solvers = [r["design"] for r in singles if any(x["task_id"] == tid and x["passed"] for x in r["tasks"])]
        oracle_by_task[tid] = solvers
    oracle_pass = sum(1 for v in oracle_by_task.values() if v)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_json = os.path.join(RESULTS_DIR, f"beyond_ceiling_v3_{ts}.json")
    out_md = os.path.join(RESULTS_DIR, f"beyond_ceiling_v3_{ts}.md")

    payload = {
        "timestamp": ts,
        "suite": "beyond_ceiling_v1_vs_v3",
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
        "results": all_results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        f"# Beyond-Ceiling 4-Tier Benchmark — MoA v2 vs MoA v3 ({ts})",
        "",
        "16 zero-bug tasks across 4 escalating tiers (AtCoder Elo 2722–3352, Codeforces Elo 2900–3500, and 4 Frontier Systems Functions).",
        f"Single-model Oracle Union (`DS-1214 ∪ GPT-6 Luna ∪ MiniMax-M3.1-Flash`): **{oracle_pass}/{len(tasks)} ({payload['single_oracle_union']['rate']:.1f}%)**",
        "",
        "| Design | Overall | T1 (AC 2722-2765) | T2 (AC 2802-3352) | T3 (CF 2900-3500) | T4 (Systems Fn) | Mean Lat | OC Tokens | Esc / Rep / Rescue |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(all_results, key=lambda x: (-x["passed"], x["mean_latency_s"])):
        bt = r["by_tier"]
        oc_tok = r["usage"].get("opencode_tokens", 0)
        e_r_r = f"{r.get('adaptive_escalations', 0)} / {r.get('repairs_attempted', 0)} / {r.get('rescues_used', 0)}"
        lines.append(
            f"| `{r['design']}` | **{r['passed']}/{r['total']} ({r['pass_rate']:.1f}%)** | "
            f"{bt['T1']['passed']}/4 | {bt['T2']['passed']}/4 | {bt['T3']['passed']}/4 | {bt['T4']['passed']}/4 | "
            f"{r['mean_latency_s']:.1f}s | {oc_tok:,} | {e_r_r} |"
        )
    lines.append("")
    lines.append("## Per-Task Matrix (Singles vs v2 vs v3)")
    hdr = "| Tier | Task | Elo | " + " | ".join(f"`{r['design']}`" for r in all_results) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(all_results)) + "|"
    lines.extend([hdr, sep])
    for t in tasks:
        tid = t["task_id"]
        elo_s = str(t["elo"]) if t.get("elo") else "SysFn"
        cells = []
        for r in all_results:
            tr = next(x for x in r["tasks"] if x["task_id"] == tid)
            cells.append("PASS" if tr["passed"] else f"FAIL ({(tr['error'] or '')[:20]})")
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
