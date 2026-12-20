"""Beyond-Ceiling 4-Tier Benchmark — MoA v4 Evaluation Runner (`exec-jev116-v4`).

Evaluates MoA v4 (Test-Time Adversarial Verification with Self-Validated Brute-Force
Oracle + Spec-Coverage Probes + Guarded Monotonic Repair + 2-Stage Plan-Then-Code Boss
Rescue) across ALL 16 Beyond-Ceiling tasks on serialized 1-CPU grading, reusing the
shared DraftCache and merging with the contention-free v2/v3 scoreboard.

Features:
  - Per-task checkpointing (`.bench_cache/beyond_ceiling_v4_tasks.json`)
  - Immediate graceful abort if OpenCode Go returns HTTP 429
  - Full v4 telemetry (oracle validation, adversarial defects, guarded repair accept/reject,
    2-stage Plan-Then-Code rescue)
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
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

PRIOR_V31_JSON = os.path.join(RESULTS_DIR, "beyond_ceiling_v31_final_20261220.json")
V4_TASK_CKPT = os.path.join(ROOT, ".bench_cache", "beyond_ceiling_v4_tasks.json")


def _build_v4_spec() -> moa_designs.DesignSpec:
    spec = moa_designs.DesignSpec(
        name="v4:exec-jev116-v4",
        kind="jev_top2_agg",
        description=moa_designs.DESIGNS["exec-jev116-v4"].description,
        params=dict(moa_designs.DESIGNS["exec-jev116-v4"].params),
    )
    spec.validate_policy()
    return spec


async def run_v4() -> None:
    tasks = load_beyond_ceiling_tasks()
    spec = _build_v4_spec()
    cache = moa_designs.DraftCache(DRAFT_CACHE_PATH, enabled=True)

    task_ckpt: Dict[str, dict] = {}
    if os.path.exists(V4_TASK_CKPT):
        try:
            task_ckpt = json.loads(open(V4_TASK_CKPT, encoding="utf-8").read())
        except Exception:  # noqa: BLE001
            task_ckpt = {}

    sem = asyncio.Semaphore(3)
    eval_sem = asyncio.Semaphore(1)  # 1-CPU clean grading (zero contention TLEs!)
    ckpt_lock = asyncio.Lock()
    oc_rate_limited = asyncio.Event()

    # Run the 4 previously unsolved target tasks FIRST so we see v4 breakthroughs immediately,
    # followed by the remaining 12 tasks to verify ZERO regressions!
    priority_ids = {"fn:linear_regex_vm", "lcb:abc398_g", "cf:2029_I", "cf:2062_H"}
    ordered_tasks = [t for t in tasks if t["task_id"] in priority_ids] + [
        t for t in tasks if t["task_id"] not in priority_ids
    ]

    print(f"==> Running {spec.name} across {len(tasks)} Beyond-Ceiling tasks (4 unsolved targets first) ...", flush=True)

    async def one(task: dict) -> dict:
        tid = task["task_id"]
        if tid in task_ckpt:
            rec = task_ckpt[tid]
            print(
                f"  [CACHED {task['tier']}] {tid:23s} -> {'PASS' if rec['passed'] else 'FAIL'} "
                f"({rec['passed_cases']:2d}/{rec['total_cases']:2d})",
                flush=True,
            )
            return rec

        async with sem:
            if oc_rate_limited.is_set():
                return {
                    "task_id": tid, "tier": task["tier"], "tier_label": task["tier_label"],
                    "elo": task.get("elo"), "title": task["title"],
                    "passed": False, "error": "SKIPPED_OPENCODE_429",
                    "passed_cases": 0, "total_cases": len(task.get("test_cases", [1])),
                    "latency_s": 0.0, "meta": {}, "usage": _sum_usage([]), "code": "",
                }
            msgs = build_task_messages(task)
            t0 = time.monotonic()
            err = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"bcv4-{tid}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=480.0,
                    )
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    if "OpenCode Go" in str(e) and "429" in str(e):
                        oc_rate_limited.set()
            lat = round(time.monotonic() - t0, 2)

        if err and not raw:
            ev = {
                "passed": False, "error": err,
                "passed_cases": 0, "total_cases": len(task.get("test_cases", [1])), "code": "",
            }
        else:
            async with eval_sem:
                ev = await asyncio.to_thread(evaluate_beyond_task, raw, task)

        oc = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        mark = "PASS" if ev["passed"] else "FAIL"
        tags = []
        if meta.get("jev_selected"):
            tags.append(f"pick={meta['jev_selected']}")
        if meta.get("specialist_sole_passer"):
            tags.append(f"SPEC_PRES={meta['specialist_sole_passer']}")
        if meta.get("adv_oracle_validated"):
            tags.append("ORACLE_OK")
        if meta.get("adv_defects_found"):
            tags.append("adv_bug")
        if meta.get("adv_repair_accepted"):
            tags.append("ADV_FIXED")
        if meta.get("adv_repair_rejected_pub_regression"):
            tags.append("adv_rej_pub")
        if meta.get("v4_plan_rescue_used"):
            tags.append("PLAN_RESCUE" + ("+" if meta.get("v4_plan_improved") else ""))
        if meta.get("repairs_attempted"):
            tags.append(f"rep={meta['repairs_attempted']}")
        tag_s = (" [" + ", ".join(tags) + "]") if tags else ""
        err_s = "" if ev["passed"] else f" | {str(ev['error'])[:72]}"
        elo_s = f"Elo{task['elo']}" if task.get("elo") else "SysFn  "
        print(
            f"  [{task['tier']} {elo_s:7s}] {tid:23s} -> {mark} "
            f"({ev['passed_cases']:2d}/{ev['total_cases']:2d}) ({lat:5.1f}s, OC={oc:6d}){tag_s}{err_s}",
            flush=True,
        )
        rec = {
            "task_id": tid,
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
        if not oc_rate_limited.is_set() and rec["error"] != "SKIPPED_OPENCODE_429":
            async with ckpt_lock:
                task_ckpt[tid] = rec
                with open(V4_TASK_CKPT, "w", encoding="utf-8") as cf:
                    json.dump(task_ckpt, cf, indent=2)
        return rec

    raw_recs = await asyncio.gather(*[one(t) for t in ordered_tasks])
    by_tid = {r["task_id"]: r for r in raw_recs}
    per_task = [by_tid[t["task_id"]] for t in tasks]

    total = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    by_tier: Dict[str, Dict[str, Any]] = {}
    for tier in ("T1", "T2", "T3", "T4"):
        sub = [r for r in per_task if r["tier"] == tier]
        tp = sum(1 for r in sub if r["passed"])
        by_tier[tier] = {"passed": tp, "total": len(sub), "rate": round(100.0 * tp / len(sub), 1)}
    lats = [r["latency_s"] for r in per_task]
    u_sum = _sum_usage([r["usage"] for r in per_task])
    adv_oracles = sum(1 for r in per_task if (r.get("meta") or {}).get("adv_oracle_validated"))
    adv_fixed = sum(1 for r in per_task if (r.get("meta") or {}).get("adv_repair_accepted"))
    plan_used = sum(1 for r in per_task if (r.get("meta") or {}).get("v4_plan_rescue_used"))

    v4_summary = {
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
        "adv_oracles_validated": adv_oracles,
        "adv_repairs_accepted": adv_fixed,
        "plan_rescues_used": plan_used,
        "opencode_rate_limited": oc_rate_limited.is_set(),
        "usage": u_sum,
        "tasks": per_task,
    }

    base = json.loads(pathlib.Path(PRIOR_V31_JSON).read_text())
    base["results"] = [r for r in base["results"] if r["design"] != spec.name] + [v4_summary]
    ts = time.strftime("%Y%m%d-%H%M%S")
    base["timestamp"] = ts
    out_json = os.path.join(RESULTS_DIR, f"beyond_ceiling_v4_{ts}.json")
    out_md = os.path.join(RESULTS_DIR, f"beyond_ceiling_v4_{ts}.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=2)

    lines = [
        f"# Beyond-Ceiling 4-Tier Coding Benchmark — MoA v2 vs v3 vs v4 ({ts})",
        "",
        "| Design | Overall | T1 (AC 2722-2765) | T2 (AC 2802-3352) | T3 (CF 2900-3500) | T4 (Systems Fn) | Mean Lat | OC Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(base["results"], key=lambda x: (-x["passed"], x["usage"].get("opencode_tokens", 0))):
        bt = r["by_tier"]
        lines.append(
            f"| `{r['design']}` | **{r['passed']}/{r['total']} ({r['pass_rate']:.1f}%)** | "
            f"{bt['T1']['passed']}/4 | {bt['T2']['passed']}/4 | {bt['T3']['passed']}/4 | {bt['T4']['passed']}/4 | "
            f"{r['mean_latency_s']:.1f}s | {r['usage'].get('opencode_tokens', 0):,} |"
        )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "=" * 78)
    print(
        f"DONE {spec.name}: {passed}/{total} ({v4_summary['pass_rate']:.1f}%) | "
        f"T1={by_tier['T1']['passed']}/4 T2={by_tier['T2']['passed']}/4 "
        f"T3={by_tier['T3']['passed']}/4 T4={by_tier['T4']['passed']}/4 | "
        f"OC={u_sum['opencode_tokens']:,} tok | oracles={adv_oracles} adv_fixed={adv_fixed} plan={plan_used}"
    )
    print(f"Saved JSON -> {out_json}")
    print(f"Saved MD   -> {out_md}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    asyncio.run(run_v4())
