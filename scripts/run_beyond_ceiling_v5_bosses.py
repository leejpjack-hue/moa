"""MoA v5 (#1 + #2 + #5) Targeted Retest on the 3 Remaining Legendary Grandmaster Bosses.

Targets:
  1. lcb:abc398_g  (AtCoder Elo 3352 — Not Only Tree Game, 25 official tests)
  2. cf:2029_I     (Codeforces Elo 3400 — Variance Challenge, 30 official tests)
  3. cf:2062_H     (Codeforces Elo 3500 — Galaxy Generator, 30 official tests)

Upgrades tested vs MoA v4 (`exec-jev116-v4`):
  - #1 Graceful Deadline Budget + Uninterrupted Specialist Quorum + 32K/16K Token Budgets + Per-Call HTTP Timeouts
  - #2 Empirical Small-N Truth-Table Induction from Self-Validated Brute-Force Oracle
  - #5 2-Stage Plan-Then-Code Escalation on Max-Constraint Stress TLE & Persistent Oracle Counterexamples

Uses serialized 1-CPU grading (zero contention) and logs full per-stage telemetry + token usage.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Must be set before importing providers so AsyncOpenAI / httpx clients never preempt 900s hard-route calls.
os.environ["MOA_ENFORCE_OPENCODE_POLICY"] = "1"
os.environ["MOA_TIMEOUT"] = "1000"
os.environ["MOA_BENCH_CALL_TIMEOUT"] = "900"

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

BOSS_IDS = ["lcb:abc398_g", "cf:2029_I", "cf:2062_H"]
V5_CKPT_PATH = os.path.join(ROOT, ".bench_cache", "beyond_ceiling_v51_bosses.json")


def _build_v5_spec() -> moa_designs.DesignSpec:
    spec = moa_designs.DesignSpec(
        name="v5:exec-jev116-v5",
        kind="jev_top2_agg",
        description=moa_designs.DESIGNS["exec-jev116-v5"].description,
        params=dict(moa_designs.DESIGNS["exec-jev116-v5"].params),
    )
    spec.validate_policy()
    return spec


async def run_v5_bosses(selected_ids: List[str], *, fresh: bool = False) -> None:
    all_tasks = {t["task_id"]: t for t in load_beyond_ceiling_tasks()}
    boss_tasks = [all_tasks[tid] for tid in selected_ids if tid in all_tasks]
    spec = _build_v5_spec()
    cache = moa_designs.DraftCache(DRAFT_CACHE_PATH, enabled=True)

    ckpt: Dict[str, dict] = {}
    if not fresh and os.path.exists(V5_CKPT_PATH):
        try:
            ckpt = json.loads(open(V5_CKPT_PATH, encoding="utf-8").read())
        except Exception:  # noqa: BLE001
            ckpt = {}

    eval_sem = asyncio.Semaphore(1)  # strict 1-CPU grading (zero contention)
    ckpt_lock = asyncio.Lock()
    oc_rate_limited = asyncio.Event()

    print(
        f"==> Running {spec.name} (#1+#2+#5) on {len(boss_tasks)} Legendary GM Bosses "
        f"(budget={spec.params.get('task_budget_s')}s, call_to={spec.params.get('call_timeout_s')}s) ...",
        flush=True,
    )

    async def run_one(task: dict) -> dict:
        tid = task["task_id"]
        if tid in ckpt:
            rec = ckpt[tid]
            print(
                f"  [CACHED] {tid:16s} -> {'PASS' if rec['passed'] else 'FAIL'} "
                f"({rec['passed_cases']:2d}/{rec['total_cases']:2d}) | {rec.get('error') or 'AC'}",
                flush=True,
            )
            return rec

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
        # Outer safety ceiling sits 100s ABOVE the internal soft task_budget_s so soft deadline
        # always returns the best verified candidate cleanly instead of raising TimeoutError.
        outer_cap = float(
            spec.params.get("hard_route_task_budget_s")
            or spec.params.get("task_budget_s", 960.0)
        ) + 180.0
        with providers.session_scope(f"bcv5-{tid}"), providers.usage_scope() as usage:
            try:
                raw, meta = await asyncio.wait_for(
                    moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                    timeout=outer_cap,
                )
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:220]}"
                if "OpenCode Go" in str(e) and "429" in str(e):
                    oc_rate_limited.set()
        lat = round(time.monotonic() - t0, 2)

        if err is not None:
            ev = {
                "passed": False, "error": err, "passed_cases": 0,
                "total_cases": len(task.get("test_cases", [1])), "code": "",
            }
        else:
            async with eval_sem:
                ev = await asyncio.to_thread(evaluate_beyond_task, raw, task)

        rec = {
            "task_id": tid,
            "tier": task["tier"],
            "tier_label": task["tier_label"],
            "elo": task.get("elo"),
            "title": task["title"],
            "passed": bool(ev["passed"]),
            "error": ev.get("error"),
            "passed_cases": int(ev.get("passed_cases", 0)),
            "total_cases": int(ev.get("total_cases", 0)),
            "latency_s": lat,
            "meta": meta,
            "usage": usage,
            "code": ev.get("code", ""),
        }

        tags: List[str] = []
        if meta.get("jev_hard_routed"):
            tags.append(f"JEV_HARD->{meta.get('jev_hard_route_model')}@{meta.get('jev_hard_route_max_tokens')}(d={meta.get('jev_hard_diff')})")
        if meta.get("specialist_sole_passer"):
            tags.append(f"SPEC={meta['specialist_sole_passer']}")
        if meta.get("adv_oracle_validated"):
            tags.append("ORACLE_OK")
        if meta.get("v5_truth_table_used"):
            tags.append(f"TT({meta.get('v5_truth_table_chars', 0)}c)")
        if meta.get("adv_repair_accepted"):
            tags.append("ADV_FIX")
        if meta.get("v4_plan_rescue_used"):
            tags.append(f"P2_PLAN({'OK' if meta.get('v4_plan_improved') else 'no'})")
        if meta.get("v5_adv_plan_rescue_used"):
            tags.append(f"V5_PLAN:{meta.get('v5_adv_plan_reason')}({'OK' if meta.get('v5_adv_plan_improved') else 'no'})")
        if meta.get("budget_exhausted_at"):
            tags.append(f"SOFT_BUDGET@{meta['budget_exhausted_at']}")
        tag_s = f" [{', '.join(tags)}]" if tags else ""

        print(
            f"  [{task['tier']} Elo {task.get('elo')}] {tid:14s} -> "
            f"{'PASS' if rec['passed'] else 'FAIL'} "
            f"({rec['passed_cases']:2d}/{rec['total_cases']:2d}) | {lat:5.1f}s{tag_s} "
            f"| {rec['error'] or 'AC'}",
            flush=True,
        )
        print(f"    proposer_samples={meta.get('proposer_samples')}", flush=True)
        print(f"    adv_summary={meta.get('adv_summary')} -> after={meta.get('adv_summary_after')}", flush=True)
        print(
            f"    by_model={ {m: (u['completion_tokens'], round(u['latency_s'], 1), u['calls']) for m, u in usage.get('by_model', {}).items()} }",
            flush=True,
        )

        if not (err and "429" in err):
            async with ckpt_lock:
                ckpt[tid] = rec
                pathlib.Path(V5_CKPT_PATH).parent.mkdir(parents=True, exist_ok=True)
                pathlib.Path(V5_CKPT_PATH).write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
        return rec

    records = await asyncio.gather(*[run_one(t) for t in boss_tasks])

    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out_json = os.path.join(RESULTS_DIR, f"beyond_ceiling_v5_bosses_{ts}.json")
    out_md = os.path.join(RESULTS_DIR, f"beyond_ceiling_v5_bosses_{ts}.md")

    total_usage = _sum_usage([r["usage"] for r in records])
    passed_n = sum(1 for r in records if r["passed"])
    payload = {
        "timestamp": ts,
        "design": spec.name,
        "description": spec.description,
        "boss_ids": BOSS_IDS,
        "passed": passed_n,
        "total": len(records),
        "usage": total_usage,
        "tasks": records,
    }
    pathlib.Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        f"# MoA v5 (#1 + #2 + #5) — 3 Legendary Grandmaster Bosses Retest ({ts} UTC)",
        "",
        f"**Result:** `{passed_n}/{len(records)}` solved | Total OpenCode tokens: `{total_usage.get('by_provider', {}).get('opencode', {}).get('total_tokens', 0):,}`",
        "",
        "| Task | Elo | Result | Cases | Latency | v5 Signals | Error |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    for r in records:
        m = r.get("meta") or {}
        sig = ", ".join(
            x for x in [
                f"spec={m['specialist_sole_passer']}" if m.get("specialist_sole_passer") else "",
                "oracle=OK" if m.get("adv_oracle_validated") else "",
                "TT" if m.get("v5_truth_table_used") else "",
                f"v5_plan:{m.get('v5_adv_plan_reason')}" if m.get("v5_adv_plan_rescue_used") else "",
                f"soft_budget@{m['budget_exhausted_at']}" if m.get("budget_exhausted_at") else "",
            ] if x
        ) or "—"
        md_lines.append(
            f"| `{r['task_id']}` ({r['title']}) | {r.get('elo')} | **{'PASS' if r['passed'] else 'FAIL'}** "
            f"| {r['passed_cases']}/{r['total_cases']} | {r['latency_s']}s | {sig} | `{(r.get('error') or 'AC')[:80]}` |"
        )
    pathlib.Path(out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {out_json}\nSaved: {out_md}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bosses", default=",".join(BOSS_IDS), help="Comma-separated task IDs")
    ap.add_argument("--fresh", action="store_true", help="Ignore prior task checkpoint")
    args = ap.parse_args()
    ids = [x.strip() for x in args.bosses.split(",") if x.strip()]
    asyncio.run(run_v5_bosses(ids, fresh=args.fresh))
