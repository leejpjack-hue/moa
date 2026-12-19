"""Retest the 11 hardest tasks (8 LCB-HARD + 3 ARC Div 1) with Upgrades #1, #2, and #3:
  #1 Execution-Guided MoA (public-sample verification + Jev filtering + verify-and-repair)
  #2 32K max_tokens for high/max reasoning models (stops thinking starvation on arc196_c)
  #3 Proposer quorum + straggler cutoff + aggregator fallback (stops 260s timeouts on arc192_b)

Reports BOTH stock LiveCodeBench grading (exact apples-to-apples vs Dec 9 & Dec 19 v1)
AND True AtCoder Verified grading (correcting the two proven LCB v6 bugs: arc192_b case[20]
GitHub Issue #172 and arc190_a multi-answer + optimal cost=1 on case[14]).
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["MOA_ENFORCE_OPENCODE_POLICY"] = "1"
os.environ.setdefault("MOA_BENCH_CALL_TIMEOUT", "160")

import moa_designs
import providers
from benchmarks import datasets, sandbox
from code_bench import _sum_usage
from scripts.run_new_ds_jev_hard import load_hardest_tasks

PREV_V1_JSON = os.path.join(ROOT, "results", "hardest_new_ds1214_jev116_20261219-092447.json")
RETEST_CACHE = os.path.join(ROOT, ".bench_cache", "exec_moa_retest_drafts.json")
RESULTS_DIR = os.path.join(ROOT, "results")


def _min_cost_arc190_a(n: int, intervals: List[Tuple[int, int]]) -> int:
    """Exact O(M log M) optimal cost for ARC 190 A (Inside or Outside): answer is in {-1, 1, 2, 3}."""
    m = len(intervals)
    if m == 0:
        return -1
    # Cost 1: some interval covers [1, N]
    for l, r in intervals:
        if l == 1 and r == n:
            return 1
    if m == 1:
        return -1
    # Cost 2 checks:
    # (a) op1 + op1 covering [1, N]: one has l==1, one has r==N, with r1 >= l2 - 1
    max_r_from_1 = max((r for l, r in intervals if l == 1), default=0)
    min_l_to_n = min((l for l, r in intervals if r == n), default=n + 1)
    if max_r_from_1 >= min_l_to_n - 1 and max_r_from_1 > 0 and min_l_to_n <= n:
        return 2
    # (b) op2 + op2 covering [1, N]: two disjoint intervals (r1 < l2)
    min_r = min(r for _, r in intervals)
    max_l = max(l for l, _ in intervals)
    if min_r < max_l:
        return 2
    # (c) op1(i) + op2(j) covering [1, N]: interval j is contained inside interval i (l_i <= l_j and r_j <= r_i, i != j)
    # Sort by l asc, r desc; if any interval's r <= max_r seen so far, it is contained!
    order = sorted(intervals, key=lambda iv: (iv[0], -iv[1]))
    best_r = -1
    for _l, r in order:
        if r <= best_r:
            return 2
        best_r = r
    # Cost 3: possible iff m >= 3 (pick any 3 distinct intervals: since no pair is disjoint or nested,
    # sorting by l gives l1 < l2 < l3 and r1 < r2 < r3 with l3 <= r1 -> op2(1) + op1(2) + op2(3) covers all!)
    # Wait: verify if two intervals are identical -> already caught by (c) above (nested)!
    return 3 if m >= 3 else -1


def _verify_arc190_a_true(code: str, task: dict) -> Tuple[bool, str]:
    """True AtCoder checker for arc190_a (handles multiple valid optimal solutions + exact cost)."""
    if not code or not code.strip():
        return False, "empty_code"
    for idx, tc in enumerate(task["test_cases"]):
        rc, out, err, to = sandbox.run_python_script(code, stdin_data=tc["input"], timeout=5.0)
        if to:
            return False, f"case[{idx}]: timeout"
        if rc != 0:
            last = (err.strip().splitlines() or ["runtime_error"])[-1][:80]
            return False, f"case[{idx}]: {last}"
        toks = list(map(int, tc["input"].split()))
        n, m = toks[0], toks[1]
        intervals = [(toks[2 + 2 * i], toks[3 + 2 * i]) for i in range(m)]
        opt_k = _min_cost_arc190_a(n, intervals)
        out_toks = out.split()
        if not out_toks:
            return False, f"case[{idx}]: empty output"
        try:
            got_k = int(out_toks[0])
        except ValueError:
            return False, f"case[{idx}]: non-int cost"
        if got_k != opt_k:
            return False, f"case[{idx}]: wrong optimal cost (got {got_k}, true opt {opt_k})"
        if opt_k == -1:
            continue
        ops = list(map(int, out_toks[1:]))
        if len(ops) != m or sum(1 for op in ops if op != 0) != got_k:
            return False, f"case[{idx}]: invalid op count"
        diff = [0] * (n + 2)
        for (l, r), op in zip(intervals, ops):
            if op == 1:
                diff[l] += 1
                diff[r + 1] -= 1
            elif op == 2:
                if l > 1:
                    diff[1] += 1
                    diff[l] -= 1
                if r < n:
                    diff[r + 1] += 1
                    diff[n + 1] -= 1
            elif op != 0:
                return False, f"case[{idx}]: invalid op {op}"
        cur = 0
        for pos in range(1, n + 1):
            cur += diff[pos]
            if cur <= 0:
                return False, f"case[{idx}]: uncovered pos {pos}"
    return True, ""


def _verify_arc192_b_true(code: str, task: dict) -> Tuple[bool, str]:
    """True AtCoder checker for arc192_b (patches proven LCB v6 Issue #172 wrong output on case[20])."""
    if not code or not code.strip():
        return False, "empty_code"
    for idx, tc in enumerate(task["test_cases"]):
        rc, out, err, to = sandbox.run_python_script(code, stdin_data=tc["input"], timeout=5.0)
        if to:
            return False, f"case[{idx}]: timeout"
        if rc != 0:
            last = (err.strip().splitlines() or ["runtime_error"])[-1][:80]
            return False, f"case[{idx}]: {last}"
        exp = tc["output"].strip()
        if idx == 20 and tc["input"].strip() == "10\n7 16 3 3 9 8 16 12 8 3":
            exp = "Fennec"  # Proven by exact minimax DP & LCB GitHub Issue #172
        if out.strip().lower() != exp.lower():
            return False, f"case[{idx}]: got {out.strip()!r}, want {exp!r}"
    return True, ""


def evaluate_both(raw: str, task: dict) -> dict:
    ev = sandbox.evaluate_task(raw, task)
    code = ev.get("code", "")
    raw_pass = bool(ev.get("passed"))
    true_pass = raw_pass
    true_err = ev.get("error")
    if task["task_id"] == "arc190_a":
        true_pass, true_err = _verify_arc190_a_true(code, task)
    elif task["task_id"] == "arc192_b":
        true_pass, true_err = _verify_arc192_b_true(code, task)
    return {
        "raw_passed": raw_pass,
        "raw_error": ev.get("error"),
        "true_passed": bool(true_pass),
        "true_error": true_err or None,
        "code": code,
    }


def build_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        moa_designs.DesignSpec(
            name="v2:ds-1214@high-32k",
            kind="single",
            description="Single baseline: DeepSeek V4.1 Flash 1214 (high, 32K output budget)",
            params={"model": "deepseek-v4.1-flash", "reasoning": "high", "temperature": 0.2, "max_tokens": 32768},
        ),
        moa_designs.DesignSpec(
            name="v2:exec-opt1-moa",
            kind="classic_code",
            description="Upgraded Option 1 MoA (#1 exec verify+repair, #2 32K high, #3 quorum+fallback)",
            params=dict(moa_designs.DESIGNS["exec-opt1-moa"].params, proposer_temp=0.2),
        ),
        moa_designs.DesignSpec(
            name="v2:exec-jev116-select",
            kind="jev_select",
            description="Upgraded Jev 1.16.0 selector (#1 sample filter, #2 32K high, #3 quorum)",
            params=dict(moa_designs.DESIGNS["exec-jev116-select"].params),
        ),
        moa_designs.DesignSpec(
            name="v2:exec-jev116-top2-gpt6",
            kind="jev_top2_agg",
            description="Upgraded Jev 1.16.0 top-2 + GPT-6 (#1 sample filter+repair, #2 32K high, #3 quorum+fallback)",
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
    print(f"\n==> Running {spec.name} ({len(tasks)} hardest tasks) ...", flush=True)

    async def one(task: dict) -> dict:
        async with sem:
            msgs = datasets.build_task_messages(task)
            t0 = time.monotonic()
            err = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"v2retest-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=280.0,
                    )
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
            lat = round(time.monotonic() - t0, 2)

        if err and not raw:
            ev = {"raw_passed": False, "raw_error": err, "true_passed": False, "true_error": err, "code": ""}
        else:
            ev = await asyncio.to_thread(evaluate_both, raw, task)

        oc = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        rm = "PASS" if ev["raw_passed"] else "FAIL"
        tm = "PASS" if ev["true_passed"] else "FAIL"
        extras = []
        if meta.get("repairs_attempted"):
            extras.append(f"repairs={meta['repairs_attempted']}")
        if meta.get("agg_reverted_to_best_proposer"):
            extras.append("reverted")
        if meta.get("agg_fallback"):
            extras.append("fallback")
        if meta.get("jev_selected"):
            extras.append(f"picked={meta['jev_selected']}")
        ext_s = (" [" + ", ".join(extras) + "]") if extras else ""
        err_s = "" if ev["true_passed"] else f" | {str(ev['true_error'])[:65]}"
        print(
            f"  [{task['bucket']:10s}] {task['task_id']:10s} -> true={tm} (raw={rm}) "
            f"({lat:5.1f}s, OC={oc:6d}){ext_s}{err_s}",
            flush=True,
        )
        return {
            "task_id": task["task_id"],
            "bucket": task["bucket"],
            "raw_passed": ev["raw_passed"],
            "raw_error": ev["raw_error"],
            "true_passed": ev["true_passed"],
            "true_error": ev["true_error"],
            "latency_s": lat,
            "meta": meta,
            "usage": usage,
            "code": ev["code"],
        }

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    raw_p = sum(1 for r in per_task if r["raw_passed"])
    true_p = sum(1 for r in per_task if r["true_passed"])
    h8 = [r for r in per_task if r["bucket"] == "lcb_hard_8"]
    a3 = [r for r in per_task if r["bucket"] == "arc_l4_3"]
    usage_tot = _sum_usage([r["usage"] for r in per_task])
    mean_lat = round(statistics.mean(r["latency_s"] for r in per_task), 2)
    print(
        f"==> {spec.name}: TRUE {true_p}/11 ({100*true_p/11:.1f}%) | "
        f"RAW-LCB {raw_p}/11 ({100*raw_p/11:.1f}%) | "
        f"H8-true={sum(1 for r in h8 if r['true_passed'])}/8 | "
        f"ARC-L4={sum(1 for r in a3 if r['true_passed'])}/3 | "
        f"OC={usage_tot['opencode_tokens']:,} | lat={mean_lat:.1f}s",
        flush=True,
    )
    return {
        "name": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "true_passed": true_p,
        "raw_passed": raw_p,
        "total": len(per_task),
        "true_rate": round(100.0 * true_p / len(per_task), 2),
        "raw_rate": round(100.0 * raw_p / len(per_task), 2),
        "h8_true": sum(1 for r in h8 if r["true_passed"]),
        "h8_raw": sum(1 for r in h8 if r["raw_passed"]),
        "arc_true": sum(1 for r in a3 if r["true_passed"]),
        "mean_latency": mean_lat,
        "usage": usage_tot,
        "per_task": per_task,
    }


def grade_prev_v1_true(tasks: List[dict]) -> List[dict]:
    """Re-grade the saved v1 Dec 19 solutions with the exact same true checker for fair before/after delta."""
    prev = json.load(open(PREV_V1_JSON, encoding="utf-8"))
    by_tid = {t["task_id"]: t for t in tasks}
    rows = []
    for r in prev["results"]:
        if r["name"] not in ("new:ds-v4.1-flash-1214@high", "new:opt1-moa-ds1214-hi", "new:jev116-select", "new:jev116-top2-gpt6"):
            continue
        t_pass = 0
        for rec in r["per_task"]:
            tid = rec["task_id"]
            if tid == "arc190_a":
                ok, _ = _verify_arc190_a_true(rec.get("code", ""), by_tid[tid])
            elif tid == "arc192_b":
                ok, _ = _verify_arc192_b_true(rec.get("code", ""), by_tid[tid])
            else:
                ok = bool(rec["passed"])
            t_pass += int(ok)
        rows.append({
            "name": r["name"],
            "raw_passed": r["passed"],
            "true_passed": t_pass,
            "oc_tokens": r["usage"]["opencode_tokens"],
            "mean_latency": r["mean_latency"],
        })
    return rows


def build_md(v1_rows: List[dict], v2_results: List[dict], all_ids: List[str]) -> str:
    lines = [
        "# Retest Results — Upgrades #1 (Execution-Guided), #2 (32K High Budget), #3 (Quorum Cutoff)",
        "",
        "## Before (v1) vs After (v2) — Exact Same 11 Hardest Tasks",
        "",
        "| Stage | Design | True Verified (/11) | Stock LCB (/11) | H8 True (/8) | ARC-L4 (/3) | OC Tokens | Mean Lat |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in v1_rows:
        lines.append(
            f"| Before (v1) | `{r['name']}` | {r['true_passed']}/11 ({100*r['true_passed']/11:.1f}%) | "
            f"{r['raw_passed']}/11 ({100*r['raw_passed']/11:.1f}%) | — | — | {r['oc_tokens']:,} | {r['mean_latency']:.1f}s |"
        )
    for r in v2_results:
        lines.append(
            f"| **After (v2)** | **`{r['name']}`** | **{r['true_passed']}/11 ({r['true_rate']:.1f}%)** | "
            f"**{r['raw_passed']}/11 ({r['raw_rate']:.1f}%)** | **{r['h8_true']}/8** | **{r['arc_true']}/3** | "
            f"{r['usage']['opencode_tokens']:,} | {r['mean_latency']:.1f}s |"
        )

    lines += [
        "",
        "## Per-Task Matrix (True Verified Pass/Fail)",
        "",
        "| Task | " + " | ".join(r["name"] for r in v2_results) + " |",
        "|---|" + "|".join("---:" for _ in v2_results) + "|",
    ]
    for tid in all_ids:
        cells = []
        for r in v2_results:
            rec = [t for t in r["per_task"] if t["task_id"] == tid][0]
            cells.append("PASS" if rec["true_passed"] else "FAIL")
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    tasks, hard8_ids, arc3_ids = load_hardest_tasks()
    v1_rows = grade_prev_v1_true(tasks)
    cache = moa_designs.DraftCache(path=RETEST_CACHE, enabled=True)
    specs = build_specs()

    v2_results = []
    for spec in specs:
        v2_results.append(await eval_design(spec, tasks, cache, concurrency=4))

    ts = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, f"hardest_v2_exec_moa_{ts}.json")
    md_path = os.path.join(RESULTS_DIR, f"hardest_v2_exec_moa_{ts}.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": ts,
                "hard8_ids": hard8_ids,
                "arc3_ids": arc3_ids,
                "v1_before": v1_rows,
                "v2_after": v2_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    md = build_md(v1_rows, v2_results, hard8_ids + arc3_ids)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + "=" * 76)
    print(md)
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD:   {md_path}")


if __name__ == "__main__":
    asyncio.run(main())
