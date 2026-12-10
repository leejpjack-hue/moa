"""Execution-verified programming benchmark for MoA designs & model lineups.

Answers quantitatively whether MoA INCREASES or DECREASES programming ability
compared to single-model baselines, while tracking OpenCode Go vs MiniMax token
burn and TypeSafe Jev decisions — with zero Docker dependency.

Quick start:
  python code_bench.py list-models
  python code_bench.py list-designs
  python code_bench.py plan --suite livecodebench --difficulty medium,hard --limit 18 --preset default-single
  python code_bench.py run  --suite livecodebench --difficulty medium,hard --limit 18 --preset fast-smoke
  python code_bench.py run  --suite humaneval+ --limit 30 --preset default-single
  python code_bench.py run-agentic --limit 12 --preset default-agentic
  python code_bench.py compare results/code_bench_*.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import moa_designs
import providers
from benchmarks import agentic_runner, agentic_tasks, datasets, sandbox

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "results")
DEFAULT_CACHE = os.path.join(HERE, ".bench_cache", "proposer_drafts.json")


# ---------------------------------------------------------------------------
# Usage & statistics aggregation
# ---------------------------------------------------------------------------
def _sum_usage(usages: Sequence[dict]) -> dict:
    tot_p = tot_c = tot_t = calls = 0
    by_prov: Dict[str, dict] = {}
    jev_calls = 0
    jev_tok = 0
    for u in usages:
        if not u:
            continue
        tot_p += int(u.get("prompt_tokens", 0))
        tot_c += int(u.get("completion_tokens", 0))
        tot_t += int(u.get("total_tokens", 0))
        calls += int(u.get("calls", 0))
        j = u.get("jev") or {}
        jev_calls += int(j.get("calls", 0))
        jev_tok += int(j.get("est_input_tokens", 0))
        for prov, st in (u.get("by_provider") or {}).items():
            b = by_prov.setdefault(prov, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0})
            b["prompt_tokens"] += int(st.get("prompt_tokens", 0))
            b["completion_tokens"] += int(st.get("completion_tokens", 0))
            b["total_tokens"] += int(st.get("total_tokens", 0))
            b["calls"] += int(st.get("calls", 0))
    oc_tok = int((by_prov.get("opencode") or {}).get("total_tokens", 0))
    mm_tok = (
        int((by_prov.get("minimax") or {}).get("total_tokens", 0))
        + int((by_prov.get("minimax-oai") or {}).get("total_tokens", 0))
    )
    return {
        "prompt_tokens": tot_p,
        "completion_tokens": tot_c,
        "total_tokens": tot_t,
        "llm_calls": calls,
        "opencode_tokens": oc_tok,
        "minimax_tokens": mm_tok,
        "jev_calls": jev_calls,
        "jev_est_tokens": jev_tok,
        "by_provider": by_prov,
    }


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_delta(delta_pct: Optional[float]) -> str:
    if delta_pct is None:
        return "n/a"
    sign = "+" if delta_pct > 0 else ""
    return f"{sign}{delta_pct:.1f}%"


def _fmt_table(rows: List[List[str]]) -> str:
    widths = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
    out = []
    for ri, row in enumerate(rows):
        out.append("  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)))
        if ri == 0:
            out.append("  ".join("-" * widths[c] for c in range(len(row))))
    return "\n".join(out)


def summarize_results(design_results: List[dict], *, agentic: bool = False) -> dict:
    """Compute pass@1, per-difficulty scores, and Δ + fixed/broke vs best single baseline."""
    baseline_kinds = ("agent_passthrough",) if agentic else ("single",)
    baselines = [r for r in design_results if r["kind"] in baseline_kinds]
    best_base = max(baselines, key=lambda r: (r["pass_rate"], -r["mean_latency"])) if baselines else None
    best_base_map = {t["task_id"]: bool(t["passed"]) for t in best_base["per_task"]} if best_base else {}
    mean_base_rate = statistics.mean(r["pass_rate"] for r in baselines) if baselines else None

    for r in design_results:
        if best_base is not None:
            r["delta_vs_best_baseline"] = round(r["pass_rate"] - best_base["pass_rate"], 2)
            r["delta_vs_mean_baseline"] = round(r["pass_rate"] - mean_base_rate, 2)
            fixed = sum(
                1 for t in r["per_task"]
                if t["passed"] and not best_base_map.get(t["task_id"], False)
            )
            broke = sum(
                1 for t in r["per_task"]
                if (not t["passed"]) and best_base_map.get(t["task_id"], False)
            )
            r["vs_best_fixed"] = fixed
            r["vs_best_broke"] = broke
        else:
            r["delta_vs_best_baseline"] = None
            r["delta_vs_mean_baseline"] = None
            r["vs_best_fixed"] = 0
            r["vs_best_broke"] = 0

    design_results.sort(key=lambda r: (-r["pass_rate"], r["usage"]["opencode_tokens"], r["mean_latency"]))
    return {
        "best_baseline_name": best_base["name"] if best_base else None,
        "best_baseline_pass_rate": best_base["pass_rate"] if best_base else None,
        "mean_baseline_pass_rate": round(mean_base_rate, 2) if mean_base_rate is not None else None,
        "results": design_results,
    }


def _resolve_selected_designs(args, *, agentic: bool) -> List[moa_designs.DesignSpec]:
    extra = moa_designs.load_custom_designs(args.design_file) if getattr(args, "design_file", "") else {}
    if getattr(args, "designs", ""):
        names = [x.strip() for x in args.designs.split(",") if x.strip()]
    else:
        preset = args.preset
        if preset not in moa_designs.EXPERIMENT_PRESETS:
            sys.exit(f"Unknown preset {preset!r}. Available: {', '.join(moa_designs.EXPERIMENT_PRESETS)}")
        names = moa_designs.EXPERIMENT_PRESETS[preset]

    specs: List[moa_designs.DesignSpec] = []
    for name in names:
        spec = moa_designs.resolve_design(name, extra=extra)
        if agentic and not spec.is_agentic():
            sys.exit(f"Design {spec.name!r} is single-turn, not agentic. Use `run` instead of `run-agentic`.")
        if not agentic and spec.is_agentic():
            sys.exit(f"Design {spec.name!r} is agentic. Use `run-agentic` instead of `run`.")
        spec.validate_policy()
        specs.append(spec)
    return specs


# ---------------------------------------------------------------------------
# Track A: Single-turn programming benchmark runner
# ---------------------------------------------------------------------------
async def _eval_single_design(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    sem: asyncio.Semaphore,
    cache: Optional[moa_designs.DraftCache],
) -> dict:
    async def one(task: dict) -> dict:
        msgs = datasets.build_task_messages(task)
        async with sem:
            t0 = time.perf_counter()
            error = ""
            raw = ""
            meta: dict = {}
            with providers.session_scope(f"code-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=220.0,
                    )
                except Exception as e:  # noqa: BLE001
                    error = f"{type(e).__name__}: {e}"
            latency = round(time.perf_counter() - t0, 2)

        if error:
            ev = {"passed": False, "error": error, "code": ""}
        else:
            ev = await asyncio.to_thread(sandbox.evaluate_task, raw, task)
        mark = "." if ev.get("passed") else ("E" if error else "x")
        print(mark, end="", flush=True)
        return {
            "task_id": task["task_id"],
            "difficulty": task.get("difficulty", "standard"),
            "passed": bool(ev.get("passed")),
            "base_passed": ev.get("base_passed"),
            "plus_passed": ev.get("plus_passed"),
            "error": ev.get("error") or error,
            "latency_s": latency,
            "meta": meta,
            "usage": usage,
            "code": ev.get("code", ""),
        }

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    print(" ", end="", flush=True)
    n = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    pass_rate = round(100.0 * passed / n, 2) if n else 0.0
    by_diff: Dict[str, str] = {}
    for d in sorted({r["difficulty"] for r in per_task}):
        sub = [r for r in per_task if r["difficulty"] == d]
        p_sub = sum(1 for r in sub if r["passed"])
        by_diff[d] = f"{p_sub}/{len(sub)} ({100.0 * p_sub / len(sub):.0f}%)"
    escalated = [r["meta"].get("escalated") for r in per_task if "escalated" in (r.get("meta") or {})]
    esc_rate = round(100.0 * sum(1 for x in escalated if x) / len(escalated), 1) if escalated else None

    return {
        "name": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "models": spec.referenced_models(),
        "uses_jev": spec.uses_jev(),
        "passed": passed,
        "total": n,
        "pass_rate": pass_rate,
        "by_difficulty": by_diff,
        "mean_latency": round(statistics.mean(r["latency_s"] for r in per_task), 2) if per_task else 0.0,
        "errors": sum(1 for r in per_task if r.get("error") and not r["passed"]),
        "escalation_rate_pct": esc_rate,
        "usage": _sum_usage([r["usage"] for r in per_task]),
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# Track B: Agentic tool-calling benchmark runner
# ---------------------------------------------------------------------------
async def _eval_agentic_design(
    spec: moa_designs.DesignSpec,
    tasks: List[dict],
    sem: asyncio.Semaphore,
    max_turns: int,
) -> dict:
    async def one(task: dict) -> dict:
        async with sem:
            res = await agentic_runner.run_agentic_task(spec, task, max_turns=max_turns)
            mark = "." if res.get("passed") else ("E" if res.get("error") else "x")
            print(mark, end="", flush=True)
            return res

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    print(" ", end="", flush=True)
    n = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    pass_rate = round(100.0 * passed / n, 2) if n else 0.0
    by_diff: Dict[str, str] = {}
    for d in sorted({r["difficulty"] for r in per_task}):
        sub = [r for r in per_task if r["difficulty"] == d]
        p_sub = sum(1 for r in sub if r["passed"])
        by_diff[d] = f"{p_sub}/{len(sub)} ({100.0 * p_sub / len(sub):.0f}%)"

    return {
        "name": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "models": spec.referenced_models(),
        "uses_jev": spec.uses_jev(),
        "passed": passed,
        "total": n,
        "pass_rate": pass_rate,
        "by_difficulty": by_diff,
        "mean_latency": round(statistics.mean(r["latency_s"] for r in per_task), 2) if per_task else 0.0,
        "mean_turns": round(statistics.mean(r["turns"] for r in per_task), 2) if per_task else 0.0,
        "jev_approved": sum(r["jev_approved"] for r in per_task),
        "jev_rejected": sum(r["jev_rejected"] for r in per_task),
        "llm_approved": sum(r["llm_approved"] for r in per_task),
        "llm_rejected": sum(r["llm_rejected"] for r in per_task),
        "errors": sum(1 for r in per_task if r.get("error")),
        "usage": _sum_usage([r["usage"] for r in per_task]),
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# Reporting & saving
# ---------------------------------------------------------------------------
def _build_leaderboard_rows(summary: dict, *, agentic: bool) -> List[List[str]]:
    if agentic:
        rows = [[
            "#", "design", "pass@1", "solved", "Δ best base", "fix/brk",
            "turns", "Jev ok/rej", "OpenCode tok", "MiniMax tok", "lat(s)",
        ]]
        for i, r in enumerate(summary["results"], 1):
            u = r["usage"]
            rows.append([
                str(i),
                r["name"],
                f"{r['pass_rate']:.1f}%",
                f"{r['passed']}/{r['total']}",
                _fmt_delta(r["delta_vs_best_baseline"]),
                f"+{r['vs_best_fixed']}/-{r['vs_best_broke']}",
                f"{r.get('mean_turns', 0):.1f}",
                f"{r.get('jev_approved', 0)}/{r.get('jev_rejected', 0)}",
                _fmt_tok(u["opencode_tokens"]),
                _fmt_tok(u["minimax_tokens"]),
                f"{r['mean_latency']:.1f}",
            ])
        return rows

    rows = [[
        "#", "design", "pass@1", "solved", "Δ best base", "fix/brk",
        "OpenCode tok", "MiniMax tok", "Jev calls", "lat(s)",
    ]]
    for i, r in enumerate(summary["results"], 1):
        u = r["usage"]
        rows.append([
            str(i),
            r["name"],
            f"{r['pass_rate']:.1f}%",
            f"{r['passed']}/{r['total']}",
            _fmt_delta(r["delta_vs_best_baseline"]),
            f"+{r['vs_best_fixed']}/-{r['vs_best_broke']}",
            _fmt_tok(u["opencode_tokens"]),
            _fmt_tok(u["minimax_tokens"]),
            str(u["jev_calls"]),
            f"{r['mean_latency']:.1f}",
        ])
    return rows


def save_report(
    summary: dict,
    *,
    suite: str,
    elapsed: float,
    out_dir: str,
    agentic: bool,
    export_bcb_samples: bool = False,
) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    prefix = "agent_bench" if agentic else f"code_bench_{suite.replace('+', 'plus')}"
    rows = _build_leaderboard_rows(summary, agentic=agentic)

    print("\n" + "=" * 96)
    title = f"AGENTIC CODING LEADERBOARD ({elapsed}s)" if agentic else f"PROGRAMMING LEADERBOARD — {suite} ({elapsed}s)"
    print(title)
    if summary.get("best_baseline_name"):
        print(
            f"Best single-model baseline: {summary['best_baseline_name']} "
            f"({summary['best_baseline_pass_rate']:.1f}% pass@1; "
            f"mean baseline: {summary['mean_baseline_pass_rate']:.1f}%)"
        )
    print("=" * 96)
    print(_fmt_table(rows))

    # Print per-difficulty summary if multiple difficulty tiers exist
    diffs = sorted({d for r in summary["results"] for d in (r.get("by_difficulty") or {})})
    if len(diffs) > 1:
        print("\nPer-difficulty breakdown:")
        drows = [["design", *diffs]]
        for r in summary["results"]:
            drows.append([r["name"], *[r["by_difficulty"].get(d, "-") for d in diffs]])
        print(_fmt_table(drows))

    # Strip full code bodies from the compact summary JSON? Keep them for reproducibility!
    json_path = os.path.join(out_dir, f"{prefix}_{ts}.json")
    payload = {
        "suite": suite,
        "agentic": agentic,
        "timestamp": ts,
        "elapsed_s": elapsed,
        **summary,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(out_dir, f"{prefix}_{ts}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        if summary.get("best_baseline_name"):
            f.write(
                f"- **Best single-model baseline:** `{summary['best_baseline_name']}` "
                f"({summary['best_baseline_pass_rate']:.1f}% pass@1)\n"
            )
            f.write(f"- **Mean baseline:** {summary['mean_baseline_pass_rate']:.1f}% pass@1\n")
        f.write(f"- **Elapsed:** {elapsed}s\n\n")
        f.write("| " + " | ".join(rows[0]) + " |\n")
        f.write("|" + "|".join("---" for _ in rows[0]) + "|\n")
        for row in rows[1:]:
            f.write("| " + " | ".join(row) + " |\n")
        if len(diffs) > 1:
            f.write("\n## Per-difficulty breakdown\n\n")
            f.write("| design | " + " | ".join(diffs) + " |\n")
            f.write("|---|" + "|".join("---" for _ in diffs) + "|\n")
            for r in summary["results"]:
                f.write("| " + r["name"] + " | " + " | ".join(r["by_difficulty"].get(d, "-") for d in diffs) + " |\n")

    if export_bcb_samples and suite == "bigcodebench-hard":
        bcb_dir = os.path.join(out_dir, f"bcb_samples_{ts}")
        os.makedirs(bcb_dir, exist_ok=True)
        for r in summary["results"]:
            safe = r["name"].replace(":", "_").replace("/", "_")
            sp = os.path.join(bcb_dir, f"{safe}.jsonl")
            with open(sp, "w", encoding="utf-8") as sf:
                for t in r["per_task"]:
                    sf.write(json.dumps({"task_id": t["task_id"], "solution": t.get("code", "")}) + "\n")
        print(f"\nExported BigCodeBench sample JSONLs to: {os.path.relpath(bcb_dir, HERE)}")

    print(f"\nSaved: {os.path.relpath(json_path, HERE)}  and  {os.path.relpath(md_path, HERE)}")
    return json_path, md_path


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
async def cmd_list_models(_args):
    print("Configured models & OpenCode Go token-burn policy:")
    rows = [["key", "provider", "upstream_id", "policy"]]
    for key, (prov, mid) in providers.MODELS.items():
        blocked = providers.is_opencode_blocked(key)
        status = "BLOCKED (token burn)" if blocked else "ALLOWED"
        rows.append([key, prov, mid, status])
    print(_fmt_table(rows))

    print("\nCredentials check:")
    print(f"  MINIMAX_API_KEY:  {'SET' if providers.PROVIDERS['minimax']['token'] else 'MISSING'}")
    print(f"  OPENCODE_API_KEY: {'SET' if providers.PROVIDERS['opencode']['token'] else 'MISSING'}")
    print(f"  TYPESAFE_API_KEY: {'SET' if os.getenv('TYPESAFE_API_KEY', '').strip() else 'MISSING'}")

    if providers.PROVIDERS["opencode"]["token"]:
        print("\nLive OpenCode Go catalog (/zen/go/v1/models):")
        ids = await providers.list_provider_models("opencode")
        allowed = [i for i in ids if not providers.is_opencode_blocked(i, i)]
        blocked = [i for i in ids if providers.is_opencode_blocked(i, i)]
        print("  ALLOWED:", ", ".join(allowed) if allowed else "(none)")
        print("  BLOCKED:", ", ".join(blocked) if blocked else "(none)")


def cmd_list_designs(_args):
    print("=== Single-Turn Designs (Track A) ===")
    rows = [["name", "kind", "jev", "models", "description"]]
    for s in moa_designs.DESIGNS.values():
        if not s.is_agentic():
            rows.append([s.name, s.kind, "yes" if s.uses_jev() else "no", ",".join(s.referenced_models()), s.description])
    print(_fmt_table(rows))

    print("\n=== Agentic Tool-Calling Designs (Track B) ===")
    arows = [["name", "kind", "jev", "models", "description"]]
    for s in moa_designs.DESIGNS.values():
        if s.is_agentic():
            arows.append([s.name, s.kind, "yes" if s.uses_jev() else "no", ",".join(s.referenced_models()), s.description])
    print(_fmt_table(arows))

    print("\n=== Experiment Presets ===")
    for pname, members in moa_designs.EXPERIMENT_PRESETS.items():
        print(f"  {pname:22s}: {', '.join(members)}")


def cmd_plan(args):
    agentic = args.agentic
    specs = _resolve_selected_designs(args, agentic=agentic)
    diffs = [d.strip() for d in args.difficulty.split(",") if d.strip()] if args.difficulty else None
    if agentic:
        tasks = agentic_tasks.load_agentic_tasks(difficulties=diffs, limit=args.limit)
        suite_label = "agentic-multi-file"
    else:
        tasks = datasets.load_suite(
            args.suite,
            difficulties=diffs,
            limit=args.limit,
            seed=args.seed,
            lcb_release=args.lcb_release,
            bcb_stdlib_only=not args.bcb_all,
        )
        suite_label = args.suite

    diff_counts: Dict[str, int] = {}
    for t in tasks:
        d = t.get("difficulty", "standard")
        diff_counts[d] = diff_counts.get(d, 0) + 1

    print(f"\nExperiment Plan — suite={suite_label}, tasks={len(tasks)} ({diff_counts}), policy=ENFORCED")
    print("-" * 92)
    rows = [["design", "kind", "jev", "models", "est calls/task"]]
    for s in specs:
        if s.kind == "single":
            est = "1"
        elif s.kind in ("classic_essay", "classic_code"):
            n_p = len(s.params.get("proposers", []))
            layers = int(s.params.get("layers", 1))
            est = f"{n_p * layers + 1} ({n_p} cached)"
        elif s.kind == "three_outcome_code":
            n_p = 1 + len(s.params.get("others", []))
            est = f"{n_p + 1} ({n_p} cached)"
        elif s.kind == "jev_select":
            n_p = len(s.params.get("proposers", []))
            est = f"{n_p} LLM (cached) + 1 Jev"
        elif s.kind == "jev_top2_agg":
            n_p = len(s.params.get("proposers", []))
            est = f"{n_p + 1} LLM + 1 Jev"
        elif s.kind == "jev_escalate":
            est = "1 LLM + 1 Jev (3-4 on escalate)"
        elif s.kind == "critique_refine":
            est = "2-3 LLM"
        else:
            est = f"<= {args.max_turns} agent turns"
        rows.append([s.name, s.kind, "yes" if s.uses_jev() else "no", ", ".join(s.referenced_models()), est])
    print(_fmt_table(rows))
    print("-" * 92)
    print("Policy check: ALL designs verified (no Argon, Kimi, or GLM-4/5.4 on OpenCode Go).\n")


async def cmd_run(args):
    specs = _resolve_selected_designs(args, agentic=False)
    diffs = [d.strip() for d in args.difficulty.split(",") if d.strip()] if args.difficulty else None
    tasks = datasets.load_suite(
        args.suite,
        difficulties=diffs,
        limit=args.limit,
        seed=args.seed,
        lcb_release=args.lcb_release,
        bcb_stdlib_only=not args.bcb_all,
    )
    if not tasks:
        sys.exit("No tasks matched the selected suite/difficulty filter.")

    cache = moa_designs.DraftCache(args.cache_path, enabled=not args.no_cache)
    sem = asyncio.Semaphore(args.concurrency)
    print(f"Running suite={args.suite} ({len(tasks)} tasks) across {len(specs)} designs "
          f"(concurrency={args.concurrency}, draft_cache={'on' if cache.enabled else 'off'}) ...\n")

    t0 = time.perf_counter()
    results: List[dict] = []
    for i, spec in enumerate(specs, 1):
        r = await _eval_single_design(spec, tasks, sem, cache)
        results.append(r)
        u = r["usage"]
        esc = f" esc={r['escalation_rate_pct']}%" if r.get("escalation_rate_pct") is not None else ""
        print(
            f"[{i}/{len(specs)}] {r['name']:28s} pass@1={r['pass_rate']:5.1f}% "
            f"({r['passed']}/{r['total']})  OC={_fmt_tok(u['opencode_tokens']):>6s}  "
            f"MM={_fmt_tok(u['minimax_tokens']):>6s}  Jev={u['jev_calls']:<3d}  "
            f"lat={r['mean_latency']:.1f}s{esc}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    summary = summarize_results(results, agentic=False)
    save_report(
        summary,
        suite=args.suite,
        elapsed=elapsed,
        out_dir=args.out,
        agentic=False,
        export_bcb_samples=args.export_bcb_samples,
    )


async def cmd_run_agentic(args):
    specs = _resolve_selected_designs(args, agentic=True)
    diffs = [d.strip() for d in args.difficulty.split(",") if d.strip()] if args.difficulty else None
    tasks = agentic_tasks.load_agentic_tasks(difficulties=diffs, limit=args.limit)
    if not tasks:
        sys.exit("No agentic tasks matched the selected difficulty filter.")

    sem = asyncio.Semaphore(args.concurrency)
    print(f"Running agentic multi-file suite ({len(tasks)} tasks, max_turns={args.max_turns}) "
          f"across {len(specs)} designs (concurrency={args.concurrency}) ...\n")

    t0 = time.perf_counter()
    results: List[dict] = []
    for i, spec in enumerate(specs, 1):
        r = await _eval_agentic_design(spec, tasks, sem, max_turns=args.max_turns)
        results.append(r)
        u = r["usage"]
        print(
            f"[{i}/{len(specs)}] {r['name']:28s} pass@1={r['pass_rate']:5.1f}% "
            f"({r['passed']}/{r['total']})  turns={r['mean_turns']:.1f}  "
            f"Jev={r['jev_approved']}/{r['jev_rejected']}  "
            f"OC={_fmt_tok(u['opencode_tokens']):>6s}  MM={_fmt_tok(u['minimax_tokens']):>6s}  "
            f"lat={r['mean_latency']:.1f}s",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    summary = summarize_results(results, agentic=True)
    save_report(summary, suite="agentic-multi-file", elapsed=elapsed, out_dir=args.out, agentic=True)


def cmd_compare(args):
    rows = [["run", "suite", "design", "pass@1", "solved", "Δ best base", "OpenCode tok", "MiniMax tok", "Jev"]]
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        run_tag = os.path.basename(path)
        suite = data.get("suite", "?")
        for r in data.get("results", []):
            u = r.get("usage") or {}
            rows.append([
                run_tag,
                suite,
                r["name"],
                f"{r['pass_rate']:.1f}%",
                f"{r['passed']}/{r['total']}",
                _fmt_delta(r.get("delta_vs_best_baseline")),
                _fmt_tok(int(u.get("opencode_tokens", 0))),
                _fmt_tok(int(u.get("minimax_tokens", 0))),
                str(int(u.get("jev_calls", 0))),
            ])
    print(_fmt_table(rows))


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Objective programming benchmark for MoA designs & models.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="show configured/live models and OpenCode Go policy status")
    sub.add_parser("list-designs", help="list available baselines, MoA designs, and presets")

    def add_common(sp, *, default_preset: str):
        sp.add_argument("--preset", default=default_preset, help="named experiment preset")
        sp.add_argument("--designs", default="", help="comma-separated design names (overrides --preset)")
        sp.add_argument("--design-file", default="", dest="design_file", help="JSON file with custom DesignSpecs")
        sp.add_argument("--difficulty", default="", help="comma-separated filter: easy,medium,hard")
        sp.add_argument("--limit", type=int, default=None, help="stratified task limit")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--out", default=DEFAULT_OUT)

    sp_plan = sub.add_parser("plan", help="dry-run experiment plan + policy validation (no API calls)")
    sp_plan.add_argument("--suite", choices=datasets.SUITES, default="livecodebench")
    sp_plan.add_argument("--lcb-release", choices=list(datasets.LIVECODEBENCH_URLS), default="v6", dest="lcb_release")
    sp_plan.add_argument("--bcb-all", action="store_true", dest="bcb_all")
    sp_plan.add_argument("--agentic", action="store_true", help="plan Track B agentic tool-calling suite")
    sp_plan.add_argument("--max-turns", type=int, default=12, dest="max_turns")
    add_common(sp_plan, default_preset="default-single")

    sp_run = sub.add_parser("run", help="run Track A single-turn programming benchmark")
    sp_run.add_argument("--suite", choices=datasets.SUITES, default="livecodebench")
    sp_run.add_argument("--lcb-release", choices=list(datasets.LIVECODEBENCH_URLS), default="v6", dest="lcb_release")
    sp_run.add_argument("--bcb-all", action="store_true", dest="bcb_all",
                        help="include all 148 BigCodeBench-Hard tasks (use with --export-bcb-samples)")
    sp_run.add_argument("--export-bcb-samples", action="store_true", dest="export_bcb_samples")
    sp_run.add_argument("--concurrency", type=int, default=3)
    sp_run.add_argument("--no-cache", action="store_true", dest="no_cache")
    sp_run.add_argument("--cache-path", default=DEFAULT_CACHE, dest="cache_path")
    add_common(sp_run, default_preset="default-single")

    sp_ag = sub.add_parser("run-agentic", help="run Track B multi-file agentic tool-calling benchmark")
    sp_ag.add_argument("--max-turns", type=int, default=12, dest="max_turns")
    sp_ag.add_argument("--concurrency", type=int, default=2)
    add_common(sp_ag, default_preset="default-agentic")

    sp_cmp = sub.add_parser("compare", help="merge and compare saved JSON benchmark reports")
    sp_cmp.add_argument("files", nargs="+")

    sp_html = sub.add_parser("html", help="render editorial HTML infographic report from results/*.json")
    sp_html.add_argument("--results-dir", default=DEFAULT_OUT, dest="results_dir")
    sp_html.add_argument("--out", default=os.path.join(DEFAULT_OUT, "report.html"))

    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "list-models":
        asyncio.run(cmd_list_models(args))
    elif args.cmd == "list-designs":
        cmd_list_designs(args)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "run":
        asyncio.run(cmd_run(args))
    elif args.cmd == "run-agentic":
        asyncio.run(cmd_run_agentic(args))
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "html":
        from scripts.render_html_report import render_to_file
        out = render_to_file(args.results_dir, args.out)
        print(f"Saved editorial HTML report: {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
