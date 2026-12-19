"""Re-run the hardest benchmark suites (Original 8 LCB v6 HARD + 3 Ladder L4 ARC Div 1)
using the new DeepSeek V4.1 Flash 1214 (2026-12-14) and TypeSafe Jev 1.16.0 (2026-12-16)
and compare directly against the original Dec 9-10 benchmark baselines.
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
os.environ.setdefault("MOA_BENCH_CALL_TIMEOUT", "150")

import moa_designs
import providers
from benchmarks import datasets, sandbox
from code_bench import _sum_usage

ORIG_HARD_JSON = os.path.join(ROOT, "results", "code_bench_livecodebench_20261209-154352.json")
ORIG_LADDER_JSON = os.path.join(ROOT, "results", "ladder_5level_20261210-092529.json")
LCB_COMPACT = os.path.join(ROOT, ".bench_cache", "lcb_v6_compact.jsonl")
LADDER_CACHE = os.path.join(ROOT, ".bench_cache", "ladder_15.json")
FRESH_DRAFT_CACHE = os.path.join(ROOT, ".bench_cache", "new_ds1214_jev116_drafts.json")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_hardest_tasks() -> tuple[List[dict], List[str], List[str]]:
    orig_hard = json.load(open(ORIG_HARD_JSON, encoding="utf-8"))
    hard8_ids = [t["task_id"] for t in orig_hard["results"][0]["per_task"]]

    lcb_by_id: Dict[str, dict] = {}
    with open(LCB_COMPACT, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                lcb_by_id[row["task_id"]] = row

    hard8_tasks = []
    for tid in hard8_ids:
        t = dict(lcb_by_id[tid])
        t["bucket"] = "lcb_hard_8"
        hard8_tasks.append(t)

    ladder_tasks = json.load(open(LADDER_CACHE, encoding="utf-8"))
    arc3_tasks = []
    for t in ladder_tasks:
        if t.get("level") == "L4":
            tc = dict(t)
            tc["bucket"] = "arc_l4_3"
            arc3_tasks.append(tc)
    arc3_ids = [t["task_id"] for t in arc3_tasks]
    return hard8_tasks + arc3_tasks, hard8_ids, arc3_ids


def build_specs() -> List[moa_designs.DesignSpec]:
    specs = [
        # 1-2. New DeepSeek V4.1 Flash 1214 solo baselines (minimal vs high reasoning)
        moa_designs.DesignSpec(
            name="new:ds-v4.1-flash-1214@min",
            kind="single",
            description="Single baseline: NEW DeepSeek V4.1 Flash 1214 (minimal reasoning)",
            params={"model": "deepseek-v4.1-flash", "reasoning": "minimal", "temperature": 0.2, "max_tokens": 12288},
        ),
        moa_designs.DesignSpec(
            name="new:ds-v4.1-flash-1214@high",
            kind="single",
            description="Single baseline: NEW DeepSeek V4.1 Flash 1214 (high reasoning)",
            params={"model": "deepseek-v4.1-flash", "reasoning": "high", "temperature": 0.2, "max_tokens": 16384},
        ),
        # 3-4. Option 1 MoA upgraded with DeepSeek 1214 (replacing old deepseek-v4-pro)
        moa_designs.DesignSpec(
            name="new:opt1-moa-ds1214",
            kind="classic_code",
            description="Option 1 MoA (DS 1214 drop-in): [GPT-6, GLM-5.3-Flash, DS-V4.1-Flash-1214] (min) -> GPT-6 (med)",
            params={
                "proposers": ["gpt-6-luna", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "aggregator": "gpt-6-luna",
                "proposer_reasoning": "minimal",
                "proposer_temp": 0.2,
                "proposer_max_tokens": 12288,
                "agg_reasoning": "medium",
                "agg_temp": 0.2,
                "agg_max_tokens": 16384,
                "layers": 1,
            },
        ),
        moa_designs.DesignSpec(
            name="new:opt1-moa-ds1214-hi",
            kind="classic_code",
            description="Option 1 MoA (DS 1214 high): [GPT-6@min, GLM-5.3-Flash@min, DS-V4.1-Flash-1214@high] -> GPT-6 (med)",
            params={
                "proposers": ["gpt-6-luna", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "per_model_reasoning": {
                    "gpt-6-luna": "minimal",
                    "glm-5.3-flash-go": "minimal",
                    "deepseek-v4.1-flash": "high",
                },
                "aggregator": "gpt-6-luna",
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "agg_reasoning": "medium",
                "agg_temp": 0.2,
                "agg_max_tokens": 16384,
                "layers": 1,
            },
        ),
        # 5-6. Pure controlled Jev 1.16.0 vs Jev 1.14.0 head-to-head on identical 4-model pool
        moa_designs.DesignSpec(
            name="new:jev116-select",
            kind="jev_select",
            description="NEW Jev 1.16.0 selector over [GPT-6@med, Qwen4@med, GLM-5.3-Flash@med, DS-1214@high] (0 agg tok)",
            params={
                "proposers": ["gpt-6-luna", "qwen4-max", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "qwen4-max": "medium",
                    "glm-5.3-flash-go": "medium",
                    "deepseek-v4.1-flash": "high",
                },
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "jev_model": "jev-1.16.0",
            },
        ),
        moa_designs.DesignSpec(
            name="ctrl:jev114-select",
            kind="jev_select",
            description="OLD Jev 1.14.0 control selector over the EXACT same 4 cached candidates",
            params={
                "proposers": ["gpt-6-luna", "qwen4-max", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "qwen4-max": "medium",
                    "glm-5.3-flash-go": "medium",
                    "deepseek-v4.1-flash": "high",
                },
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "jev_model": "jev-1.14.0",
            },
        ),
        # 7-8. NEW Jev 1.16.0 Top-2 + Aggregator (GPT-6 agg vs NEW DS 1214 agg)
        moa_designs.DesignSpec(
            name="new:jev116-top2-gpt6",
            kind="jev_top2_agg",
            description="NEW Jev 1.16.0 top-2 from [GPT-6, Qwen4, GLM-5.3-Flash, DS-1214@high] -> GPT-6 (med)",
            params={
                "proposers": ["gpt-6-luna", "qwen4-max", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "qwen4-max": "medium",
                    "glm-5.3-flash-go": "medium",
                    "deepseek-v4.1-flash": "high",
                },
                "aggregator": "gpt-6-luna",
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "agg_reasoning": "medium",
                "agg_temp": 0.2,
                "agg_max_tokens": 16384,
                "jev_model": "jev-1.16.0",
            },
        ),
        moa_designs.DesignSpec(
            name="new:jev116-top2-ds1214",
            kind="jev_top2_agg",
            description="NEW Jev 1.16.0 top-2 from [GPT-6, Qwen4, GLM-5.3-Flash, DS-1214@high] -> NEW DS-1214 (high)",
            params={
                "proposers": ["gpt-6-luna", "qwen4-max", "glm-5.3-flash-go", "deepseek-v4.1-flash"],
                "per_model_reasoning": {
                    "gpt-6-luna": "medium",
                    "qwen4-max": "medium",
                    "glm-5.3-flash-go": "medium",
                    "deepseek-v4.1-flash": "high",
                },
                "aggregator": "deepseek-v4.1-flash",
                "proposer_temp": 0.2,
                "proposer_max_tokens": 16384,
                "agg_reasoning": "high",
                "agg_temp": 0.2,
                "agg_max_tokens": 16384,
                "jev_model": "jev-1.16.0",
            },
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
    print(f"\n==> Running {spec.name} ({len(tasks)} hard tasks) ...", flush=True)

    async def one(task: dict) -> dict:
        async with sem:
            msgs = datasets.build_task_messages(task)
            t0 = time.monotonic()
            err = None
            raw = ""
            meta: Dict[str, Any] = {}
            with providers.session_scope(f"newdsjev-{spec.name}-{task['task_id']}"), providers.usage_scope() as usage:
                try:
                    raw, meta = await asyncio.wait_for(
                        moa_designs.run_single_turn_design(spec, msgs, cache=cache),
                        timeout=260.0,
                    )
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
            lat = round(time.monotonic() - t0, 2)

        if err and not raw:
            ev = {"passed": False, "error": err, "code": ""}
        else:
            ev = await asyncio.to_thread(sandbox.evaluate_task, raw, task)
        mark = "PASS" if ev.get("passed") else ("ERR " if err else "FAIL")
        oc = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        sel = f" picked={meta['jev_selected']}" if meta.get("jev_selected") else ""
        print(
            f"  [{task['bucket']:10s}] {task['task_id']:10s} -> {mark} "
            f"({lat:5.1f}s, OC={oc:6d}{sel})"
            + (f" | {str(ev.get('error') or err)[:68]}" if not ev.get("passed") else ""),
            flush=True,
        )
        return {
            "task_id": task["task_id"],
            "bucket": task["bucket"],
            "passed": bool(ev.get("passed")),
            "error": ev.get("error") or err,
            "latency_s": lat,
            "meta": meta,
            "usage": usage,
            "code": ev.get("code", ""),
        }

    per_task = await asyncio.gather(*[one(t) for t in tasks])
    h8 = [r for r in per_task if r["bucket"] == "lcb_hard_8"]
    a3 = [r for r in per_task if r["bucket"] == "arc_l4_3"]
    p_tot = sum(1 for r in per_task if r["passed"])
    p_h8 = sum(1 for r in h8 if r["passed"])
    p_a3 = sum(1 for r in a3 if r["passed"])
    usage_tot = _sum_usage([r["usage"] for r in per_task])
    usage_h8 = _sum_usage([r["usage"] for r in h8])
    usage_a3 = _sum_usage([r["usage"] for r in a3])
    mean_lat = round(statistics.mean(r["latency_s"] for r in per_task), 2)
    h8_lat = round(statistics.mean(r["latency_s"] for r in h8), 2)
    a3_lat = round(statistics.mean(r["latency_s"] for r in a3), 2)

    print(
        f"==> {spec.name}: TOTAL {p_tot}/{len(per_task)} ({100*p_tot/len(per_task):.1f}%) | "
        f"LCB-HARD8 {p_h8}/8 ({100*p_h8/8:.1f}%) | ARC-L4 {p_a3}/3 ({100*p_a3/3:.1f}%) | "
        f"OC={usage_tot['opencode_tokens']:,} | lat={mean_lat:.1f}s",
        flush=True,
    )
    return {
        "name": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "models": spec.referenced_models(),
        "jev_model": spec.params.get("jev_model"),
        "passed": p_tot,
        "total": len(per_task),
        "pass_rate": round(100.0 * p_tot / len(per_task), 2),
        "lcb_hard_8": {"passed": p_h8, "total": 8, "pass_rate": round(100.0 * p_h8 / 8, 2), "opencode_tokens": usage_h8["opencode_tokens"], "mean_latency": h8_lat},
        "arc_l4_3": {"passed": p_a3, "total": 3, "pass_rate": round(100.0 * p_a3 / 3, 2), "opencode_tokens": usage_a3["opencode_tokens"], "mean_latency": a3_lat},
        "mean_latency": mean_lat,
        "usage": usage_tot,
        "per_task": per_task,
    }


def build_comparison_md(results: List[dict], hard8_ids: List[str], arc3_ids: List[str]) -> str:
    orig_hard = json.load(open(ORIG_HARD_JSON, encoding="utf-8"))
    orig_ladder = json.load(open(ORIG_LADDER_JSON, encoding="utf-8"))
    orig_h_map = {r["name"]: r for r in orig_hard["results"]}
    orig_l_map = {r["name"]: r for r in orig_ladder["results"]}

    lines = [
        "# New DeepSeek V4.1 Flash 1214 & TypeSafe Jev 1.16.0 vs Original Hardest Tests",
        "",
        "- **New DeepSeek:** `deepseek-v4.1-flash` → `DeepSeek V4.1 Flash 1214` (released 2026-12-14, 552B MoE, 100/mo OpenCode Go quota)",
        "- **New Jev:** `jev-1.16.0` / `jev-preview` (released 2026-12-16, 24-mo LTSafe, 50% cheaper input tokens vs `jev-1.14.0`)",
        "- **Original Baselines:** Dec 9 LCB v6 HARD (`20261209-154352`, 8 tasks) & Dec 10 Ladder L4 ARC Div 1 (`20261210-092529`, 3 tasks)",
        "",
        "## Part A — Original LiveCodeBench v6 HARD (Exact Same 8 Tasks)",
        "",
        "| Version | Design | Solved | Pass@1 | OC Tokens | Mean Lat |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for nm in ("hard:classic-code-gpt6", "hard:jev-top2-gpt6", "hard:jev-select", "baseline:qwen4-max", "baseline:gpt-6-luna", "baseline:deepseek-v4-pro"):
        r = orig_h_map[nm]
        lines.append(f"| Original (Dec 9) | `{nm}` | {r['passed']}/8 | {r['pass_rate']:.1f}% | {r['usage']['opencode_tokens']:,} | {r['mean_latency']:.1f}s |")
    for r in sorted(results, key=lambda x: (-x["lcb_hard_8"]["passed"], x["lcb_hard_8"]["opencode_tokens"])):
        h = r["lcb_hard_8"]
        tag = "Control (Jev 1.14)" if r["name"].startswith("ctrl:") else "NEW (Dec 14–16)"
        lines.append(f"| **{tag}** | **`{r['name']}`** | **{h['passed']}/8** | **{h['pass_rate']:.1f}%** | {h['opencode_tokens']:,} | {h['mean_latency']:.1f}s |")

    lines += [
        "",
        "## Part B — Original Ladder L4 Extreme ARC Div 1 (Exact Same 3 Tasks)",
        "",
        "| Version | Design | Solved | Pass@1 | OC Tokens | Mean Lat |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for nm in ("gemini-4-neon:direct", "moa:opt1-tuned", "baseline:gpt-6-luna", "baseline:qwen4-max"):
        r = orig_l_map[nm]
        l4 = r["by_level"]["L4"]
        oc = "0 (Direct)" if nm == "gemini-4-neon:direct" else f"{l4['opencode_tokens']:,}"
        lat = "Direct" if nm == "gemini-4-neon:direct" else f"{l4['mean_latency_s']:.1f}s"
        lines.append(f"| Original (Dec 10) | `{nm}` | {l4['passed']}/3 | {l4['pass_rate']:.1f}% | {oc} | {lat} |")
    for r in sorted(results, key=lambda x: (-x["arc_l4_3"]["passed"], x["arc_l4_3"]["opencode_tokens"])):
        a = r["arc_l4_3"]
        tag = "Control (Jev 1.14)" if r["name"].startswith("ctrl:") else "NEW (Dec 14–16)"
        lines.append(f"| **{tag}** | **`{r['name']}`** | **{a['passed']}/3** | **{a['pass_rate']:.1f}%** | {a['opencode_tokens']:,} | {a['mean_latency']:.1f}s |")

    lines += [
        "",
        "## Combined 11 Hardest Tasks (Per-Task Matrix)",
        "",
        "| Task | " + " | ".join(r["name"] for r in results) + " |",
        "|---|" + "|".join("---:" for _ in results) + "|",
    ]
    for tid in hard8_ids + arc3_ids:
        row = []
        for r in results:
            rec = [t for t in r["per_task"] if t["task_id"] == tid][0]
            row.append("PASS" if rec["passed"] else "FAIL")
        lines.append(f"| `{tid}` | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    tasks, hard8_ids, arc3_ids = load_hardest_tasks()
    specs = build_specs()
    cache = moa_designs.DraftCache(path=FRESH_DRAFT_CACHE, enabled=True)

    results = []
    for spec in specs:
        results.append(await eval_design(spec, tasks, cache, concurrency=4))

    ts = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, f"hardest_new_ds1214_jev116_{ts}.json")
    md_path = os.path.join(RESULTS_DIR, f"hardest_new_ds1214_jev116_{ts}.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": ts,
                "hard8_ids": hard8_ids,
                "arc3_ids": arc3_ids,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    md = build_comparison_md(results, hard8_ids, arc3_ids)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + "=" * 76)
    print(md)
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD:   {md_path}")


if __name__ == "__main__":
    asyncio.run(main())
