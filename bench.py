"""MOA combination benchmark.

Finds which "(3 proposers) + (1 aggregator)" line-up produces the best answers,
using an LLM judge to score each line-up over a set of questions.

  python bench.py list-models          # what each provider actually serves
  python bench.py plan                  # combinations + call-count estimate (no API calls)
  python bench.py run                   # run the benchmark and print a leaderboard

Common options for `plan` / `run`:
  --combos {distinct,all}   distinct (default): the 3 proposers span the 3 providers
                            (MiniMax + GLM + one opencode), aggregator = another model.
                            all: every 3-proposer / 1-aggregator combo from the pool.
  --pool a,b,c              restrict the candidate model pool (default: all 6)
  --questions N             use only the first N questions
  --judge MODEL             judge model key (default: deepseek-v4-pro)
  --max-combos K            cap (sample) the number of combinations
  --concurrency N           max simultaneous upstream calls (default: 4)
  --max-tokens / --proposer-temp / --agg-temp
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import re
import statistics
import sys
import time
from typing import Dict, List, Optional, Tuple

import config
import moa
import providers

HERE = os.path.dirname(__file__)
QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
DEFAULT_OUT = os.path.join(HERE, "results")

JUDGE_TEMPLATE = """You are a strict, impartial evaluator. Rate the assistant's answer to the question on an integer scale from 1 (very poor) to 10 (excellent).

Prioritize, in order: factual correctness, completeness, sound reasoning, then clarity. Penalize hallucinations and mistakes heavily. Do not reward verbosity.
{ref_block}Respond with ONLY compact JSON, no other text:
{{"score": <int 1-10>, "reason": "<one short sentence>"}}

### QUESTION
{question}

### ANSWER
{answer}
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_questions(limit: Optional[int]) -> List[dict]:
    qs: List[dict] = []
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                qs.append(json.loads(line))
    return qs[:limit] if limit else qs


def build_combos(pool: List[str], mode: str) -> List[Tuple[Tuple[str, ...], str]]:
    combos: List[Tuple[Tuple[str, ...], str]] = []
    for proposers in itertools.combinations(pool, 3):
        if mode == "distinct":
            if len({providers.provider_of(p) for p in proposers}) < 3:
                continue  # proposers must come from 3 different providers ("3 API")
        for agg in pool:
            if agg not in proposers:
                combos.append((proposers, agg))
    return combos


def parse_score(raw: str) -> Tuple[int, str]:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = int(round(float(obj.get("score"))))
            return max(1, min(10, score)), str(obj.get("reason", ""))[:200]
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r"\b(10|[1-9])\b", raw)
    if m:
        return int(m.group(1)), raw.strip()[:200]
    return 0, "unparseable judge output"


def combo_label(proposers: Tuple[str, ...], aggregator: str) -> str:
    return f"[{' + '.join(proposers)}]  =>  {aggregator}"


def estimate(combos, n_q) -> dict:
    proposer_models = sorted({m for c, _ in combos for m in c})
    proposer_calls = len(proposer_models) * n_q
    agg_calls = len(combos) * n_q
    judge_calls = len(combos) * n_q
    return {
        "combos": len(combos),
        "questions": n_q,
        "proposer_calls": proposer_calls,
        "aggregator_calls": agg_calls,
        "judge_calls": judge_calls,
        "total_calls": proposer_calls + agg_calls + judge_calls,
    }


def print_plan(combos, n_q, judge):
    est = estimate(combos, n_q)
    print(f"\nPlan: {est['combos']} combinations x {n_q} questions   (judge: {judge})")
    print("-" * 72)
    for proposers, agg in combos:
        print("  " + combo_label(proposers, agg))
    print("-" * 72)
    print(f"Estimated upstream calls: {est['total_calls']}")
    print(f"  proposer (cached, reused across combos): {est['proposer_calls']}")
    print(f"  aggregator: {est['aggregator_calls']}   judge: {est['judge_calls']}\n")
    return est


# --------------------------------------------------------------------------- #
# Async work
# --------------------------------------------------------------------------- #
async def gather_proposer_cache(models, questions, temp, max_tokens, reasoning, sem) -> Dict[Tuple[str, str], Optional[str]]:
    cache: Dict[Tuple[str, str], Optional[str]] = {}

    async def one(m, q):
        async with sem:
            try:
                cache[(m, q["id"])] = await providers.complete(
                    m, [{"role": "user", "content": q["prompt"]}], temp, max_tokens, reasoning
                )
            except Exception as e:  # noqa: BLE001
                cache[(m, q["id"])] = None
                print(f"  ! proposer {m} failed on {q['id']}: {e}")

    print(f"Generating proposer answers: {len(models)} models x {len(questions)} questions ...")
    await asyncio.gather(*[one(m, q) for m in models for q in questions])
    ok = sum(1 for v in cache.values() if v)
    print(f"  proposer answers ready: {ok}/{len(cache)} succeeded\n")
    return cache


async def judge_answer(judge_model, q, answer, sem) -> Tuple[int, str]:
    ref = q.get("reference")
    ref_block = (
        "A reference answer (ground truth, may be partial) is given — judge correctness against it:\n"
        f"### REFERENCE\n{ref}\n\n"
        if ref else ""
    )
    prompt = JUDGE_TEMPLATE.format(ref_block=ref_block, question=q["prompt"], answer=answer)
    # Scoring judge: thinking OFF so it reliably emits the JSON verdict (this is the
    # eval judge, distinct from the MOA aggregator-judge which thinks hard).
    async with sem:
        raw = await providers.complete(judge_model, [{"role": "user", "content": prompt}], 0.0, 600, "minimal")
    return parse_score(raw)


async def eval_combo(proposers, aggregator, questions, cache, args, sem) -> dict:
    async def one(q):
        proposals = [cache[(m, q["id"])] for m in proposers if cache.get((m, q["id"]))]
        rec: dict = {"qid": q["id"]}
        if not proposals:
            rec.update(score=0, latency=0.0, error="no proposer outputs", reason="", answer=None)
            return rec

        msgs = moa.build_aggregation_messages([{"role": "user", "content": q["prompt"]}], proposals)
        async with sem:
            t0 = time.perf_counter()
            try:
                answer = await providers.complete(aggregator, msgs, args.agg_temp, args.agg_max_tokens, args.agg_reasoning)
                latency = round(time.perf_counter() - t0, 2)
            except Exception as e:  # noqa: BLE001
                rec.update(score=0, latency=round(time.perf_counter() - t0, 2),
                           error=f"aggregator: {e}", reason="", answer=None)
                return rec
        try:
            score, reason = await judge_answer(args.judge, q, answer, sem)
        except Exception as e:  # noqa: BLE001
            score, reason = 0, f"judge error: {e}"
        rec.update(score=score, latency=latency, error=None, reason=reason, answer=answer)
        return rec

    per_q = await asyncio.gather(*[one(q) for q in questions])
    scores = [r["score"] for r in per_q]
    lats = [r["latency"] for r in per_q if r.get("latency")]
    return {
        "proposers": list(proposers),
        "aggregator": aggregator,
        "mean_score": round(statistics.mean(scores), 2) if scores else 0.0,
        "min_score": min(scores) if scores else 0,
        "mean_latency": round(statistics.mean(lats), 2) if lats else 0.0,
        "fails": sum(1 for r in per_q if r.get("error")),
        "per_q": per_q,
    }


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
async def cmd_list_models(_args):
    print("Configured models (logical key -> provider / upstream id):")
    for key, (prov, mid) in providers.MODELS.items():
        print(f"  {key:18s} {prov:9s} {mid}")
    print("\nLive catalog from each OpenAI-protocol provider (/v1/models):")
    for prov in ("zai", "opencode"):
        ids = await providers.list_provider_models(prov)
        shown = ", ".join(ids[:40]) if ids else "(none / not supported)"
        print(f"  {prov}: {shown}")
    print("  minimax: Anthropic protocol — no list endpoint; using", providers.MODELS["minimax-m3"][1])


def cmd_plan(args):
    questions = load_questions(args.questions)
    pool = args.pool.split(",") if args.pool else list(providers.MODELS)
    combos = build_combos(pool, args.combos)
    if args.max_combos:
        combos = combos[: args.max_combos]
    print_plan(combos, len(questions), args.judge)


async def cmd_run(args):
    questions = load_questions(args.questions)
    pool = [p.strip() for p in args.pool.split(",")] if args.pool else list(providers.MODELS)
    combos = build_combos(pool, args.combos)
    if args.max_combos:
        combos = combos[: args.max_combos]
    if not combos:
        sys.exit("No combinations to run (need >= 4 models in the pool).")

    print_plan(combos, len(questions), args.judge)
    sem = asyncio.Semaphore(args.concurrency)
    t_start = time.perf_counter()

    proposer_models = sorted({m for c, _ in combos for m in c})
    cache = await gather_proposer_cache(
        proposer_models, questions, args.proposer_temp,
        args.proposer_max_tokens, args.proposer_reasoning, sem,
    )

    results = []
    for i, (proposers, agg) in enumerate(combos, 1):
        r = await eval_combo(proposers, agg, questions, cache, args, sem)
        results.append(r)
        print(f"[{i}/{len(combos)}] {combo_label(proposers, agg):60s} "
              f"score={r['mean_score']:.2f} lat={r['mean_latency']:.1f}s fails={r['fails']}")

    results.sort(key=lambda r: (-r["mean_score"], r["mean_latency"]))
    elapsed = round(time.perf_counter() - t_start, 1)
    save_and_report(results, args, len(questions), elapsed)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _leaderboard_rows(results) -> List[List[str]]:
    rows = [["#", "proposers", "aggregator", "score", "min", "latency(s)", "fails"]]
    for i, r in enumerate(results, 1):
        rows.append([
            str(i),
            " + ".join(r["proposers"]),
            r["aggregator"],
            f"{r['mean_score']:.2f}",
            str(r["min_score"]),
            f"{r['mean_latency']:.1f}",
            str(r["fails"]),
        ])
    return rows


def _fmt_table(rows: List[List[str]]) -> str:
    widths = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
    out = []
    for ri, row in enumerate(rows):
        out.append("  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)))
        if ri == 0:
            out.append("  ".join("-" * widths[c] for c in range(len(row))))
    return "\n".join(out)


def save_and_report(results, args, n_q, elapsed):
    os.makedirs(args.out, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    rows = _leaderboard_rows(results)

    print("\n" + "=" * 72)
    print(f"LEADERBOARD  ({len(results)} combinations, {n_q} questions, {elapsed}s, judge={args.judge})")
    print("=" * 72)
    print(_fmt_table(rows))

    if results:
        best = results[0]
        print("\nBest combination:")
        print(f"  MOA_PROPOSERS={','.join(best['proposers'])}")
        print(f"  MOA_AGGREGATOR={best['aggregator']}")
        print("  (copy these into .env to use the winner in the proxy)")

    json_path = os.path.join(args.out, f"results_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "judge": args.judge, "questions": n_q, "combos": args.combos,
            "elapsed_s": elapsed, "results": results,
        }, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(args.out, f"leaderboard_{ts}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# MOA combination leaderboard\n\n")
        f.write(f"- judge: `{args.judge}` · questions: {n_q} · mode: {args.combos} · {elapsed}s\n\n")
        f.write("| " + " | ".join(rows[0]) + " |\n")
        f.write("|" + "|".join("---" for _ in rows[0]) + "|\n")
        for row in rows[1:]:
            f.write("| " + " | ".join(row) + " |\n")

    print(f"\nSaved: {os.path.relpath(json_path, HERE)}  and  {os.path.relpath(md_path, HERE)}")


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark MOA proposer/aggregator combinations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="show configured + live-available models")

    def add_common(sp):
        sp.add_argument("--combos", choices=["distinct", "all"], default="distinct")
        sp.add_argument("--pool", default="", help="comma-separated model keys (default: all)")
        sp.add_argument("--questions", type=int, default=None)
        sp.add_argument("--judge", default="deepseek-v4-pro")
        sp.add_argument("--max-combos", type=int, default=None, dest="max_combos")
        sp.add_argument("--concurrency", type=int, default=4)
        sp.add_argument("--proposer-temp", type=float, default=config.PROPOSER_TEMPERATURE, dest="proposer_temp")
        sp.add_argument("--agg-temp", type=float, default=config.AGGREGATOR_TEMPERATURE, dest="agg_temp")
        sp.add_argument("--proposer-max-tokens", type=int, default=config.PROPOSER_MAX_TOKENS, dest="proposer_max_tokens")
        sp.add_argument("--agg-max-tokens", type=int, default=config.AGGREGATOR_MAX_TOKENS, dest="agg_max_tokens")
        sp.add_argument("--proposer-reasoning", default=config.PROPOSER_REASONING, dest="proposer_reasoning",
                        help="panel thinking: minimal/low (off) or medium/high (on)")
        sp.add_argument("--agg-reasoning", default=config.AGGREGATOR_REASONING, dest="agg_reasoning",
                        help="judge thinking: minimal/low (off) or medium/high (on)")
        sp.add_argument("--out", default=DEFAULT_OUT)

    add_common(sub.add_parser("plan", help="show combinations + call estimate (no API calls)"))
    add_common(sub.add_parser("run", help="run the benchmark"))
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "list-models":
        asyncio.run(cmd_list_models(args))
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "run":
        asyncio.run(cmd_run(args))


if __name__ == "__main__":
    main()
