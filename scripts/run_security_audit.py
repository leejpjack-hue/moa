"""Run the live Tuned Option 1 MoA (and GPT-6 Luna single control) on a full security audit
of this MoA proxy server codebase, strictly excluding `.env` secrets and enforcing OpenCode Go policy.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["MOA_ENFORCE_OPENCODE_POLICY"] = "1"
os.environ.setdefault("MOA_BENCH_CALL_TIMEOUT", "180")

import config
import moa_designs
import providers

AUDIT_FILES = [
    "server.py",
    "config.py",
    "providers.py",
    "moa.py",
    "moa_designs.py",
    "requirements.txt",
    ".env.example",
]
CACHE_PATH = os.path.join(ROOT, ".bench_cache", "security_audit_drafts.json")
RESULTS_DIR = os.path.join(ROOT, "results")


def build_audit_messages() -> List[dict]:
    blocks = []
    for rel in AUDIT_FILES:
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8") as f:
            numbered = "".join(f"{i:4d}: {line}" for i, line in enumerate(f, 1))
        blocks.append(f"=== FILE: {rel} ===\n```python\n{numbered}\n```")

    codebase = "\n\n".join(blocks)
    return [
        {
            "role": "system",
            "content": (
                "You are a principal application security engineer performing a thorough "
                "security audit of an OpenAI-compatible Mixture-of-Agents (MoA) Python/FastAPI proxy server."
            ),
        },
        {
            "role": "user",
            "content": (
                "Inspect the complete server codebase below and list all required security improvements.\n"
                "For each finding, include:\n"
                "1. Severity (Critical / High / Medium / Low)\n"
                "2. Exact file name and line numbers\n"
                "3. Concrete vulnerability / attack scenario grounded strictly in the provided code (no speculation)\n"
                "4. Concrete recommended fix\n\n"
                "Format the answer as a clean, well-structured Markdown security audit report.\n\n"
                + codebase
            ),
        },
    ]


async def main() -> None:
    messages = build_audit_messages()
    prompt_chars = sum(len(m["content"]) for m in messages)
    print(f"Audit prompt size: {prompt_chars:,} chars (~{prompt_chars // 4:,} est. tokens)", flush=True)

    cache = moa_designs.DraftCache(path=CACHE_PATH, enabled=True)

    specs = [
        moa_designs.DesignSpec(
            name="moa:opt1-essay",
            kind="classic_essay",
            description="Option 1 MoA lineup ([gpt-6-luna, glm-5.3-flash-go, deepseek-v4-pro] -> gpt-6-luna) with AGGREGATOR_SYSTEM_PROMPT",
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
            name="moa:opt1-code-default",
            kind="classic_code",
            description="Option 1 MoA exact current .env default (MOA_PROMPT_STYLE=code -> CODE_AGGREGATOR_SYSTEM_PROMPT)",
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
    ]

    for s in specs:
        s.validate_policy()

    outputs: Dict[str, dict] = {}
    for spec in specs:
        print(f"\n==> Running {spec.name} ...", flush=True)
        t0 = time.monotonic()
        err = None
        text = ""
        meta = {}
        with providers.session_scope(f"secaudit-{spec.name}"), providers.usage_scope() as usage:
            try:
                text, meta = await asyncio.wait_for(
                    moa_designs.run_single_turn_design(spec, messages, cache=cache),
                    timeout=300.0,
                )
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
        lat = round(time.monotonic() - t0, 2)
        oc_tok = (usage.get("by_provider") or {}).get("opencode", {}).get("total_tokens", 0)
        print(
            f"  done in {lat:.1f}s | chars={len(text):,} | OC tok={oc_tok:,} | "
            f"cache_hits={meta.get('cache_hits', 0)} | err={err}",
            flush=True,
        )
        outputs[spec.name] = {
            "name": spec.name,
            "kind": spec.kind,
            "description": spec.description,
            "latency_s": lat,
            "usage": usage,
            "meta": meta,
            "error": err,
            "output": text,
        }

    # Also capture cached individual proposer drafts for attribution analysis
    proposer_drafts = {}
    for m in ("gpt-6-luna", "glm-5.3-flash-go", "deepseek-v4-pro"):
        eff_r = "minimal"
        k = moa_designs.DraftCache.make_key(m, messages, 0.5, 16384, eff_r)
        hit = cache.get(k)
        proposer_drafts[m] = {
            "chars": len(hit["text"]) if hit else 0,
            "usage": hit.get("usage") if hit else {},
            "text": hit["text"] if hit else "",
        }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "security_audit_moa_run.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y%m%d-%H%M%S"),
                "files": AUDIT_FILES,
                "prompt_chars": prompt_chars,
                "runs": outputs,
                "proposer_drafts": proposer_drafts,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    file_map = {
        "moa:opt1-essay": "security_audit_moa_opt1.md",
        "moa:opt1-code-default": "security_audit_moa_code_prompt.md",
        "baseline:gpt-6-luna": "security_audit_gpt6_single.md",
    }
    for name, fname in file_map.items():
        p = os.path.join(RESULTS_DIR, fname)
        with open(p, "w", encoding="utf-8") as f:
            f.write(outputs[name]["output"] or f"(error: {outputs[name]['error']})\n")
        print(f"Saved {p}", flush=True)
    print(f"Saved {json_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
