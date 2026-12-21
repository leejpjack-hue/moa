"""MOA recipe + proxy settings.

Provider / model / token wiring now lives in `providers.py`. This file is just
the pipeline recipe the proxy runs and a few server settings. All overridable
via `.env`.
"""
import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# --- MOA recipe: benchmark-winning Option 1 (DS V4.1 Flash 1214 + Jev 1.16.0) ---
# Set these to whatever the benchmark (`code_bench.py`) tells you wins.
# Panel (proposers) + judge (aggregator).
_raw_proposers = os.getenv("MOA_PROPOSERS", "gpt-6-luna,glm-5.3-flash-go,deepseek-v4.1-flash")
PROPOSERS = [p.strip() for p in _raw_proposers.split(",") if p.strip()]
AGGREGATOR = os.getenv("MOA_AGGREGATOR", "gpt-6-luna")
_raw_agg_fallbacks = os.getenv("MOA_AGGREGATOR_FALLBACKS", "glm-5.3-flash-go,minimax-m4-oai,minimax-m3-oai")
AGGREGATOR_FALLBACKS = [m.strip() for m in _raw_agg_fallbacks.split(",") if m.strip()]

# Proposer layers before final aggregation (1 = simplest, 2 = extra refinement).
LAYERS = int(os.getenv("MOA_LAYERS", "1"))

PROPOSER_TEMPERATURE = float(os.getenv("MOA_PROPOSER_TEMP", "0.7"))
AGGREGATOR_TEMPERATURE = float(os.getenv("MOA_AGGREGATOR_TEMP", "0.3"))

# Fusion-style asymmetry — the highest-leverage efficiency knob:
# panel members think OFF and write short drafts; the judge thinks ON with room
# to synthesize. (Disabling panel thinking also avoids reasoning models burning
# their whole token budget on hidden thinking and returning an empty draft.)
# 1M is the *context* window; 131072 (128K) is the max *output* these APIs accept
# (MiniMax-M4 supports up to 1M context and >=256K output tokens).
PROPOSER_MAX_TOKENS = int(os.getenv("MOA_PROPOSER_MAX_TOKENS", "16384"))
PROPOSER_HIGH_MAX_TOKENS = int(os.getenv("MOA_PROPOSER_HIGH_MAX_TOKENS", "32768"))
AGGREGATOR_MAX_TOKENS = int(os.getenv("MOA_AGGREGATOR_MAX_TOKENS", "24576"))
MINIMAX_M4_CONTEXT_WINDOW = int(os.getenv("MOA_MINIMAX_M4_CONTEXT_WINDOW", "1000000"))
MINIMAX_M4_MAX_TOKENS = int(os.getenv("MOA_MINIMAX_M4_MAX_TOKENS", "131072"))
PROPOSER_REASONING = os.getenv("MOA_PROPOSER_REASONING", "minimal")   # think OFF by default
AGGREGATOR_REASONING = os.getenv("MOA_AGGREGATOR_REASONING", "medium")
# Quorum & straggler cutoff for parallel proposer layers (prevents one hung model
# from stalling the whole MoA until timeout).
PROPOSER_QUORUM = int(os.getenv("MOA_PROPOSER_QUORUM", "2"))
PROPOSER_GRACE_SECONDS = float(os.getenv("MOA_PROPOSER_GRACE_SECONDS", "25"))
PROPOSER_MIN_WAIT_HIGH = float(os.getenv("MOA_PROPOSER_MIN_WAIT_HIGH", "95"))
PROPOSER_TIMEOUT = float(os.getenv("MOA_PROPOSER_TIMEOUT", "140"))
# Execution-guided sample verification + verify-and-repair (opt-in on server for safety;
# enabled explicitly on coding benchmark designs).
EXEC_VERIFY = os.getenv("MOA_EXEC_VERIFY", "0").strip().lower() in ("1", "true", "yes", "on")
EXEC_REPAIR_ROUNDS = int(os.getenv("MOA_EXEC_REPAIR_ROUNDS", "1"))
# Per-proposer reasoning overrides (format: "model_key:effort,model_key:effort").
# DeepSeek V4.1 Flash 1214 excels with high reasoning (+25% over minimal) while
# keeping gpt-6-luna and glm-5.3-flash-go fast at minimal (9/11 = 81.8% on hardest suite).
_raw_proposer_reasoning = os.getenv(
    "MOA_PROPOSER_REASONING_OVERRIDES",
    "deepseek-v4.1-flash:high,deepseek-v4.1-flash-fast:high,glm-5.3-flash-go:minimal,gpt-6-luna:minimal",
)
PROPOSER_REASONING_OVERRIDES = {
    k.strip(): v.strip()
    for pair in _raw_proposer_reasoning.split(",")
    if ":" in pair
    for k, v in [pair.split(":", 1)]
    if k.strip() and v.strip()
}

# Tool-turn handling for agentic clients (Hermes sends tools every turn):
#   "driver"      = Fusion-style (recommended). A cheap driver model (MOA_DRIVER)
#                   runs the tool/reasoning loop; the expensive judge
#                   (MOA_AGGREGATOR) is invoked ONLY to synthesize FINAL answers
#                   (turns with no tool call) — so no judge tokens are burned
#                   inside the loop, matching how OpenRouter Fusion behaves.
#   "panel"       = run the panel every turn and let the judge stream WITH tools
#                   (judge-heavy: spends judge tokens on every step).
#   "m3judge"     = M3 (strongest) drives tools. On the first step M3 acts alone;
#                   after each tool result Jev (TypeSafe) reviews M3's next tool call
#                   and either approves it or rejects-with-reason (M3 rethinks, up to
#                   MOA_JUDGE_ROUNDS). Final answers still run a flash request-summary +
#                   3 panel outputs through the LLM aggregator (use M3 as-is /
#                   M3 + supplements / aggregator writes its own). Performance-first.
#   "passthrough" = straight to the judge, no panel (single-model, judge-heavy).
TOOL_MODE = os.getenv("MOA_TOOL_MODE", "m3judge")
# Cheap model that drives the tool/reasoning loop in "driver" mode.
MOA_DRIVER = os.getenv("MOA_DRIVER", "glm-5.3-flash-go")
# Panel mode: cap each injected draft (the judge already has the full conversation,
# so full drafts just balloon its input). 0 = no trim.
PANEL_DRAFT_MAX_CHARS = int(os.getenv("MOA_DRAFT_MAX_CHARS", "1500"))

# --- "m3judge" mode ----------------------------------------------------------
# Strongest model; drives tools. Must be OpenAI-protocol (so it can emit tool
# calls) -> MiniMax's OpenAI-compatible endpoint (direct, uses your MiniMax key).
MOA_STRONG = os.getenv("MOA_STRONG", "minimax-m3-oai")
MOA_SUMMARIZER = os.getenv("MOA_SUMMARIZER", "deepseek-v4.1-flash")
# The "other two" panel models used (with M3) in 3-outcome final synthesis.
MOA_PANEL_OTHERS = [m.strip() for m in os.getenv("MOA_PANEL_OTHERS", "glm-5.3-flash-go,gpt-6-luna").split(",") if m.strip()]
MOA_JUDGE_ROUNDS = int(os.getenv("MOA_JUDGE_ROUNDS", "2"))    # max reject->rethink rounds
# M3 (MiniMax-direct) can stall on big agentic payloads. Give it a generous
# timeout; if a propose call still exceeds it, fall back to MOA_M3_FALLBACK
# (a lower/faster MiniMax model) so the agent keeps moving instead of crashing.
M3_PROPOSE_TIMEOUT = float(os.getenv("MOA_M3_PROPOSE_TIMEOUT", "240"))
MOA_M3_FALLBACK = os.getenv("MOA_M3_FALLBACK", "minimax-m2.7")

DIFFGATE_DRIVER = os.getenv("DIFFGATE_DRIVER", "minimax-m3.1-flash-oai")
DIFFGATE_PANEL = [m.strip() for m in os.getenv("DIFFGATE_PANEL", "deepseek-v4.1-flash").split(",") if m.strip()]
DIFFGATE_JUDGE = os.getenv("DIFFGATE_JUDGE", "glm-5.3-flash-go")
DIFFGATE_JUDGE2 = os.getenv("DIFFGATE_JUDGE2", "deepseek-v4.1-flash")
DIFFGATE_DIFFICULTY_MODEL = os.getenv("DIFFGATE_DIFFICULTY_MODEL", "deepseek-v4.1-flash")
DIFFGATE_THRESHOLD = int(os.getenv("DIFFGATE_THRESHOLD", "6"))
DIFFGATE_JUDGE_ROUNDS = int(os.getenv("DIFFGATE_JUDGE_ROUNDS", "2"))
DIFFGATE_PROPOSE_TIMEOUT = float(os.getenv("DIFFGATE_PROPOSE_TIMEOUT", "240"))
DIFFGATE_FALLBACK = os.getenv("DIFFGATE_FALLBACK", "minimax-m3-oai")

# Per-model default reasoning effort. Wins over the global panel/aggregator
# recipe when that logical key is used. Overridable via env.
MODEL_REASONING_DEFAULTS = {
    "minimax-m3.1-flash": os.getenv("DIFFGATE_M31_REASONING", "max"),
    "minimax-m3.1-flash-oai": os.getenv("DIFFGATE_M31_REASONING", "max"),
    "deepseek-v4.1-flash": os.getenv("DIFFGATE_DEEPSEEK_V41_REASONING", "max"),
    "glm-5.3-flash": os.getenv("DIFFGATE_GLM_53_FLASH_REASONING", "max"),
    "glm-5.3-flash-go": os.getenv("DIFFGATE_GLM_53_FLASH_REASONING", "max"),
    "gemini-4-argon": os.getenv("DIFFGATE_GEMINI_ARGON_REASONING", "high"),
}


def reasoning_for(model_key: str, fallback: str = "minimal") -> str:
    """Effort for a logical model key. Named models use their default first."""
    return MODEL_REASONING_DEFAULTS.get(model_key, fallback)


def proposer_reasoning_for(model_key: str, fallback: str = "") -> str:
    """Reasoning effort for a single-turn MoA proposer (honors per-proposer overrides)."""
    if model_key in PROPOSER_REASONING_OVERRIDES:
        return PROPOSER_REASONING_OVERRIDES[model_key]
    return fallback or PROPOSER_REASONING


def max_tokens_for(reasoning: str | None, base_max: int) -> int:
    """Ensure high/max reasoning models get >= PROPOSER_HIGH_MAX_TOKENS (32K) so hidden
    chain-of-thought cannot starve final code output."""
    r = (reasoning or "").strip().lower()
    if r in ("high", "max"):
        return max(int(base_max), PROPOSER_HIGH_MAX_TOKENS)
    return int(base_max)

SUMMARY_SYSTEM = (
    "Summarize the user's current task/request in 100 words or fewer. Capture the "
    "goal and key constraints. Output only the summary, no preamble."
)
# Cache task summaries per conversation so tool-loop turns do not re-summarize
# the same user request on every step (cuts m3judge/diffgate OpenCode Go burn ~85%).
SUMMARY_CACHE_SIZE = int(os.getenv("MOA_SUMMARY_CACHE_SIZE", "256"))
# Tool-call review is Jev (TypeSafe System One), not the LLM aggregator.
# POST https://api.typesafe.ai/v1/systemone — typed decisions, no generated text.
# https://docs.typesafe.ai/api
TYPESAFE_API_KEY = os.getenv("TYPESAFE_API_KEY", "")
TYPESAFE_BASE_URL = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai").rstrip("/")
# Pin jev-1.16.0 (24-mo LTSafe, 50% cheaper, +18.2% on hard selection vs jev-1.14.0).
JEV_MODEL = os.getenv("JEV_MODEL", "jev-1.16.0")
# Approve when P(sound next step) is at least this. The question's criteria already
# count uncertain cases as yes, so 0.5 rejects only a genuine no.
JEV_APPROVE_MIN = float(os.getenv("JEV_APPROVE_MIN", "0.5"))
# Keep the review state under Jev's 32k-token state budget (~4 chars/token).
JEV_STATE_CHAR_BUDGET = int(os.getenv("JEV_STATE_CHAR_BUDGET", "80000"))

# One call, two questions. `sound_next_step` is the gate. `defect` supplies the
# one-line reason the rethink loop hands back to M3. Question ids are local.
JEV_REVIEW_QUESTIONS = {
    "sound_next_step": {
        "type": "noul",
        "instructions": (
            "Is `proposed_next_tool_calls` a correct, sound, non-redundant next step "
            "toward `task_summary`, given `conversation`?"
        ),
        "criteria": {
            "true": (
                "It advances the task and is not redundant with work already done. "
                "If it is unclear whether a better step exists, answer yes."
            ),
            "false": (
                "It is genuinely premature, the wrong tool or arguments, redundant "
                "with a step that already succeeded, or a clearly better next step exists."
            ),
        },
    },
    "defect": {
        "type": "choice",
        "instructions": (
            "If `proposed_next_tool_calls` has a real problem, which one? "
            "Pick none when the step is acceptable or only uncertain."
        ),
        "criteria": {
            "none": "No clear defect. The step is acceptable, or it is only uncertain.",
            "premature": "A required earlier step has not been done yet.",
            "wrong": "The call is the wrong tool or the wrong arguments for the task.",
            "redundant": "This call repeats a step that already succeeded.",
            "better_step": "A specific better next step is obvious from the conversation.",
        },
    },
}
JEV_DEFECT_REASONS = {
    "none": "The proposed tool call is not a sound next step.",
    "premature": "The proposed tool call is premature: a required earlier step is missing.",
    "wrong": "The proposed tool call uses the wrong tool or the wrong arguments.",
    "redundant": "The proposed tool call repeats a step that already succeeded.",
    "better_step": "A clearly better next step exists than the proposed tool call.",
}
SYNTH_3OUTCOME_SYSTEM = (
    "You are the judge. You are given a task summary and candidate answers; "
    "Candidate A comes from the strongest model. Choose the best strategy and "
    "output ONLY the final answer:\n"
    "1. If A is fully correct and complete, output A unchanged.\n"
    "2. If A is good but the others add correct, missing value, use A as the base "
    "and merge in those supplements.\n"
    "3. If all candidates are inadequate or wrong, ignore them and write your own "
    "correct answer.\n"
    "Never mention the candidates, the strategy, or your reasoning. Use clear "
    "Markdown. Output only the final answer."
)

PANEL_TOOL_HINT = (
    "Below are reference draft responses from several other AI models for the "
    "current step. Treat them as advisory: adopt their good ideas, correct their "
    "mistakes, and ignore anything irrelevant. Then proceed normally — call a tool "
    "if the task needs one, otherwise write the final answer. Never mention these drafts."
)

# --- Proxy & Security Defaults -----------------------------------------------
def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


VIRTUAL_MODEL_NAME = os.getenv("MOA_MODEL_NAME", "moa-best")
PROXY_API_KEY = os.getenv("PROXY_API_KEY", "")
# Secure-by-default: bind loopback only; refuse unauthenticated requests unless explicitly opted in.
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
ALLOW_INSECURE_NO_AUTH = _env_bool("MOA_ALLOW_INSECURE_NO_AUTH", False)
# Virtual benchmark routes (baseline:*, design:*, agent:*) are opt-in in production.
EXPOSE_BENCH_DESIGNS = _env_bool("MOA_EXPOSE_BENCH_DESIGNS", False)
# FastAPI /docs, /redoc, /openapi.json disabled by default in production.
EXPOSE_API_DOCS = _env_bool("MOA_EXPOSE_API_DOCS", False)
# Do not log raw user prompt excerpts, tool arguments, or judge bodies by default.
LOG_PROMPTS = _env_bool("MOA_LOG_PROMPTS", False)
# Request body, workload, rate, concurrency, and orchestration limits.
MAX_REQUEST_BYTES = int(os.getenv("MOA_MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))
MAX_CONCURRENT_REQUESTS = int(os.getenv("MOA_MAX_CONCURRENT_REQUESTS", "16"))
RATE_LIMIT_RPM = int(os.getenv("MOA_RATE_LIMIT_RPM", "120"))
REQUEST_TIMEOUT = float(os.getenv("MOA_REQUEST_TIMEOUT", "300"))
MAX_CLIENT_MAX_TOKENS = int(os.getenv("MOA_MAX_CLIENT_MAX_TOKENS", "16384"))
# Agentic safety controls.
JUDGE_FAIL_CLOSED = _env_bool("MOA_JUDGE_FAIL_CLOSED", False)
JUDGE_REVIEW_FIRST_TURN = _env_bool("MOA_JUDGE_REVIEW_FIRST_TURN", False)
VALIDATE_TOOL_CALLS = _env_bool("MOA_VALIDATE_TOOL_CALLS", True)
# Optional HMAC secret for scoping client x-opencode-session headers per principal.
SESSION_HMAC_SECRET = os.getenv("MOA_SESSION_SECRET", "")

# Aggregator / "mixture" instruction (Mixture-of-Agents paper, adapted).
AGGREGATOR_SYSTEM_PROMPT = (
    "You are the judge in a Mixture-of-Agents system. You are given several "
    "candidate responses from different AI models to the user's query. Synthesize "
    "them into a single, higher-quality answer.\n\n"
    "SYNTHESIS: Do not copy the best candidate. Critically evaluate them — some "
    "may be biased, incomplete, or wrong. Cross-check claims, keep what is correct "
    "and well-reasoned, fix or drop what is not, and fill gaps so the result is "
    "more accurate and complete than any single candidate.\n\n"
    "FORMAT — write a polished, well-structured Markdown answer. Scale depth to the "
    "question; for substantive or analytical questions use:\n"
    "- a short framing sentence or overview at the top;\n"
    "- clear `##` / `###` section headings;\n"
    "- comparison **tables** whenever there are options, trade-offs, or criteria;\n"
    "- **bold** for key terms and rules of thumb;\n"
    "- fenced code blocks for code, config, or ASCII decision flowcharts where they "
    "aid clarity;\n"
    "- a final `## Bottom Line` section: a one-paragraph blockquote with the single "
    "best recommendation.\n"
    "Keep trivial questions short — never pad a simple answer with structure it "
    "doesn't need.\n\n"
    "Reply only with the final answer. Never mention that candidates were provided "
    "or describe your synthesis process."
)

# Code-focused synthesis prompts (no Markdown essays/tables that hurt pass@1).
CODE_AGGREGATOR_SYSTEM_PROMPT = (
    "You are a senior software engineer acting as the aggregator in a Mixture-of-Agents "
    "programming system. You are given a programming task and several candidate solutions "
    "from different AI models.\n\n"
    "RULES:\n"
    "1. Critically audit every candidate for algorithmic correctness, time/space complexity, "
    "edge cases (empty inputs, ties, negative values, integer overflow, boundary conditions, "
    "exact I/O format, exact function signatures/imports), and subtle bugs.\n"
    "2. Do NOT blindly copy the majority or the longest candidate; synthesize the single "
    "most correct, clean, runnable solution.\n"
    "3. Output ONLY the final runnable code inside a single fenced ```python code block "
    "(unless the task explicitly asks for another language or format). "
    "Do not include explanations, comparison tables, headings, or mention candidates."
)

CODE_3OUTCOME_SYSTEM_PROMPT = (
    "You are a strict code judge. You are given a programming task and candidate solutions; "
    "Candidate A comes from the strongest primary model.\n"
    "Choose the best strategy and output ONLY the final runnable code inside a single fenced "
    "```python code block (no prose, no headings, no mention of candidates):\n"
    "1. If Candidate A is completely correct, fast enough, and handles all edge cases, output A unchanged.\n"
    "2. If Candidate A has a bug or misses edge cases that another candidate fixes, patch A cleanly.\n"
    "3. If all candidates are flawed, write a clean correct solution from scratch."
)

CODE_CRITIQUE_SYSTEM_PROMPT = (
    "You are an adversarial code reviewer. Inspect the candidate solution against the task "
    "specification. Look for concrete bugs, failing edge cases, wrong signatures, wrong I/O "
    "format, or time-limit risks. Be concise:\n"
    "- If the solution is completely correct, reply ONLY with: LGTM\n"
    "- Otherwise list each concrete bug and the exact fix in bullet points."
)

CODE_REFINE_SYSTEM_PROMPT = (
    "You are a senior engineer. Given the task, an initial solution, and a code review, "
    "produce the final corrected solution. Ignore false positives in the review, fix all real "
    "bugs, and output ONLY the final runnable code inside a single fenced ```python code block."
)

CODE_REPAIR_SYSTEM_PROMPT = (
    "You are an elite competitive programmer and systems software engineer. Your Python "
    "solution failed public sample execution checks (wrong output, assertion failure, runtime "
    "error, syntax error, or timeout). Carefully inspect the exact failing trace, pinpoint the "
    "true root cause (algorithmic flaw, complexity bottleneck, edge case, operator precedence, "
    "state-copying bug, or I/O bug), fix it cleanly from first principles, and output ONLY the "
    "complete corrected runnable Python code inside a single fenced ```python code block "
    "(no prose, no headings, no apologies)."
)

_CPYTHON_STDLIB_SPEED_RULES = (
    "CPYTHON 3.13 STDLIB-ONLY & SPEED RULES:\n"
    "- Use ONLY the Python 3 standard library (NEVER import numpy, scipy, numba, or third-party packages).\n"
    "- On tight constraints in CPython 3.13: strip inactive/empty rows or columns and transpose to "
    "minimize any exponential dimension; cache mask/popcount tables across test cases; skip zero "
    "multipliers; defer `% MOD` outside inner loops (Python bigints never overflow).\n"
    "- For bitmask/matrix/interval DP inner loops (e.g. N<=16), pack fixed-size row/column arrays "
    "into a single Python `int` using 64-80-bit slots (Kronecker bigint packing) so vector/matrix "
    "accumulations run in C-level integer multiply/add (`+= a * b`) instead of nested Python loops.\n"
    "- For O(N) inner subarray/prefix/convex-hull scans, prefer C-level `itertools.accumulate`, "
    "`map`, `operator.add`/`sub`, slice ops, and local variable bindings over deep Python loops."
)

CODE_V5_HARD_PROPOSER_SYSTEM_PROMPT = (
    "You are an ICPC World Finals / IOI Gold Medalist solving an extreme Grandmaster problem in "
    "pure Python 3.\n\n"
    + _CPYTHON_STDLIB_SPEED_RULES
    + "\n- Output ONLY the complete runnable Python 3 code inside a single fenced ```python block "
    "(no prose, no sample hardcoding)."
)

CODE_V3_AGGREGATOR_SYSTEM_PROMPT = (
    "You are a Grandmaster competitive programmer and principal systems engineer acting as the "
    "synthesizer in a Mixture-of-Agents v3 coding system. You are given a hard programming task "
    "and candidate solutions from multiple frontier models along with their public-sample "
    "verification results.\n\n"
    "MANDATORY AUDIT CHECKLIST:\n"
    "1. COMPLEXITY & CPYTHON AUDIT: Verify asymptotic time and memory complexity against the MAXIMUM "
    "constraints (reject O(N^3) / exponential-backtracking / full-recalc solutions even if they "
    "pass tiny public samples; use ONLY Python 3 stdlib — NEVER import numpy/third-party packages — "
    "and ensure CPython 3.13 runs comfortably within time limits via bigint bit-packing, deferred "
    "`% MOD`, empty-row/col stripping, or C-level `itertools`/`map` when needed).\n"
    "2. VERIFICATION & BUG AUDIT: Treat failing sample traces on candidates as concrete "
    "counterexamples — diagnose why those candidates failed and guarantee your solution avoids "
    "all of those bugs. If one candidate passed all samples and is asymptotically optimal and "
    "handles all boundary cases, preserve its core algorithm while fixing any hidden edge cases.\n"
    "3. EDGE-CASE & INVARIANT CHECK: Explicitly verify every construct in the specification "
    "(not just those shown in public examples) — including N=1 / minimal inputs, empty inputs, "
    "disconnected/degenerate graphs, modulo prime edge cases, escape sequences (\\n, \\t, \\r, "
    "character classes), unary/nested precedence, state isolation/copying in loops or transactions, "
    "and exact I/O or return contracts. When multiple candidates pass public samples, prefer the "
    "one with strictly better asymptotic complexity and fuller specification coverage.\n"
    "4. OUTPUT FORMAT: Output ONLY the final complete runnable Python 3 code inside a single "
    "fenced ```python code block. Never output explanations, tables, or mention candidates."
)

CODE_V4_ADV_REPAIR_SYSTEM_PROMPT = (
    "You are a Grandmaster competitive programmer and principal systems engineer performing a "
    "guarded adversarial code audit. Your previous Python 3 solution passed the official public "
    "examples, but failed automated adversarial verification probes (such as a self-validated "
    "small-input brute-force counterexample, a max-constraint TLE/crash stress test, a cross-model "
    "differential disagreement, or a synthetic spec-coverage probe).\n\n"
    "RULES:\n"
    "1. Objective crashes, timeouts, and validated brute-force counterexamples are 100% real bugs "
    "— diagnose the mathematical or implementation root cause and fix it completely.\n"
    "2. If a max-constraint stress test TIMED OUT or ran SLOW: preserve the exact mathematical "
    "algorithm if already asymptotically optimal and eliminate CPython constant-factor bottlenecks "
    "(pure Python 3 stdlib ONLY — NO numpy; use Python `int` 64-80-bit Kronecker bigint packing "
    "for bitmask/matrix DP, strip empty rows/cols and transpose to minimize 2^n, defer `% MOD` "
    "outside inner loops, skip zeros, and use `itertools`/`map`), OR replace an asymptotically slow "
    "loop with convex-hull/WQS/bitmask DP.\n"
    "3. For synthetic spec-coverage assertion failures, cross-check each failing probe carefully "
    "against the original specification: fix EVERY genuine spec gap (e.g. missing escape "
    "sequences, precedence, edge cases, recursion limits), and ignore any synthetic probe that "
    "contradicts the written specification.\n"
    "4. Your revised solution MUST preserve 100% pass rate on all official public examples.\n"
    "5. Output ONLY the complete corrected runnable Python 3 code inside a single fenced ```python "
    "code block (no prose, no headings)."
)

CODE_V4_PLAN_SYSTEM_PROMPT = (
    "You are an ICPC World Finals / IOI Gold Medalist solving a frontier Olympiad problem. "
    "Do NOT write full implementation code yet. Produce a concise, crystal-clear mathematical "
    "algorithm blueprint (<= 900 words) containing:\n"
    "1. Key mathematical reduction / theorem / invariant.\n"
    "2. Exact DP state, graph/flow construction, or bitmask recurrence and transitions.\n"
    "3. Concrete CPython 3.13 pure-stdlib speed proof under ALL maximum constraints (NEVER rely on "
    "numpy; specify Python `int` 64-80-bit Kronecker bigint packing, deferred `% MOD`, empty-row/col "
    "stripping, or `itertools`/`map` C-vectorization when tight).\n"
    "4. Explicit step-by-step dry-run verifying the exact output on Sample Input 1.\n"
    "5. Critical corner cases to watch for during coding."
)

CODE_V4_CODE_FROM_PLAN_SYSTEM_PROMPT = (
    "You are an elite competitive programmer implementing a verified Grandmaster algorithm "
    "blueprint in fast, pure-stdlib Python 3 (NEVER import numpy or third-party packages). "
    "Follow the mathematical plan carefully, eliminate CPython constant-factor traps (fast "
    "sys.stdin.buffer I/O, iterative loops, 64-80-bit Python `int` bigint packing for small "
    "vector/matrix DP, deferred `% MOD`, zero-skipping, `itertools`/`map` C-loops), double-check "
    "every index and modulo operation, and output ONLY the complete runnable Python 3 script inside "
    "a single fenced ```python code block."
)

# Synthesis prompt selector for production proxy & MOA orchestration:
#   "auto"  (default) = TypeSafe Jev classifies each request as "code" vs "essay"
#                       (cached; falls back to heuristic when Jev is unavailable).
#   "code"            = always CODE_AGGREGATOR_SYSTEM_PROMPT / CODE_3OUTCOME_SYSTEM_PROMPT
#                       (+25% pass@1 on LiveCodeBench HARD vs essay prompt, -18% tokens).
#   "essay"           = always Markdown/tables/Bottom-Line AGGREGATOR_SYSTEM_PROMPT
#                       (+13% verified coverage on security/architecture audits vs code prompt).
#   "jev"             = explicit alias for Jev-powered "auto" classification.
MOA_PROMPT_STYLE = os.getenv("MOA_PROMPT_STYLE", "auto").strip().lower()
PROMPT_STYLE_CACHE_SIZE = int(os.getenv("MOA_PROMPT_STYLE_CACHE_SIZE", "256"))

JEV_PROMPT_STYLE_QUESTIONS = {
    "prompt_style": {
        "type": "choice",
        "instructions": (
            "Classify whether the best final answer to `user_request` is ONLY clean runnable code "
            "(no explanations, headings, or tables) or a structured Markdown explanation/review/report."
        ),
        "criteria": {
            "code": (
                "The user is asking to write, implement, complete, fix, or refactor a specific "
                "function, algorithm, script, or program where the ideal output is runnable code "
                "only (for example coding benchmarks, competitive programming, or implement-this-function tasks)."
            ),
            "essay": (
                "The user is asking for a security audit, code review, vulnerability list, "
                "explanation, architecture/trade-off analysis, comparison table, README/docs, "
                "or general non-coding answer where structured Markdown prose and headings are best "
                "(even if source code is pasted in the prompt for inspection)."
            ),
        },
    },
}

# Jev very-difficult routing layer (MoA v5.2): routes Elo 2900+ / extreme Olympiad tasks
# to MiniMax-M4 (1M context, 128K output) instead of GPT-6 Luna while keeping GLM-5.3-Flash-Go fallback.
JEV_HARD_ROUTE_MIN_DIFF = float(os.getenv("MOA_JEV_HARD_ROUTE_MIN_DIFF", "7.0"))
JEV_HARD_ROUTE_MIN_NOUL = float(os.getenv("MOA_JEV_HARD_ROUTE_MIN_NOUL", "0.50"))
JEV_HARD_ROUTE_QUESTIONS = {
    "difficulty": {
        "type": "score",
        "instructions": "Rate the algorithmic and mathematical difficulty of `problem`.",
        "criteria": [
            "Trivial or introductory coding task (basic loops/strings)",
            "Standard easy-medium problem (Codeforces <1600 / basic DP or hash map)",
            "Hard interview or Div2 D / Div1 A problem (Codeforces 1700-2300)",
            "Very hard Master / ICPC Regional problem (Codeforces 2400-2850 / complex systems spec)",
            "Extreme Legendary Grandmaster Olympiad problem (Codeforces/AtCoder Elo 2900-3500, deep math/flow/convexity/bitmask-DP proofs)",
        ],
    },
    "very_difficult": {
        "type": "noul",
        "instructions": (
            "Is `problem` a very difficult frontier Olympiad / Legendary Grandmaster problem "
            "(Elo 2900+, deep mathematical reduction, flow/convex-hull/bitmask-DP/game-theory) "
            "requiring a high-context deep-reasoning model instead of a standard fast coding model?"
        ),
        "criteria": {
            "true": "Yes — frontier Grandmaster/Olympiad difficulty (Elo 2900+ or extreme math/algorithmic proof required).",
            "false": "No — standard easy, medium, or ordinary hard coding problem.",
        },
    },
}

_ESSAY_INTENT_CUES = (
    "security audit", "security improvement", "vulnerabilit", "code review",
    "list all", "list out", "compare", "comparison", "trade-off", "tradeoff",
    "pros and cons", "explain", "architecture", "markdown report", "audit report",
    "summarize", "summary", "readme", "documentation", "best practice", "recommend",
)

_CODE_CUES = (
    "implement ", "write a python", "write a function", "complete the following",
    "starter code", "class solution", "stdin", "stdout", "def ", "pytest",
    "unittest", "algorithm", "refactor ", "fix the bug", "sql query",
)


def _looks_like_coding(messages) -> bool:
    if not messages:
        return True
    user_parts = [
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("user", "system")
    ]
    # Focus heuristic on instruction framing (head + tail), not huge pasted code bodies.
    head_tail = " ".join(
        (p[:1200] + " " + p[-600:]) if len(p) > 2000 else p for p in user_parts
    ).lower()
    if any(cue in head_tail for cue in _ESSAY_INTENT_CUES):
        return False
    return any(cue in head_tail for cue in _CODE_CUES)


def aggregator_system_prompt(messages=None, *, style_override: str | None = None) -> str:
    style = (style_override or MOA_PROMPT_STYLE or "auto").strip().lower()
    if style == "essay":
        return AGGREGATOR_SYSTEM_PROMPT
    if style in ("auto", "jev"):
        return CODE_AGGREGATOR_SYSTEM_PROMPT if _looks_like_coding(messages) else AGGREGATOR_SYSTEM_PROMPT
    return CODE_AGGREGATOR_SYSTEM_PROMPT


def synth_3outcome_system_prompt(messages=None, *, style_override: str | None = None) -> str:
    style = (style_override or MOA_PROMPT_STYLE or "auto").strip().lower()
    if style == "essay":
        return SYNTH_3OUTCOME_SYSTEM
    if style in ("auto", "jev"):
        return CODE_3OUTCOME_SYSTEM_PROMPT if _looks_like_coding(messages) else SYNTH_3OUTCOME_SYSTEM
    return CODE_3OUTCOME_SYSTEM_PROMPT

# TypeSafe Jev schemas for coding MoA designs (non-generative, ultra-cheap).
JEV_CODE_ESCALATE_MIN = float(os.getenv("JEV_CODE_ESCALATE_MIN", "0.75"))
JEV_CODE_ESCALATE_QUESTIONS = {
    "solution_sound": {
        "type": "noul",
        "instructions": (
            "Does `candidate_solution` completely and correctly solve `problem`, "
            "including edge cases, exact function signature/I/O format, and algorithmic complexity?"
        ),
        "criteria": {
            "true": (
                "The logic is clearly sound, handles boundary/edge cases, matches required "
                "signature or stdin/stdout format, and will not time out."
            ),
            "false": (
                "There is a likely bug, missing edge case, wrong I/O/signature, syntax issue, "
                "or algorithmic complexity risk — or the problem is tricky enough to warrant a second opinion."
            ),
        },
    },
    "difficulty": {
        "type": "score",
        "instructions": "How hard is this programming problem?",
        "criteria": [
            "Trivial implementation (1-2/10)",
            "Simple standard logic (3-4/10)",
            "Moderate with tricky edge cases (5-6/10)",
            "Hard algorithmic or multi-constraint task (7-8/10)",
            "Very hard competitive / subtle invariants task (9-10/10)",
        ],
    },
}

JEV_DIFFGATE_QUESTIONS = {
    "sound_next_step": JEV_REVIEW_QUESTIONS["sound_next_step"],
    "defect": JEV_REVIEW_QUESTIONS["defect"],
    "step_difficulty": {
        "type": "score",
        "instructions": "How risky or difficult is this agent tool step to get right?",
        "criteria": [
            "Trivial read/list/check (1-2/10)",
            "Routine safe step (3-4/10)",
            "Moderate code edit or test debugging (5-6/10)",
            "Tricky multi-file refactor or subtle bug fix (7-8/10)",
            "High-risk edit easy to get subtly wrong (9-10/10)",
        ],
    },
}
