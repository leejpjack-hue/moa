"""MOA recipe + proxy settings.

Provider / model / token wiring now lives in `providers.py`. This file is just
the pipeline recipe the proxy runs and a few server settings. All overridable
via `.env`.
"""
import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# --- MOA recipe: 3 proposers (one per provider) + 1 aggregator ---------------
# Set these to whatever the benchmark (`bench.py`) tells you wins.
# Panel (proposers) + judge (aggregator). Default = your Fusion-style recipe.
_raw_proposers = os.getenv("MOA_PROPOSERS", "minimax-m3,mimo-v2.5,deepseek-v4-flash")
PROPOSERS = [p.strip() for p in _raw_proposers.split(",") if p.strip()]
AGGREGATOR = os.getenv("MOA_AGGREGATOR", "deepseek-v4-pro")

# Proposer layers before final aggregation (1 = simplest, 2 = extra refinement).
LAYERS = int(os.getenv("MOA_LAYERS", "1"))

PROPOSER_TEMPERATURE = float(os.getenv("MOA_PROPOSER_TEMP", "0.7"))
AGGREGATOR_TEMPERATURE = float(os.getenv("MOA_AGGREGATOR_TEMP", "0.3"))

# Fusion-style asymmetry — the highest-leverage efficiency knob:
# panel members think OFF and write short drafts; the judge thinks ON with room
# to synthesize. (Disabling panel thinking also avoids reasoning models burning
# their whole token budget on hidden thinking and returning an empty draft.)
# 1M is the *context* window; 131072 (128K) is the max *output* these APIs accept.
PROPOSER_MAX_TOKENS = int(os.getenv("MOA_PROPOSER_MAX_TOKENS", "131072"))
AGGREGATOR_MAX_TOKENS = int(os.getenv("MOA_AGGREGATOR_MAX_TOKENS", "16384"))
PROPOSER_REASONING = os.getenv("MOA_PROPOSER_REASONING", "minimal")   # think OFF
AGGREGATOR_REASONING = os.getenv("MOA_AGGREGATOR_REASONING", "medium")

# Tool-turn handling for agentic clients (Hermes sends tools every turn):
#   "driver"      = Fusion-style (recommended). A cheap driver model (MOA_DRIVER)
#                   runs the tool/reasoning loop; the expensive judge
#                   (MOA_AGGREGATOR) is invoked ONLY to synthesize FINAL answers
#                   (turns with no tool call) — so no judge tokens are burned
#                   inside the loop, matching how OpenRouter Fusion behaves.
#   "panel"       = run the panel every turn and let the judge stream WITH tools
#                   (judge-heavy: spends judge tokens on every step).
#   "m3judge"     = M3 (strongest) drives tools. On the first step M3 acts alone;
#                   after each tool result the judge reviews M3's next tool call and
#                   either approves it or rejects-with-reason (M3 rethinks, up to
#                   MOA_JUDGE_ROUNDS). Final answers run a flash request-summary +
#                   3 panel outputs through a 3-outcome judge (use M3 as-is /
#                   M3 + supplements / judge writes its own). Performance-first.
#   "passthrough" = straight to the judge, no panel (single-model, judge-heavy).
TOOL_MODE = os.getenv("MOA_TOOL_MODE", "driver")
# Cheap model that drives the tool/reasoning loop in "driver" mode.
MOA_DRIVER = os.getenv("MOA_DRIVER", "deepseek-v4-flash")
# Panel mode: cap each injected draft (the judge already has the full conversation,
# so full drafts just balloon its input). 0 = no trim.
PANEL_DRAFT_MAX_CHARS = int(os.getenv("MOA_DRAFT_MAX_CHARS", "1500"))

# --- "m3judge" mode ----------------------------------------------------------
# Strongest model; drives tools. Must be OpenAI-protocol (so it can emit tool
# calls) -> MiniMax's OpenAI-compatible endpoint (direct, uses your MiniMax key).
MOA_STRONG = os.getenv("MOA_STRONG", "minimax-m3-oai")
MOA_SUMMARIZER = os.getenv("MOA_SUMMARIZER", "deepseek-v4-flash")
# The "other two" panel models used (with M3) in 3-outcome final synthesis.
MOA_PANEL_OTHERS = [m.strip() for m in os.getenv("MOA_PANEL_OTHERS", "mimo-v2.5,deepseek-v4-flash").split(",") if m.strip()]
MOA_JUDGE_ROUNDS = int(os.getenv("MOA_JUDGE_ROUNDS", "2"))    # max reject->rethink rounds
# M3 (MiniMax-direct) can stall on big agentic payloads. Give it a generous
# timeout; if a propose call still exceeds it, fall back to MOA_M3_FALLBACK
# (a lower/faster MiniMax model) so the agent keeps moving instead of crashing.
M3_PROPOSE_TIMEOUT = float(os.getenv("MOA_M3_PROPOSE_TIMEOUT", "240"))
MOA_M3_FALLBACK = os.getenv("MOA_M3_FALLBACK", "minimax-m2.7")

SUMMARY_SYSTEM = (
    "Summarize the user's current task/request in 100 words or fewer. Capture the "
    "goal and key constraints. Output only the summary, no preamble."
)
JUDGE_REVIEW_SYSTEM = (
    "You are a strict reviewer for an AI agent's tool use.\n\n"
    "Task summary:\n{summary}\n\n"
    "You will be shown the conversation so far, then the agent's PROPOSED next tool "
    "call. Approve it only if it is a correct, sound, non-redundant next step toward "
    "the task. Reject (with a one-sentence reason) only if it is genuinely premature, "
    "wrong, redundant, or a clearly better step exists. When in doubt, approve. "
    "Respond with ONLY compact JSON: "
    '{{"approve": true|false, "reason": "<one short sentence>"}}.'
)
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

# --- Proxy -------------------------------------------------------------------
VIRTUAL_MODEL_NAME = os.getenv("MOA_MODEL_NAME", "moa-best")
PROXY_API_KEY = os.getenv("PROXY_API_KEY", "")  # empty => proxy auth disabled
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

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
