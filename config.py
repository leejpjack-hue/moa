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
#                   after each tool result Jev (TypeSafe) reviews M3's next tool call
#                   and either approves it or rejects-with-reason (M3 rethinks, up to
#                   MOA_JUDGE_ROUNDS). Final answers still run a flash request-summary +
#                   3 panel outputs through the LLM aggregator (use M3 as-is /
#                   M3 + supplements / aggregator writes its own). Performance-first.
#   "diffgate"    = MiniMax M3.1 flash (OpenAI key) drives tools. On the first step
#                   it acts alone. After each tool result an OpenCode model scores
#                   difficulty from 1 to 10 once. GLM 5.3 Flash then reviews the next
#                   tool call as chat JSON, using the same sound-next-step bar as Jev
#                   and never calling Jev. When the score is greater than
#                   DIFFGATE_THRESHOLD, Gemini 4 Argon also checks that call plus the
#                   previous tool step. Both must approve. Final answers still use the
#                   3-outcome aggregator path (DIFFGATE_PANEL, then AGGREGATOR).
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

# --- "diffgate" mode ---------------------------------------------------------
# Own knobs so tuning this mode does not move m3judge. Judge 2 runs only when
# the scored difficulty is greater than DIFFGATE_THRESHOLD (6 scores one judge).
# DIFFGATE_DRIVER must be an OpenAI-protocol key. The fallback is not MOA_M3_FALLBACK.
DIFFGATE_DRIVER = os.getenv("DIFFGATE_DRIVER", "minimax-m3.1-flash-oai")
DIFFGATE_PANEL = [m.strip() for m in os.getenv("DIFFGATE_PANEL", "deepseek-v4.1-flash").split(",") if m.strip()]
DIFFGATE_JUDGE = os.getenv("DIFFGATE_JUDGE", "glm-5.3-flash")
DIFFGATE_JUDGE2 = os.getenv("DIFFGATE_JUDGE2", "gemini-4-argon")
DIFFGATE_DIFFICULTY_MODEL = os.getenv("DIFFGATE_DIFFICULTY_MODEL", "deepseek-v4-flash")
DIFFGATE_THRESHOLD = int(os.getenv("DIFFGATE_THRESHOLD", "6"))
DIFFGATE_JUDGE_ROUNDS = int(os.getenv("DIFFGATE_JUDGE_ROUNDS", "2"))
DIFFGATE_PROPOSE_TIMEOUT = float(os.getenv("DIFFGATE_PROPOSE_TIMEOUT", "240"))
DIFFGATE_FALLBACK = os.getenv("DIFFGATE_FALLBACK", "minimax-m3-oai")

SUMMARY_SYSTEM = (
    "Summarize the user's current task/request in 100 words or fewer. Capture the "
    "goal and key constraints. Output only the summary, no preamble."
)
# Tool-call review is Jev (TypeSafe System One), not the LLM aggregator.
# POST https://api.typesafe.ai/v1/systemone — typed decisions, no generated text.
# https://docs.typesafe.ai/api
TYPESAFE_API_KEY = os.getenv("TYPESAFE_API_KEY", "")
TYPESAFE_BASE_URL = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai").rstrip("/")
JEV_MODEL = os.getenv("JEV_MODEL", "jev-latest")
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
