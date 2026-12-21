# MOA — Mixture-of-Agents Proxy & Programming Benchmark Suite

MOA is an OpenAI-compatible Mixture-of-Agents proxy plus an execution-verified programming benchmark suite.

It is for developers who want one OpenAI-compatible endpoint that combines models, and who want to compare coding results.

To try it: clone this repository, install the dependencies, fill `.env`, and start `server.py`. The proxy serves `http://localhost:8000/v1`. The Quick Start below has the commands.

The stack is built over **MiniMax Token Plan**, **OpenCode Go**, and **TypeSafe Jev** (with optional support for z.ai GLM Coding Plan and local `llama.cpp`).

- **`server.py`** — Exposes your MoA pipeline as a single OpenAI-compatible endpoint (`http://localhost:8000/v1`, model `moa-best`), plus named virtual routes (`baseline:*`, `design:*`, `agent:*`) for live A/B benchmarking.
- **`code_bench.py`** — Zero-Docker, unit-test-verified programming benchmark suite (Track A single-turn + Track B multi-file agentic tool calling) with per-provider token telemetry, McNemar fixed/broken diagnostics, and an editorial HTML infographic generator (`code_bench.py html`).
- **`bench.py`** — Lightweight LLM-judge combination benchmark over `questions.jsonl` for general QA.

---

## Quick Start

```bash
git clone https://github.com/leejpjack-hue/moa.git
cd moa

# Create venv (uv or standard venv)
uv venv .venv --python 3.13 && uv pip install --python .venv/bin/python -r requirements.txt pytest
# Or: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt pytest

cp .env.example .env && chmod 600 .env
# Fill in PROXY_API_KEY (required by default), MINIMAX_API_KEY, OPENCODE_API_KEY, and TYPESAFE_API_KEY in .env

# Verify credentials, live OpenCode Go catalog, and token-burn policy
.venv/bin/python code_bench.py list-models

# Start the OpenAI-compatible proxy on 127.0.0.1:8000
.venv/bin/python server.py
```

Point any OpenAI SDK client or coding agent at `http://localhost:8000/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local-key")
resp = client.chat.completions.create(
    model="moa-best",  # or baseline:gpt-6-luna / design:jev-escalate / agent:m3judge
    messages=[{"role": "user", "content": "Write a lock-free token bucket limiter in Python."}],
)
print(resp.choices[0].message.content)
```

Streaming (`stream=true`) and OpenAI tool calling (`tools=[...]`) are both supported. Run `.venv/bin/python smoke_test.py` for a quick proxy health check.

---

## Default Production Recipe (Benchmark-Winning Option 1)

`server.py` automatically splits requests into two optimized paths:

1. **Non-tool requests (single-turn / coding & analysis):** Runs a 1-layer Fusion-style MoA — `[gpt-6-luna@minimal, glm-5.3-flash-go@minimal, deepseek-v4.1-flash@high]` (**DeepSeek V4.1 Flash 1214**, 6.7× cheaper OpenCode Go quota than old `deepseek-v4-pro`) synthesized by `gpt-6-luna` (`medium`). With `MOA_PROMPT_STYLE=auto` (default), **TypeSafe Jev `jev-1.16.0`** classifies each prompt (cached via `_PROMPT_STYLE_CACHE`) as **`code`** (`CODE_AGGREGATOR_SYSTEM_PROMPT`, +25% on LiveCodeBench HARD) or **`essay`** (`AGGREGATOR_SYSTEM_PROMPT`, +13% verified coverage on security/architecture audits).
2. **Tool-bearing agentic requests (`MOA_TOOL_MODE=m3judge`):** Offloads the heavy multi-turn tool loop to **MiniMax Token Plan** (`minimax-m3-oai`, fallback `minimax-m2.7`), gates each post-tool step with **TypeSafe Jev `jev-1.16.0`** (24-mo LTSafe, 50% cheaper input tokens, +18.2% selection accuracy over `jev-1.14.0`), caches the task summary once per session (`MOA_SUMMARY_CACHE_SIZE=256`), and synthesizes the final response via Jev-routed 3-outcome synthesis.

```env
MOA_PROMPT_STYLE=auto                # auto (TypeSafe Jev code vs essay) | code | essay
MOA_PROMPT_STYLE_CACHE_SIZE=256      # LRU cache for Jev prompt classifications
MOA_SUMMARY_CACHE_SIZE=256           # cache task summary once per session (~85% less OC burn)
MOA_ENFORCE_OPENCODE_POLICY=1        # block argon, kimi, glm-4 / glm-5.4 on OpenCode Go
JEV_MODEL=jev-1.16.0                 # 24-mo LTSafe, 50% cheaper, +18.2% on hard selection

# Single-turn MoA (9/11 = 81.8% on hardest LCB-HARD + ARC Div 1 suite)
MOA_PROPOSERS=gpt-6-luna,glm-5.3-flash-go,deepseek-v4.1-flash
MOA_AGGREGATOR=gpt-6-luna
MOA_PROPOSER_REASONING=minimal
MOA_PROPOSER_REASONING_OVERRIDES=deepseek-v4.1-flash:high,deepseek-v4.1-flash-fast:high,glm-5.3-flash-go:minimal,gpt-6-luna:minimal
MOA_AGGREGATOR_REASONING=medium

# Agentic tool loop
MOA_TOOL_MODE=m3judge
MOA_STRONG=minimax-m3-oai
MOA_M3_FALLBACK=minimax-m2.7
MOA_SUMMARIZER=deepseek-v4.1-flash
MOA_PANEL_OTHERS=glm-5.3-flash-go,gpt-6-luna
```

### Key Efficiency & Accuracy Knobs
- **TypeSafe Jev auto prompt router (`MOA_PROMPT_STYLE=auto`):** Uses a cheap non-generative TypeSafe Jev `Choice` call (`JEV_PROMPT_STYLE_QUESTIONS`, cached in LRU `_PROMPT_STYLE_CACHE`, with an analytical-first heuristic fallback if Jev is offline) to pick `CODE_AGGREGATOR_SYSTEM_PROMPT` for coding/algorithm tasks and `AGGREGATOR_SYSTEM_PROMPT` for security audits, code reviews, trade-off tables, and explanations. Override with `code` or `essay` anytime, or run `design:classic-auto`.
- **Conversation summary cache (`MOA_SUMMARY_CACHE_SIZE=256`):** `summarize_request()` caches per `(session_scope, summarizer_model, system + user prompts)`, avoiding repeated summarizer calls across agent tool turns while isolating sessions and invalidating automatically on new user follow-ups.
- **Reasoning-effort asymmetry & `32K` thinking budget:** Keep `MOA_PROPOSER_REASONING=minimal` for fast drafters and `MOA_PROPOSER_REASONING_OVERRIDES` (`deepseek-v4.1-flash:high`) for DeepSeek V4.1 Flash 1214. `config.max_tokens_for()` automatically raises `high`/`max` reasoning models to `MOA_PROPOSER_HIGH_MAX_TOKENS=32768` so hidden chain-of-thought cannot starve code output (and reserves ≥4,096 output tokens on MiniMax Anthropic extended thinking).
- **Proposer quorum & straggler cutoff:** `moa.gather_proposers_with_quorum()` cancels hung stragglers once `MOA_PROPOSER_QUORUM=2` valid drafts arrive (respecting `MOA_PROPOSER_MIN_WAIT_HIGH=95s` + `MOA_PROPOSER_GRACE_SECONDS=25s`), with automatic fallback to the best proposer draft if the aggregator times out or returns empty — cutting mean hard-task latency by **−24.5%**.
- **Execution-guided MoA (`code_verify.py`, opt-in `MOA_EXEC_VERIFY=1` / `design:exec-*`):** Parses public prompt samples (AtCoder stdin/stdout & LeetCode `class Solution` examples, strictly blind to hidden tests), executes drafts in the isolated subprocess sandbox, filters sample-failing candidates before **Jev 1.16.0** votes, runs targeted verify-and-repair on aggregated output, and reverts any regression to the best sample-passing proposer draft.

---

## Security Hardening Defaults

`server.py`, `providers.py`, `moa.py`, and `moa_designs.py` ship hardened by default:

- **Fail-closed constant-time auth & loopback bind:** `HOST` defaults to `127.0.0.1` and empty `PROXY_API_KEY` fails closed (HTTP 503) unless `MOA_ALLOW_INSECURE_NO_AUTH=1` is explicitly enabled. Bearer tokens use `hmac.compare_digest()` and startup refuses non-loopback binds without auth.
- **Request validation, body limits, rate limiting & cancellation:** Rejects payloads > `MOA_MAX_REQUEST_BYTES` (2 MiB, HTTP 413), enforces per-client `MOA_RATE_LIMIT_RPM` (120/min, HTTP 429) + `MOA_MAX_CONCURRENT_REQUESTS` (16) + `MOA_REQUEST_TIMEOUT` (300s), validates strict boolean `stream`, `n == 1`, positive capped `max_tokens`, and allowlists upstream fields (stripping client `thinking`/`reasoning_effort` overrides). Disconnected SSE streams immediately cancel background `_with_heartbeats` tasks.
- **Gated virtual routes & scoped sessions:** Benchmark routes (`baseline:*`, `design:*`, `agent:*`) and FastAPI `/docs`/`/openapi.json` are disabled by default (`MOA_EXPOSE_BENCH_DESIGNS=0`, `MOA_EXPOSE_API_DOCS=0`). Client `x-opencode-session` headers are regex-validated, HMAC-scoped per authenticated principal, and kept active across all streaming generators.
- **Prompt-injection isolation & agentic guardrails:** Untrusted candidate drafts and summaries are separated out of `role: "system"` into escaped `<candidate>` / `<advisory_draft>` user-role blocks. Returned tool calls are validated against caller-declared tool names and JSON schemas (`MOA_VALIDATE_TOOL_CALLS=1`), and optional `MOA_JUDGE_FAIL_CLOSED=1` + `MOA_JUDGE_REVIEW_FIRST_TURN=1` enforce fail-closed tool gating.
- **Safe logging, opaque errors, HTTPS & `0600` cache files:** Prompt previews and raw judge bodies are redacted unless `MOA_LOG_PROMPTS=1`; streaming/500 errors return opaque messages with `request_id`; `providers.validate_provider_urls()` enforces `https://` on remote upstreams (`follow_redirects=False`); `DraftCache` writes bounded LRU files atomically with `0600` permissions.

---

## Providers, Protocols & Token-Burn Policy

| Provider | Protocol | Default Endpoint | Registered Model Keys |
|---|---|---|---|
| **MiniMax Token Plan** | Anthropic Messages | `https://api.minimaxi.com/anthropic` | `minimax-m4`, `minimax-m3`, `minimax-m3.1-flash` |
| **MiniMax OpenAI** | OpenAI (tools) | `https://api.minimaxi.com/v1` | `minimax-m4-oai`, `minimax-m3-oai`, `minimax-m3.1-flash-oai`, `minimax-m2.7` |
| **OpenCode Go** | OpenAI (tools) | `https://opencode.ai/zen/go/v1` | `gpt-6-luna`, `gpt-5.6-luna`, `glm-5.3-go`, `glm-5.3-flash-go`, `deepseek-v4.1-flash` (`1214`), `deepseek-v4.1-flash-fast`, `deepseek-v4-pro`, `qwen4-max`, `qwen3.8-max`, `qwen3.8-flash`, `qwen3.7-plus`, `mimo-v2.6-pro`, `mimo-v2.6-flash`, `claude-haiku-5.5` |
| **TypeSafe Jev** | System One REST | `https://api.typesafe.ai/v1/systemone` | `jev-1.16.0` (`jev-preview`, LTSafe default), `jev-latest` (`jev-1.14.0`) — typed `Noul` / `Choice` / `Score` decisions |
| **z.ai Coding Plan** *(optional)* | OpenAI | `https://api.z.ai/api/coding/paas/v4` | `glm-5.2`, `glm-5.3`, `glm-5.3-flash` |
| **Local `llama-server`** *(optional)* | OpenAI | `http://127.0.0.1:8080/v1` | `qwen4-35b-a3b-lite` |

### OpenCode Go Notes & Policy Guard
- **Per-conversation session header:** `providers.py` automatically attaches a stable per-conversation `x-opencode-session` header (required by OpenCode Go for routing & prompt caching) and retries without `thinking` if an OpenAI Responses model (`gpt-6-luna`) rejects it on tool-calling requests.
- **Token-burn guard (`MOA_ENFORCE_OPENCODE_POLICY=1`):** Enforced automatically inside `code_bench.py` and optionally in `server.py`:
  - **Blocked on OpenCode Go:** `argon` (`gemini-4-argon`), `kimi` (`kimi-k3`, `kimi-k3.1-pro`, `kimi-k2.7-code`), and `glm-4*` / `glm-5.4`.
  - **Allowed on OpenCode Go:** `glm-5.3-go` (`glm-5.3`), `glm-5.3-flash-go` (`glm-5.3-flash`), `gpt-6-luna`, `deepseek-v4-pro`, `deepseek-v4.1-flash`, `qwen4-max`, `qwen3.8-*`, `mimo-v2.6-*`, `claude-haiku-5.5`.

---

## Agentic Tool Modes (`MOA_TOOL_MODE`)

> Keep `MOA_DRIVER`, `MOA_STRONG`, and `MOA_AGGREGATOR` on OpenAI-protocol keys; the tool router verifies all three before dispatching.

| Mode | Behavior | Best For |
|---|---|---|
| **`m3judge`** *(default)* | `MOA_STRONG` (`minimax-m3-oai`) drives tools; **TypeSafe Jev** approves/rejects each post-tool step (up to `MOA_JUDGE_ROUNDS` rethinks, fails open); final answer runs 3-outcome synthesis. | High accuracy on MiniMax Token Plan with minimal OpenCode Go burn. |
| **`passthrough`** | Forwards tool requests directly to `MOA_AGGREGATOR` (e.g. `gpt-6-luna`) with zero MoA overhead. | Fastest & simplest single-model agentic coding. |
| **`driver`** | Cheap `MOA_DRIVER` (or local `qwen4-35b-a3b-lite`) runs the tool loop; panel + `MOA_AGGREGATOR` synthesize only final answers. | Low-cost Fusion-style tool loops. |
| **`diffgate`** | `DIFFGATE_DRIVER` drives tools; `DIFFGATE_DIFFICULTY_MODEL` scores step difficulty (1–10); `DIFFGATE_JUDGE` reviews every step and `DIFFGATE_JUDGE2` joins when `difficulty > DIFFGATE_THRESHOLD` (never calls Jev). | Pure LLM-judged tool gating without TypeSafe. |
| **`panel`** | Runs the proposer panel on every turn and injects truncated advisory drafts (`MOA_DRAFT_MAX_CHARS`) into `MOA_AGGREGATOR`. | Maximum per-turn context diversity (highest token cost). |

<details>
<summary>Optional: Running <code>diffgate</code> or a local <code>Qwen4-35B-A3B-Lite</code> driver</summary>

### `diffgate` configuration
```env
MOA_TOOL_MODE=diffgate
DIFFGATE_DRIVER=minimax-m3.1-flash-oai
DIFFGATE_PANEL=deepseek-v4.1-flash
DIFFGATE_JUDGE=glm-5.3-flash-go
DIFFGATE_JUDGE2=deepseek-v4-pro
DIFFGATE_DIFFICULTY_MODEL=deepseek-v4.1-flash
DIFFGATE_THRESHOLD=6
DIFFGATE_JUDGE_ROUNDS=2
DIFFGATE_PROPOSE_TIMEOUT=240
DIFFGATE_FALLBACK=minimax-m3-oai
```

### Local driver: `Qwen4-35B-A3B-Lite` (`llama.cpp`)
1. Place the `IQ2_XXS` GGUF weights in `~/models/qwen4-lite/` (`Poindexter-Labs/Qwen4-35B-A3B-Lite`).
2. Start `llama-server` on port `:8080`:
   ```bash
   CTX=4096 ./scripts/run_qwen4_lite_cpu.sh ~/models/qwen4-lite
   ```
3. Configure `.env`:
   ```env
   LOCAL_LLM_BASE_URL=http://127.0.0.1:8080/v1
   LOCAL_LLM_API_KEY=local
   QWEN4_LITE_MODEL=Qwen4-35B-A3B-Lite
   MOA_TOOL_MODE=driver
   MOA_DRIVER=qwen4-35b-a3b-lite
   ```
</details>

---

## Programming Benchmark Suite (`code_bench.py`)

Evaluates whether MoA **increases or decreases** programming ability with objective unit-test scores (`pass@1`), **Δ vs. best single baseline**, **fixed/broken** problem counts, and per-provider token burn — **no Docker required**.

- **Track A (Single-Turn):** `livecodebench` (official LiveCodeBench `v6`, public + private hidden tests), `humaneval+` & `mbpp+` (official EvalPlus base + fuzz tests), `bigcodebench-hard` (`v0.1.4`, locally runnable stdlib filter or full export), and `builtin-code` (15 offline easy/medium/hard tasks). Disk-backed `DraftCache` reuses proposer drafts across MoA designs while attributing full token costs fairly.
- **Track B (Agentic Multi-File):** 12 multi-file Python repository bug-fixing tasks (4 easy, 4 medium, 4 hard) using real OpenAI tools (`list_files`, `read_file`, `write_file`, `replace_in_file`, `run_tests`), graded blind by hidden `pytest` suites.

### Measured Benchmark Highlights

| Suite | Winning Design | Pass@1 | Δ vs. Best Single | Key Takeaway |
|---|---|---:|---:|---|
| **Beyond-Ceiling 4-Tier — v5.2 (16: AC 2722–3352, CF 2900–3500, 4 Systems Fns)** | `v5:exec-jev116-v5` | **93.8%** (15/16) | **+37.6%** vs `ds-1214@high-32k` (9/16), **+56.3%** vs `gpt-6-luna` (6/16), **+6.3%** vs v5.1 (14/16) | **Solved Codeforces Elo 3500 `cf:2062_H` (`30/30 AC`, `6.77s` pure CPython all-1s `14×14`, beating Gemini Carbon High `19/30 TLE`!)** via Jev very-difficult routing (`claude-haiku-5.5` `128K`, no `gpt-6-luna`, `glm-5.3-flash-go` #1 fallback) + pure-stdlib CPython 72-bit Kronecker bigint packing! |
| **Beyond-Ceiling 4-Tier — v5.1 (16: AC 2722–3352, CF 2900–3500, 4 Systems Fns)** | `v5:exec-jev116-v5` | **87.5%** (14/16) | **+31.3%** vs `ds-1214@high-32k` (9/16), **+50.0%** vs `gpt-6-luna` (6/16), **+6.3%** vs v4 (13/16) | **14/14 (100%)** across T1, T2 (**all AtCoder up to Elo 3352 `abc398_g` 25/25 AC!**), and T4 (4/4 Systems Fns); 64K anti-truncation + protected specialist quorum + `glm-5.3-flash-go` #1 fallback + soft deadline budget + truth-table induction + TLE/counterexample Plan-Then-Code |
| **Beyond-Ceiling 4-Tier — v4 (16: AC 2722–3352, CF 2900–3500, 4 Systems Fns)** | `v4:exec-jev116-v4` | **81.2%** (13/16) | **+25.0%** vs `ds-1214@high-32k` (9/16), **+43.7%** vs `gpt-6-luna` (6/16), **+6.2%** vs v3 (12/16) | **13/13 (100%)** on every task below Elo 3352 (**4/4** Systems Fns); fuzz-oracle `ADV_FIXED` + `PLAN_RESCUE` on CF 2900 + `SPEC_PRES` on Elo 3142 |
| **Beyond-Ceiling 4-Tier — v3 (16: AC 2722–3352, CF 2900–3500, 4 Systems Fns)** | `v3:exec-jev116-v3` | **75.0%** (12/16) | **+18.8%** vs `ds-1214@high-32k` (9/16), **−18.2% OC tok** vs v2 (`614.7K` vs `751.7K`) | Beat 3-model single Oracle Union (11/16) by solving `fn:reactive_spreadsheet` (0/4 singles); solved CF 2900 `2001_E2` + CF 3100 `2046_D` |
| **Hardest 11 — v2 Exec-Guided (8 LCB HARD + 3 ARC Div 1)** | `v2:exec-opt1-moa` & `v2:exec-jev116-top2-gpt6` | **100.0%** (11/11 true; 9/11 stock LCB*) | **+9.1%** vs `ds-1214@high-32k` (10/11), **−24.5% lat & −7.8% OC tok** vs v1 | Upgrades #1/#2/#3 fixed `3733` Jev pick, `arc192_b` 260s timeout & `arc190_a` regression |
| **Hardest 11 — v1 (8 LCB HARD + 3 ARC Div 1)** | `new:opt1-moa-ds1214-hi` | **81.8%** (9/11) | **+9.1%** vs `ds-v4.1-flash-1214@high` (8/11), **+27.3%** vs `gpt-6-luna` (6/11) | DS-1214 solo jumped +62.5% over old DS-Pro (6/8 vs 1/8); `jev-1.16.0` beat `jev-1.14.0` by **+18.2%** (`8/11` vs `6/11`) |
| **5-Level Ladder (L1–L4 Algos)** (12) | Option 1 MoA & Gemini 4 Neon | **100.0%** (12/12) | **+8.3%** vs `gpt-6-luna` (11/12), **+25.0%** vs `qwen4-max` (9/12) | Option 1 MoA solved ARC Div 1 `arc196_c` where both single models failed |
| **Server Security Audit** (20 areas) | Option 1 MoA (`essay`) | **78%** (15.5/20, 0 FP) | **+35%** vs `gpt-6-luna` single (43%, 8.5/20) | MoA nearly doubled verified findings over single model while filtering proposer noise |
| **LiveCodeBench v6 HARD** (8) | `hard:classic-code-gpt6` | **75.0%** (6/8) | **+12.5%** vs `qwen4-max` (62.5%), **+25.0%** vs `gpt-6-luna` (50.0%) | Solved `abc397_g` (0/5 singles solved); `classic-essay` dropped to **50.0%** (-25%) |
| **LiveCodeBench v6 Easy+Med** (16) | `exp:jev-escalate` / `gpt-6-luna` / `minimax-m4` | **100.0%** (16/16) | **+18.8%** over `glm-5.3-flash-go` (81.2%) | Cheapest 100% MoA (**43.9K OC tok**, 56.2% escalation) |
| **Builtin Code** (15) | `jev-select-flash` | **100.0%** (15/15) | **+20.0%** over `glm-5.3-flash-go` (80.0%) | Zero aggregator tokens; Jev picked passing code on 4/4 disagreements |
| **Agentic Multi-File** (8 med+hard) | `exp-agent:m3judge-jev` & `gpt-6-luna` | **100.0%** (8/8) | **+25% to +50%** over `minimax-m3-oai` (50–62.5%) | Jev rejected 37 bad steps vs LLM `diffgate` 70/0 at 2.26× OC tokens |

### Commands

```bash
# Inspect models, policy status, designs, and presets
.venv/bin/python code_bench.py list-models
.venv/bin/python code_bench.py list-designs

# Dry-run plan + policy validation (zero API calls)
.venv/bin/python code_bench.py plan --suite livecodebench --difficulty medium,hard --limit 16 --preset default-single
.venv/bin/python code_bench.py plan --agentic --difficulty medium,hard --limit 8 --preset default-agentic

# Track A — Single-turn coding
.venv/bin/python code_bench.py run --suite builtin-code --preset fast-smoke
.venv/bin/python code_bench.py run --suite livecodebench --difficulty easy,medium --limit 16 --preset default-single
.venv/bin/python code_bench.py run --suite humaneval+ --limit 30 --preset jev-ablation

# Track B — Multi-file agentic tool calling
.venv/bin/python code_bench.py run-agentic --difficulty medium,hard --limit 8 --preset default-agentic

# Custom MoA topologies / model lineups
.venv/bin/python code_bench.py run --suite livecodebench --limit 12 \
  --design-file examples/custom_designs.json \
  --designs "baseline:minimax-m3,baseline:glm-5.3-go,custom:glm53-agg-panel,custom:jev-select-glm-ds-mm"

# Compare saved runs and generate the editorial HTML infographic (results/report.html)
.venv/bin/python code_bench.py compare results/code_bench_*.json
.venv/bin/python code_bench.py html
```

### External Benchmark Tools via `server.py` Virtual Routes
When `MOA_EXPOSE_BENCH_DESIGNS=1` is set, `server.py` advertises `baseline:<model>`, `design:<name>`, and `agent:<name>` on `/v1/models` and `/v1/chat/completions`, letting external tools (EvalPlus, BigCodeBench, Aider Polyglot, Inspect AI, mini-SWE-agent) benchmark any design against a single running proxy:

```bash
MOA_EXPOSE_BENCH_DESIGNS=1 MOA_ENFORCE_OPENCODE_POLICY=1 .venv/bin/python server.py
./scripts/run_external_bench.sh evalplus design:jev-select
```

---

## General-QA Combination Benchmark (`bench.py`)

For quick LLM-judged comparisons across `questions.jsonl`:

```bash
.venv/bin/python bench.py list-models
.venv/bin/python bench.py plan
.venv/bin/python bench.py run --questions 4 --max-combos 4
```

---

## Testing & Project Structure

Run the full unit, security & calibration test suite (130 tests, zero network calls):

```bash
.venv/bin/pytest -q test_diffgate.py test_code_bench.py test_security_and_jev_router.py
```

| Path | Purpose |
|---|---|
| `server.py` | OpenAI-compatible HTTP proxy (`moa-best` + virtual `baseline:*` / `design:*` / `agent:*` routes) |
| `moa.py` | Core MoA orchestration (`run_moa`, `m3judge`, `diffgate`, cached `summarize_request`) |
| `providers.py` | Protocol-aware model registry, `x-opencode-session` routing, OpenCode Go policy guard, usage telemetry |
| `config.py` | Production recipe, prompt styles (`code`/`essay`/`auto`), Jev & `diffgate` configuration |
| `moa_designs.py` | Modular single-turn & agentic MoA design registry (`exec-jev116-v5`, `exec-opt1-v5`, `exec-jev116-v4`, `exec-opt1-moa`, `classic-auto`) + 0600 bounded `DraftCache` |
| `code_verify.py` | Public-sample extractor & sandboxed execution verifier for Execution-Guided MoA verify-and-repair |
| `code_adv_verify.py` | Blind test-time adversarial verification engine (self-validated brute-force fuzz oracle, empirical small-N truth-table induction, stress TLE & spec-edge probes) |
| `code_bench.py` | Execution-verified programming benchmark CLI (Track A, Track B, compare, HTML report) |
| `benchmarks/` | Isolated subprocess evaluators (`sandbox.py`), official dataset loaders (`datasets.py`), 12 multi-file agentic tasks & runner |
| `scripts/render_html_report.py` / `render_ladder_html.py` | Generates self-contained editorial HTML infographics (`results/report.html`, `results/ladder_report.html`) |
| `scripts/run_ladder.py` / `run_security_audit.py` / `run_new_ds_jev_hard.py` / `retest_exec_moa_hard.py` | Reproducible 5-level ladder, security audit, DS-1214/Jev-1.16 & v2 Exec-MoA benchmark harnesses |
| `scripts/run_external_bench.sh` | Command generator for EvalPlus, BigCodeBench, Aider, Inspect AI, and mini-SWE-agent |
| `scripts/run_qwen4_lite_cpu.sh` | Starts local CPU `llama-server` for `qwen4-35b-a3b-lite` |
| `examples/` | Custom design templates (`custom_designs.json`) and full benchmark matrix (`live_experiment.json`) |
| `bench.py` / `questions.jsonl` | General-QA LLM-judge combination benchmark |
| `test_diffgate.py` / `test_code_bench.py` / `test_security_and_jev_router.py` | Automated test suite (130 tests) |
| `.env.example` | Environment template (copy to `.env`; `.env`, `.bench_cache/`, and `results/` are gitignored) |
