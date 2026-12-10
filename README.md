# MOA proxy + combination benchmark

Two tools over your three model providers:

1. **`bench.py`** — finds which **3-proposers + 1-aggregator** line-up gives the best
   answers, using an LLM judge over a question set. *(the thing you asked for)*
2. **`server.py`** — serves the chosen line-up as one OpenAI-compatible model
   (`moa-best`) that any client can call.

## Providers & protocols

| Provider | Protocol | Endpoint | Models |
|---|---|---|---|
| MiniMax | **Anthropic** Messages | `https://api.minimaxi.com/anthropic` | `minimax-m3`, `minimax-m3.1-flash` |
| MiniMax OpenAI | OpenAI | `https://api.minimaxi.com/v1` | `minimax-m3-oai`, `minimax-m3.1-flash-oai` |
| z.ai (GLM Coding Plan) | OpenAI | `https://api.z.ai/api/coding/paas/v4` | `glm-5.2`, `glm-5.3`, `glm-5.3-flash` |
| OpenCode Go ("opencode go") | OpenAI | `https://opencode.ai/zen/go/v1` | `deepseek-v4-pro`, `deepseek-v4-flash`, `deepseek-v4.1-flash`, `gemini-4-argon`, `mimo-v2.5`, `qwen3.7-plus` |

Keys are already in `.env`. These are the **subscription** endpoints (z.ai Coding
Plan and OpenCode Go), *not* the pay-per-token ones — pointing a valid key at the
wrong base URL returns "insufficient balance". All six models were verified
generating live on 2026-06-20. `python bench.py list-models` prints the full
catalog if you want to swap any id in `.env`.

`minimax-m3.1-flash`, `minimax-m3.1-flash-oai`, `deepseek-v4.1-flash`,
`glm-5.3-flash`, and `gemini-4-argon` ship with placeholder upstream ids.
Confirm them with `python bench.py list-models` before a live diffgate run.
Set `MINIMAX_M31_FLASH_MODEL`, `MINIMAX_M31_FLASH_OAI_MODEL`,
`DEEPSEEK_V41_FLASH_MODEL`, `GLM_53_FLASH_MODEL`, and `GEMINI_4_ARGON_MODEL`.
Leave `MINIMAX_MODEL`, `MINIMAX_OAI_MODEL`, `DEEPSEEK_FLASH_MODEL`, and
`GLM_53_MODEL` on the ids the other modes already use. `gemini-4-argon` is
registered on OpenCode Go.

> **Note:** "deepseek flash 4" is the id `deepseek-v4-flash`. The reasoning models
> (deepseek / glm / mimo) need a real token budget — with a tiny `max_tokens` they
> spend it all "thinking" and return an empty answer. The benchmark default of
> 1024 is fine.

## Setup

```bash
cd moa-proxy
python -m venv .venv && source .venv/bin/activate     # Python 3.9+
pip install -r requirements.txt
# .env already contains your keys
```

## Benchmark — find the best combination

```bash
python bench.py list-models      # configured + live-available models per provider
python bench.py plan             # combinations + call-count estimate (NO api calls)
python bench.py run              # run it; prints a leaderboard + saves results/
```

**What a combination is:** 3 proposers answer in parallel, then 1 aggregator
synthesizes their answers into the final response. The benchmark scores each
line-up's final answer.

**Modes (`--combos`):**
- `distinct` (default) — the 3 proposers span the 3 providers (MiniMax + GLM +
  one opencode model); the aggregator is another opencode model. With your pool
  that's **12 combinations** — directly answers "best 3-API + 1-aggregator setup".
- `all` — every 3-proposer/1-aggregator combo from the model pool.

**How it scores:** an LLM judge (`--judge`, default `deepseek-v4-pro`) rates each
final answer 1–10 on correctness → completeness → reasoning → clarity, against a
reference answer where one exists (see `questions.jsonl`). Combos are ranked by
mean score, tie-broken by latency. Proposer answers are **cached per (model,
question)** and reused across combos, so cost stays low.

**Output:** a console leaderboard, plus `results/results_*.json` and
`results/leaderboard_*.md`. The winner is printed as ready-to-paste `.env` lines.

Useful flags: `--questions N` (subset), `--max-combos K` (sample), `--concurrency N`,
`--judge MODEL`, `--pool a,b,c`, `--proposer-reasoning`, `--agg-reasoning`,
`--proposer-max-tokens`, `--agg-max-tokens`, `--proposer-temp`, `--agg-temp`.

```bash
# quick shakeout: 2 questions, cap to 4 combos
python bench.py run --questions 2 --max-combos 4
```

> **Judge caveat:** the default judge (`deepseek-v4-pro`) is also a contestant, so
> there's mild self-preference bias. Use an independent judge (e.g. `--judge
> minimax-m3`) for a cleaner ranking.

## Tuning: reasoning-effort asymmetry (Fusion-style)

The highest-leverage efficiency knob, straight from the Fusion playbook: **the
panel doesn't need to think hard — only the judge does.** Both the proxy and the
benchmark apply this:

| Role | Thinking | Max tokens | Why |
|---|---|---|---|
| Panel (proposers) | **off** (`minimal`) | 1024 | Fast, cheap, diverse drafts |
| Judge (aggregator) | **on** (`high`) | 4096 | Deep synthesis is where quality is made |

Verified on OpenCode Go: `thinking:{type:disabled}` drops reasoning tokens to
**zero** (graded `reasoning_effort` is accepted but not honored, so the on/off
flag is what we use; unsupported providers fall back automatically). A bonus:
turning panel thinking off also fixes reasoning models returning *empty* drafts
when they'd otherwise spend the whole token budget thinking.

Measured on this recipe: panel drafts ~2–4s each, judge synthesis ~7s.

Override per run, e.g. let the panel think a little:
```bash
python bench.py run --proposer-reasoning low --agg-reasoning high
```
or in `.env`: `MOA_PROPOSER_REASONING`, `MOA_AGGREGATOR_REASONING`,
`MOA_PROPOSER_MAX_TOKENS`, `MOA_AGGREGATOR_MAX_TOKENS`.

> Two LLM roles called "judge": the **aggregator-judge** synthesizes the final answer
> (thinks hard); the **scoring-judge** in `bench.py` only emits a 1–10 verdict
> (thinking off, for reliable JSON). Different jobs.
>
> Tool-call review in `m3judge` mode is not either of those. After each tool result,
> [Jev](https://docs.typesafe.ai/models) (`JEV_MODEL`, default `jev-latest`) approves
> or rejects M3's next tool call via `POST /v1/systemone`. Set `TYPESAFE_API_KEY`.
> A missing key or an API error fails open (the call is approved). Final answers
> still go through `MOA_AGGREGATOR`.
>
> `diffgate` reviews tool calls with chat models. See [Run diffgate](#run-diffgate).

## Run diffgate

Set `MOA_TOOL_MODE=diffgate`. Point the client at `http://localhost:8000/v1` with model `moa-best`, and send `tools` as usual.

The first step of a turn forwards `DIFFGATE_DRIVER`. The default key is `minimax-m3.1-flash-oai`. After a tool result, `DIFFGATE_DIFFICULTY_MODEL` scores the next step from 1 to 10, once for that turn. `DIFFGATE_JUDGE` reviews the proposed calls as JSON. The default key is `glm-5.3-flash`. It uses the same sound-next-step bar as Jev. This mode never calls `jev_systemone`. When the score is greater than `DIFFGATE_THRESHOLD`, `DIFFGATE_JUDGE2` also checks those calls and the previous tool step. The default key is `gemini-4-argon`, and the default threshold is 6. A score of 6 uses the first judge only. The call ships when every judge on that list approves.

A proposal with no tool call runs `DIFFGATE_PANEL`, default `deepseek-v4.1-flash`, and then `AGGREGATOR` on the 3-outcome prompt. The driver text is Candidate A.

A score that is missing or outside 1 to 10 becomes 1, so the second judge stays off. A failed judge request approves the call. After `DIFFGATE_JUDGE_ROUNDS` rejections, the proxy returns the tool call even when a judge still rejects it.

Keep `MOA_DRIVER`, `MOA_STRONG`, and `AGGREGATOR` on OpenAI-protocol keys. The router checks those three keys before it reads `MOA_TOOL_MODE`.

Copy these lines into `.env`.

```
MOA_TOOL_MODE=diffgate
DIFFGATE_DRIVER=minimax-m3.1-flash-oai
DIFFGATE_PANEL=deepseek-v4.1-flash
DIFFGATE_JUDGE=glm-5.3-flash
DIFFGATE_JUDGE2=gemini-4-argon
DIFFGATE_DIFFICULTY_MODEL=deepseek-v4-flash
DIFFGATE_THRESHOLD=6
DIFFGATE_JUDGE_ROUNDS=2
DIFFGATE_PROPOSE_TIMEOUT=240
DIFFGATE_FALLBACK=minimax-m3-oai
DIFFGATE_M31_REASONING=max
DIFFGATE_DEEPSEEK_V41_REASONING=max
DIFFGATE_GLM_53_FLASH_REASONING=max
DIFFGATE_GEMINI_ARGON_REASONING=high
```

Default reasoning for those keys is **max** for MiniMax M3.1, Deepseek flash V4.1, and GLM 5.3 Flash, and **high** for Gemini 4 Argon. The proxy sends both `thinking.type=enabled` and `reasoning_effort` so gateways that honor either still get the level.

## Local driver: Qwen4-35B-A3B-Lite (llama.cpp)

To drive the tool loop with a local GGUF (Fusion-style `MOA_TOOL_MODE=driver`):

1. Put the IQ2_XXS weights under `~/models/qwen4-lite/` (same layout as the Drive
   `qwen4-lite/models` folder, or Hugging Face `Poindexter-Labs/Qwen4-35B-A3B-Lite`).
2. Install `llama-server` b13005 (Ubuntu x64 CPU build is fine without a GPU).
3. Start the local OpenAI-compatible server on **:8080** (MOA keeps **:8000**):

```bash
CTX=4096 ./scripts/run_qwen4_lite_cpu.sh ~/models/qwen4-lite
```

4. Point the recipe at it in `.env`:

```
LOCAL_LLM_BASE_URL=http://127.0.0.1:8080/v1
LOCAL_LLM_API_KEY=local
QWEN4_LITE_MODEL=Qwen4-35B-A3B-Lite
MOA_TOOL_MODE=driver
MOA_DRIVER=qwen4-35b-a3b-lite
```

On CPU-only machines use a small context (`CTX=4096`) and leave MTP off. The
logical model key `qwen4-35b-a3b-lite` is registered in `providers.py` against
the `local` OpenAI provider.

## Proxy — serve the winning combination

Set the panel + judge in `.env` (current default = benchmark-winning Option 1):

```
MOA_PROMPT_STYLE=code
MOA_SUMMARY_CACHE_SIZE=256
MOA_ENFORCE_OPENCODE_POLICY=1
MOA_PROPOSERS=gpt-6-luna,glm-5.3-flash-go,deepseek-v4-pro
MOA_AGGREGATOR=gpt-6-luna
MOA_PROPOSER_REASONING=minimal
MOA_AGGREGATOR_REASONING=medium
MOA_TOOL_MODE=m3judge
MOA_STRONG=minimax-m3-oai
MOA_M3_FALLBACK=minimax-m2.7
MOA_SUMMARIZER=deepseek-v4.1-flash
MOA_PANEL_OTHERS=glm-5.3-flash-go,gpt-6-luna
```

Run it:

```bash
set -a && source .env && set +a
python server.py            # http://0.0.0.0:8000
```

Point any OpenAI client at it:

| Setting | Value |
|---|---|
| `base_url` | `http://localhost:8000/v1` |
| `api_key` | your `PROXY_API_KEY` (any non-empty string if auth left disabled) |
| `model` | `moa-best` |

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="local-key")
print(client.chat.completions.create(
    model="moa-best",
    messages=[{"role": "user", "content": "Explain CAP theorem."}],
).choices[0].message.content)
```

Streaming is supported (proposers run first, then the aggregator answer streams).
`smoke_test.py` is a ready-made client check.

## Files

| File | Purpose |
|---|---|
| `providers.py` | Protocol-aware model registry (Anthropic for MiniMax, OpenAI for the rest) |
| `bench.py` | Combination benchmark + LLM judge + leaderboard |
| `questions.jsonl` | Benchmark questions (edit/extend freely) |
| `moa.py` | MOA orchestration (proposers → aggregation) |
| `server.py` | OpenAI-compatible proxy |
| `config.py` | Proxy recipe + settings |
| `.env` | Credentials + recipe (already filled in) |
| `smoke_test.py` | Proxy client check |
| `moa_designs.py` | Modular single-turn & agentic MoA design registry + proposer draft cache |
| `code_bench.py` | Execution-verified programming benchmark CLI (Track A & Track B + leaderboards) |
| `benchmarks/` | Isolated subprocess evaluators, official dataset loaders, and 12 multi-file agentic tasks |
| `examples/custom_designs.json` | Template for defining custom MoA topologies & model lineups |
| `scripts/run_external_bench.sh` | Commands to run EvalPlus, BigCodeBench, Aider, Inspect AI, or mini-SWE-agent against `server.py` |

## Programming ability benchmark (`code_bench.py`)

Measures objectively (unit-test verified `pass@1`, **Δ vs best single baseline**, **fixed/broke** problem counts, and per-provider token burn) whether different MoA designs **increase or decrease** programming ability — with **zero Docker dependency**.

### Token-burn policy (enforced automatically in `code_bench.py`)
- **MiniMax Token Plan:** `minimax-m3`, `minimax-m3-oai`, `minimax-m3.1-flash`, `minimax-m3.1-flash-oai`, `minimax-m2.7`
- **OpenCode Go (`https://opencode.ai/zen/go/v1`):**
  - **Allowed:** `glm-5.3-go` (`glm-5.3`), `glm-5.3-flash-go` (`glm-5.3-flash`), `deepseek-v4-pro`, `deepseek-v4-flash`, `deepseek-v4.1-flash`, `gpt-5.6-luna`, `qwen3.7-plus`, `mimo-v2.5`, etc.
  - **Blocked (high token burn):** `argon` (`gemini-4-argon`), `kimi` (`kimi-*`), and `glm-4` / `glm-5.4`
- **TypeSafe Jev (`jev-latest`):** used for cheap typed selection (`jev-select`), adaptive escalation (`jev-escalate`), tool-call gating (`agent:m3judge`), and hybrid difficulty gating (`agent:diffgate-jev`).

### Commands

```bash
# 1. Inspect allowed/blocked models + live OpenCode Go catalog
.venv/bin/python code_bench.py list-models
.venv/bin/python code_bench.py list-designs

# 2. Dry-run experiment plan (no API calls; validates policy)
.venv/bin/python code_bench.py plan --suite livecodebench --difficulty medium,hard --limit 18 --preset default-single
.venv/bin/python code_bench.py plan --agentic --limit 12 --preset default-agentic

# 3. Track A — Single-turn coding (LiveCodeBench v6 / HumanEval+ / MBPP+ / BigCodeBench-Hard / builtin-code)
.venv/bin/python code_bench.py run --suite builtin-code --preset fast-smoke
.venv/bin/python code_bench.py run --suite livecodebench --difficulty medium,hard --limit 18 --preset default-single
.venv/bin/python code_bench.py run --suite humaneval+ --limit 30 --preset jev-ablation

# 4. Track B — Multi-file agentic tool-calling (tests passthrough vs m3judge+Jev vs diffgate vs diffgate-jev vs driver)
.venv/bin/python code_bench.py run-agentic --limit 12 --preset default-agentic

# 5. Custom MoA designs & model combinations
.venv/bin/python code_bench.py run --suite livecodebench --limit 12 \
  --design-file examples/custom_designs.json \
  --designs "baseline:minimax-m3,baseline:glm-5.3-go,custom:glm53-agg-panel,custom:jev-select-glm-ds-mm"

# 6. Merge & compare multiple saved JSON reports, or render editorial HTML infographic
.venv/bin/python code_bench.py compare results/code_bench_*.json
.venv/bin/python code_bench.py html          # -> results/report.html
```

### Using external coding benchmark tools against `server.py`

`server.py` also exposes named virtual routes (`baseline:<model>`, `design:<name>`, `agent:<name>`) on `/v1/models` and `/v1/chat/completions`, so tools like EvalPlus, BigCodeBench, Aider Polyglot, Inspect AI, or mini-SWE-agent can test any single model or MoA design against one server:

```bash
MOA_ENFORCE_OPENCODE_POLICY=1 .venv/bin/python server.py
./scripts/run_external_bench.sh evalplus design:jev-select
```
