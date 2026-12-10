#!/usr/bin/env bash
# Helper reference for running external OpenAI-compatible coding benchmark tools
# directly against `server.py` (which exposes `baseline:<model>`, `design:<name>`,
# and `agent:<name>` routes while enforcing the OpenCode Go token-burn policy).
#
# Usage:
#   1. Start the proxy in terminal 1:
#        MOA_ENFORCE_OPENCODE_POLICY=1 .venv/bin/python server.py
#   2. Print commands for a tool + model route:
#        ./scripts/run_external_bench.sh evalplus baseline:minimax-m3
#        ./scripts/run_external_bench.sh evalplus design:jev-select
#        ./scripts/run_external_bench.sh bigcodebench design:classic-code
#        ./scripts/run_external_bench.sh aider design:3outcome-code
#        ./scripts/run_external_bench.sh inspect agent:m3judge
#        ./scripts/run_external_bench.sh mini-swe-agent agent:diffgate-jev

set -euo pipefail

TOOL="${1:-help}"
MODEL="${2:-design:classic-code}"
BASE_URL="${MOA_PROXY_URL:-http://127.0.0.1:8000/v1}"
API_KEY="${PROXY_API_KEY:-local-bench-key}"

case "$TOOL" in
  evalplus)
    cat <<EOF
# EvalPlus (HumanEval+ / MBPP+) against $BASE_URL using route '$MODEL'
export OPENAI_API_KEY="$API_KEY"
python -m evalplus.codegen \\
  --model "$MODEL" \\
  --backend openai \\
  --base-url "$BASE_URL" \\
  --dataset humaneval \\
  --greedy \\
  --root ./results/evalplus
python -m evalplus.evaluate \\
  --dataset humaneval \\
  --samples ./results/evalplus/*/*.jsonl
EOF
    ;;
  bigcodebench)
    cat <<EOF
# BigCodeBench-Hard (remote Gradio sandbox, no local Docker needed)
export OPENAI_API_KEY="$API_KEY"
bigcodebench.generate \\
  --model "$MODEL" \\
  --backend openai \\
  --base_url "$BASE_URL" \\
  --split instruct \\
  --subset hard \\
  --greedy
# Or generate via code_bench.py without installing torch/vllm:
.venv/bin/python code_bench.py run \\
  --suite bigcodebench-hard --bcb-all --export-bcb-samples \\
  --designs "baseline:minimax-m3,classic-code,jev-select"
EOF
    ;;
  aider)
    cat <<EOF
# Aider Polyglot benchmark (Python subset runs locally without Docker)
export OPENAI_API_BASE="$BASE_URL"
export OPENAI_API_KEY="$API_KEY"
python benchmark/benchmark.py "moa-${MODEL//:/_}" \\
  --model "openai/$MODEL" \\
  --edit-format whole \\
  --threads 2 \\
  --languages python \\
  --exercises-dir tmp.benchmarks/polyglot-benchmark
EOF
    ;;
  inspect)
    cat <<EOF
# Inspect AI (UK AISI) against $BASE_URL using route '$MODEL'
export OPENAI_BASE_URL="$BASE_URL"
export OPENAI_API_KEY="$API_KEY"
inspect eval inspect_evals/humaneval --model "openai/$MODEL"
# inspect eval inspect_evals/bigcodebench --model "openai/$MODEL" --limit 20
EOF
    ;;
  mini-swe-agent)
    cat <<EOF
# mini-SWE-agent (with Modal cloud sandbox + sb-cli cloud grading; no local Docker)
export OPENAI_API_BASE="$BASE_URL"
export OPENAI_API_KEY="$API_KEY"
# Run on a fixed SWE-bench Lite/Verified subset with agentic route '$MODEL':
#   model="openai/$MODEL"  (e.g. agent:passthrough-m3 vs agent:m3judge vs agent:diffgate-jev)
# Submit predictions via:
#   sb-cli submit swe-bench_lite test --predictions_path predictions.json --run_id "${MODEL//:/_}"
EOF
    ;;
  *)
    cat <<EOF
External coding benchmark commands for MOA proxy ($BASE_URL):
  $0 evalplus       <baseline:model | design:name>
  $0 bigcodebench   <baseline:model | design:name>
  $0 aider          <baseline:model | design:name>
  $0 inspect        <baseline:model | design:name | agent:name>
  $0 mini-swe-agent <agent:name>

Tip: You can also run LiveCodeBench v6, HumanEval+, MBPP+, BigCodeBench-Hard,
and the 12-task multi-file agentic suite directly via:
  .venv/bin/python code_bench.py --help
EOF
    ;;
esac
