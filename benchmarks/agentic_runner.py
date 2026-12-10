"""Multi-turn tool-calling agent runner for benchmarking agentic MoA designs.

Directly drives `moa_designs.run_agent_turn_design(spec, body)` with standard
OpenAI `tools=[...]` definitions (`list_files`, `read_file`, `write_file`,
`replace_in_file`, `run_tests`), isolated inside a temporary repository copy.
Grades strictly with hidden pytest suites that the agent cannot see during editing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import moa_designs
import providers

AGENT_TOOLS: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all relative file paths inside the repository workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional relative subdirectory (default '.')."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to read, e.g. 'src/cache.py'."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace with complete new contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside workspace."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replace an exact substring inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "old_text": {"type": "string", "description": "Exact existing text to find."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on the repository's visible tests and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_path": {"type": "string", "description": "Optional test file/dir (default 'tests')."},
                },
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = (
    "You are an autonomous senior software engineer fixing bugs in a Python repository.\n"
    "Use the provided tools (`list_files`, `read_file`, `replace_in_file`, `write_file`, `run_tests`) "
    "to inspect the code, fix EVERY requirement and edge case described in the issue, and verify "
    "your changes with `run_tests`. You may also add extra unit tests to verify edge cases, "
    "without breaking existing public interfaces.\n"
    "When all fixes are complete and verified, reply with a concise summary (no more tool calls)."
)


def _safe_join(root: str, rel_path: str) -> str:
    clean = (rel_path or ".").lstrip("/")
    full = os.path.realpath(os.path.join(root, clean))
    root_real = os.path.realpath(root)
    if full != root_real and not full.startswith(root_real + os.sep):
        raise ValueError(f"path escapes workspace: {rel_path!r}")
    return full


def _write_files(root: str, files: Dict[str, str]) -> None:
    for rel, content in files.items():
        full = _safe_join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)


def _run_pytest(root: str, target: str = "tests", timeout: float = 15.0) -> Tuple[int, str]:
    target_path = _safe_join(root, target)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": root,
        "PYTHONPATH": root,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", target_path],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode, combined[:4000]
    except subprocess.TimeoutExpired:
        return -1, "pytest timed out"


def execute_tool_call(root: str, name: str, raw_args: Any) -> str:
    """Execute one workspace tool safely inside `root`."""
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        if not isinstance(args, dict):
            args = {}
    except Exception as e:  # noqa: BLE001
        return f"ERROR: invalid JSON arguments: {e}"

    try:
        if name == "list_files":
            base = _safe_join(root, str(args.get("path") or "."))
            if not os.path.exists(base):
                return f"ERROR: path does not exist: {args.get('path')}"
            found: List[str] = []
            for dp, dns, fns in os.walk(base):
                dns[:] = [d for d in sorted(dns) if d not in ("__pycache__", ".pytest_cache", ".git")]
                for fn in sorted(fns):
                    if fn.endswith(".pyc"):
                        continue
                    rel = os.path.relpath(os.path.join(dp, fn), root)
                    found.append(rel)
            return "\n".join(found) if found else "(empty)"

        if name == "read_file":
            path = _safe_join(root, str(args.get("path") or ""))
            if not os.path.isfile(path):
                return f"ERROR: file not found: {args.get('path')}"
            start = max(1, int(args.get("start_line") or 1))
            end = max(start, int(args.get("end_line") or 250))
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()
            sliced = lines[start - 1 : end]
            return "".join(f"{start + i}: {ln}" for i, ln in enumerate(sliced)) or "(empty file)"

        if name == "write_file":
            rel = str(args.get("path") or "")
            if not rel:
                return "ERROR: path is required"
            full = _safe_join(root, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(str(args.get("content") or ""))
            return f"OK: wrote {rel}"

        if name == "replace_in_file":
            rel = str(args.get("path") or "")
            old_text = str(args.get("old_text") or "")
            new_text = str(args.get("new_text") or "")
            full = _safe_join(root, rel)
            if not os.path.isfile(full):
                return f"ERROR: file not found: {rel}"
            with open(full, encoding="utf-8") as f:
                text = f.read()
            if old_text not in text:
                return f"ERROR: old_text not found in {rel}"
            updated = text.replace(old_text, new_text, 1)
            with open(full, "w", encoding="utf-8") as f:
                f.write(updated)
            return f"OK: updated {rel}"

        if name == "run_tests":
            rc, output = _run_pytest(root, str(args.get("test_path") or "tests"))
            return f"exit_code={rc}\n{output}"

        return f"ERROR: unknown tool {name!r}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}: {e}"


def grade_workspace_hidden(root: str, task: dict) -> Tuple[bool, str]:
    """Inject hidden tests into `root` and run pytest for objective pass/fail grading."""
    _write_files(root, task["hidden_tests"])
    hidden_paths = list(task["hidden_tests"].keys())
    all_ok = True
    outputs: List[str] = []
    for hp in hidden_paths:
        rc, out = _run_pytest(root, hp, timeout=20.0)
        outputs.append(f"[{hp}] rc={rc}\n{out}")
        if rc != 0:
            all_ok = False
    return all_ok, "\n".join(outputs)[:3000]


async def run_agentic_task(
    spec: moa_designs.DesignSpec,
    task: dict,
    *,
    max_turns: int = 12,
) -> dict:
    """Run one agentic multi-file task end-to-end against `spec` and grade with hidden pytest."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="moa_agent_") as workspace:
        _write_files(workspace, task["starter_files"])
        messages: List[dict] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"# {task['title']}\n\n{task['issue']}"},
        ]

        turns = 0
        tool_calls_executed = 0
        jev_approved = 0
        jev_rejected = 0
        llm_approved = 0
        llm_rejected = 0
        error_msg = ""

        with providers.session_scope(f"agent-{spec.name}-{task['task_id']}-{int(t0 * 1000)}"), providers.usage_scope() as usage:
            for turn in range(max_turns):
                turns = turn + 1
                body = {
                    "model": spec.name,
                    "messages": messages,
                    "tools": AGENT_TOOLS,
                    "tool_choice": "auto",
                    "temperature": 0.2,
                }
                try:
                    resp, meta = await moa_designs.run_agent_turn_design(spec, body)
                except Exception as e:  # noqa: BLE001
                    error_msg = f"turn {turns}: {type(e).__name__}: {e}"
                    break

                jev_approved += int(meta.get("jev_approved", 0))
                jev_rejected += int(meta.get("jev_rejected", 0))
                llm_approved += int(meta.get("llm_approved", 0))
                llm_rejected += int(meta.get("llm_rejected", 0))

                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tcs = msg.get("tool_calls") or []
                assistant_msg: dict = {"role": "assistant", "content": msg.get("content") or ""}
                if tcs:
                    assistant_msg["tool_calls"] = tcs
                messages.append(assistant_msg)

                if not tcs:
                    break

                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    args = fn.get("arguments") or "{}"
                    result = execute_tool_call(workspace, name, args)
                    tool_calls_executed += 1
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{tool_calls_executed}",
                        "content": result,
                    })

        passed, grade_output = grade_workspace_hidden(workspace, task)
        elapsed = round(time.perf_counter() - t0, 2)

        return {
            "task_id": task["task_id"],
            "difficulty": task["difficulty"],
            "passed": passed,
            "turns": turns,
            "tool_calls": tool_calls_executed,
            "jev_approved": jev_approved,
            "jev_rejected": jev_rejected,
            "llm_approved": llm_approved,
            "llm_rejected": llm_rejected,
            "latency_s": elapsed,
            "error": error_msg,
            "grade_output": grade_output if not passed else "passed",
            "usage": usage,
        }
