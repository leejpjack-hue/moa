"""Isolated subprocess code execution & extraction for programming benchmarks.

No Docker required: executes untrusted model code inside a fresh temporary
directory with wall-clock + CPU/memory limits (on Linux) and clean stdin/stdout
capture. Supports:
  - EvalPlus (HumanEval+ / MBPP+) base + plus fuzz test verification
  - LiveCodeBench (stdin/stdout competitive programming + functional LeetCode)
  - BigCodeBench-Hard (unittest runner for locally importable stdlib/installed libs)
  - Built-in Python coding tasks & agentic pytest grading
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Code extraction from raw LLM / MoA output
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_python_code(text: str, entry_point: Optional[str] = None) -> str:
    """Extract clean runnable Python code from raw LLM or MoA responses.

    Handles `<think>` blocks, multiple fenced Markdown blocks (e.g. from essay-style
    aggregators), and raw unfenced Python. Prefers valid Python defining `entry_point`.
    """
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text).strip()
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(cleaned) if m.group(1).strip()]

    if blocks:
        # Priority 1: syntactically valid block defining entry_point
        if entry_point:
            ep_pat = re.compile(rf"\b(?:def|class)\s+{re.escape(entry_point)}\b")
            valid_ep = [b for b in blocks if ep_pat.search(b) and _is_valid_python(b)]
            if valid_ep:
                return valid_ep[-1]
            any_ep = [b for b in blocks if ep_pat.search(b)]
            if any_ep:
                return any_ep[-1]
        # Priority 2: syntactically valid block defining `class Solution` (LeetCode style)
        sol_blocks = [b for b in blocks if "class Solution" in b and _is_valid_python(b)]
        if sol_blocks:
            return sol_blocks[-1]
        # Priority 3: longest syntactically valid block
        valid = [b for b in blocks if _is_valid_python(b)]
        if valid:
            return max(valid, key=len)
        return blocks[-1]

    # No code fences: if raw text parses as Python, return it directly
    if _is_valid_python(cleaned):
        return cleaned

    # Fallback: locate first Python definition/import line
    lines = cleaned.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+|@)", line.strip()):
            cand = "\n".join(lines[i:]).strip()
            if _is_valid_python(cand):
                return cand
    return cleaned


def _assemble_function_solution(prompt: str, extracted: str, entry_point: str) -> str:
    """Combine benchmark prompt with model output safely whether model returned a
    complete function or only an indented body."""
    if not extracted:
        return prompt
    ep_pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.MULTILINE)
    if ep_pat.search(extracted):
        # Preserve imports from prompt that might not be repeated by the model
        import_lines = [
            line for line in prompt.splitlines()
            if re.match(r"^\s*(?:import\s+|from\s+\S+\s+import\s+)", line)
        ]
        prefix = "\n".join(import_lines) + "\n\n" if import_lines else ""
        return prefix + extracted
    # Model returned only the function body -> indent under prompt
    indented = textwrap.indent(textwrap.dedent(extracted), "    ")
    return prompt.rstrip() + "\n" + indented + "\n"


# ---------------------------------------------------------------------------
# Safe subprocess runner
# ---------------------------------------------------------------------------
def _make_preexec(cpu_seconds: int, mem_mb: int):
    def _limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            if mem_mb > 0:
                mem_bytes = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:  # noqa: BLE001
            pass
    return _limits


def run_python_script(
    script: str,
    *,
    stdin_data: str = "",
    timeout: float = 8.0,
    mem_mb: int = 768,
    cwd: Optional[str] = None,
) -> Tuple[int, str, str, bool]:
    """Run Python `script` in an isolated subprocess.

    Returns (returncode, stdout, stderr, timed_out).
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": cwd or tempfile.gettempdir(),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }
    preexec = _make_preexec(max(2, int(timeout) + 2), mem_mb) if os.name == "posix" else None
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
            preexec_fn=preexec,
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return -1, out, err, True


# ---------------------------------------------------------------------------
# Evaluator 1: Built-in coding tasks & EvalPlus (HumanEval+ / MBPP+)
# ---------------------------------------------------------------------------
_EVALPLUS_DRIVER = r"""
import copy
import json
import math
import re
import sys

def _fast_copy(args):
    if all(type(x) in (int, float, str, bool, type(None)) for x in args):
        return args
    return copy.deepcopy(args)

def _values_equal(a, b, atol=0.0):
    if isinstance(a, re.Match) and isinstance(b, re.Match):
        return a.span() == b.span() and a.group(0) == b.group(0) and a.groups() == b.groups()
    if type(a) is bool or type(b) is bool:
        return a == b and type(a) is type(b)
    if not atol and type(a) is type(b) and isinstance(a, (int, float, str, list, tuple, dict, set)):
        try:
            if a == b:
                return True
        except Exception:
            pass
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        if atol and atol > 0:
            return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=float(atol))
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_values_equal(a[k], b[k], atol) for k in a)
    if isinstance(a, set) and isinstance(b, set):
        return a == b
    return a == b

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)

    entry_point = cfg["entry_point"]
    atol = float(cfg.get("atol") or 0.0)
    cand_ns = {"__name__": "__candidate__"}
    exec(compile(cfg["candidate_code"], "<candidate>", "exec"), cand_ns)
    if entry_point not in cand_ns:
        print(json.dumps({"passed": False, "base_passed": False, "plus_passed": False,
                          "error": f"missing entry_point {entry_point}"}))
        return
    cand_fn = cand_ns[entry_point]

    # 1. Run base tests (HumanEval `check(candidate)` or MBPP `assertion`)
    base_passed = True
    base_error = ""
    try:
        if cfg.get("base_test_code"):
            test_ns = dict(cand_ns)
            exec(compile(cfg["base_test_code"], "<base_test>", "exec"), test_ns)
            if "check" in test_ns and callable(test_ns["check"]):
                test_ns["check"](cand_fn)
    except Exception as e:
        base_passed = False
        base_error = f"base: {type(e).__name__}: {e}"

    if not base_passed:
        print(json.dumps({"passed": False, "base_passed": False, "plus_passed": False, "error": base_error}))
        return

    # 2. Run EvalPlus extra fuzz tests against canonical solution outputs
    plus_inputs = cfg.get("plus_inputs") or []
    canonical_code = cfg.get("canonical_code") or ""
    plus_passed = True
    plus_error = ""
    if plus_inputs and canonical_code:
        ref_ns = {"__name__": "__canonical__"}
        exec(compile(canonical_code, "<canonical>", "exec"), ref_ns)
        ref_fn = ref_ns[entry_point]
        unordered_set = "set(" in (cfg.get("base_test_code") or "")
        for idx, args in enumerate(plus_inputs):
            try:
                expected = ref_fn(*_fast_copy(args))
            except Exception:
                continue  # skip malformed fuzz inputs where canonical raises
            try:
                actual = cand_fn(*_fast_copy(args))
            except Exception as e:
                plus_passed = False
                plus_error = f"plus[{idx}]: {type(e).__name__}: {e}"
                break
            ok = _values_equal(actual, expected, atol)
            if not ok and unordered_set and isinstance(actual, (list, tuple, set)) and isinstance(expected, (list, tuple, set)):
                try:
                    ok = set(actual) == set(expected)
                except TypeError:
                    ok = False
            if not ok:
                plus_passed = False
                plus_error = f"plus[{idx}]: wrong output (got {repr(actual)[:120]}, expected {repr(expected)[:120]})"
                break

    print(json.dumps({
        "passed": bool(base_passed and plus_passed),
        "base_passed": bool(base_passed),
        "plus_passed": bool(plus_passed),
        "error": plus_error,
    }))

if __name__ == "__main__":
    main()
"""


def evaluate_evalplus_task(raw_output: str, task: dict, *, timeout: float = 20.0) -> dict:
    """Evaluate a HumanEval+, MBPP+, or built-in function task in an isolated subprocess."""
    entry_point = task["entry_point"]
    extracted = extract_python_code(raw_output, entry_point=entry_point)
    if not extracted:
        return {"passed": False, "base_passed": False, "plus_passed": False, "error": "empty_code", "code": ""}

    if task.get("kind") == "humaneval+":
        candidate_code = _assemble_function_solution(task["prompt"], extracted, entry_point)
        canonical_code = task["prompt"] + task["canonical_solution"]
        base_test_code = task.get("test", "")
    elif task.get("kind") == "mbpp+":
        candidate_code = extracted
        canonical_code = task["canonical_solution"]
        base_test_code = task.get("assertion", "")
    else:
        # Built-in function task
        candidate_code = _assemble_function_solution(task.get("starter_code", ""), extracted, entry_point)
        canonical_code = task.get("canonical_solution", "")
        base_test_code = task.get("test", "")

    if not _is_valid_python(candidate_code):
        return {
            "passed": False, "base_passed": False, "plus_passed": False,
            "error": "syntax_error", "code": candidate_code,
        }

    # Cap plus inputs to keep runtime snappy while preserving thorough fuzz coverage
    plus_inputs = list(task.get("base_input") or []) + list(task.get("plus_input") or [])[:250]

    with tempfile.TemporaryDirectory(prefix="moa_eval_") as tmpdir:
        cfg_path = os.path.join(tmpdir, "cfg.json")
        driver_path = os.path.join(tmpdir, "driver.py")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "entry_point": entry_point,
                "atol": task.get("atol", 0.0),
                "candidate_code": candidate_code,
                "canonical_code": canonical_code,
                "base_test_code": base_test_code,
                "plus_inputs": plus_inputs,
            }, f)
        with open(driver_path, "w", encoding="utf-8") as f:
            f.write(_EVALPLUS_DRIVER)

        rc, out, err, timed_out = run_python_script(
            f"import runpy, sys; sys.argv=['driver.py', {cfg_path!r}]; runpy.run_path({driver_path!r}, run_name='__main__')",
            timeout=timeout,
            cwd=tmpdir,
        )
        if timed_out:
            return {"passed": False, "base_passed": False, "plus_passed": False, "error": "timeout", "code": candidate_code}
        if rc != 0:
            msg = (err or out).strip().splitlines()[-1:] or ["runtime_error"]
            return {"passed": False, "base_passed": False, "plus_passed": False, "error": msg[0][:240], "code": candidate_code}
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                res = json.loads(line)
                res["code"] = candidate_code
                return res
        return {"passed": False, "base_passed": False, "plus_passed": False, "error": f"no_verdict: {err[:160]}", "code": candidate_code}


# ---------------------------------------------------------------------------
# Evaluator 2: LiveCodeBench (stdin/stdout + LeetCode functional)
# ---------------------------------------------------------------------------
def _outputs_match_stdin(actual: str, expected: str) -> bool:
    a_lines = [line.strip() for line in actual.strip().splitlines() if line.strip()]
    e_lines = [line.strip() for line in expected.strip().splitlines() if line.strip()]
    if a_lines == e_lines:
        return True
    # Token-by-token comparison with float tolerance (official LCB convention)
    a_toks = actual.split()
    e_toks = expected.split()
    if len(a_toks) != len(e_toks):
        return False
    for at, et in zip(a_toks, e_toks):
        if at == et:
            continue
        try:
            af, ef = float(at), float(et)
            if abs(af - ef) <= max(1e-6, 1e-6 * abs(ef)):
                continue
        except ValueError:
            pass
        return False
    return True


_LCB_FUNCTIONAL_DRIVER = r"""
import json
import sys
import typing
from typing import *
from collections import *
from itertools import *
from functools import *
from bisect import *
from heapq import *
import math

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ns = dict(globals())
    exec(compile(cfg["code"], "<lcb_candidate>", "exec"), ns)
    fn_name = cfg["func_name"]
    fn = None
    if "Solution" in ns and hasattr(ns["Solution"], fn_name):
        fn = getattr(ns["Solution"](), fn_name)
    elif fn_name in ns:
        fn = ns[fn_name]
    else:
        print(json.dumps({"passed": False, "passed_cases": 0, "total_cases": len(cfg["cases"]),
                          "error": f"missing function {fn_name}"}))
        return

    passed_cases = 0
    total = len(cfg["cases"])
    for idx, case in enumerate(cfg["cases"]):
        raw_in = case["input"]
        args = [json.loads(line) for line in raw_in.splitlines() if line.strip()]
        expected = json.loads(case["output"])
        try:
            actual = fn(*args)
        except Exception as e:
            print(json.dumps({"passed": False, "passed_cases": passed_cases, "total_cases": total,
                              "error": f"case[{idx}]: {type(e).__name__}: {e}"}))
            return
        if actual != expected:
            print(json.dumps({"passed": False, "passed_cases": passed_cases, "total_cases": total,
                              "error": f"case[{idx}]: got {repr(actual)[:100]}, expected {repr(expected)[:100]}"}))
            return
        passed_cases += 1
    print(json.dumps({"passed": True, "passed_cases": passed_cases, "total_cases": total, "error": ""}))

if __name__ == "__main__":
    main()
"""


def evaluate_livecodebench_task(raw_output: str, task: dict, *, per_case_timeout: float = 4.0) -> dict:
    """Evaluate a LiveCodeBench task across all public + private hidden tests."""
    func_name = (task.get("metadata") or {}).get("func_name")
    code = extract_python_code(raw_output, entry_point=func_name)
    if not code:
        return {"passed": False, "passed_cases": 0, "total_cases": len(task["test_cases"]),
                "error": "empty_code", "code": ""}
    if not _is_valid_python(code):
        return {"passed": False, "passed_cases": 0, "total_cases": len(task["test_cases"]),
                "error": "syntax_error", "code": code}

    cases: List[dict] = task["test_cases"]
    if not cases:
        return {"passed": False, "passed_cases": 0, "total_cases": 0, "error": "no_test_cases", "code": code}

    testtype = cases[0].get("testtype", "stdin")
    with tempfile.TemporaryDirectory(prefix="moa_lcb_") as tmpdir:
        if testtype == "functional" and func_name:
            cfg_path = os.path.join(tmpdir, "cfg.json")
            driver_path = os.path.join(tmpdir, "driver.py")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({"code": code, "func_name": func_name, "cases": cases}, f)
            with open(driver_path, "w", encoding="utf-8") as f:
                f.write(_LCB_FUNCTIONAL_DRIVER)
            rc, out, err, timed_out = run_python_script(
                f"import runpy, sys; sys.argv=['driver.py', {cfg_path!r}]; runpy.run_path({driver_path!r}, run_name='__main__')",
                timeout=max(8.0, min(30.0, per_case_timeout * len(cases))),
                cwd=tmpdir,
            )
            if timed_out:
                return {"passed": False, "passed_cases": 0, "total_cases": len(cases), "error": "timeout", "code": code}
            for line in reversed(out.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    res = json.loads(line)
                    res["code"] = code
                    return res
            msg = (err or out).strip().splitlines()[-1:] or ["runtime_error"]
            return {"passed": False, "passed_cases": 0, "total_cases": len(cases), "error": msg[0][:240], "code": code}

        # Stdin/stdout competitive programming evaluation
        sol_path = os.path.join(tmpdir, "solution.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code)
        passed_cases = 0
        for idx, case in enumerate(cases):
            rc, out, err, timed_out = run_python_script(
                f"import runpy; runpy.run_path({sol_path!r}, run_name='__main__')",
                stdin_data=str(case.get("input", "")),
                timeout=per_case_timeout,
                cwd=tmpdir,
            )
            if timed_out:
                return {"passed": False, "passed_cases": passed_cases, "total_cases": len(cases),
                        "error": f"case[{idx}]: timeout", "code": code}
            if rc != 0:
                msg = (err or out).strip().splitlines()[-1:] or ["runtime_error"]
                return {"passed": False, "passed_cases": passed_cases, "total_cases": len(cases),
                        "error": f"case[{idx}]: {msg[0][:180]}", "code": code}
            if not _outputs_match_stdin(out, str(case.get("output", ""))):
                return {
                    "passed": False,
                    "passed_cases": passed_cases,
                    "total_cases": len(cases),
                    "error": f"case[{idx}]: wrong_answer (got {out.strip()[:80]!r}, want {str(case.get('output', '')).strip()[:80]!r})",
                    "code": code,
                }
            passed_cases += 1
        return {"passed": True, "passed_cases": passed_cases, "total_cases": len(cases), "error": "", "code": code}


# ---------------------------------------------------------------------------
# Evaluator 3: BigCodeBench-Hard (local unittest for installed/stdlib tasks)
# ---------------------------------------------------------------------------
def evaluate_bigcodebench_local(raw_output: str, task: dict, *, timeout: float = 12.0) -> dict:
    """Run BigCodeBench unittest locally in a subprocess (works best on --stdlib-only tasks)."""
    entry_point = task.get("entry_point", "task_func")
    extracted = extract_python_code(raw_output, entry_point=entry_point)
    if not extracted:
        return {"passed": False, "error": "empty_code", "code": ""}
    if not _is_valid_python(extracted):
        return {"passed": False, "error": "syntax_error", "code": extracted}

    harness = (
        extracted
        + "\n\n"
        + task["test"]
        + "\n\nimport unittest\n"
        + "if __name__ == '__main__':\n"
        + "    res = unittest.main(exit=False, verbosity=0)\n"
        + "    raise SystemExit(0 if res.result.wasSuccessful() else 1)\n"
    )
    with tempfile.TemporaryDirectory(prefix="moa_bcb_") as tmpdir:
        test_path = os.path.join(tmpdir, "test_bcb.py")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(harness)
        rc, out, err, timed_out = run_python_script(
            f"import runpy; runpy.run_path({test_path!r}, run_name='__main__')",
            timeout=timeout,
            cwd=tmpdir,
        )
        if timed_out:
            return {"passed": False, "error": "timeout", "code": extracted}
        if rc == 0:
            return {"passed": True, "error": "", "code": extracted}
        msg = (err or out).strip().splitlines()[-1:] or ["unittest_failed"]
        return {"passed": False, "error": msg[0][:240], "code": extracted}


def evaluate_task(raw_output: str, task: dict) -> dict:
    """Dispatch evaluation to the appropriate suite evaluator."""
    kind = task.get("kind")
    if kind in ("humaneval+", "mbpp+", "builtin-code"):
        return evaluate_evalplus_task(raw_output, task)
    if kind == "livecodebench":
        return evaluate_livecodebench_task(raw_output, task)
    if kind == "bigcodebench-hard":
        return evaluate_bigcodebench_local(raw_output, task)
    raise ValueError(f"Unknown task kind: {kind!r}")
