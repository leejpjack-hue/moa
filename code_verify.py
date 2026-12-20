"""Public-sample extraction and sandboxed execution verification for Execution-Guided MoA.

Strictly blind to hidden tests: parses ONLY the public Sample Input/Output or
LeetCode Example blocks already present in the user's prompt, executes candidate
Python solutions inside the isolated `benchmarks/sandbox.py` subprocess (3s cap),
and produces structured pass/fail diagnostics for Jev selection, MoA aggregation,
and single-round verify-and-repair.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from benchmarks import sandbox

_MULTI_ANSWER_RE = re.compile(
    r"(printing\s+any\s+one\s+of\s+them|print\s+any\s+(?:one|valid)|output\s+any\s+(?:one|valid)|"
    r"return\s+any\s+(?:one|valid)|any\s+of\s+them\s+(?:is|will\s+be)\s+accepted|"
    r"if\s+there\s+are\s+multiple\s+(?:ways|answers|solutions|valid)\b|"
    r"multiple\s+valid\s+(?:answers|solutions|outputs))",
    re.IGNORECASE,
)


@dataclasses.dataclass
class PublicSample:
    kind: str  # "stdin" | "leetcode" | "assert"
    label: str
    stdin_input: str = ""
    expected_output: str = ""
    method_name: str = ""
    kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
    expected_val: Any = None
    assert_code: str = ""


@dataclasses.dataclass
class SampleVerification:
    has_code: bool
    syntax_ok: bool
    code: str
    samples_total: int
    samples_passed: int
    runtime_ok: int
    multi_answer: bool
    details: List[str] = dataclasses.field(default_factory=list)
    detailed_traces: List[str] = dataclasses.field(default_factory=list)
    max_sample_ms: float = 0.0

    @property
    def score_tuple(self) -> Tuple[int, int, int, int]:
        """Higher is better: (syntax_ok, effective_passed, runtime_ok, has_code)."""
        eff_pass = self.runtime_ok if self.multi_answer else self.samples_passed
        return (int(self.syntax_ok), eff_pass, self.runtime_ok, int(self.has_code))

    @property
    def all_passed(self) -> bool:
        if not self.syntax_ok:
            return False
        if self.samples_total == 0:
            return True
        if self.multi_answer:
            return self.runtime_ok == self.samples_total
        return self.samples_passed == self.samples_total

    def summary_line(self) -> str:
        if not self.has_code:
            return "EMPTY CODE (no Python code extracted)"
        if not self.syntax_ok:
            return "SYNTAX ERROR (extracted Python failed ast.parse)"
        if self.samples_total == 0:
            return "syntax OK (no public samples parsed from prompt)"
        if self.multi_answer:
            base = f"multi-answer prompt: {self.runtime_ok}/{self.samples_total} ran cleanly, {self.samples_passed}/{self.samples_total} exact-sample match"
        else:
            base = f"{self.samples_passed}/{self.samples_total} public samples PASSED"
        if self.max_sample_ms >= 1000.0:
            base += f" [SLOW_SAMPLE {self.max_sample_ms:.0f}ms — TLE risk]"
        if self.details:
            return f"{base} | " + "; ".join(self.details[:3])
        return base

    def detailed_report(self, max_chars: int = 1600) -> str:
        """Multi-line structured failure diagnostic for v3 traceback-guided repair."""
        lines = [self.summary_line()]
        if self.detailed_traces:
            lines.append("--- Detailed Failure Trace ---")
            lines.extend(self.detailed_traces[:3])
        report = "\n".join(lines)
        if len(report) > max_chars:
            return report[:max_chars].rstrip() + "\n...[trace truncated]"
        return report


def _is_multi_answer_prompt(prompt: str) -> bool:
    return bool(_MULTI_ANSWER_RE.search(prompt or ""))


def _extract_stdin_samples(prompt: str) -> List[PublicSample]:
    """Parse AtCoder / Codeforces style `Sample Input k` / `Sample Output k` blocks."""
    # Match Sample Input N ... Sample Output N ... until next Sample Input / Constraints / Notes / EOF
    pattern = re.compile(
        r"Sample Input\s*(\d+)\s*\n(.*?)\n\s*Sample Output\s*\1\s*\n(.*?)(?=\n\s*(?:Sample Input\s*\d+|Constraints|Notes?|Write a complete)|\Z)",
        re.DOTALL,
    )
    samples: List[PublicSample] = []
    for m in pattern.finditer(prompt.replace("\r\n", "\n")):
        idx = m.group(1)
        raw_in = m.group(2).strip()
        raw_out_block = m.group(3)
        # Strip trailing explanation paragraphs after the first blank line in Sample Output
        out_lines: List[str] = []
        started = False
        for line in raw_out_block.splitlines():
            s = line.strip()
            if not s:
                if started:
                    break
                continue
            # Stop if a prose explanation starts immediately without a blank line
            if started and len(s) > 40 and any(w in s.lower() for w in (" is ", " are ", " the ", " can ", " we ", " here,", " for example", " therefore", " note that", " thus")):
                break
            started = True
            out_lines.append(line.rstrip())
        raw_out = "\n".join(out_lines).strip()
        if raw_in and raw_out:
            samples.append(PublicSample(
                kind="stdin",
                label=f"Sample {idx}",
                stdin_input=raw_in + "\n",
                expected_output=raw_out,
            ))
    return samples


def _split_top_level_assignments(text: str) -> List[Tuple[str, str]]:
    """Split `a = [1, 2], b = "x, y", k = 3` at top-level commas only."""
    pairs: List[Tuple[str, str]] = []
    depth = 0
    in_str: Optional[str] = None
    esc = False
    start = 0
    chunks: List[str] = []
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            chunks.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        chunks.append(tail)
    for chunk in chunks:
        if "=" not in chunk:
            return []
        name, val = chunk.split("=", 1)
        name = name.strip()
        if not name.isidentifier():
            return []
        pairs.append((name, val.strip()))
    return pairs


def _literal_parse(expr: str) -> Tuple[bool, Any]:
    """Safely parse JSON/Python literals (supports true/false/null as well as Python syntax)."""
    expr = expr.strip()
    try:
        return True, ast.literal_eval(expr)
    except Exception:  # noqa: BLE001
        pass
    try:
        return True, json.loads(expr)
    except Exception:  # noqa: BLE001
        return False, None


def _extract_leetcode_samples(prompt: str) -> List[PublicSample]:
    """Parse LeetCode `class Solution: def method(...)` + `Example k: Input: ... Output: ...`."""
    m_def = re.search(r"class\s+Solution\b.*?def\s+([A-Za-z_]\w*)\s*\(\s*self", prompt, re.DOTALL)
    if not m_def:
        return []
    method_name = m_def.group(1)

    ex_re = re.compile(
        r"Example\s*(\d+)\s*:.*?Input:\s*(.+?)\n\s*Output:\s*(.+?)(?=\n|$)",
        re.DOTALL,
    )
    samples: List[PublicSample] = []
    for m in ex_re.finditer(prompt.replace("\r\n", "\n")):
        idx = m.group(1)
        in_line = m.group(2).strip()
        out_line = m.group(3).strip()
        assigns = _split_top_level_assignments(in_line)
        if not assigns:
            continue
        kwargs: Dict[str, Any] = {}
        ok_all = True
        for k, v_str in assigns:
            ok, val = _literal_parse(v_str)
            if not ok:
                ok_all = False
                break
            kwargs[k] = val
        ok_out, exp_val = _literal_parse(out_line)
        if ok_all and ok_out:
            samples.append(PublicSample(
                kind="leetcode",
                label=f"Example {idx}",
                method_name=method_name,
                kwargs=kwargs,
                expected_val=exp_val,
            ))
    return samples


def _extract_assert_samples(prompt: str) -> List[PublicSample]:
    """Parse fenced Python `assert` example blocks after a `Public Examples` / `Examples` heading."""
    hdr_re = re.compile(r"(?:^|\n)#{1,4}\s*(?:Public\s+)?Examples?\b[^\n]*\n", re.IGNORECASE)
    fence_re = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    text = prompt.replace("\r\n", "\n")
    samples: List[PublicSample] = []
    idx = 0
    for hm in hdr_re.finditer(text):
        tail = text[hm.end():]
        # Scan fenced code blocks until the next markdown heading OUTSIDE a fence
        pos = 0
        for fm in fence_re.finditer(tail):
            gap = tail[pos:fm.start()]
            if re.search(r"(?:^|\n)#{1,4}\s+\S", gap):
                break
            pos = fm.end()
            block = fm.group(1).strip()
            if not block or "assert " not in block:
                continue
            try:
                ast.parse(block)
            except SyntaxError:
                continue
            idx += 1
            samples.append(PublicSample(
                kind="assert",
                label=f"Public Example {idx}",
                assert_code=block,
            ))
    return samples


def extract_public_samples(prompt: str) -> Tuple[List[PublicSample], bool]:
    """Extract public sample test cases directly from prompt text. Returns (samples, is_multi_answer)."""
    multi = _is_multi_answer_prompt(prompt)
    lc = _extract_leetcode_samples(prompt)
    if lc:
        # Scalar int/bool/float LeetCode returns are never multi-answer
        if all(isinstance(s.expected_val, (int, float, bool)) for s in lc):
            multi = False
        return lc, multi
    stdin_s = _extract_stdin_samples(prompt)
    if stdin_s:
        if all(s.expected_output.strip().lower() in ("yes", "no") for s in stdin_s):
            multi = False
        return stdin_s, multi
    assert_s = _extract_assert_samples(prompt)
    if assert_s:
        return assert_s, False
    return [], multi


_LC_SAMPLE_DRIVER = r"""
import json, sys, types, typing
from typing import *
import collections, heapq, bisect, math, itertools, functools

cfg = json.loads(sys.stdin.read())
mod = types.ModuleType("__candidate__")
sys.modules["__candidate__"] = mod
ns = mod.__dict__
exec(compile(cfg["code"], "<candidate>", "exec"), ns)
sol = ns["Solution"]()
fn = getattr(sol, cfg["method"])
res = fn(**cfg["kwargs"])
print(json.dumps({"ok": True, "result": res}, default=repr))
"""


_ASSERT_SAMPLE_DRIVER = r"""
import json, sys, traceback, types

cfg = json.loads(sys.stdin.read())
mod = types.ModuleType("__candidate__")
sys.modules["__candidate__"] = mod
ns = mod.__dict__
try:
    exec(compile(cfg["code"], "<candidate>", "exec"), ns)
    exec(compile(cfg["assert_code"], "<public_example>", "exec"), ns)
except Exception as e:
    tb_frames = traceback.extract_tb(e.__traceback__)
    ex_lines = cfg["assert_code"].splitlines()
    failing_src = ""
    for fr in reversed(tb_frames):
        if fr.filename == "<public_example>" and fr.lineno and 1 <= fr.lineno <= len(ex_lines):
            failing_src = f"Failing assertion (line {fr.lineno}): {ex_lines[fr.lineno - 1].strip()}"
            break
    cand_lines = cfg["code"].splitlines()
    cand_src = ""
    for fr in reversed(tb_frames):
        if fr.filename == "<candidate>" and fr.lineno and 1 <= fr.lineno <= len(cand_lines):
            cand_src = f"Candidate line {fr.lineno}: {cand_lines[fr.lineno - 1].strip()}"
            break
    parts = [f"{type(e).__name__}: {e}".strip()]
    if failing_src:
        parts.append(failing_src)
    if cand_src:
        parts.append(cand_src)
    sys.stderr.write("\n".join(parts) + "\n")
    sys.exit(1)
print(json.dumps({"ok": True}))
"""


def _clip_trace(s: str, n: int = 360) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rstrip() + "..."


def verify_candidate_on_samples(
    raw_text: str,
    prompt_text: str,
    *,
    per_sample_timeout: float = 3.0,
) -> SampleVerification:
    """Syntax-check and execute a candidate solution on public prompt samples inside the sandbox."""
    samples, multi = extract_public_samples(prompt_text)
    code = sandbox.extract_python_code(raw_text or "")
    if not code or not code.strip():
        return SampleVerification(
            has_code=False, syntax_ok=False, code="",
            samples_total=len(samples), samples_passed=0, runtime_ok=0,
            multi_answer=multi, details=["empty_code"],
            detailed_traces=["No runnable Python code was extracted from the candidate output."],
        )
    try:
        ast.parse(code)
    except SyntaxError as e:
        code_lines = code.splitlines()
        bad_line = code_lines[e.lineno - 1].strip() if (e.lineno and 1 <= e.lineno <= len(code_lines)) else ""
        msg = f"syntax_error: {e.msg} (line {e.lineno})"
        trace = f"{msg}\nOffending line {e.lineno}: {bad_line}" if bad_line else msg
        return SampleVerification(
            has_code=True, syntax_ok=False, code=code,
            samples_total=len(samples), samples_passed=0, runtime_ok=0,
            multi_answer=multi, details=[msg], detailed_traces=[trace],
        )

    if not samples:
        return SampleVerification(
            has_code=True, syntax_ok=True, code=code,
            samples_total=0, samples_passed=0, runtime_ok=0,
            multi_answer=multi, details=[],
        )

    passed = 0
    ran_ok = 0
    details: List[str] = []
    detailed_traces: List[str] = []
    max_ms = 0.0

    for smp in samples:
        t0 = time.perf_counter()
        if smp.kind == "stdin":
            rc, out, err, timed_out = sandbox.run_python_script(
                code, stdin_data=smp.stdin_input, timeout=per_sample_timeout,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            max_ms = max(max_ms, dt_ms)
            if timed_out:
                details.append(f"{smp.label}: TIMEOUT (>{per_sample_timeout:.0f}s)")
                detailed_traces.append(
                    f"[{smp.label}] TIMEOUT (>{per_sample_timeout:.0f}s) on input:\n{_clip_trace(smp.stdin_input, 200)}\n"
                    "Diagnosis: infinite loop or suboptimal asymptotic complexity."
                )
                continue
            if rc != 0:
                err_lines = err.strip().splitlines()
                last = (err_lines or ["runtime_error"])[-1][:100]
                details.append(f"{smp.label}: RuntimeError ({last})")
                tail_tb = "\n".join(err_lines[-6:])
                detailed_traces.append(
                    f"[{smp.label}] RuntimeError on input:\n{_clip_trace(smp.stdin_input, 180)}\n"
                    f"Traceback:\n{_clip_trace(tail_tb, 380)}"
                )
                continue
            if not out.strip():
                details.append(f"{smp.label}: empty stdout")
                detailed_traces.append(
                    f"[{smp.label}] Empty stdout on input:\n{_clip_trace(smp.stdin_input, 180)}\n"
                    f"Expected:\n{_clip_trace(smp.expected_output, 180)}"
                )
                continue
            ran_ok += 1
            if sandbox._outputs_match_stdin(out, smp.expected_output):
                passed += 1
            else:
                got_s = out.strip().replace("\n", "\\n")[:60]
                exp_s = smp.expected_output.strip().replace("\n", "\\n")[:60]
                if multi:
                    g0 = out.split()[0] if out.split() else ""
                    e0 = smp.expected_output.split()[0] if smp.expected_output.split() else ""
                    if g0 != e0:
                        ran_ok -= 1
                        details.append(f"{smp.label}: first token mismatch (got {g0!r}, expected {e0!r})")
                        detailed_traces.append(
                            f"[{smp.label}] Optimal first-token mismatch: got {g0!r}, expected {e0!r}\n"
                            f"Input:\n{_clip_trace(smp.stdin_input, 180)}"
                        )
                    else:
                        details.append(f"{smp.label}: alternate valid-cost output (got {got_s!r} vs sample {exp_s!r})")
                else:
                    details.append(f"{smp.label}: FAIL (got {got_s!r}, expected {exp_s!r})")
                    detailed_traces.append(
                        f"[{smp.label}] Wrong Answer:\n"
                        f"Input:\n{_clip_trace(smp.stdin_input, 180)}\n"
                        f"Expected:\n{_clip_trace(smp.expected_output, 180)}\n"
                        f"Actual:\n{_clip_trace(out, 180)}"
                    )
        elif smp.kind == "assert":
            payload = json.dumps({
                "code": code,
                "assert_code": smp.assert_code,
            })
            rc, out, err, timed_out = sandbox.run_python_script(
                _ASSERT_SAMPLE_DRIVER, stdin_data=payload, timeout=per_sample_timeout,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            max_ms = max(max_ms, dt_ms)
            if timed_out:
                details.append(f"{smp.label}: TIMEOUT (>{per_sample_timeout:.0f}s)")
                detailed_traces.append(
                    f"[{smp.label}] TIMEOUT (>{per_sample_timeout:.0f}s) executing public examples. "
                    "Likely exponential backtracking, infinite loop, or non-incremental recalculation."
                )
                continue
            if rc != 0:
                err_lines = [ln for ln in err.strip().splitlines() if ln.strip()]
                first_line = (err_lines[0] if err_lines else "assertion_failed")[:120]
                details.append(f"{smp.label}: FAIL ({first_line})")
                detailed_traces.append(f"[{smp.label}] Public Example Failure:\n{_clip_trace(err, 480)}")
                continue
            ran_ok += 1
            passed += 1
        else:
            payload = json.dumps({
                "code": code,
                "method": smp.method_name,
                "kwargs": smp.kwargs,
            })
            rc, out, err, timed_out = sandbox.run_python_script(
                _LC_SAMPLE_DRIVER, stdin_data=payload, timeout=per_sample_timeout,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            max_ms = max(max_ms, dt_ms)
            if timed_out:
                details.append(f"{smp.label}: TIMEOUT (>{per_sample_timeout:.0f}s)")
                detailed_traces.append(f"[{smp.label}] TIMEOUT on kwargs={_clip_trace(repr(smp.kwargs), 180)}")
                continue
            if rc != 0:
                err_lines = err.strip().splitlines()
                last = (err_lines or ["runtime_error"])[-1][:100]
                details.append(f"{smp.label}: RuntimeError ({last})")
                detailed_traces.append(
                    f"[{smp.label}] RuntimeError on kwargs={_clip_trace(repr(smp.kwargs), 160)}\n"
                    f"{_clip_trace(chr(10).join(err_lines[-6:]), 360)}"
                )
                continue
            try:
                last_line = [ln for ln in out.splitlines() if ln.strip()][-1]
                got = json.loads(last_line)["result"]
            except Exception:  # noqa: BLE001
                details.append(f"{smp.label}: unparseable return value")
                detailed_traces.append(f"[{smp.label}] Unparseable return value from method {smp.method_name}")
                continue
            ran_ok += 1
            if got == smp.expected_val:
                passed += 1
            else:
                details.append(f"{smp.label}: FAIL (got {got!r}, expected {smp.expected_val!r})")
                detailed_traces.append(
                    f"[{smp.label}] Wrong Answer on kwargs={_clip_trace(repr(smp.kwargs), 180)}\n"
                    f"Expected: {smp.expected_val!r}\nActual: {got!r}"
                )

    return SampleVerification(
        has_code=True,
        syntax_ok=True,
        code=code,
        samples_total=len(samples),
        samples_passed=passed,
        runtime_ok=ran_ok,
        multi_answer=multi,
        details=details,
        detailed_traces=detailed_traces,
        max_sample_ms=round(max_ms, 1),
    )
