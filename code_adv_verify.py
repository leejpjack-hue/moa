"""Test-Time Adversarial Verification Engine for MoA v4.

Strictly blind to hidden benchmark test suites: reads ONLY the user's prompt
specification and synthesizes targeted adversarial verification probes at test
time to catch subtle bugs, missing spec constructs, and TLE complexity cliffs
that tiny public samples miss.

Two anti-hallucination mechanisms protect already-correct solutions:
  1. For competitive `stdin` tasks: generated naive brute-force oracles are
     SELF-VALIDATED against all small official public samples first — any oracle
     that disagrees with even one public sample is immediately discarded.
     Objective crashes, stress-input TLEs, and cross-candidate disagreements
     never rely on synthetic expected outputs.
  2. For function/class `assert` specs: failures are triaged into objective
     hard crashes/timeouts vs. spec-coverage assertion gaps, and any v4 repair
     MUST preserve 100% of official public examples (monotonic rollback guard).
"""
from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import logging
import re
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

import code_verify
from benchmarks import sandbox

log = logging.getLogger("code_adv_verify")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HARD_EXCEPTIONS = (
    "RecursionError",
    "UnboundLocalError",
    "NameError",
    "AttributeError",
    "IndexError",
    "KeyError",
    "ZeroDivisionError",
    "SyntaxError",
    "MemoryError",
    "TIMEOUT",
)

_STDIN_ADV_SYSTEM = (
    "You are an adversarial competitive-programming test engineer. Given a problem "
    "statement, synthesize a compact JSON object to stress-test candidate Python 3 "
    "solutions for edge-case bugs and TLE complexity cliffs.\n"
    "Return ONLY valid JSON inside a ```json block with exact keys:\n"
    '{\n'
    '  "brute_code": "<optional self-contained Python 3 naive/brute-force stdin->stdout script '
    'guaranteed exact for TINY inputs (e.g. N<=7, exact recursion/minimax/simulation); empty string if infeasible>",\n'
    '  "small_inputs": ["<8 to 10 diverse, strictly valid TINY stdin inputs covering edge cases NOT in samples: '
    'N=1, N=2, disconnected graphs, isolated nodes, parity corners, all-zero, ties, minimal/maximal small values>"],\n'
    '  "small_fuzz_gen_code": "<optional short Python 3 script using random.Random(42) that prints 30 diverse '
    'strictly-valid TINY inputs (e.g. N=1..8, systematically covering disconnected components of sizes 1/2/3/4, '
    'isolated vs non-trivial odd/even components, sparse/dense, parity & small-parameter corners) separated by '
    'the exact delimiter line ===CASE=== so the harness can fuzz-test and build a truth table against brute_code in <1s>",\n'
    '  "stress_gen_code": "<optional short Python 3 script that prints ONE strictly valid large/max-constraint '
    'stdin input (completing generation in <0.5s) to expose O(N^3)/exponential TLEs; empty string if N is tiny>"\n'
    "}\n"
    "CRITICAL RULES:\n"
    "- Every input in `small_inputs` MUST strictly obey ALL constraints in the problem statement.\n"
    "- `brute_code` MUST prioritize 100% mathematical exactness on tiny inputs over speed.\n"
    "- Never output prose outside the ```json block."
)

_ASSERT_ADV_SYSTEM = (
    "You are an adversarial systems-testing engineer. Given a Python function or class "
    "specification (which already includes a few Public Examples), synthesize 8 to 10 "
    "INDEPENDENT adversarial Python test probes that test every subtle specification "
    "requirement NOT already covered by the Public Examples.\n"
    "Focus specifically on:\n"
    "- Escape sequences / special characters mentioned or implied by the spec (e.g. \\n, \\t, \\r, \\d, \\w, \\s, negated/edge char classes)\n"
    "- Operator precedence, unary/double negation, non-associativity, empty/boundary inputs\n"
    "- Deep invariants: occurs check, shadowing, read-your-own-write, read-only anomalies, cycle recovery, nested rollback\n"
    "- 1-2 scale/performance/anti-backtracking/anti-recursion-limit stress probes (e.g. 1500+ node chain or ReDoS input)\n\n"
    "Return ONLY a valid JSON array inside a ```json block:\n"
    '[\n'
    '  {"name": "short_label", "category": "spec_edge" | "scale_perf", "code": "assert ..."},\n'
    '  ...\n'
    ']\n'
    "CRITICAL RULES:\n"
    "- Every assertion MUST strictly follow the written specification (never invent unspecified behavior).\n"
    "- Each probe runs standalone in the candidate's namespace (do not rely on variables from other probes).\n"
    "- Keep each probe concise (<25 lines) and fast (<1.5s for a correct implementation).\n"
    "- Never output prose outside the ```json block."
)


@dataclasses.dataclass
class AdversarialSuite:
    mode: str  # "stdin" | "assert" | "none"
    # stdin mode fields
    brute_code: str = ""
    brute_validated: bool = False
    brute_validation_note: str = ""
    small_inputs: List[str] = dataclasses.field(default_factory=list)
    stress_input: str = ""
    # assert mode fields: list of {"name", "category", "code"}
    assert_probes: List[Dict[str, str]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class AdversarialAudit:
    mode: str
    oracle_validated: bool = False
    total_probes: int = 0
    passed_probes: int = 0
    hard_failures: List[str] = dataclasses.field(default_factory=list)
    oracle_counterexamples: List[str] = dataclasses.field(default_factory=list)
    counterexample_inputs: List[str] = dataclasses.field(default_factory=list)
    soft_failures: List[str] = dataclasses.field(default_factory=list)
    diff_disagreements: List[str] = dataclasses.field(default_factory=list)

    @property
    def has_actionable_defect(self) -> bool:
        return bool(
            self.hard_failures
            or self.oracle_counterexamples
            or self.soft_failures
            or self.diff_disagreements
        )

    @property
    def has_high_confidence_defect(self) -> bool:
        return bool(self.hard_failures or self.oracle_counterexamples or self.diff_disagreements)

    @property
    def has_stress_tle(self) -> bool:
        return any("TIMEOUT" in h or "Max-Constraint Stress" in h for h in self.hard_failures)

    @property
    def has_oracle_counterexample(self) -> bool:
        return bool(self.oracle_counterexamples)

    @property
    def needs_plan_escalation(self) -> bool:
        return bool(self.has_stress_tle or self.has_oracle_counterexample or self.hard_failures)

    @property
    def rank_tuple(self) -> Tuple[int, int, int, int]:
        """Higher is better: fewer hard defects, fewer oracle counterexamples, more probes passed."""
        return (
            -len(self.hard_failures),
            -len(self.oracle_counterexamples),
            -len(self.soft_failures),
            self.passed_probes,
        )

    def summary_line(self) -> str:
        if self.total_probes == 0 and not self.has_actionable_defect:
            return "no adversarial probes executed"
        parts = [f"adv {self.passed_probes}/{self.total_probes} passed"]
        if self.oracle_validated:
            parts.append("oracle=VALID")
        if self.hard_failures:
            parts.append(f"hard={len(self.hard_failures)}")
        if self.oracle_counterexamples:
            parts.append(f"counterex={len(self.oracle_counterexamples)}")
        if self.soft_failures:
            parts.append(f"spec_gaps={len(self.soft_failures)}")
        if self.diff_disagreements:
            parts.append(f"diffs={len(self.diff_disagreements)}")
        return " | ".join(parts)

    def detailed_report(self, max_chars: int = 1800) -> str:
        sections: List[str] = [self.summary_line()]
        if self.hard_failures:
            sections.append("--- OBJECTIVE CRASHES / TIMEOUTS (100% Real Bugs) ---")
            sections.extend(self.hard_failures[:3])
        if self.oracle_counterexamples:
            sections.append("--- VALIDATED BRUTE-FORCE COUNTEREXAMPLES (Oracle passed all small public samples) ---")
            sections.extend(self.oracle_counterexamples[:2])
        if self.diff_disagreements:
            sections.append("--- CROSS-CANDIDATE DIFFERENTIAL DISAGREEMENTS ---")
            sections.extend(self.diff_disagreements[:2])
        if self.soft_failures:
            sections.append("--- SYNTHETIC SPEC-COVERAGE PROBE FAILURES (Verify against spec; fix real gaps only) ---")
            sections.extend(self.soft_failures[:3])
        rep = "\n".join(sections)
        if len(rep) > max_chars:
            return rep[:max_chars].rstrip() + "\n...[adversarial report truncated]"
        return rep


def _extract_json_blob(raw_text: str) -> Any:
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    candidates = [m.group(1).strip() for m in _JSON_FENCE_RE.finditer(cleaned)]
    candidates.append(cleaned)
    for blob in candidates:
        if not blob:
            continue
        try:
            return json.loads(blob)
        except Exception:  # noqa: BLE001
            # Try locating outermost { ... } or [ ... ]
            for open_ch, close_ch in (("{", "}"), ("[", "]")):
                i = blob.find(open_ch)
                j = blob.rfind(close_ch)
                if i != -1 and j > i:
                    try:
                        return json.loads(blob[i:j + 1])
                    except Exception:  # noqa: BLE001
                        continue
    return None


def detect_task_mode(prompt_text: str) -> str:
    samples, _ = code_verify.extract_public_samples(prompt_text)
    if samples:
        k = samples[0].kind
        if k in ("stdin", "assert"):
            return k
    return "none"


def validate_brute_oracle(brute_code: str, prompt_text: str, *, per_sample_timeout: float = 2.5) -> Tuple[bool, str]:
    """Self-validate a synthesized brute-force oracle against all small official public samples."""
    code = sandbox.extract_python_code(brute_code or "")
    if not code or not code.strip():
        return False, "no brute code"
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"brute syntax error: {e.msg}"

    samples, multi = code_verify.extract_public_samples(prompt_text)
    if multi:
        return False, "multi-answer prompt (exact oracle disabled)"
    small_pub = [s for s in samples if s.kind == "stdin" and len(s.stdin_input) <= 450]
    if not small_pub:
        return False, "no small stdin public samples to validate oracle"

    for smp in small_pub:
        rc, out, err, timed_out = sandbox.run_python_script(
            code, stdin_data=smp.stdin_input, timeout=per_sample_timeout,
        )
        if timed_out or rc != 0 or not out.strip():
            return False, f"brute failed {smp.label} (rc={rc}, to={timed_out})"
        if not sandbox._outputs_match_stdin(out, smp.expected_output):
            return False, f"brute mismatch on {smp.label}"
    return True, f"validated on {len(small_pub)}/{len(small_pub)} small public samples"


def _build_stdin_suite_from_raw(raw_json_text: str, prompt_text: str) -> AdversarialSuite:
    data = _extract_json_blob(raw_json_text)
    if not isinstance(data, dict):
        return AdversarialSuite(mode="stdin")

    brute_raw = str(data.get("brute_code") or "").strip()
    brute_code = sandbox.extract_python_code(brute_raw) if brute_raw else ""
    b_ok, b_note = validate_brute_oracle(brute_code, prompt_text) if brute_code else (False, "none")

    small_inputs: List[str] = []
    seen = set()
    for item in (data.get("small_inputs") or [])[:12]:
        if isinstance(item, str) and item.strip():
            norm = item.replace("\r\n", "\n").strip() + "\n"
            if norm not in seen and len(norm) <= 4000:
                seen.add(norm)
                small_inputs.append(norm)

    # Optional randomized tiny-case fuzz generator (crucial for hitting sparse/parity corners against brute_code!)
    fgen_raw = str(data.get("small_fuzz_gen_code") or "").strip()
    fgen_code = sandbox.extract_python_code(fgen_raw) if fgen_raw else ""
    if fgen_code:
        try:
            ast.parse(fgen_code)
            rc, out, _err, to = sandbox.run_python_script(fgen_code, timeout=2.0, mem_mb=512)
            if not to and rc == 0 and out.strip():
                for chunk in out.split("===CASE==="):
                    norm = chunk.replace("\r\n", "\n").strip()
                    if norm and len(norm) <= 4000:
                        norm_nl = norm + "\n"
                        if norm_nl not in seen:
                            seen.add(norm_nl)
                            small_inputs.append(norm_nl)
                            if len(small_inputs) >= 40:
                                break
        except Exception:  # noqa: BLE001
            pass

    stress_input = ""
    sgen_raw = str(data.get("stress_gen_code") or "").strip()
    sgen_code = sandbox.extract_python_code(sgen_raw) if sgen_raw else ""
    if sgen_code:
        try:
            ast.parse(sgen_code)
            rc, out, _err, to = sandbox.run_python_script(sgen_code, timeout=2.0, mem_mb=512)
            if not to and rc == 0 and out.strip() and len(out) <= 600_000:
                stress_input = out if out.endswith("\n") else out + "\n"
        except Exception:  # noqa: BLE001
            pass

    return AdversarialSuite(
        mode="stdin",
        brute_code=brute_code if b_ok else "",
        brute_validated=b_ok,
        brute_validation_note=b_note,
        small_inputs=small_inputs,
        stress_input=stress_input,
    )


def _build_assert_suite_from_raw(raw_json_text: str) -> AdversarialSuite:
    data = _extract_json_blob(raw_json_text)
    if isinstance(data, dict) and isinstance(data.get("probes"), list):
        data = data["probes"]
    if not isinstance(data, list):
        return AdversarialSuite(mode="assert")

    probes: List[Dict[str, str]] = []
    for i, item in enumerate(data[:10]):
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()
        if not code:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        probes.append({
            "name": str(item.get("name") or f"probe_{i + 1}")[:48],
            "category": str(item.get("category") or "spec_edge"),
            "code": code,
        })
    return AdversarialSuite(mode="assert", assert_probes=probes)


async def synthesize_adversarial_suite(
    prompt_text: str,
    complete_fn: Callable[[List[dict]], Coroutine[Any, Any, str]],
) -> AdversarialSuite:
    """Ask a fast LLM (via caller-supplied `complete_fn`) to synthesize a blind adversarial suite."""
    mode = detect_task_mode(prompt_text)
    if mode == "none":
        return AdversarialSuite(mode="none")

    sys_prompt = _STDIN_ADV_SYSTEM if mode == "stdin" else _ASSERT_ADV_SYSTEM
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": prompt_text[:18000]},
    ]
    try:
        raw = await complete_fn(msgs)
    except Exception as e:  # noqa: BLE001
        log.warning("adversarial suite synthesis failed: %s", e)
        return AdversarialSuite(mode=mode)

    if mode == "stdin":
        return await asyncio.to_thread(_build_stdin_suite_from_raw, raw, prompt_text)
    return await asyncio.to_thread(_build_assert_suite_from_raw, raw)


def run_adversarial_audit(
    raw_candidate: str,
    suite: AdversarialSuite,
    *,
    peer_candidates: Optional[List[Tuple[str, str]]] = None,
    per_probe_timeout: float = 2.5,
    stress_timeout: float = 5.0,
) -> AdversarialAudit:
    """Execute `suite` against `raw_candidate` inside the isolated sandbox."""
    if suite.mode == "none":
        return AdversarialAudit(mode="none")

    code = sandbox.extract_python_code(raw_candidate or "")
    if not code or not code.strip():
        return AdversarialAudit(mode=suite.mode, hard_failures=["empty_code"])
    try:
        ast.parse(code)
    except SyntaxError as e:
        return AdversarialAudit(mode=suite.mode, hard_failures=[f"syntax_error: {e.msg} (line {e.lineno})"])

    if suite.mode == "stdin":
        return _audit_stdin(
            code, suite, peer_candidates=peer_candidates,
            per_probe_timeout=per_probe_timeout, stress_timeout=stress_timeout,
        )
    return _audit_assert(code, suite, per_probe_timeout=per_probe_timeout)


def _audit_stdin(
    code: str,
    suite: AdversarialSuite,
    *,
    peer_candidates: Optional[List[Tuple[str, str]]] = None,
    per_probe_timeout: float = 2.5,
    stress_timeout: float = 5.0,
) -> AdversarialAudit:
    hard: List[str] = []
    cex: List[str] = []
    cex_inputs: List[str] = []
    diffs: List[str] = []
    total = 0
    passed = 0

    peer_codes: List[Tuple[str, str]] = []
    for lbl, raw_p in (peer_candidates or []):
        pc = sandbox.extract_python_code(raw_p or "")
        if pc and pc.strip() and pc.strip() != code.strip():
            try:
                ast.parse(pc)
                peer_codes.append((lbl, pc))
            except SyntaxError:
                pass

    # Fast batch fuzzing: when validated brute_code exists, run up to 40 small cases
    # within a strict 12s wall budget so fuzzing never stalls!
    t_fuzz_start = time.monotonic()
    for idx, inp in enumerate(suite.small_inputs, 1):
        if time.monotonic() - t_fuzz_start > 12.0:
            break
        total += 1
        rc, out, err, to = sandbox.run_python_script(code, stdin_data=inp, timeout=per_probe_timeout)

        oracle_out: Optional[str] = None
        if suite.brute_validated and suite.brute_code:
            b_rc, b_out, _b_err, b_to = sandbox.run_python_script(
                suite.brute_code, stdin_data=inp, timeout=per_probe_timeout,
            )
            if not b_to and b_rc == 0 and b_out.strip():
                oracle_out = b_out

        if to:
            if oracle_out is not None:
                hard.append(f"[Small Edge #{idx}] TIMEOUT (>{per_probe_timeout:.1f}s) on tiny input:\n{inp[:180]}")
            continue
        if rc != 0:
            err_tail = "\n".join((err.strip().splitlines() or ["RuntimeError"])[-4:])
            # Only flag crash if oracle succeeded OR no oracle exists (small valid input crashed!)
            if oracle_out is not None or not suite.brute_validated:
                hard.append(
                    f"[Small Edge #{idx}] CRASH on input:\n{inp[:180]}\nTraceback:\n{err_tail[:240]}"
                )
            continue
        if not out.strip():
            if oracle_out is not None:
                hard.append(f"[Small Edge #{idx}] Empty stdout on input:\n{inp[:180]}")
            continue

        if oracle_out is not None:
            if sandbox._outputs_match_stdin(out, oracle_out):
                passed += 1
            else:
                cex_inputs.append(inp)
                cex.append(
                    f"[Small Edge #{idx}] Input:\n{inp[:200]}\n"
                    f"Validated Brute-Force Expected:\n{oracle_out.strip()[:180]}\n"
                    f"Candidate Actual:\n{out.strip()[:180]}"
                )
                if len(cex) >= 2:
                    break
        else:
            # No validated brute-force oracle: check cross-candidate disagreement if peers exist
            disagreed = False
            for plbl, pc in peer_codes[:2]:
                p_rc, p_out, _p_err, p_to = sandbox.run_python_script(pc, stdin_data=inp, timeout=per_probe_timeout)
                if not p_to and p_rc == 0 and p_out.strip():
                    if not sandbox._outputs_match_stdin(out, p_out):
                        disagreed = True
                        if len(diffs) < 2:
                            diffs.append(
                                f"[Diff Edge #{idx}] Input:\n{inp[:180]}\n"
                                f"Current Candidate Output: {out.strip()[:120]}\n"
                                f"Peer ({plbl}) Output: {p_out.strip()[:120]}"
                            )
                        break
            if not disagreed:
                passed += 1

    # Stress / TLE timing check on generated large input
    if suite.stress_input:
        total += 1
        t0 = time.perf_counter()
        rc, out, err, to = sandbox.run_python_script(
            code, stdin_data=suite.stress_input, timeout=stress_timeout, mem_mb=1024,
        )
        dt = time.perf_counter() - t0
        if to:
            hard.append(
                f"[Max-Constraint Stress] TIMEOUT (>{stress_timeout:.1f}s) on generated large input "
                f"(first line: {suite.stress_input.splitlines()[0][:80]!r}). Optimize asymptotic "
                f"complexity and CPython 3.13 pure-stdlib inner loops (bigint bit-packing, defer % MOD, "
                f"strip empty rows/cols, skip zeros, itertools/map — NO numpy)!"
            )
        elif rc != 0:
            err_tail = "\n".join((err.strip().splitlines() or ["RuntimeError"])[-4:])
            hard.append(
                f"[Max-Constraint Stress] CRASH ({dt:.2f}s) on generated large input:\n{err_tail[:240]}"
            )
        elif dt >= 3.5:
            hard.append(
                f"[Max-Constraint Stress] SLOW ({dt:.2f}s >= 3.5s — high TLE risk on dense hidden tests). "
                f"Micro-optimize CPython 3.13 inner loops (pure stdlib only, 64-80-bit bigint packing, "
                f"defer % MOD, strip empty rows/cols, skip zero multipliers)!"
            )
        else:
            passed += 1

    return AdversarialAudit(
        mode="stdin",
        oracle_validated=suite.brute_validated,
        total_probes=total,
        passed_probes=passed,
        hard_failures=hard,
        oracle_counterexamples=cex,
        counterexample_inputs=cex_inputs,
        diff_disagreements=diffs,
    )


def _compact_io(text: str, max_len: int = 120) -> str:
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    joined = " ; ".join(lines)
    if len(joined) > max_len:
        return joined[: max_len - 3].rstrip() + "..."
    return joined


def build_empirical_truth_table(
    suite: AdversarialSuite,
    candidate_raw: Optional[str] = None,
    *,
    priority_inputs: Optional[List[str]] = None,
    max_cases: int = 24,
    per_case_timeout: float = 1.5,
    max_wall_s: float = 8.0,
    max_chars: int = 3600,
) -> str:
    """Build a compact small-N ground-truth table using a self-validated brute-force oracle.

    Strictly requires `suite.brute_validated` (passed 100% of small official public samples),
    eliminating hallucinated labels. When `candidate_raw` is provided, annotates every row
    with `[OK]` vs `[WRONG: got X]` so the theorem-discovery / repair stage sees the exact
    structural boundary separating passing vs failing cases.
    """
    if suite.mode != "stdin" or not suite.brute_validated or not suite.brute_code:
        return ""

    cand_code = ""
    if candidate_raw:
        extracted = sandbox.extract_python_code(candidate_raw)
        if extracted and extracted.strip():
            try:
                ast.parse(extracted)
                cand_code = extracted
            except SyntaxError:
                cand_code = ""

    ordered: List[str] = []
    seen = set()
    for inp in (priority_inputs or []):
        norm = inp.replace("\r\n", "\n").strip() + "\n"
        if norm.strip() and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    for inp in sorted(suite.small_inputs, key=lambda s: (len(s), s)):
        norm = inp.replace("\r\n", "\n").strip() + "\n"
        if norm.strip() and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
            if len(ordered) >= max_cases:
                break

    if not ordered:
        return ""

    t_start = time.monotonic()
    wrong_rows: List[str] = []
    ok_rows: List[str] = []
    neutral_rows: List[str] = []

    for inp in ordered:
        if time.monotonic() - t_start > max_wall_s:
            break
        b_rc, b_out, _b_err, b_to = sandbox.run_python_script(
            suite.brute_code, stdin_data=inp, timeout=per_case_timeout,
        )
        if b_to or b_rc != 0 or not b_out.strip():
            continue

        inp_s = _compact_io(inp, 110)
        exp_s = _compact_io(b_out, 60)

        if cand_code:
            c_rc, c_out, _c_err, c_to = sandbox.run_python_script(
                cand_code, stdin_data=inp, timeout=per_case_timeout,
            )
            if c_to:
                wrong_rows.append(f"- INPUT({inp_s}) => EXACT={exp_s} | [WRONG: TIMEOUT]")
            elif c_rc != 0:
                wrong_rows.append(f"- INPUT({inp_s}) => EXACT={exp_s} | [WRONG: CRASH rc={c_rc}]")
            elif sandbox._outputs_match_stdin(c_out, b_out):
                ok_rows.append(f"- INPUT({inp_s}) => EXACT={exp_s} | [OK]")
            else:
                got_s = _compact_io(c_out, 60) or "<empty>"
                wrong_rows.append(f"- INPUT({inp_s}) => EXACT={exp_s} | [WRONG: got={got_s}]")
        else:
            neutral_rows.append(f"- INPUT({inp_s}) => EXACT={exp_s}")

    if not (wrong_rows or ok_rows or neutral_rows):
        return ""

    header = (
        f"Self-validated brute-force oracle ground truth ({suite.brute_validation_note}). "
        f"Format: lines separated by ';'."
    )
    lines = [header]
    if wrong_rows:
        lines.append(f"FAILING CASES ({len(wrong_rows)} — current hypothesis FALSIFIED here):")
        lines.extend(wrong_rows[:14])
    if ok_rows:
        lines.append(f"PASSING CASES ({len(ok_rows)} — contrast against failing cases to find exact invariant):")
        lines.extend(ok_rows[:12])
    if neutral_rows:
        lines.append(f"EXACT SMALL-N CASES ({len(neutral_rows)}):")
        lines.extend(neutral_rows[:max_cases])

    table = "\n".join(lines)
    if len(table) > max_chars:
        table = table[: max_chars - 28].rstrip() + "\n...[truth table truncated]"
    return table


def _audit_assert(
    code: str,
    suite: AdversarialSuite,
    *,
    per_probe_timeout: float = 2.5,
) -> AdversarialAudit:
    hard: List[str] = []
    soft: List[str] = []
    total = len(suite.assert_probes)
    passed = 0

    for pr in suite.assert_probes:
        name = pr["name"]
        cat = pr.get("category", "spec_edge")
        probe_code = pr["code"]
        payload = json.dumps({"code": code, "assert_code": probe_code})
        rc, _out, err, to = sandbox.run_python_script(
            code_verify._ASSERT_SAMPLE_DRIVER,
            stdin_data=payload,
            timeout=per_probe_timeout,
            mem_mb=1024,
        )
        if to:
            hard.append(
                f"[{name} | {cat}] TIMEOUT (>{per_probe_timeout:.1f}s) — likely exponential backtracking, "
                f"infinite loop, or O(N^2) full-sheet recomputation.\nProbe:\n{probe_code[:220]}"
            )
            continue
        if rc != 0:
            err_txt = (err or "AssertionError").strip()
            is_hard = any(h in err_txt for h in _HARD_EXCEPTIONS)
            entry = f"[{name} | {cat}] Failed:\n{err_txt[:340]}\nProbe:\n{probe_code[:240]}"
            if is_hard:
                hard.append(entry)
            else:
                soft.append(entry)
            continue
        passed += 1

    return AdversarialAudit(
        mode="assert",
        oracle_validated=False,
        total_probes=total,
        passed_probes=passed,
        hard_failures=hard,
        soft_failures=soft,
    )
