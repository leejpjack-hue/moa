"""Lightweight, zero-bloat dataset loaders for objective coding benchmarks.

Supported suites (all execute locally in isolated Python subprocesses, no Docker):
  - `livecodebench`     Official LiveCodeBench v6 (contamination-free 2025 problems,
                        public + private hidden tests, filterable by difficulty).
  - `humaneval+`        Official EvalPlus HumanEval+ (164 tasks, base + fuzz tests).
  - `mbpp+`             Official EvalPlus MBPP+ (378 tasks, base + fuzz tests).
  - `bigcodebench-hard` Official BigCodeBench-Hard v0.1.4 (148 tasks; `--stdlib-only`
                        filters to tasks importable locally without Docker).
  - `builtin-code`      15 built-in zero-network Python tasks (5 easy, 5 medium, 5 hard)
                        with comprehensive edge-case tests & verified canonical solutions.
"""
from __future__ import annotations

import ast
import base64
import gzip
import importlib.util
import json
import os
import pickle
import random
import zlib
from typing import Dict, List, Optional, Sequence

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, ".bench_cache")

HUMANEVAL_PLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
)
MBPP_PLUS_URL = (
    "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"
)
LIVECODEBENCH_URLS = {
    "v6": "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl",
    "v5": "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test5.jsonl",
    "v4": "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test4.jsonl",
}
BIGCODEBENCH_HARD_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=bigcode/bigcodebench-hard&config=default&split=v0.1.4&offset={offset}&length={length}"
)

SUITES = ("livecodebench", "humaneval+", "mbpp+", "bigcodebench-hard", "builtin-code")


def _ensure_cache_dir() -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return CACHE_DIR


def _download_bytes(url: str, dest: str, timeout: float = 120.0) -> str:
    _ensure_cache_dir()
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".tmp"
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _stratified_sample(tasks: List[dict], limit: Optional[int], seed: int) -> List[dict]:
    """Deterministic stratified sampling across difficulty buckets when `limit` is set."""
    if not limit or limit >= len(tasks):
        return tasks
    rng = random.Random(seed)
    by_diff: Dict[str, List[dict]] = {}
    for t in tasks:
        by_diff.setdefault(str(t.get("difficulty") or "standard"), []).append(t)
    keys = sorted(by_diff.keys())
    for k in keys:
        rng.shuffle(by_diff[k])
    chosen: List[dict] = []
    idx = 0
    while len(chosen) < limit:
        progressed = False
        for k in keys:
            bucket = by_diff[k]
            if idx < len(bucket) and len(chosen) < limit:
                chosen.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return chosen


# ---------------------------------------------------------------------------
# Prompt builders (clean, benchmark-standard instructions)
# ---------------------------------------------------------------------------
def build_task_messages(task: dict) -> List[dict]:
    """Build standard OpenAI chat messages for a single-turn coding task."""
    kind = task["kind"]
    if kind == "humaneval+":
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. Complete the requested Python function "
                    "accurately and handle all edge cases. Output ONLY runnable Python code inside "
                    "a single ```python fenced code block."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Complete the following Python function (keep the exact function name and signature):\n\n"
                    f"```python\n{task['prompt']}\n```"
                ),
            },
        ]

    if kind == "mbpp+":
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. Write clean, bug-free Python code "
                    "matching the exact required function name and behavior. Output ONLY runnable "
                    "Python code inside a single ```python fenced code block."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Write a Python function named `{task['entry_point']}` solving the task below:\n\n"
                    f"{task['prompt']}"
                ),
            },
        ]

    if kind == "livecodebench":
        starter = (task.get("starter_code") or "").strip()
        if starter:
            fmt_note = (
                "Implement the solution using the exact starter code structure below:\n\n"
                f"```python\n{starter}\n```"
            )
        else:
            fmt_note = (
                "Write a complete standalone Python 3 program that reads from standard input "
                "(stdin) and writes the exact required output to standard output (stdout)."
            )
        return [
            {
                "role": "system",
                "content": (
                    "You are a competitive programming grandmaster. Solve the problem accurately "
                    "within time and memory limits. Output ONLY the final runnable Python 3 code "
                    "inside a single ```python fenced code block."
                ),
            },
            {
                "role": "user",
                "content": f"# {task.get('title', task['task_id'])}\n\n{task['question']}\n\n{fmt_note}",
            },
        ]

    if kind == "bigcodebench-hard":
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert Python engineer. Implement the requested function with all "
                    "required imports and exact return contract. Output ONLY runnable Python code "
                    "inside a single ```python fenced code block."
                ),
            },
            {"role": "user", "content": task["instruct_prompt"]},
        ]

    # builtin-code
    return [
        {
            "role": "system",
            "content": (
                "You are an expert Python engineer. Solve the programming task accurately, "
                "handling all edge cases and complexity requirements. Output ONLY runnable Python "
                "code inside a single ```python fenced code block."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{task['description']}\n\nStarter signature:\n```python\n{task['starter_code']}\n```"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Official dataset loaders
# ---------------------------------------------------------------------------
def load_humaneval_plus(limit: Optional[int] = None, seed: int = 42) -> List[dict]:
    gz_path = _download_bytes(HUMANEVAL_PLUS_URL, os.path.join(CACHE_DIR, "HumanEvalPlus.jsonl.gz"))
    tasks: List[dict] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            row["kind"] = "humaneval+"
            row["difficulty"] = "standard"
            tasks.append(row)
    return _stratified_sample(tasks, limit, seed)


def load_mbpp_plus(limit: Optional[int] = None, seed: int = 42) -> List[dict]:
    gz_path = _download_bytes(MBPP_PLUS_URL, os.path.join(CACHE_DIR, "MbppPlus.jsonl.gz"))
    tasks: List[dict] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            row["kind"] = "mbpp+"
            row["difficulty"] = "standard"
            tasks.append(row)
    return _stratified_sample(tasks, limit, seed)


def _decode_lcb_private(raw: str) -> List[dict]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:  # noqa: BLE001
        pass
    try:
        dec = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        parsed = json.loads(dec) if isinstance(dec, str) else dec
        return parsed if isinstance(parsed, list) else []
    except Exception:  # noqa: BLE001
        return []


def load_livecodebench(
    *,
    release: str = "v6",
    difficulties: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    seed: int = 42,
    max_cases_per_task: int = 25,
) -> List[dict]:
    """Load LiveCodeBench tasks from Hugging Face (cached locally under `.bench_cache/`)."""
    if release not in LIVECODEBENCH_URLS:
        raise ValueError(f"Unknown LiveCodeBench release {release!r}; choose from {list(LIVECODEBENCH_URLS)}")
    _ensure_cache_dir()
    compact_path = os.path.join(CACHE_DIR, f"lcb_{release}_compact.jsonl")
    if not os.path.exists(compact_path):
        url = LIVECODEBENCH_URLS[release]
        tmp = compact_path + ".tmp"
        # Stream the large JSONL so peak RAM stays tiny (<20 MB)
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(tmp, "w", encoding="utf-8") as out:
                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.strip():
                            continue
                        row = json.loads(raw_line)
                        pub = json.loads(row.get("public_test_cases") or "[]")
                        priv = _decode_lcb_private(row.get("private_test_cases") or "")
                        # Keep public + sampled private tests (capped in size so cache stays small)
                        all_cases = [
                            c for c in (pub + priv)
                            if len(str(c.get("input", ""))) <= 200_000 and len(str(c.get("output", ""))) <= 200_000
                        ][:max_cases_per_task]
                        if not all_cases:
                            continue
                        meta_raw = row.get("metadata") or "{}"
                        try:
                            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
                        except Exception:  # noqa: BLE001
                            meta = {}
                        compact = {
                            "kind": "livecodebench",
                            "task_id": row["question_id"],
                            "title": row.get("question_title", row["question_id"]),
                            "platform": row.get("platform", ""),
                            "difficulty": str(row.get("difficulty") or "medium").lower(),
                            "contest_date": row.get("contest_date", ""),
                            "question": row.get("question_content", ""),
                            "starter_code": row.get("starter_code") or "",
                            "metadata": meta,
                            "test_cases": all_cases,
                        }
                        out.write(json.dumps(compact, ensure_ascii=False) + "\n")
        os.replace(tmp, compact_path)

    diff_filter = {d.strip().lower() for d in (difficulties or []) if d.strip()}
    tasks: List[dict] = []
    with open(compact_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            if diff_filter and t.get("difficulty") not in diff_filter:
                continue
            tasks.append(t)
    return _stratified_sample(tasks, limit, seed)


def _libs_locally_importable(libs, test_code: str = "") -> bool:
    if isinstance(libs, str):
        try:
            libs = ast.literal_eval(libs)
        except Exception:  # noqa: BLE001
            libs = [x.strip(" '\"") for x in libs.strip("[]").split(",") if x.strip()]
    mods = set()
    for lib in libs or []:
        top = str(lib).split(".")[0].strip()
        if top:
            mods.add(top)
    if test_code:
        try:
            tree = ast.parse(test_code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mods.add(node.module.split(".")[0])
        except SyntaxError:
            pass
    for top in mods:
        if importlib.util.find_spec(top) is None:
            return False
    return True


def load_bigcodebench_hard(
    *,
    stdlib_only: bool = True,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[dict]:
    """Load BigCodeBench-Hard v0.1.4 (148 tasks) via HF Datasets Server API."""
    _ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "bigcodebench_hard_v0.1.4.jsonl")
    if not os.path.exists(cache_path):
        rows: List[dict] = []
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            for offset in (0, 100):
                r = client.get(BIGCODEBENCH_HARD_API.format(offset=offset, length=100))
                r.raise_for_status()
                for item in r.json().get("rows", []):
                    row = item["row"]
                    row["kind"] = "bigcodebench-hard"
                    row["difficulty"] = "hard"
                    rows.append(row)
        tmp = cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, cache_path)

    tasks: List[dict] = []
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            if stdlib_only and not _libs_locally_importable(t.get("libs") or [], t.get("test") or ""):
                continue
            tasks.append(t)
    return _stratified_sample(tasks, limit, seed)


# ---------------------------------------------------------------------------
# Built-in 15-problem Python programming suite (5 easy, 5 medium, 5 hard)
# Zero network, verified canonical solutions, strong edge-case assertions.
# ---------------------------------------------------------------------------
def load_builtin_code(
    *,
    difficulties: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[dict]:
    diff_filter = {d.strip().lower() for d in (difficulties or []) if d.strip()}
    tasks = [dict(t) for t in BUILTIN_CODE_TASKS if not diff_filter or t["difficulty"] in diff_filter]
    return _stratified_sample(tasks, limit, seed)


def load_suite(
    suite: str,
    *,
    difficulties: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    seed: int = 42,
    lcb_release: str = "v6",
    bcb_stdlib_only: bool = True,
) -> List[dict]:
    if suite == "livecodebench":
        return load_livecodebench(release=lcb_release, difficulties=difficulties, limit=limit, seed=seed)
    if suite == "humaneval+":
        return load_humaneval_plus(limit=limit, seed=seed)
    if suite == "mbpp+":
        return load_mbpp_plus(limit=limit, seed=seed)
    if suite == "bigcodebench-hard":
        return load_bigcodebench_hard(stdlib_only=bcb_stdlib_only, limit=limit, seed=seed)
    if suite == "builtin-code":
        return load_builtin_code(difficulties=difficulties, limit=limit, seed=seed)
    raise ValueError(f"Unknown suite {suite!r}; choose from {SUITES}")


BUILTIN_CODE_TASKS: List[dict] = [
    # --- EASY (5) ---
    {
        "kind": "builtin-code",
        "task_id": "builtin/easy-rle-decode",
        "difficulty": "easy",
        "entry_point": "decode_rle",
        "description": (
            "Implement `decode_rle(s: str) -> str` to decode a run-length encoded string where "
            "each run is `<positive_integer><single_char>` (digits may be multi-digit like `12a`, "
            "and escaped characters preceded by `\\` like `3\\2` mean three `'2'` characters and "
            "`2\\\\` means two backslashes). Raise `ValueError` on malformed input (e.g., missing "
            "count, zero count, trailing digits, or dangling backslash). Empty string returns `''`."
        ),
        "starter_code": "def decode_rle(s: str) -> str:\n    pass",
        "canonical_solution": (
            "def decode_rle(s: str) -> str:\n"
            "    out = []\n"
            "    i, n = 0, len(s)\n"
            "    while i < n:\n"
            "        j = i\n"
            "        while j < n and s[j].isdigit():\n"
            "            j += 1\n"
            "        if j == i or j >= n:\n"
            "            raise ValueError('bad count')\n"
            "        cnt = int(s[i:j])\n"
            "        if cnt <= 0:\n"
            "            raise ValueError('zero count')\n"
            "        if s[j] == '\\\\':\n"
            "            if j + 1 >= n:\n"
            "                raise ValueError('dangling escape')\n"
            "            ch = s[j + 1]\n"
            "            i = j + 2\n"
            "        else:\n"
            "            ch = s[j]\n"
            "            i = j + 1\n"
            "        out.append(ch * cnt)\n"
            "    return ''.join(out)\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn('') == ''\n"
            "    assert fn('3a2b1c') == 'aaabbc'\n"
            "    assert fn('12x') == 'xxxxxxxxxxxx'\n"
            "    assert fn('3\\\\22\\\\\\\\1a') == '222\\\\\\\\a'\n"
            "    for bad in ('a', '0a', '3', '3\\\\', '2a5'):\n"
            "        try:\n"
            "            fn(bad)\n"
            "            raise AssertionError(f'should fail: {bad}')\n"
            "        except ValueError:\n"
            "            pass\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/easy-merge-intervals-subtract",
        "difficulty": "easy",
        "entry_point": "subtract_intervals",
        "description": (
            "Given two lists of half-open integer intervals `[start, end)` (`start < end`), "
            "`base` and `remove`, return the sorted, disjoint, maximally-merged list of half-open "
            "intervals representing `(union of base) \\ (union of remove)`. Ignore empty/invalid "
            "intervals where `start >= end`."
        ),
        "starter_code": "from typing import List, Tuple\n\ndef subtract_intervals(base: List[Tuple[int, int]], remove: List[Tuple[int, int]]) -> List[Tuple[int, int]]:\n    pass",
        "canonical_solution": (
            "from typing import List, Tuple\n\n"
            "def _merge(ivs):\n"
            "    clean = sorted((a, b) for a, b in ivs if a < b)\n"
            "    res = []\n"
            "    for a, b in clean:\n"
            "        if not res or a > res[-1][1]:\n"
            "            res.append([a, b])\n"
            "        elif b > res[-1][1]:\n"
            "            res[-1][1] = b\n"
            "    return [(a, b) for a, b in res]\n\n"
            "def subtract_intervals(base: List[Tuple[int, int]], remove: List[Tuple[int, int]]) -> List[Tuple[int, int]]:\n"
            "    cur = _merge(base)\n"
            "    rems = _merge(remove)\n"
            "    for ra, rb in rems:\n"
            "        nxt = []\n"
            "        for a, b in cur:\n"
            "            if rb <= a or ra >= b:\n"
            "                nxt.append((a, b))\n"
            "            else:\n"
            "                if a < ra:\n"
            "                    nxt.append((a, ra))\n"
            "                if rb < b:\n"
            "                    nxt.append((rb, b))\n"
            "        cur = nxt\n"
            "    return cur\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn([(0, 10)], [(2, 3), (5, 7)]) == [(0, 2), (3, 5), (7, 10)]\n"
            "    assert fn([(1, 5), (4, 8), (8, 10)], [(0, 2), (9, 12)]) == [(2, 9)]\n"
            "    assert fn([(5, 5), (3, 1), (0, 4)], [(1, 2)]) == [(0, 1), (2, 4)]\n"
            "    assert fn([(0, 5)], [(0, 5)]) == []\n"
            "    assert fn([], [(1, 2)]) == []\n"
            "    assert fn([(-10, -2), (-5, 5)], [(-3, 0)]) == [(-10, -3), (0, 5)]\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/easy-semver-sort",
        "difficulty": "easy",
        "entry_point": "sort_semver",
        "description": (
            "Implement `sort_semver(versions: list[str]) -> list[str]` following SemVer 2.0.0 "
            "precedence: `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`. Build metadata (`+...`) is "
            "ignored for precedence (preserve input order on ties). A normal release has higher "
            "precedence than a pre-release (`1.0.0-alpha < 1.0.0`). Pre-release dot-separated "
            "identifiers compare numerically if both are purely numeric, ASCII lexically if both "
            "are non-numeric, and numeric identifiers ALWAYS have lower precedence than non-numeric "
            "ones. Shorter pre-release list has lower precedence if all preceding identifiers match."
        ),
        "starter_code": "from typing import List\n\ndef sort_semver(versions: List[str]) -> List[str]:\n    pass",
        "canonical_solution": (
            "from typing import List\n\n"
            "def sort_semver(versions: List[str]) -> List[str]:\n"
            "    def key(v: str):\n"
            "        core_pre = v.split('+', 1)[0]\n"
            "        if '-' in core_pre:\n"
            "            core, pre = core_pre.split('-', 1)\n"
            "            parts = tuple((0, int(p), '') if p.isdigit() else (1, 0, p) for p in pre.split('.'))\n"
            "            is_release = 0\n"
            "        else:\n"
            "            core, parts, is_release = core_pre, (), 1\n"
            "        maj, mino, pat = (int(x) for x in core.split('.'))\n"
            "        return (maj, mino, pat, is_release, parts)\n"
            "    return sorted(versions, key=key)\n"
        ),
        "test": (
            "def check(fn):\n"
            "    raw = ['1.0.0', '1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-alpha.beta', '1.0.0-beta', '1.0.0-beta.2', '1.0.0-beta.11', '1.0.0-rc.1']\n"
            "    assert fn(list(reversed(raw))) == ['1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-alpha.beta', '1.0.0-beta', '1.0.0-beta.2', '1.0.0-beta.11', '1.0.0-rc.1', '1.0.0']\n"
            "    assert fn(['1.0.0+b2', '1.0.0+b1', '0.9.9']) == ['0.9.9', '1.0.0+b2', '1.0.0+b1']\n"
            "    assert fn(['2.0.0-1', '2.0.0-a', '2.0.0-10']) == ['2.0.0-1', '2.0.0-10', '2.0.0-a']\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/easy-balanced-brackets-strings",
        "difficulty": "easy",
        "entry_point": "is_code_balanced",
        "description": (
            "Implement `is_code_balanced(code: str) -> bool` checking whether `()`, `[]`, `{}` "
            "brackets are properly nested and balanced in a Python-like source snippet, IGNORING "
            "any brackets inside single-quoted `'...'` or double-quoted `\"...\"` string literals "
            "(handling backslash escapes like `\\'` and `\\\\`) and `# ...` line comments. "
            "An unclosed string literal returns `False`."
        ),
        "starter_code": "def is_code_balanced(code: str) -> bool:\n    pass",
        "canonical_solution": (
            "def is_code_balanced(code: str) -> bool:\n"
            "    stack = []\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    quote = None\n"
            "    i, n = 0, len(code)\n"
            "    while i < n:\n"
            "        ch = code[i]\n"
            "        if quote:\n"
            "            if ch == '\\\\':\n"
            "                i += 2\n"
            "                continue\n"
            "            if ch == quote:\n"
            "                quote = None\n"
            "            elif ch == '\\n':\n"
            "                return False\n"
            "        else:\n"
            "            if ch == '#':\n"
            "                nl = code.find('\\n', i)\n"
            "                if nl == -1:\n"
            "                    break\n"
            "                i = nl + 1\n"
            "                continue\n"
            "            if ch in ('\"', \"'\"):\n"
            "                quote = ch\n"
            "            elif ch in '([{':\n"
            "                stack.append(ch)\n"
            "            elif ch in pairs:\n"
            "                if not stack or stack[-1] != pairs[ch]:\n"
            "                    return False\n"
            "                stack.pop()\n"
            "        i += 1\n"
            "    return quote is None and not stack\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn('f([1, \"(\", \\'{}\\']) # {[(') is True\n"
            "    assert fn('x = \"escaped \\\\\\\" (\" + (1 + 2)') is True\n"
            "    assert fn('x = \"unclosed') is False\n"
            "    assert fn('([)]') is False\n"
            "    assert fn('a = \"\\\\\\\\\" + (1)') is True\n"
            "    assert fn('# comment (\\n[1, 2])') is False\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/easy-flatten-json-paths",
        "difficulty": "easy",
        "entry_point": "flatten_json",
        "description": (
            "Implement `flatten_json(obj) -> dict[str, object]` turning nested dicts and lists "
            "into dot-separated flat keys (`a.b`, `items.0.name`). Empty dict `{}` or empty list "
            "`[]` at a non-root path maps to itself (`{'a': {}}` -> `{'a': {}}`); root `{}` or "
            "`[]` returns `{}`. Keys containing literal `.` or `\\` must be escaped with `\\` "
            "(`a.b` key -> `a\\.b`)."
        ),
        "starter_code": "from typing import Any, Dict\n\ndef flatten_json(obj: Any) -> Dict[str, Any]:\n    pass",
        "canonical_solution": (
            "from typing import Any, Dict\n\n"
            "def _esc(k: str) -> str:\n"
            "    return k.replace('\\\\', '\\\\\\\\').replace('.', '\\\\.')\n\n"
            "def flatten_json(obj: Any) -> Dict[str, Any]:\n"
            "    out: Dict[str, Any] = {}\n"
            "    def rec(val, prefix):\n"
            "        if isinstance(val, dict):\n"
            "            if not val:\n"
            "                if prefix:\n"
            "                    out[prefix] = {}\n"
            "                return\n"
            "            for k, v in val.items():\n"
            "                ek = _esc(str(k))\n"
            "                rec(v, f'{prefix}.{ek}' if prefix else ek)\n"
            "        elif isinstance(val, list):\n"
            "            if not val:\n"
            "                if prefix:\n"
            "                    out[prefix] = []\n"
            "                return\n"
            "            for i, v in enumerate(val):\n"
            "                rec(v, f'{prefix}.{i}' if prefix else str(i))\n"
            "        else:\n"
            "            out[prefix] = val\n"
            "    rec(obj, '')\n"
            "    return out\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn({}) == {}\n"
            "    assert fn([]) == {}\n"
            "    assert fn({'a': {'b': [1, {'c': 2}]}, 'e': {}, 'f': []}) == {'a.b.0': 1, 'a.b.1.c': 2, 'e': {}, 'f': []}\n"
            "    assert fn({'a.b': {'c\\\\d': 3}}) == {'a\\\\.b.c\\\\\\\\d': 3}\n"
        ),
    },

    # --- MEDIUM (5) ---
    {
        "kind": "builtin-code",
        "task_id": "builtin/med-topo-lex-cycle",
        "difficulty": "medium",
        "entry_point": "resolve_build_order",
        "description": (
            "Implement `resolve_build_order(deps: dict[str, list[str]]) -> list[str]` where "
            "`deps[pkg]` lists packages that MUST be built BEFORE `pkg` (a dependency may also "
            "appear only inside values and not as a top-level key — include it automatically). "
            "Return the lexicographically smallest valid build order (Kahn's algorithm with a "
            "min-heap). Ignore duplicate dependencies, but raise `ValueError` on any cycle "
            "(including self-dependency)."
        ),
        "starter_code": "from typing import Dict, List\n\ndef resolve_build_order(deps: Dict[str, List[str]]) -> List[str]:\n    pass",
        "canonical_solution": (
            "import heapq\n"
            "from typing import Dict, List\n\n"
            "def resolve_build_order(deps: Dict[str, List[str]]) -> List[str]:\n"
            "    nodes = set(deps.keys())\n"
            "    for vs in deps.values():\n"
            "        nodes.update(vs)\n"
            "    adj = {u: set() for u in nodes}\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    for pkg, reqs in deps.items():\n"
            "        for r in set(reqs):\n"
            "            if r == pkg:\n"
            "                raise ValueError('cycle')\n"
            "            adj[r].add(pkg)\n"
            "            indeg[pkg] += 1\n"
            "    heap = [u for u, d in indeg.items() if d == 0]\n"
            "    heapq.heapify(heap)\n"
            "    order = []\n"
            "    while heap:\n"
            "        u = heapq.heappop(heap)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(heap, v)\n"
            "    if len(order) != len(nodes):\n"
            "        raise ValueError('cycle')\n"
            "    return order\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn({'app': ['lib', 'auth', 'lib'], 'auth': ['core'], 'lib': ['core']}) == ['core', 'auth', 'lib', 'app']\n"
            "    assert fn({'z': [], 'a': [], 'm': ['z']}) == ['a', 'z', 'm']\n"
            "    assert fn({}) == []\n"
            "    for cyc in ({'a': ['a']}, {'a': ['b'], 'b': ['c'], 'c': ['a']}):\n"
            "        try:\n"
            "            fn(cyc)\n"
            "            raise AssertionError('missed cycle')\n"
            "        except ValueError:\n"
            "            pass\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/med-expr-eval",
        "difficulty": "medium",
        "entry_point": "eval_expr",
        "description": (
            "Implement `eval_expr(expr: str) -> float` evaluating arithmetic expressions with "
            "integers, floats, parentheses `(...)`, unary `+`/`-`, binary `+`, `-`, `*`, `/`, "
            "and RIGHT-associative exponentiation `^` (with standard precedence: unary `-` binds "
            "looser than `^` so `-2^2 == -4` and `2^-3 == 0.125`, and `2^3^2 == 512`). Do NOT use "
            "`eval`/`exec`. Raise `ZeroDivisionError` on division by zero and `ValueError` on syntax errors."
        ),
        "starter_code": "def eval_expr(expr: str) -> float:\n    pass",
        "canonical_solution": (
            "import re\n\n"
            "def eval_expr(expr: str) -> float:\n"
            "    toks = []\n"
            "    i, n = 0, len(expr)\n"
            "    while i < n:\n"
            "        if expr[i].isspace():\n"
            "            i += 1\n"
            "            continue\n"
            "        m = re.match(r'(?:\\d+\\.\\d*|\\.\\d+|\\d+)', expr[i:])\n"
            "        if m:\n"
            "            toks.append(('NUM', float(m.group(0))))\n"
            "            i += len(m.group(0))\n"
            "            continue\n"
            "        if expr[i] in '+-*/^()':\n"
            "            toks.append((expr[i], expr[i]))\n"
            "            i += 1\n"
            "            continue\n"
            "        raise ValueError(f'bad char: {expr[i]}')\n"
            "    pos = 0\n"
            "    def peek(): return toks[pos][0] if pos < len(toks) else None\n"
            "    def eat(t=None):\n"
            "        nonlocal pos\n"
            "        if pos >= len(toks) or (t is not None and toks[pos][0] != t):\n"
            "            raise ValueError('syntax')\n"
            "        v = toks[pos]; pos += 1; return v\n"
            "    def parse_add():\n"
            "        v = parse_mul()\n"
            "        while peek() in ('+', '-'):\n"
            "            op = eat()[0]\n"
            "            r = parse_mul()\n"
            "            v = v + r if op == '+' else v - r\n"
            "        return v\n"
            "    def parse_mul():\n"
            "        v = parse_unary()\n"
            "        while peek() in ('*', '/'):\n"
            "            op = eat()[0]\n"
            "            r = parse_unary()\n"
            "            if op == '*': v *= r\n"
            "            else:\n"
            "                if r == 0: raise ZeroDivisionError('div0')\n"
            "                v /= r\n"
            "        return v\n"
            "    def parse_unary():\n"
            "        if peek() == '+': eat(); return +parse_unary()\n"
            "        if peek() == '-': eat(); return -parse_unary()\n"
            "        return parse_pow()\n"
            "    def parse_pow():\n"
            "        base = parse_atom()\n"
            "        if peek() == '^':\n"
            "            eat('^')\n"
            "            exp = parse_unary()\n"
            "            return base ** exp\n"
            "        return base\n"
            "    def parse_atom():\n"
            "        if peek() == 'NUM': return eat('NUM')[1]\n"
            "        if peek() == '(':\n"
            "            eat('('); v = parse_add(); eat(')'); return v\n"
            "        raise ValueError('expected atom')\n"
            "    res = parse_add()\n"
            "    if pos != len(toks): raise ValueError('trailing')\n"
            "    return float(res)\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert abs(fn('2^3^2') - 512.0) < 1e-9\n"
            "    assert abs(fn('-2^2') - (-4.0)) < 1e-9\n"
            "    assert abs(fn('(-2)^2') - 4.0) < 1e-9\n"
            "    assert abs(fn('2^-3') - 0.125) < 1e-9\n"
            "    assert abs(fn('3 + 4 * 2 / (1 - 5)^2') - 3.5) < 1e-9\n"
            "    assert abs(fn('--5 + +2.5') - 7.5) < 1e-9\n"
            "    try:\n"
            "        fn('1 / (2 - 2)')\n"
            "        raise AssertionError('expected ZeroDivisionError')\n"
            "    except ZeroDivisionError:\n"
            "        pass\n"
            "    for bad in ('', '2 + * 3', '(1 + 2', '1 2'):\n"
            "        try:\n"
            "            fn(bad)\n"
            "            raise AssertionError(f'should fail: {bad}')\n"
            "        except ValueError:\n"
            "            pass\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/med-lru-ttl-sim",
        "difficulty": "medium",
        "entry_point": "simulate_lru_ttl",
        "description": (
            "Simulate an LRU cache with capacity `cap` and per-key TTL. Each op in `ops` is:\n"
            "- `('put', t, key, val, ttl)`: at timestamp `t`, first purge all keys whose `expiry <= t`, "
            "then insert/update `key` with value `val` and `expiry = t + ttl` (updating marks it MRU; "
            "if `ttl <= 0`, delete `key` if present and do not insert; if `cap <= 0`, ignore). If at "
            "capacity and inserting a new key, evict the LRU non-expired key.\n"
            "- `('get', t, key)`: purge keys with `expiry <= t`; if `key` exists, mark MRU and append "
            "its value to output list, else append `None`.\n"
            "Return the list of results from all `'get'` operations."
        ),
        "starter_code": "from typing import Any, List, Tuple\n\ndef simulate_lru_ttl(cap: int, ops: List[Tuple]) -> List[Any]:\n    pass",
        "canonical_solution": (
            "from collections import OrderedDict\n"
            "from typing import Any, List, Tuple\n\n"
            "def simulate_lru_ttl(cap: int, ops: List[Tuple]) -> List[Any]:\n"
            "    od: OrderedDict = OrderedDict()\n"
            "    out: List[Any] = []\n"
            "    def purge(now):\n"
            "        dead = [k for k, (_, exp) in od.items() if exp <= now]\n"
            "        for k in dead:\n"
            "            del od[k]\n"
            "    for op in ops:\n"
            "        kind = op[0]\n"
            "        if kind == 'put':\n"
            "            _, t, k, v, ttl = op\n"
            "            purge(t)\n"
            "            if ttl <= 0:\n"
            "                od.pop(k, None)\n"
            "                continue\n"
            "            if cap <= 0:\n"
            "                continue\n"
            "            if k in od:\n"
            "                od[k] = (v, t + ttl)\n"
            "                od.move_to_end(k)\n"
            "            else:\n"
            "                if len(od) >= cap:\n"
            "                    od.popitem(last=False)\n"
            "                od[k] = (v, t + ttl)\n"
            "        elif kind == 'get':\n"
            "            _, t, k = op\n"
            "            purge(t)\n"
            "            if k in od:\n"
            "                od.move_to_end(k)\n"
            "                out.append(od[k][0])\n"
            "            else:\n"
            "                out.append(None)\n"
            "    return out\n"
        ),
        "test": (
            "def check(fn):\n"
            "    ops = [\n"
            "        ('put', 1, 'a', 10, 5),\n"
            "        ('put', 2, 'b', 20, 10),\n"
            "        ('get', 3, 'a'),\n"
            "        ('put', 4, 'c', 30, 10),\n"
            "        ('get', 4, 'b'),\n"
            "        ('get', 4, 'a'),\n"
            "        ('put', 6, 'd', 40, 10),\n"
            "        ('get', 6, 'a'),\n"
            "        ('get', 6, 'c'),\n"
            "        ('get', 6, 'd'),\n"
            "    ]\n"
            "    assert fn(2, ops) == [10, None, 10, None, 30, 40]\n"
            "    assert fn(1, [('put', 0, 'x', 1, 5), ('put', 1, 'x', 2, 0), ('get', 1, 'x')]) == [None]\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/med-min-window-subseq",
        "difficulty": "medium",
        "entry_point": "min_window_subsequence",
        "description": (
            "Implement `min_window_subsequence(s: str, t: str) -> str`: find the shortest contiguous "
            "substring of `s` such that `t` is a subsequence of that substring. If multiple windows "
            "have the same minimum length, return the leftmost one. If none exists, return `''`. "
            "Must run in O(len(s) * len(t)) or better (handle `len(s) = 20000`, `len(t) = 50`)."
        ),
        "starter_code": "def min_window_subsequence(s: str, t: str) -> str:\n    pass",
        "canonical_solution": (
            "def min_window_subsequence(s: str, t: str) -> str:\n"
            "    if not t:\n"
            "        return ''\n"
            "    n, m = len(s), len(t)\n"
            "    best_start, best_len = -1, n + 1\n"
            "    i = 0\n"
            "    while i < n:\n"
            "        j = 0\n"
            "        while i < n:\n"
            "            if s[i] == t[j]:\n"
            "                j += 1\n"
            "                if j == m:\n"
            "                    break\n"
            "            i += 1\n"
            "        if j < m:\n"
            "            break\n"
            "        end = i\n"
            "        j = m - 1\n"
            "        while j >= 0:\n"
            "            if s[i] == t[j]:\n"
            "                j -= 1\n"
            "            i -= 1\n"
            "        start = i + 1\n"
            "        if end - start + 1 < best_len:\n"
            "            best_len = end - start + 1\n"
            "            best_start = start\n"
            "        i = start + 1\n"
            "    return '' if best_start == -1 else s[best_start:best_start + best_len]\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn('abcdebdde', 'bde') == 'bcde'\n"
            "    assert fn('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == ''\n"
            "    assert fn('abcbde', 'bde') == 'bde'\n"
            "    assert fn('cnhczmccqouqadqtmjjzl', 'mm') == 'mccqouqadqtm'\n"
            "    assert fn('a' * 15000 + 'b' + 'c' * 50 + 'd', 'abd') == 'ab' + 'c' * 50 + 'd'\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/med-glob-match",
        "difficulty": "medium",
        "entry_point": "glob_match",
        "description": (
            "Implement `glob_match(pattern: str, path: str) -> bool` for POSIX-style path globs:\n"
            "- `?` matches any single character EXCEPT `/`\n"
            "- `*` matches zero or more characters EXCEPT `/`\n"
            "- `**` as a full path segment (e.g., `**/a.py`, `src/**/test.py`, `src/**`) matches "
            "zero or more path segments (including zero segments, so `src/**/a.py` matches `src/a.py` "
            "AND `src/x/y/a.py`).\n"
            "Must handle pathological patterns like `**/**/**/**/**/z` without exponential backtracking."
        ),
        "starter_code": "def glob_match(pattern: str, path: str) -> bool:\n    pass",
        "canonical_solution": (
            "from functools import lru_cache\n\n"
            "def _seg_match(pat: str, text: str) -> bool:\n"
            "    @lru_cache(None)\n"
            "    def dp(i: int, j: int) -> bool:\n"
            "        if i == len(pat) and j == len(text):\n"
            "            return True\n"
            "        if i == len(pat):\n"
            "            return False\n"
            "        if pat[i] == '*':\n"
            "            return dp(i + 1, j) or (j < len(text) and dp(i, j + 1))\n"
            "        if j < len(text) and (pat[i] == '?' or pat[i] == text[j]):\n"
            "            return dp(i + 1, j + 1)\n"
            "        return False\n"
            "    return dp(0, 0)\n\n"
            "def glob_match(pattern: str, path: str) -> bool:\n"
            "    psegs = pattern.split('/') if pattern else []\n"
            "    tsegs = path.split('/') if path else []\n"
            "    @lru_cache(None)\n"
            "    def dp(i: int, j: int) -> bool:\n"
            "        if i == len(psegs) and j == len(tsegs):\n"
            "            return True\n"
            "        if i == len(psegs):\n"
            "            return False\n"
            "        if psegs[i] == '**':\n"
            "            return dp(i + 1, j) or (j < len(tsegs) and dp(i, j + 1))\n"
            "        if j < len(tsegs) and _seg_match(psegs[i], tsegs[j]):\n"
            "            return dp(i + 1, j + 1)\n"
            "        return False\n"
            "    return dp(0, 0)\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn('src/**/test_*.py', 'src/test_a.py') is True\n"
            "    assert fn('src/**/test_*.py', 'src/a/b/c/test_x.py') is True\n"
            "    assert fn('src/*.py', 'src/a/b.py') is False\n"
            "    assert fn('**/a/?b.txt', 'a/xb.txt') is True\n"
            "    assert fn('**/a/?b.txt', 'x/y/a/b.txt') is False\n"
            "    assert fn('a/**/**/**/**/**/**/z', 'a/' + 'b/' * 40 + 'y') is False\n"
        ),
    },

    # --- HARD (5) ---
    {
        "kind": "builtin-code",
        "task_id": "builtin/hard-weighted-job-k",
        "difficulty": "hard",
        "entry_point": "max_profit_k_jobs",
        "description": (
            "Given `jobs` as a list of `(start, end, profit)` with half-open intervals `[start, end)` "
            "(two jobs `[s1, e1)` and `[s2, e2)` are non-overlapping if `e1 <= s2`) and integer `k >= 0`, "
            "return the maximum total profit obtainable by choosing AT MOST `k` non-overlapping jobs. "
            "Must handle up to 500 jobs and `k <= 50` cleanly in O(n log n + n*k)."
        ),
        "starter_code": "from typing import List, Tuple\n\ndef max_profit_k_jobs(jobs: List[Tuple[int, int, int]], k: int) -> int:\n    pass",
        "canonical_solution": (
            "import bisect\n"
            "from typing import List, Tuple\n\n"
            "def max_profit_k_jobs(jobs: List[Tuple[int, int, int]], k: int) -> int:\n"
            "    if not jobs or k <= 0:\n"
            "        return 0\n"
            "    jobs = sorted(jobs, key=lambda x: (x[1], x[0]))\n"
            "    n = len(jobs)\n"
            "    ends = [j[1] for j in jobs]\n"
            "    prev = [bisect.bisect_right(ends, jobs[i][0]) - 1 for i in range(n)]\n"
            "    dp_prev = [0] * (n + 1)\n"
            "    for _ in range(min(k, n)):\n"
            "        dp_cur = [0] * (n + 1)\n"
            "        for i in range(1, n + 1):\n"
            "            take = jobs[i - 1][2] + dp_prev[prev[i - 1] + 1]\n"
            "            dp_cur[i] = max(dp_cur[i - 1], dp_prev[i], take)\n"
            "        dp_prev = dp_cur\n"
            "    return dp_prev[n]\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn([(1, 3, 50), (2, 4, 10), (3, 5, 40), (3, 6, 70)], 2) == 120\n"
            "    assert fn([(1, 3, 50), (3, 5, 40), (5, 7, 60)], 2) == 110\n"
            "    assert fn([(1, 3, 50), (3, 5, 40), (5, 7, 60)], 0) == 0\n"
            "    assert fn([(1, 10, 100), (2, 3, 60), (3, 4, 60)], 1) == 100\n"
            "    assert fn([(1, 10, 100), (2, 3, 60), (3, 4, 60)], 2) == 120\n"
            "    big = [(i * 2, i * 2 + 2, (i % 7) + 1) for i in range(300)]\n"
            "    assert fn(big, 30) > 0\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/hard-skyline-area",
        "difficulty": "hard",
        "entry_point": "rect_union_area",
        "description": (
            "Implement `rect_union_area(rects: list[tuple[int, int, int, int]]) -> int` returning "
            "the exact area of the union of axis-aligned rectangles `(x1, y1, x2, y2)` with `x1 < x2` "
            "and `y1 < y2`. Coordinates may be negative and up to `±10^9` (so coordinate compression "
            "+ sweep-line is required). Ignore degenerate rectangles where `x1 >= x2` or `y1 >= y2`."
        ),
        "starter_code": "from typing import List, Tuple\n\ndef rect_union_area(rects: List[Tuple[int, int, int, int]]) -> int:\n    pass",
        "canonical_solution": (
            "from typing import List, Tuple\n\n"
            "def rect_union_area(rects: List[Tuple[int, int, int, int]]) -> int:\n"
            "    events = []\n"
            "    ys = set()\n"
            "    for x1, y1, x2, y2 in rects:\n"
            "        if x1 >= x2 or y1 >= y2:\n"
            "            continue\n"
            "        events.append((x1, 1, y1, y2))\n"
            "        events.append((x2, -1, y1, y2))\n"
            "        ys.add(y1); ys.add(y2)\n"
            "    if not events:\n"
            "        return 0\n"
            "    events.sort()\n"
            "    sy = sorted(ys)\n"
            "    y_idx = {y: i for i, y in enumerate(sy)}\n"
            "    cnt = [0] * (len(sy) - 1)\n"
            "    area = 0\n"
            "    prev_x = events[0][0]\n"
            "    i = 0\n"
            "    while i < len(events):\n"
            "        x = events[i][0]\n"
            "        dx = x - prev_x\n"
            "        if dx > 0:\n"
            "            covered = sum(sy[j + 1] - sy[j] for j, c in enumerate(cnt) if c > 0)\n"
            "            area += dx * covered\n"
            "        while i < len(events) and events[i][0] == x:\n"
            "            _, d, y1, y2 = events[i]\n"
            "            for j in range(y_idx[y1], y_idx[y2]):\n"
            "                cnt[j] += d\n"
            "            i += 1\n"
            "        prev_x = x\n"
            "    return area\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn([(0, 0, 2, 2), (1, 0, 2, 3), (1, 0, 3, 1)]) == 6\n"
            "    assert fn([(-10**9, -10**9, 10**9, 10**9), (0, 0, 10, 10)]) == 4 * 10**18\n"
            "    assert fn([(0, 0, 0, 5), (2, 2, 1, 3)]) == 0\n"
            "    assert fn([(0, 0, 4, 4), (1, 1, 3, 3), (2, 2, 5, 5)]) == 21\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/hard-regex-nfa",
        "difficulty": "hard",
        "entry_point": "regex_fullmatch",
        "description": (
            "Implement `regex_fullmatch(pattern: str, text: str) -> bool` from scratch (NO `re` module) "
            "supporting literals, `.` (any single char), `*` (0+), `+` (1+), `?` (0 or 1), grouping "
            "`(...)`, and alternation `|` (e.g., `(ab|cd)+e?`). Must run in polynomial time via NFA / "
            "Thompson simulation — no catastrophic backtracking on `(a+)+b` against `'a'*40 + 'c'`!"
        ),
        "starter_code": "def regex_fullmatch(pattern: str, text: str) -> bool:\n    pass",
        "canonical_solution": (
            "def regex_fullmatch(pattern: str, text: str) -> bool:\n"
            "    # Recursive descent to Thompson NFA\n"
            "    nxt_id = 0\n"
            "    edges = {}\n"
            "    def new_state():\n"
            "        nonlocal nxt_id\n"
            "        s = nxt_id; nxt_id += 1; edges[s] = []; return s\n"
            "    pos = 0\n"
            "    def peek(): return pattern[pos] if pos < len(pattern) else None\n"
            "    def parse_alt():\n"
            "        parts = [parse_concat()]\n"
            "        while peek() == '|':\n"
            "            nonlocal pos; pos += 1\n"
            "            parts.append(parse_concat())\n"
            "        if len(parts) == 1:\n"
            "            return parts[0]\n"
            "        s, e = new_state(), new_state()\n"
            "        for ps, pe in parts:\n"
            "            edges[s].append((None, ps))\n"
            "            edges[pe].append((None, e))\n"
            "        return s, e\n"
            "    def parse_concat():\n"
            "        items = []\n"
            "        while peek() is not None and peek() not in (')', '|'):\n"
            "            items.append(parse_quant())\n"
            "        if not items:\n"
            "            s = new_state(); return s, s\n"
            "        s, e = items[0]\n"
            "        for ns, ne in items[1:]:\n"
            "            edges[e].append((None, ns))\n"
            "            e = ne\n"
            "        return s, e\n"
            "    def parse_quant():\n"
            "        nonlocal pos\n"
            "        s, e = parse_atom()\n"
            "        while peek() in ('*', '+', '?'):\n"
            "            q = pattern[pos]; pos += 1\n"
            "            ns, ne = new_state(), new_state()\n"
            "            if q == '*':\n"
            "                edges[ns].extend([(None, s), (None, ne)])\n"
            "                edges[e].extend([(None, s), (None, ne)])\n"
            "            elif q == '+':\n"
            "                edges[ns].append((None, s))\n"
            "                edges[e].extend([(None, s), (None, ne)])\n"
            "            else:\n"
            "                edges[ns].extend([(None, s), (None, ne)])\n"
            "                edges[e].append((None, ne))\n"
            "            s, e = ns, ne\n"
            "        return s, e\n"
            "    def parse_atom():\n"
            "        nonlocal pos\n"
            "        ch = peek()\n"
            "        if ch == '(':\n"
            "            pos += 1\n"
            "            frag = parse_alt()\n"
            "            if peek() != ')': raise ValueError('unclosed')\n"
            "            pos += 1\n"
            "            return frag\n"
            "        pos += 1\n"
            "        s, e = new_state(), new_state()\n"
            "        edges[s].append((ch, e))\n"
            "        return s, e\n"
            "    start, accept = parse_alt()\n"
            "    def eps(states):\n"
            "        st = set(states); stack = list(states)\n"
            "        while stack:\n"
            "            u = stack.pop()\n"
            "            for lbl, v in edges[u]:\n"
            "                if lbl is None and v not in st:\n"
            "                    st.add(v); stack.append(v)\n"
            "        return st\n"
            "    cur = eps({start})\n"
            "    for ch in text:\n"
            "        nxt = set()\n"
            "        for u in cur:\n"
            "            for lbl, v in edges[u]:\n"
            "                if lbl is not None and (lbl == '.' or lbl == ch):\n"
            "                    nxt.add(v)\n"
            "        cur = eps(nxt)\n"
            "        if not cur:\n"
            "            return False\n"
            "    return accept in cur\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn('(ab|cd)+e?', 'abcdcde') is True\n"
            "    assert fn('(ab|cd)+e?', 'e') is False\n"
            "    assert fn('a(|b)c', 'ac') is True\n"
            "    assert fn('a(|b)c', 'abc') is True\n"
            "    assert fn('(.*)x.*', 'hello world x!') is True\n"
            "    assert fn('(a+)+b', 'a' * 40 + 'c') is False\n"
            "    assert fn('(a+)+b', 'a' * 40 + 'b') is True\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/hard-shortest-path-k-coupons",
        "difficulty": "hard",
        "entry_point": "min_cost_with_coupons",
        "description": (
            "Given `n` cities (`0..n-1`), directed weighted edges `(u, v, w)` (`w >= 0`), source `src`, "
            "destination `dst`, and `k` discount coupons (each coupon halves one traversed edge's weight "
            "using floor division `w // 2`; at most ONE coupon may be used per edge traversal), return "
            "the minimum total cost from `src` to `dst`, or `-1` if unreachable."
        ),
        "starter_code": "from typing import List, Tuple\n\ndef min_cost_with_coupons(n: int, edges: List[Tuple[int, int, int]], src: int, dst: int, k: int) -> int:\n    pass",
        "canonical_solution": (
            "import heapq\n"
            "from typing import List, Tuple\n\n"
            "def min_cost_with_coupons(n: int, edges: List[Tuple[int, int, int]], src: int, dst: int, k: int) -> int:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "    INF = 10**30\n"
            "    dist = [[INF] * (k + 1) for _ in range(n)]\n"
            "    dist[src][0] = 0\n"
            "    pq = [(0, src, 0)]\n"
            "    while pq:\n"
            "        d, u, used = heapq.heappop(pq)\n"
            "        if d != dist[u][used]:\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return d\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist[v][used]:\n"
            "                dist[v][used] = nd\n"
            "                heapq.heappush(pq, (nd, v, used))\n"
            "            if used < k:\n"
            "                nd2 = d + (w // 2)\n"
            "                if nd2 < dist[v][used + 1]:\n"
            "                    dist[v][used + 1] = nd2\n"
            "                    heapq.heappush(pq, (nd2, v, used + 1))\n"
            "    return -1\n"
        ),
        "test": (
            "def check(fn):\n"
            "    assert fn(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 1) == 12\n"
            "    assert fn(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 2) == 12\n"
            "    assert fn(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 3) == 12\n"
            "    assert fn(4, [(0,1,10),(1,2,10),(2,3,10)], 0, 3, 2) == 20\n"
            "    assert fn(3, [(0,1,7)], 0, 2, 1) == -1\n"
            "    assert fn(2, [(0,1,9)], 0, 1, 5) == 4\n"
            "    assert fn(3, [], 1, 1, 0) == 0\n"
        ),
    },
    {
        "kind": "builtin-code",
        "task_id": "builtin/hard-consistent-hash-ring",
        "difficulty": "hard",
        "entry_point": "simulate_hash_ring",
        "description": (
            "Implement `simulate_hash_ring(vnodes: int, ops: list[tuple]) -> list[str | None]`:\n"
            "Use deterministic 32-bit hash `h(s) = int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'big')`.\n"
            "- `('add', node)`: adds virtual nodes `f'{node}#{i}'` for `i in range(vnodes)` onto the ring "
            "(ignore if `node` is already active; if two virtual nodes collide on the exact same hash, "
            "the lexicographically smaller `node` wins that hash slot).\n"
            "- `('remove', node)`: removes all virtual nodes of `node` (no-op if absent).\n"
            "- `('get', key)`: returns the node owning the smallest ring hash `>= h(key)`, wrapping "
            "around to the smallest hash on the ring if none is `>=`, or `None` if ring is empty.\n"
            "Return the list of results from all `'get'` operations."
        ),
        "starter_code": "from typing import List, Optional, Tuple\n\ndef simulate_hash_ring(vnodes: int, ops: List[Tuple]) -> List[Optional[str]]:\n    pass",
        "canonical_solution": (
            "import bisect\n"
            "import hashlib\n"
            "from typing import Dict, List, Optional, Set, Tuple\n\n"
            "def _h(s: str) -> int:\n"
            "    return int.from_bytes(hashlib.sha256(s.encode('utf-8')).digest()[:4], 'big')\n\n"
            "def simulate_hash_ring(vnodes: int, ops: List[Tuple]) -> List[Optional[str]]:\n"
            "    active: Set[str] = set()\n"
            "    slots: Dict[int, Set[str]] = {}\n"
            "    keys: List[int] = []\n"
            "    dirty = False\n"
            "    out: List[Optional[str]] = []\n"
            "    for op in ops:\n"
            "        kind, arg = op[0], op[1]\n"
            "        if kind == 'add':\n"
            "            if arg in active:\n"
            "                continue\n"
            "            active.add(arg)\n"
            "            for i in range(vnodes):\n"
            "                hv = _h(f'{arg}#{i}')\n"
            "                slots.setdefault(hv, set()).add(arg)\n"
            "            dirty = True\n"
            "        elif kind == 'remove':\n"
            "            if arg not in active:\n"
            "                continue\n"
            "            active.remove(arg)\n"
            "            for i in range(vnodes):\n"
            "                hv = _h(f'{arg}#{i}')\n"
            "                s = slots.get(hv)\n"
            "                if s:\n"
            "                    s.discard(arg)\n"
            "                    if not s:\n"
            "                        del slots[hv]\n"
            "            dirty = True\n"
            "        elif kind == 'get':\n"
            "            if not slots:\n"
            "                out.append(None)\n"
            "                continue\n"
            "            if dirty:\n"
            "                keys = sorted(slots.keys())\n"
            "                dirty = False\n"
            "            hv = _h(arg)\n"
            "            idx = bisect.bisect_left(keys, hv)\n"
            "            if idx == len(keys):\n"
            "                idx = 0\n"
            "            out.append(min(slots[keys[idx]]))\n"
            "    return out\n"
        ),
        "test": (
            "def check(fn):\n"
            "    ops = [\n"
            "        ('get', 'k1'),\n"
            "        ('add', 'n1'),\n"
            "        ('add', 'n2'),\n"
            "        ('get', 'k1'),\n"
            "        ('get', 'k2'),\n"
            "        ('add', 'n3'),\n"
            "        ('remove', 'n3'),\n"
            "        ('get', 'k1'),\n"
            "        ('get', 'k2'),\n"
            "        ('remove', 'n1'),\n"
            "        ('remove', 'n2'),\n"
            "        ('get', 'k1'),\n"
            "    ]\n"
            "    res = fn(8, ops)\n"
            "    assert res[0] is None and res[-1] is None\n"
            "    assert res[1] in ('n1', 'n2') and res[2] in ('n1', 'n2')\n"
            "    assert res[3] == res[1] and res[4] == res[2]\n"
        ),
    },
]
