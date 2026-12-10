"""Multi-file agentic Python engineering tasks for tool-calling MoA evaluation.

Each task defines:
  - `starter_files`: realistic multi-file mini-repo with subtle bugs + small smoke test
  - `reference_files`: clean fixed files (verified in unit tests to pass 100% of hidden tests)
  - `hidden_tests`: comprehensive pytest suite injected ONLY during final grading
  - `issue`: GitHub-issue-style problem statement

Exercises multi-turn tool calling (`list_files`, `read_file`, `write_file`,
`replace_in_file`, `run_tests`) so `agent:passthrough`, `agent:m3judge` (TypeSafe Jev),
`agent:diffgate-clean`, `agent:diffgate-jev`, `agent:driver`, and `agent:panel` are
scored objectively on real multi-file code editing without Docker.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence


AGENTIC_TASKS: List[dict] = [
    # =========================================================================
    # EASY (4)
    # =========================================================================
    {
        "task_id": "agent/easy-ttl-cache",
        "difficulty": "easy",
        "title": "Fix TTL expiration and LRU promotion in cache package",
        "issue": (
            "Bug report in `src/cache.py` & `src/store.py`:\n"
            "1. Expired entries (`now >= expiry`) are still returned by `get()` instead of being purged.\n"
            "2. Updating an existing key via `put()` or reading via `get()` fails to promote it to MRU, "
            "causing recently used keys to be evicted prematurely.\n"
            "3. `put()` with `ttl <= 0` should immediately remove any existing entry and NOT insert.\n"
            "Inspect the repo, fix the bugs, and verify with `run_tests`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/clock.py": (
                "class FakeClock:\n"
                "    def __init__(self, start: float = 0.0):\n"
                "        self.now = float(start)\n\n"
                "    def advance(self, dt: float) -> None:\n"
                "        self.now += float(dt)\n"
            ),
            "src/cache.py": (
                "from collections import OrderedDict\n"
                "from typing import Any, Optional\n"
                "from .clock import FakeClock\n\n"
                "class TTLCache:\n"
                "    def __init__(self, capacity: int, clock: Optional[FakeClock] = None):\n"
                "        self.capacity = capacity\n"
                "        self.clock = clock or FakeClock()\n"
                "        self._data: OrderedDict = OrderedDict()\n\n"
                "    def put(self, key: str, value: Any, ttl: float) -> None:\n"
                "        if self.capacity <= 0:\n"
                "            return\n"
                "        expiry = self.clock.now + ttl\n"
                "        if key not in self._data and len(self._data) >= self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = (value, expiry)\n\n"
                "    def get(self, key: str, default: Any = None) -> Any:\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        val, expiry = self._data[key]\n"
                "        if self.clock.now > expiry:\n"
                "            return default\n"
                "        return val\n\n"
                "    def __len__(self) -> int:\n"
                "        return len(self._data)\n"
            ),
            "tests/test_smoke.py": (
                "from src.cache import TTLCache\n"
                "from src.clock import FakeClock\n\n"
                "def test_basic_put_get():\n"
                "    c = TTLCache(2, FakeClock(0))\n"
                "    c.put('a', 1, ttl=10)\n"
                "    assert c.get('a') == 1\n"
            ),
        },
        "reference_files": {
            "src/cache.py": (
                "from collections import OrderedDict\n"
                "from typing import Any, Optional\n"
                "from .clock import FakeClock\n\n"
                "class TTLCache:\n"
                "    def __init__(self, capacity: int, clock: Optional[FakeClock] = None):\n"
                "        self.capacity = capacity\n"
                "        self.clock = clock or FakeClock()\n"
                "        self._data: OrderedDict = OrderedDict()\n\n"
                "    def _purge(self) -> None:\n"
                "        now = self.clock.now\n"
                "        dead = [k for k, (_, exp) in self._data.items() if now >= exp]\n"
                "        for k in dead:\n"
                "            del self._data[k]\n\n"
                "    def put(self, key: str, value: Any, ttl: float) -> None:\n"
                "        self._purge()\n"
                "        if ttl <= 0:\n"
                "            self._data.pop(key, None)\n"
                "            return\n"
                "        if self.capacity <= 0:\n"
                "            return\n"
                "        expiry = self.clock.now + ttl\n"
                "        if key in self._data:\n"
                "            self._data[key] = (value, expiry)\n"
                "            self._data.move_to_end(key)\n"
                "        else:\n"
                "            if len(self._data) >= self.capacity:\n"
                "                self._data.popitem(last=False)\n"
                "            self._data[key] = (value, expiry)\n\n"
                "    def get(self, key: str, default: Any = None) -> Any:\n"
                "        self._purge()\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        self._data.move_to_end(key)\n"
                "        return self._data[key][0]\n\n"
                "    def __len__(self) -> int:\n"
                "        self._purge()\n"
                "        return len(self._data)\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_cache.py": (
                "from src.cache import TTLCache\n"
                "from src.clock import FakeClock\n\n"
                "def test_expiry_boundary_and_purge():\n"
                "    clk = FakeClock(10.0)\n"
                "    c = TTLCache(2, clk)\n"
                "    c.put('a', 1, ttl=5.0)\n"
                "    clk.advance(5.0)\n"
                "    assert c.get('a') is None\n"
                "    assert len(c) == 0\n\n"
                "def test_lru_promotion_on_get_and_update():\n"
                "    clk = FakeClock(0.0)\n"
                "    c = TTLCache(2, clk)\n"
                "    c.put('a', 1, 100)\n"
                "    c.put('b', 2, 100)\n"
                "    assert c.get('a') == 1\n"
                "    c.put('c', 3, 100)\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 1\n"
                "    c.put('c', 30, 100)\n"
                "    c.put('d', 4, 100)\n"
                "    assert c.get('a') is None\n"
                "    assert c.get('c') == 30\n\n"
                "def test_expired_entry_freed_before_eviction_and_nonpositive_ttl():\n"
                "    clk = FakeClock(0.0)\n"
                "    c = TTLCache(2, clk)\n"
                "    c.put('a', 1, 2)\n"
                "    c.put('b', 2, 10)\n"
                "    clk.advance(3)\n"
                "    c.put('c', 3, 10)\n"
                "    assert c.get('b') == 2 and c.get('c') == 3\n"
                "    c.put('b', 99, 0)\n"
                "    assert c.get('b') is None\n"
            ),
        },
    },
    {
        "task_id": "agent/easy-ini-parser",
        "difficulty": "easy",
        "title": "Fix INI config parser comments, escapes, and interpolation",
        "issue": (
            "Bug report in `src/ini_parser.py`:\n"
            "1. Inline comments starting with `#` or `;` outside quotes should be stripped, "
            "but `#` or `;` inside double-quoted values (e.g. `color = \"#ff00aa\"`) must be preserved.\n"
            "2. Duplicate section headers should MERGE keys into the existing section instead of wiping earlier keys.\n"
            "3. Variable interpolation `%(key)s` should resolve against the current section first, "
            "then `[DEFAULT]`, and raise `KeyError` if missing or cyclic.\n"
            "Fix `src/ini_parser.py` without breaking existing public API."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/ini_parser.py": (
                "import re\n"
                "from typing import Dict\n\n"
                "def _strip_comment(val: str) -> str:\n"
                "    for ch in ('#', ';'):\n"
                "        if ch in val:\n"
                "            val = val.split(ch, 1)[0]\n"
                "    return val.strip().strip('\"')\n\n"
                "def parse_ini(text: str) -> Dict[str, Dict[str, str]]:\n"
                "    data: Dict[str, Dict[str, str]] = {}\n"
                "    section = 'DEFAULT'\n"
                "    data[section] = {}\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.strip()\n"
                "        if not line or line.startswith(('#', ';')):\n"
                "            continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            section = line[1:-1].strip()\n"
                "            data[section] = {}\n"
                "            continue\n"
                "        if '=' in line:\n"
                "            k, v = line.split('=', 1)\n"
                "            data[section][k.strip()] = _strip_comment(v)\n"
                "    return data\n"
            ),
            "tests/test_smoke.py": (
                "from src.ini_parser import parse_ini\n\n"
                "def test_basic():\n"
                "    cfg = parse_ini('[app]\\nname = demo\\n')\n"
                "    assert cfg['app']['name'] == 'demo'\n"
            ),
        },
        "reference_files": {
            "src/ini_parser.py": (
                "import re\n"
                "from typing import Dict, Set\n\n"
                "_INTERP_RE = re.compile(r'%\\(([^)]+)\\)s')\n\n"
                "def _clean_value(raw: str) -> str:\n"
                "    s = raw.strip()\n"
                "    if s.startswith('\"'):\n"
                "        out = []\n"
                "        i = 1\n"
                "        while i < len(s):\n"
                "            if s[i] == '\\\\' and i + 1 < len(s):\n"
                "                out.append(s[i + 1])\n"
                "                i += 2\n"
                "                continue\n"
                "            if s[i] == '\"':\n"
                "                return ''.join(out)\n"
                "            out.append(s[i])\n"
                "            i += 1\n"
                "        return ''.join(out)\n"
                "    for i, ch in enumerate(s):\n"
                "        if ch in ('#', ';'):\n"
                "            return s[:i].strip()\n"
                "    return s\n\n"
                "def _resolve(sec: str, key: str, data: Dict[str, Dict[str, str]], seen: Set[str]) -> str:\n"
                "    token = f'{sec}:{key}'\n"
                "    if token in seen:\n"
                "        raise KeyError(f'cyclic interpolation: {key}')\n"
                "    if key in data.get(sec, {}):\n"
                "        raw = data[sec][key]\n"
                "    elif key in data.get('DEFAULT', {}):\n"
                "        raw = data['DEFAULT'][key]\n"
                "    else:\n"
                "        raise KeyError(key)\n"
                "    seen = seen | {token}\n"
                "    return _INTERP_RE.sub(lambda m: _resolve(sec, m.group(1), data, seen), raw)\n\n"
                "def parse_ini(text: str) -> Dict[str, Dict[str, str]]:\n"
                "    raw_data: Dict[str, Dict[str, str]] = {'DEFAULT': {}}\n"
                "    section = 'DEFAULT'\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.strip()\n"
                "        if not line or line.startswith(('#', ';')):\n"
                "            continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            section = line[1:-1].strip()\n"
                "            raw_data.setdefault(section, {})\n"
                "            continue\n"
                "        if '=' in line:\n"
                "            k, v = line.split('=', 1)\n"
                "            raw_data.setdefault(section, {})[k.strip()] = _clean_value(v)\n"
                "    out: Dict[str, Dict[str, str]] = {}\n"
                "    for sec, kv in raw_data.items():\n"
                "        out[sec] = {k: _resolve(sec, k, raw_data, set()) for k in kv}\n"
                "    return out\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_ini.py": (
                "import pytest\n"
                "from src.ini_parser import parse_ini\n\n"
                "def test_quoted_hash_and_merge_and_interp():\n"
                "    txt = '''\n"
                "    [DEFAULT]\n"
                "    base = /srv/app\n"
                "    [ui]\n"
                "    color = \"#ff00aa\" # brand hex\n"
                "    port = 8080 ; inline comment\n"
                "    [ui]\n"
                "    log = %(base)s/ui-%(port)s.log\n"
                "    '''\n"
                "    cfg = parse_ini(txt)\n"
                "    assert cfg['ui']['color'] == '#ff00aa'\n"
                "    assert cfg['ui']['port'] == '8080'\n"
                "    assert cfg['ui']['log'] == '/srv/app/ui-8080.log'\n\n"
                "def test_missing_and_cyclic_interp():\n"
                "    with pytest.raises(KeyError):\n"
                "        parse_ini('[a]\\nx = %(missing)s\\n')\n"
                "    with pytest.raises(KeyError):\n"
                "        parse_ini('[a]\\nx = %(y)s\\ny = %(x)s\\n')\n"
            ),
        },
    },
    {
        "task_id": "agent/easy-rate-limiter",
        "difficulty": "easy",
        "title": "Fix multi-tenant token bucket rate limiter refill and multi-cost consume",
        "issue": (
            "Bug report in `src/limiter.py`:\n"
            "1. `allow(client, cost=1)` consumes tokens even when returning `False` (should be atomic).\n"
            "2. Token refill ignores elapsed time when `now < last_ts` (clock skew should clamp dt >= 0) "
            "and fails to cap tokens at `capacity`.\n"
            "3. `retry_after(client, cost=1)` should return exact seconds until `cost` tokens are available "
            "(0.0 if immediately allowed, `float('inf')` if `cost > capacity` or `refill_rate <= 0`).\n"
            "Fix `src/limiter.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/limiter.py": (
                "from typing import Callable, Dict, Tuple\n\n"
                "class TokenBucketLimiter:\n"
                "    def __init__(self, capacity: float, refill_rate: float, clock: Callable[[], float]):\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_rate = float(refill_rate)\n"
                "        self.clock = clock\n"
                "        self._buckets: Dict[str, Tuple[float, float]] = {}\n\n"
                "    def _refill(self, client: str) -> float:\n"
                "        now = self.clock()\n"
                "        if client not in self._buckets:\n"
                "            self._buckets[client] = (self.capacity, now)\n"
                "            return self.capacity\n"
                "        tokens, last = self._buckets[client]\n"
                "        tokens = tokens + (now - last) * self.refill_rate\n"
                "        self._buckets[client] = (tokens, now)\n"
                "        return tokens\n\n"
                "    def allow(self, client: str, cost: float = 1.0) -> bool:\n"
                "        tokens = self._refill(client)\n"
                "        self._buckets[client] = (tokens - cost, self.clock())\n"
                "        return tokens >= cost\n\n"
                "    def retry_after(self, client: str, cost: float = 1.0) -> float:\n"
                "        tokens = self._refill(client)\n"
                "        return max(0.0, (cost - tokens) / self.refill_rate)\n"
            ),
            "tests/test_smoke.py": (
                "from src.limiter import TokenBucketLimiter\n\n"
                "def test_smoke():\n"
                "    t = [0.0]\n"
                "    lim = TokenBucketLimiter(5, 1.0, lambda: t[0])\n"
                "    assert lim.allow('u1', 3) is True\n"
            ),
        },
        "reference_files": {
            "src/limiter.py": (
                "import math\n"
                "from typing import Callable, Dict, Tuple\n\n"
                "class TokenBucketLimiter:\n"
                "    def __init__(self, capacity: float, refill_rate: float, clock: Callable[[], float]):\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_rate = float(refill_rate)\n"
                "        self.clock = clock\n"
                "        self._buckets: Dict[str, Tuple[float, float]] = {}\n\n"
                "    def _refill(self, client: str) -> float:\n"
                "        now = float(self.clock())\n"
                "        if client not in self._buckets:\n"
                "            self._buckets[client] = (self.capacity, now)\n"
                "            return self.capacity\n"
                "        tokens, last = self._buckets[client]\n"
                "        dt = max(0.0, now - last)\n"
                "        tokens = min(self.capacity, tokens + dt * self.refill_rate)\n"
                "        self._buckets[client] = (tokens, max(now, last))\n"
                "        return tokens\n\n"
                "    def allow(self, client: str, cost: float = 1.0) -> bool:\n"
                "        if cost <= 0:\n"
                "            return True\n"
                "        tokens = self._refill(client)\n"
                "        if tokens + 1e-12 < cost:\n"
                "            return False\n"
                "        _, ts = self._buckets[client]\n"
                "        self._buckets[client] = (max(0.0, tokens - cost), ts)\n"
                "        return True\n\n"
                "    def retry_after(self, client: str, cost: float = 1.0) -> float:\n"
                "        if cost <= 0:\n"
                "            return 0.0\n"
                "        if cost > self.capacity:\n"
                "            return math.inf\n"
                "        tokens = self._refill(client)\n"
                "        if tokens >= cost:\n"
                "            return 0.0\n"
                "        if self.refill_rate <= 0:\n"
                "            return math.inf\n"
                "        return (cost - tokens) / self.refill_rate\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_limiter.py": (
                "import math\n"
                "from src.limiter import TokenBucketLimiter\n\n"
                "def test_atomic_reject_and_cap():\n"
                "    t = [0.0]\n"
                "    lim = TokenBucketLimiter(5, 2.0, lambda: t[0])\n"
                "    assert lim.allow('a', 4) is True\n"
                "    assert lim.allow('a', 3) is False\n"
                "    assert lim.allow('a', 1) is True\n"
                "    t[0] = 100.0\n"
                "    assert lim.allow('a', 5) is True\n"
                "    assert lim.allow('a', 1) is False\n\n"
                "def test_clock_skew_and_retry_after():\n"
                "    t = [10.0]\n"
                "    lim = TokenBucketLimiter(4, 2.0, lambda: t[0])\n"
                "    assert lim.allow('x', 3) is True\n"
                "    t[0] = 5.0\n"
                "    assert lim.allow('x', 1) is True\n"
                "    assert abs(lim.retry_after('x', 2) - 1.0) < 1e-9\n"
                "    assert math.isinf(lim.retry_after('x', 10))\n"
            ),
        },
    },
    {
        "task_id": "agent/easy-interval-calendar",
        "difficulty": "easy",
        "title": "Fix meeting calendar free-slot finder across busy intervals & business hours",
        "issue": (
            "Bug report in `src/calendar_ops.py`:\n"
            "`find_free_slots(busy, day_start, day_end, min_duration)` returns wrong results when:\n"
            "1. Busy intervals are unsorted, overlapping, or partially outside `[day_start, day_end)`.\n"
            "2. Touching busy intervals like `(10, 12)` and `(12, 14)` leave a zero-length gap.\n"
            "3. A free slot of exact length `min_duration` was dropped because of `>` instead of `>=`.\n"
            "Fix `src/calendar_ops.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/calendar_ops.py": (
                "from typing import List, Tuple\n\n"
                "def find_free_slots(\n"
                "    busy: List[Tuple[int, int]],\n"
                "    day_start: int,\n"
                "    day_end: int,\n"
                "    min_duration: int = 1,\n"
                ") -> List[Tuple[int, int]]:\n"
                "    free = []\n"
                "    cur = day_start\n"
                "    for s, e in busy:\n"
                "        if s - cur > min_duration:\n"
                "            free.append((cur, s))\n"
                "        cur = e\n"
                "    if day_end - cur > min_duration:\n"
                "        free.append((cur, day_end))\n"
                "    return free\n"
            ),
            "tests/test_smoke.py": (
                "from src.calendar_ops import find_free_slots\n\n"
                "def test_smoke():\n"
                "    assert find_free_slots([(10, 11)], 9, 17, 1) == [(9, 10), (11, 17)]\n"
            ),
        },
        "reference_files": {
            "src/calendar_ops.py": (
                "from typing import List, Tuple\n\n"
                "def find_free_slots(\n"
                "    busy: List[Tuple[int, int]],\n"
                "    day_start: int,\n"
                "    day_end: int,\n"
                "    min_duration: int = 1,\n"
                ") -> List[Tuple[int, int]]:\n"
                "    if day_end <= day_start:\n"
                "        return []\n"
                "    clipped = []\n"
                "    for s, e in busy:\n"
                "        cs = max(day_start, s)\n"
                "        ce = min(day_end, e)\n"
                "        if cs < ce:\n"
                "            clipped.append((cs, ce))\n"
                "    clipped.sort()\n"
                "    merged: List[Tuple[int, int]] = []\n"
                "    for s, e in clipped:\n"
                "        if not merged or s > merged[-1][1]:\n"
                "            merged.append((s, e))\n"
                "        else:\n"
                "            merged[-1] = (merged[-1][0], max(merged[-1][1], e))\n"
                "    free: List[Tuple[int, int]] = []\n"
                "    cur = day_start\n"
                "    for s, e in merged:\n"
                "        if s - cur >= min_duration:\n"
                "            free.append((cur, s))\n"
                "        cur = e\n"
                "    if day_end - cur >= min_duration:\n"
                "        free.append((cur, day_end))\n"
                "    return free\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_cal.py": (
                "from src.calendar_ops import find_free_slots\n\n"
                "def test_unsorted_overlapping_out_of_bounds():\n"
                "    busy = [(14, 18), (8, 10), (11, 13), (10, 12), (20, 22)]\n"
                "    assert find_free_slots(busy, 9, 17, 1) == [(13, 14)]\n\n"
                "def test_exact_duration_and_full_block():\n"
                "    assert find_free_slots([(10, 12)], 9, 15, 3) == [(12, 15)]\n"
                "    assert find_free_slots([(0, 24)], 9, 17, 1) == []\n"
                "    assert find_free_slots([], 9, 12, 3) == [(9, 12)]\n"
            ),
        },
    },

    # =========================================================================
    # MEDIUM (4)
    # =========================================================================
    {
        "task_id": "agent/med-wal-kv",
        "difficulty": "medium",
        "title": "Fix Write-Ahead Log replay, tombstones, and corrupt tail recovery",
        "issue": (
            "Bug report in `src/wal.py` & `src/kv.py`:\n"
            "1. Deleting a key does not persist a tombstone to the WAL, so deleted keys reappear after reopen.\n"
            "2. A crash mid-write can leave a truncated/corrupt trailing line in the WAL; `open()` currently "
            "crashes with `JSONDecodeError` instead of cleanly ignoring a corrupt trailing partial record and "
            "truncating the WAL to the last valid record boundary (while still raising `ValueError` if a "
            "corrupt record occurs in the MIDDLE before subsequent valid records).\n"
            "3. `compact()` should rewrite the WAL with only live keys atomically (via temp file + `os.replace`).\n"
            "Fix the codebase."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/wal.py": (
                "import json\n"
                "import os\n"
                "from typing import List, Tuple\n\n"
                "def append_record(path: str, rec: dict) -> None:\n"
                "    with open(path, 'a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec) + '\\n')\n\n"
                "def read_records(path: str) -> Tuple[List[dict], int]:\n"
                "    if not os.path.exists(path):\n"
                "        return [], 0\n"
                "    recs = []\n"
                "    with open(path, 'rb') as f:\n"
                "        for raw in f:\n"
                "            recs.append(json.loads(raw.decode('utf-8')))\n"
                "        return recs, f.tell()\n"
            ),
            "src/kv.py": (
                "import os\n"
                "from typing import Any, Dict, Optional\n"
                "from .wal import append_record, read_records\n\n"
                "class WALStore:\n"
                "    def __init__(self, wal_path: str):\n"
                "        self.wal_path = wal_path\n"
                "        self._data: Dict[str, Any] = {}\n"
                "        recs, _ = read_records(wal_path)\n"
                "        for r in recs:\n"
                "            if r.get('op') == 'set':\n"
                "                self._data[r['k']] = r['v']\n\n"
                "    def set(self, key: str, value: Any) -> None:\n"
                "        append_record(self.wal_path, {'op': 'set', 'k': key, 'v': value})\n"
                "        self._data[key] = value\n\n"
                "    def delete(self, key: str) -> None:\n"
                "        self._data.pop(key, None)\n\n"
                "    def get(self, key: str, default: Any = None) -> Any:\n"
                "        return self._data.get(key, default)\n\n"
                "    def compact(self) -> None:\n"
                "        pass\n"
            ),
            "tests/test_smoke.py": (
                "from src.kv import WALStore\n\n"
                "def test_basic_persistence(tmp_path):\n"
                "    p = str(tmp_path / 'db.wal')\n"
                "    s = WALStore(p)\n"
                "    s.set('a', 1)\n"
                "    s2 = WALStore(p)\n"
                "    assert s2.get('a') == 1\n"
            ),
        },
        "reference_files": {
            "src/wal.py": (
                "import json\n"
                "import os\n"
                "from typing import List, Tuple\n\n"
                "def append_record(path: str, rec: dict) -> None:\n"
                "    with open(path, 'a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec, separators=(',', ':')) + '\\n')\n"
                "        f.flush()\n\n"
                "def read_records(path: str) -> Tuple[List[dict], int]:\n"
                "    if not os.path.exists(path):\n"
                "        return [], 0\n"
                "    with open(path, 'rb') as f:\n"
                "        raw_lines = f.readlines()\n"
                "    recs: List[dict] = []\n"
                "    valid_offset = 0\n"
                "    for idx, raw in enumerate(raw_lines):\n"
                "        is_last = (idx == len(raw_lines) - 1)\n"
                "        try:\n"
                "            obj = json.loads(raw.decode('utf-8'))\n"
                "            if not isinstance(obj, dict) or 'op' not in obj or 'k' not in obj:\n"
                "                raise ValueError('bad record schema')\n"
                "        except Exception as e:\n"
                "            if is_last:\n"
                "                break\n"
                "            raise ValueError(f'corrupt WAL record at line {idx + 1}') from e\n"
                "        recs.append(obj)\n"
                "        valid_offset += len(raw)\n"
                "    return recs, valid_offset\n"
            ),
            "src/kv.py": (
                "import json\n"
                "import os\n"
                "from typing import Any, Dict\n"
                "from .wal import append_record, read_records\n\n"
                "class WALStore:\n"
                "    def __init__(self, wal_path: str):\n"
                "        self.wal_path = wal_path\n"
                "        self._data: Dict[str, Any] = {}\n"
                "        recs, valid_offset = read_records(wal_path)\n"
                "        if os.path.exists(wal_path) and os.path.getsize(wal_path) > valid_offset:\n"
                "            with open(wal_path, 'r+b') as f:\n"
                "                f.truncate(valid_offset)\n"
                "        for r in recs:\n"
                "            op = r.get('op')\n"
                "            if op == 'set':\n"
                "                self._data[r['k']] = r['v']\n"
                "            elif op == 'del':\n"
                "                self._data.pop(r['k'], None)\n\n"
                "    def set(self, key: str, value: Any) -> None:\n"
                "        append_record(self.wal_path, {'op': 'set', 'k': key, 'v': value})\n"
                "        self._data[key] = value\n\n"
                "    def delete(self, key: str) -> None:\n"
                "        append_record(self.wal_path, {'op': 'del', 'k': key})\n"
                "        self._data.pop(key, None)\n\n"
                "    def get(self, key: str, default: Any = None) -> Any:\n"
                "        return self._data.get(key, default)\n\n"
                "    def compact(self) -> None:\n"
                "        tmp = self.wal_path + '.compact.tmp'\n"
                "        with open(tmp, 'w', encoding='utf-8') as f:\n"
                "            for k, v in self._data.items():\n"
                "                f.write(json.dumps({'op': 'set', 'k': k, 'v': v}, separators=(',', ':')) + '\\n')\n"
                "            f.flush()\n"
                "        os.replace(tmp, self.wal_path)\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_wal.py": (
                "import pytest\n"
                "from src.kv import WALStore\n\n"
                "def test_tombstone_and_compact(tmp_path):\n"
                "    p = str(tmp_path / 'db.wal')\n"
                "    s = WALStore(p)\n"
                "    s.set('a', 1)\n"
                "    s.set('b', 2)\n"
                "    s.set('a', 3)\n"
                "    s.delete('b')\n"
                "    s2 = WALStore(p)\n"
                "    assert s2.get('a') == 3 and s2.get('b') is None\n"
                "    s2.compact()\n"
                "    lines = open(p).read().splitlines()\n"
                "    assert len(lines) == 1\n"
                "    assert WALStore(p).get('a') == 3\n\n"
                "def test_corrupt_tail_vs_middle(tmp_path):\n"
                "    p = str(tmp_path / 'tail.wal')\n"
                "    s = WALStore(p)\n"
                "    s.set('x', 42)\n"
                "    with open(p, 'a') as f:\n"
                "        f.write('{\"op\":\"set\",\"k\":\"y\"')  # crash mid-write\n"
                "    s2 = WALStore(p)\n"
                "    assert s2.get('x') == 42 and s2.get('y') is None\n"
                "    s2.set('z', 99)\n"
                "    assert WALStore(p).get('z') == 99\n\n"
                "    p2 = str(tmp_path / 'mid.wal')\n"
                "    with open(p2, 'w') as f:\n"
                "        f.write('{\"op\":\"set\",\"k\":\"a\",\"v\":1}\\nBAD_LINE\\n{\"op\":\"set\",\"k\":\"b\",\"v\":2}\\n')\n"
                "    with pytest.raises(ValueError):\n"
                "        WALStore(p2)\n"
            ),
        },
    },
    {
        "task_id": "agent/med-dep-graph",
        "difficulty": "medium",
        "title": "Fix package dependency resolver version constraints and transitive cycles",
        "issue": (
            "Bug report in `src/resolver.py` & `src/models.py`:\n"
            "1. `resolve(packages, targets)` returns packages in non-deterministic order instead of "
            "lexicographically smallest topological order (dependencies before dependents).\n"
            "2. Diamond dependencies cause duplicate entries in the output list.\n"
            "3. Indirect cycles (`A -> B -> C -> A`) hit RecursionError instead of raising `CycleError` "
            "containing the cycle nodes.\n"
            "4. `targets` may include transitive deps that don't exist in `packages` — raise `MissingPackageError`.\n"
            "Inspect `src/` and fix all issues."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/models.py": (
                "class CycleError(ValueError):\n"
                "    pass\n\n"
                "class MissingPackageError(KeyError):\n"
                "    pass\n"
            ),
            "src/resolver.py": (
                "from typing import Dict, List\n"
                "from .models import CycleError, MissingPackageError\n\n"
                "def resolve(packages: Dict[str, List[str]], targets: List[str]) -> List[str]:\n"
                "    order: List[str] = []\n"
                "    def visit(pkg: str):\n"
                "        for dep in packages.get(pkg, []):\n"
                "            visit(dep)\n"
                "        order.append(pkg)\n"
                "    for t in targets:\n"
                "        visit(t)\n"
                "    return order\n"
            ),
            "tests/test_smoke.py": (
                "from src.resolver import resolve\n\n"
                "def test_smoke():\n"
                "    assert resolve({'a': ['b'], 'b': []}, ['a']) == ['b', 'a']\n"
            ),
        },
        "reference_files": {
            "src/resolver.py": (
                "import heapq\n"
                "from typing import Dict, List, Set\n"
                "from .models import CycleError, MissingPackageError\n\n"
                "def resolve(packages: Dict[str, List[str]], targets: List[str]) -> List[str]:\n"
                "    needed: Set[str] = set()\n"
                "    stack = list(targets)\n"
                "    while stack:\n"
                "        u = stack.pop()\n"
                "        if u not in packages:\n"
                "            raise MissingPackageError(u)\n"
                "        if u in needed:\n"
                "            continue\n"
                "        needed.add(u)\n"
                "        for dep in packages[u]:\n"
                "            stack.append(dep)\n\n"
                "    adj: Dict[str, Set[str]] = {u: set() for u in needed}\n"
                "    indeg: Dict[str, int] = {u: 0 for u in needed}\n"
                "    for u in needed:\n"
                "        for dep in set(packages[u]):\n"
                "            if dep == u:\n"
                "                raise CycleError(f'cycle: {u} -> {u}')\n"
                "            adj[dep].add(u)\n"
                "            indeg[u] += 1\n\n"
                "    heap = [u for u, d in indeg.items() if d == 0]\n"
                "    heapq.heapify(heap)\n"
                "    order: List[str] = []\n"
                "    while heap:\n"
                "        u = heapq.heappop(heap)\n"
                "        order.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(heap, v)\n"
                "    if len(order) != len(needed):\n"
                "        stuck = sorted(u for u, d in indeg.items() if d > 0)\n"
                "        raise CycleError(f'cycle involving: {stuck}')\n"
                "    return order\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_resolver.py": (
                "import pytest\n"
                "from src.models import CycleError, MissingPackageError\n"
                "from src.resolver import resolve\n\n"
                "def test_diamond_lex_and_unused_ignored():\n"
                "    pkgs = {\n"
                "        'app': ['web', 'auth'],\n"
                "        'web': ['core'],\n"
                "        'auth': ['core'],\n"
                "        'core': [],\n"
                "        'unused_cycle': ['unused_cycle'],\n"
                "    }\n"
                "    assert resolve(pkgs, ['app']) == ['core', 'auth', 'web', 'app']\n\n"
                "def test_cycle_and_missing():\n"
                "    with pytest.raises(CycleError):\n"
                "        resolve({'a': ['b'], 'b': ['c'], 'c': ['a']}, ['a'])\n"
                "    with pytest.raises(MissingPackageError):\n"
                "        resolve({'a': ['ghost']}, ['a'])\n"
            ),
        },
    },
    {
        "task_id": "agent/med-cron-scheduler",
        "difficulty": "medium",
        "title": "Fix cron expression next_run with steps, ranges, leap years & DOM/DOW OR rule",
        "issue": (
            "Bug report in `src/cron.py`:\n"
            "`next_run(expr, after)` for 5-field cron (`minute hour dom month dow`, where `dow` is "
            "0=Sunday..6=Saturday and 7=Sunday):\n"
            "1. Does not support step values (`*/15`, `10-30/5`) or comma lists (`1,15,30`).\n"
            "2. Violates POSIX cron DOM/DOW semantics: when BOTH `dom` and `dow` are restricted "
            "(neither starts with `*`), a date matches if EITHER `dom` OR `dow` matches (not AND!).\n"
            "3. Fails to advance across Feb 29 (leap years) or returns `after` itself instead of "
            "strictly AFTER `after` (at least +1 minute, seconds/microseconds zeroed).\n"
            "Fix `src/cron.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/cron.py": (
                "from datetime import datetime, timedelta\n\n"
                "def _match_field(expr: str, val: int) -> bool:\n"
                "    if expr == '*':\n"
                "        return True\n"
                "    return int(expr) == val\n\n"
                "def next_run(expr: str, after: datetime) -> datetime:\n"
                "    m_e, h_e, dom_e, mon_e, dow_e = expr.split()\n"
                "    cur = after.replace(second=0, microsecond=0)\n"
                "    for _ in range(60 * 24 * 366):\n"
                "        dow = (cur.weekday() + 1) % 7\n"
                "        if (_match_field(m_e, cur.minute) and _match_field(h_e, cur.hour)\n"
                "                and _match_field(dom_e, cur.day) and _match_field(mon_e, cur.month)\n"
                "                and _match_field(dow_e, dow)):\n"
                "            return cur\n"
                "        cur += timedelta(minutes=1)\n"
                "    raise ValueError('no run found')\n"
            ),
            "tests/test_smoke.py": (
                "from datetime import datetime\n"
                "from src.cron import next_run\n\n"
                "def test_smoke():\n"
                "    assert next_run('30 9 * * *', datetime(2025, 1, 1, 8, 0)) == datetime(2025, 1, 1, 9, 30)\n"
            ),
        },
        "reference_files": {
            "src/cron.py": (
                "import calendar\n"
                "from datetime import datetime, timedelta\n"
                "from typing import Set\n\n"
                "def _parse_field(expr: str, lo: int, hi: int, is_dow: bool = False) -> Set[int]:\n"
                "    vals: Set[int] = set()\n"
                "    for part in expr.split(','):\n"
                "        if '/' in part:\n"
                "            base, step_s = part.split('/', 1)\n"
                "            step = int(step_s)\n"
                "            if step <= 0:\n"
                "                raise ValueError('bad step')\n"
                "        else:\n"
                "            base, step = part, 1\n"
                "        if base == '*':\n"
                "            a, b = lo, hi\n"
                "        elif '-' in base:\n"
                "            a_s, b_s = base.split('-', 1)\n"
                "            a, b = int(a_s), int(b_s)\n"
                "        else:\n"
                "            a = int(base)\n"
                "            b = hi if '/' in part else a\n"
                "        for v in range(a, b + 1, step):\n"
                "            if is_dow and v == 7:\n"
                "                vals.add(0)\n"
                "            elif lo <= v <= hi:\n"
                "                vals.add(v)\n"
                "            else:\n"
                "                raise ValueError(f'out of range: {v}')\n"
                "    if not vals:\n"
                "        raise ValueError(f'empty field: {expr}')\n"
                "    return vals\n\n"
                "def next_run(expr: str, after: datetime) -> datetime:\n"
                "    parts = expr.split()\n"
                "    if len(parts) != 5:\n"
                "        raise ValueError('expected 5 fields')\n"
                "    m_e, h_e, dom_e, mon_e, dow_e = parts\n"
                "    mins = sorted(_parse_field(m_e, 0, 59))\n"
                "    hours = sorted(_parse_field(h_e, 0, 23))\n"
                "    doms = _parse_field(dom_e, 1, 31)\n"
                "    mons = sorted(_parse_field(mon_e, 1, 12))\n"
                "    dows = _parse_field(dow_e, 0, 7, is_dow=True)\n"
                "    dom_wild = dom_e.startswith('*')\n"
                "    dow_wild = dow_e.startswith('*')\n\n"
                "    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)\n"
                "    end_year = cur.year + 8\n"
                "    while cur.year <= end_year:\n"
                "        if cur.month not in mons:\n"
                "            if cur.month == 12:\n"
                "                cur = datetime(cur.year + 1, 1, 1, 0, 0)\n"
                "            else:\n"
                "                cur = datetime(cur.year, cur.month + 1, 1, 0, 0)\n"
                "            continue\n"
                "        dow = (cur.weekday() + 1) % 7\n"
                "        dom_ok = cur.day in doms\n"
                "        dow_ok = dow in dows\n"
                "        if not dom_wild and not dow_wild:\n"
                "            day_ok = dom_ok or dow_ok\n"
                "        else:\n"
                "            day_ok = dom_ok and dow_ok\n"
                "        if not day_ok:\n"
                "            cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)\n"
                "            continue\n"
                "        if cur.hour not in hours:\n"
                "            cur = (cur + timedelta(hours=1)).replace(minute=0)\n"
                "            continue\n"
                "        if cur.minute not in mins:\n"
                "            cur += timedelta(minutes=1)\n"
                "            continue\n"
                "        return cur\n"
                "    raise ValueError('no matching datetime within 8 years')\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_cron.py": (
                "from datetime import datetime\n"
                "from src.cron import next_run\n\n"
                "def test_strictly_after_and_steps():\n"
                "    assert next_run('*/15 9-11/2 * * *', datetime(2025, 1, 1, 9, 0)) == datetime(2025, 1, 1, 9, 15)\n"
                "    assert next_run('0 10 * * 7', datetime(2025, 1, 4, 12, 0)) == datetime(2025, 1, 5, 10, 0)\n\n"
                "def test_dom_dow_or_semantics():\n"
                "    # 2025-01-01 is Wednesday (dow=3). 15th or Monday (dow=1) -> Monday Jan 6\n"
                "    assert next_run('0 8 15 * 1', datetime(2025, 1, 1, 9, 0)) == datetime(2025, 1, 6, 8, 0)\n\n"
                "def test_leap_day():\n"
                "    assert next_run('0 0 29 2 *', datetime(2025, 1, 1, 0, 0)) == datetime(2028, 2, 29, 0, 0)\n"
            ),
        },
    },
    {
        "task_id": "agent/med-diff-patcher",
        "difficulty": "medium",
        "title": "Fix unified diff parser and multi-hunk patch applier",
        "issue": (
            "Bug report in `src/patcher.py`:\n"
            "1. Multi-hunk unified diffs break because line offset drift from earlier hunks is not tracked.\n"
            "2. Context lines (`' '`) and deleted lines (`'-'`) are not verified against the original file "
            "before applying — mismatched hunks must raise `PatchConflictError` instead of silently corrupting text.\n"
            "3. Inserting into an empty file (`@@ -0,0 +1,2 @@`) fails.\n"
            "Fix `src/patcher.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/patcher.py": (
                "import re\n"
                "from typing import List\n\n"
                "class PatchConflictError(ValueError):\n"
                "    pass\n\n"
                "_HUNK_RE = re.compile(r'^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@')\n\n"
                "def apply_unified_diff(original: str, diff_text: str) -> str:\n"
                "    lines = original.splitlines()\n"
                "    diff_lines = diff_text.splitlines()\n"
                "    i = 0\n"
                "    while i < len(diff_lines):\n"
                "        m = _HUNK_RE.match(diff_lines[i])\n"
                "        if not m:\n"
                "            i += 1\n"
                "            continue\n"
                "        old_start = int(m.group(1)) - 1\n"
                "        i += 1\n"
                "        new_chunk = []\n"
                "        old_len = 0\n"
                "        while i < len(diff_lines) and not diff_lines[i].startswith('@@ '):\n"
                "            dl = diff_lines[i]\n"
                "            if dl.startswith('+'):\n"
                "                new_chunk.append(dl[1:])\n"
                "            elif dl.startswith('-'):\n"
                "                old_len += 1\n"
                "            elif dl.startswith(' '):\n"
                "                new_chunk.append(dl[1:])\n"
                "                old_len += 1\n"
                "            i += 1\n"
                "        lines[old_start:old_start + old_len] = new_chunk\n"
                "    return '\\n'.join(lines) + ('\\n' if lines else '')\n"
            ),
            "tests/test_smoke.py": (
                "from src.patcher import apply_unified_diff\n\n"
                "def test_single_hunk():\n"
                "    orig = 'a\\nb\\nc\\n'\n"
                "    diff = '@@ -1,3 +1,3 @@\\n a\\n-b\\n+B\\n c\\n'\n"
                "    assert apply_unified_diff(orig, diff) == 'a\\nB\\nc\\n'\n"
            ),
        },
        "reference_files": {
            "src/patcher.py": (
                "import re\n"
                "from typing import List\n\n"
                "class PatchConflictError(ValueError):\n"
                "    pass\n\n"
                "_HUNK_RE = re.compile(r'^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@')\n\n"
                "def apply_unified_diff(original: str, diff_text: str) -> str:\n"
                "    lines: List[str] = original.splitlines()\n"
                "    diff_lines = diff_text.splitlines()\n"
                "    i = 0\n"
                "    delta = 0\n"
                "    while i < len(diff_lines):\n"
                "        m = _HUNK_RE.match(diff_lines[i])\n"
                "        if not m:\n"
                "            i += 1\n"
                "            continue\n"
                "        old_start_raw = int(m.group(1))\n"
                "        old_count = int(m.group(2)) if m.group(2) is not None else 1\n"
                "        idx = 0 if (old_start_raw == 0 and old_count == 0) else (old_start_raw - 1 + delta)\n"
                "        i += 1\n"
                "        expected_old: List[str] = []\n"
                "        new_chunk: List[str] = []\n"
                "        while i < len(diff_lines):\n"
                "            dl = diff_lines[i]\n"
                "            if dl.startswith('@@ ') or dl.startswith('--- ') or dl.startswith('+++ '):\n"
                "                break\n"
                "            if dl.startswith('\\\\'):\n"
                "                i += 1\n"
                "                continue\n"
                "            if dl.startswith('+'):\n"
                "                new_chunk.append(dl[1:])\n"
                "            elif dl.startswith('-'):\n"
                "                expected_old.append(dl[1:])\n"
                "            elif dl.startswith(' '):\n"
                "                expected_old.append(dl[1:])\n"
                "                new_chunk.append(dl[1:])\n"
                "            else:\n"
                "                break\n"
                "            i += 1\n"
                "        if idx < 0 or idx + len(expected_old) > len(lines):\n"
                "            raise PatchConflictError('hunk out of bounds')\n"
                "        actual_old = lines[idx:idx + len(expected_old)]\n"
                "        if actual_old != expected_old:\n"
                "            raise PatchConflictError(f'context mismatch at line {idx + 1}')\n"
                "        lines[idx:idx + len(expected_old)] = new_chunk\n"
                "        delta += len(new_chunk) - len(expected_old)\n"
                "    return '\\n'.join(lines) + ('\\n' if lines else '')\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_patcher.py": (
                "import pytest\n"
                "from src.patcher import PatchConflictError, apply_unified_diff\n\n"
                "def test_multi_hunk_with_line_shift():\n"
                "    orig = '1\\n2\\n3\\n4\\n5\\n6\\n7\\n8\\n'\n"
                "    diff = (\n"
                "        '--- a/f\\n+++ b/f\\n'\n"
                "        '@@ -1,3 +1,5 @@\\n 1\\n+1a\\n+1b\\n 2\\n 3\\n'\n"
                "        '@@ -6,3 +8,2 @@\\n 6\\n-7\\n 8\\n'\n"
                "    )\n"
                "    assert apply_unified_diff(orig, diff) == '1\\n1a\\n1b\\n2\\n3\\n4\\n5\\n6\\n8\\n'\n\n"
                "def test_conflict_and_empty_file():\n"
                "    assert apply_unified_diff('', '@@ -0,0 +1,2 @@\\n+hi\\n+bye\\n') == 'hi\\nbye\\n'\n"
                "    with pytest.raises(PatchConflictError):\n"
                "        apply_unified_diff('a\\nx\\nc\\n', '@@ -1,3 +1,3 @@\\n a\\n-b\\n+B\\n c\\n')\n"
            ),
        },
    },

    # =========================================================================
    # HARD (4)
    # =========================================================================
    {
        "task_id": "agent/hard-query-engine",
        "difficulty": "hard",
        "title": "Fix in-memory relational query engine LEFT JOIN, GROUP BY NULLs, and multi-key ORDER BY",
        "issue": (
            "Bug report across `src/engine.py` and `src/ops.py`:\n"
            "1. `left_join(left, right, left_key, right_key, right_prefix='r_')` drops unmatched left rows "
            "(behaves like inner join) and fails to fill missing right columns with `None` (using all right table keys).\n"
            "2. `group_by(rows, key, aggs)` crashes when aggregating `sum`/`avg`/`min`/`max` over `None` values "
            "(SQL semantics: `count` counts all rows in group; `sum`/`avg`/`min`/`max` ignore `None`, returning `None` "
            "if all values are `None` — except `sum` returns `None` if all values are `None`).\n"
            "3. `order_by(rows, specs)` where `specs` is `[('col', 'asc'|'desc'), ...]` fails on mixed directions "
            "and crashes comparing `None` with numbers/strings (SQL NULLS LAST for both asc and desc).\n"
            "Fix `src/ops.py` and `src/engine.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/ops.py": (
                "from typing import Any, Dict, List, Tuple\n\n"
                "def left_join(left: List[dict], right: List[dict], lk: str, rk: str, right_prefix: str = 'r_') -> List[dict]:\n"
                "    out = []\n"
                "    for lr in left:\n"
                "        for rr in right:\n"
                "            if lr.get(lk) == rr.get(rk):\n"
                "                merged = dict(lr)\n"
                "                for k, v in rr.items():\n"
                "                    merged[right_prefix + k] = v\n"
                "                out.append(merged)\n"
                "    return out\n\n"
                "def group_by(rows: List[dict], key: str, aggs: Dict[str, Tuple[str, str]]) -> List[dict]:\n"
                "    buckets: Dict[Any, List[dict]] = {}\n"
                "    for r in rows:\n"
                "        buckets.setdefault(r.get(key), []).append(r)\n"
                "    out = []\n"
                "    for k, grp in buckets.items():\n"
                "        rec = {key: k}\n"
                "        for out_col, (fn, col) in aggs.items():\n"
                "            vals = [g.get(col) for g in grp]\n"
                "            if fn == 'count': rec[out_col] = len(vals)\n"
                "            elif fn == 'sum': rec[out_col] = sum(vals)\n"
                "            elif fn == 'avg': rec[out_col] = sum(vals) / len(vals)\n"
                "            elif fn == 'min': rec[out_col] = min(vals)\n"
                "            elif fn == 'max': rec[out_col] = max(vals)\n"
                "        out.append(rec)\n"
                "    return out\n\n"
                "def order_by(rows: List[dict], specs: List[Tuple[str, str]]) -> List[dict]:\n"
                "    res = list(rows)\n"
                "    for col, direction in specs:\n"
                "        res.sort(key=lambda r: r.get(col), reverse=(direction == 'desc'))\n"
                "    return res\n"
            ),
            "src/engine.py": (
                "from typing import Callable, Dict, List, Tuple\n"
                "from .ops import group_by, left_join, order_by\n\n"
                "class Query:\n"
                "    def __init__(self, rows: List[dict]):\n"
                "        self._rows = [dict(r) for r in rows]\n\n"
                "    def where(self, pred: Callable[[dict], bool]) -> 'Query':\n"
                "        return Query([r for r in self._rows if pred(r)])\n\n"
                "    def left_join(self, right: List[dict], lk: str, rk: str, right_prefix: str = 'r_') -> 'Query':\n"
                "        return Query(left_join(self._rows, right, lk, rk, right_prefix))\n\n"
                "    def group_by(self, key: str, aggs: Dict[str, Tuple[str, str]]) -> 'Query':\n"
                "        return Query(group_by(self._rows, key, aggs))\n\n"
                "    def order_by(self, specs: List[Tuple[str, str]]) -> 'Query':\n"
                "        return Query(order_by(self._rows, specs))\n\n"
                "    def all(self) -> List[dict]:\n"
                "        return list(self._rows)\n"
            ),
            "tests/test_smoke.py": (
                "from src.engine import Query\n\n"
                "def test_smoke():\n"
                "    rows = [{'d': 'a', 'v': 2}, {'d': 'a', 'v': 4}]\n"
                "    res = Query(rows).group_by('d', {'s': ('sum', 'v')}).all()\n"
                "    assert res == [{'d': 'a', 's': 6}]\n"
            ),
        },
        "reference_files": {
            "src/ops.py": (
                "from functools import cmp_to_key\n"
                "from typing import Any, Dict, List, Tuple\n\n"
                "def left_join(left: List[dict], right: List[dict], lk: str, rk: str, right_prefix: str = 'r_') -> List[dict]:\n"
                "    right_cols = []\n"
                "    seen = set()\n"
                "    index: Dict[Any, List[dict]] = {}\n"
                "    for rr in right:\n"
                "        for k in rr.keys():\n"
                "            if k not in seen:\n"
                "                seen.add(k)\n"
                "                right_cols.append(k)\n"
                "        rk_val = rr.get(rk)\n"
                "        if rk_val is not None:\n"
                "            index.setdefault(rk_val, []).append(rr)\n"
                "    out = []\n"
                "    for lr in left:\n"
                "        lk_val = lr.get(lk)\n"
                "        matches = index.get(lk_val, []) if lk_val is not None else []\n"
                "        if not matches:\n"
                "            merged = dict(lr)\n"
                "            for k in right_cols:\n"
                "                merged[right_prefix + k] = None\n"
                "            out.append(merged)\n"
                "        else:\n"
                "            for rr in matches:\n"
                "                merged = dict(lr)\n"
                "                for k in right_cols:\n"
                "                    merged[right_prefix + k] = rr.get(k)\n"
                "                out.append(merged)\n"
                "    return out\n\n"
                "def group_by(rows: List[dict], key: str, aggs: Dict[str, Tuple[str, str]]) -> List[dict]:\n"
                "    buckets: Dict[Any, List[dict]] = {}\n"
                "    for r in rows:\n"
                "        buckets.setdefault(r.get(key), []).append(r)\n"
                "    out = []\n"
                "    for k, grp in buckets.items():\n"
                "        rec: Dict[str, Any] = {key: k}\n"
                "        for out_col, (fn, col) in aggs.items():\n"
                "            if fn == 'count':\n"
                "                rec[out_col] = len(grp)\n"
                "                continue\n"
                "            vals = [g.get(col) for g in grp if g.get(col) is not None]\n"
                "            if not vals:\n"
                "                rec[out_col] = None\n"
                "            elif fn == 'sum':\n"
                "                rec[out_col] = sum(vals)\n"
                "            elif fn == 'avg':\n"
                "                rec[out_col] = sum(vals) / len(vals)\n"
                "            elif fn == 'min':\n"
                "                rec[out_col] = min(vals)\n"
                "            elif fn == 'max':\n"
                "                rec[out_col] = max(vals)\n"
                "            else:\n"
                "                raise ValueError(f'unknown agg: {fn}')\n"
                "        out.append(rec)\n"
                "    return out\n\n"
                "def order_by(rows: List[dict], specs: List[Tuple[str, str]]) -> List[dict]:\n"
                "    def cmp(a: dict, b: dict) -> int:\n"
                "        for col, direction in specs:\n"
                "            va, vb = a.get(col), b.get(col)\n"
                "            if va is None and vb is None:\n"
                "                continue\n"
                "            if va is None:\n"
                "                return 1\n"
                "            if vb is None:\n"
                "                return -1\n"
                "            if va == vb:\n"
                "                continue\n"
                "            c = -1 if va < vb else 1\n"
                "            return -c if direction.lower() == 'desc' else c\n"
                "        return 0\n"
                "    return sorted(rows, key=cmp_to_key(cmp))\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_query.py": (
                "from src.engine import Query\n\n"
                "def test_left_join_nulls_and_groupby_and_orderby():\n"
                "    users = [{'id': 1, 'team': 'A'}, {'id': 2, 'team': 'A'}, {'id': 3, 'team': 'B'}]\n"
                "    orders = [{'uid': 1, 'amt': 10}, {'uid': 1, 'amt': 30}]\n"
                "    res = (\n"
                "        Query(users)\n"
                "        .left_join(orders, 'id', 'uid', 'o_')\n"
                "        .group_by('team', {'cnt': ('count', 'id'), 'tot': ('sum', 'o_amt'), 'avg': ('avg', 'o_amt')})\n"
                "        .order_by([('tot', 'desc'), ('team', 'asc')])\n"
                "        .all()\n"
                "    )\n"
                "    assert res == [\n"
                "        {'team': 'A', 'cnt': 3, 'tot': 40, 'avg': 20.0},\n"
                "        {'team': 'B', 'cnt': 1, 'tot': None, 'avg': None},\n"
                "    ]\n\n"
                "def test_multi_key_orderby_nulls_last():\n"
                "    rows = [\n"
                "        {'g': 'a', 'v': None},\n"
                "        {'g': 'a', 'v': 5},\n"
                "        {'g': 'a', 'v': 10},\n"
                "        {'g': 'b', 'v': 1},\n"
                "    ]\n"
                "    res = Query(rows).order_by([('g', 'asc'), ('v', 'desc')]).all()\n"
                "    assert [r['v'] for r in res] == [10, 5, None, 1]\n"
            ),
        },
    },
    {
        "task_id": "agent/hard-dag-scheduler",
        "difficulty": "hard",
        "title": "Fix DAG task scheduler retries, priority ordering, and cancellation propagation",
        "issue": (
            "Bug report in `src/scheduler.py`:\n"
            "1. Ready tasks are executed in insertion order instead of highest `priority` first "
            "(tie-break lexicographically by `task_id`).\n"
            "2. When a task raises an exception and still has `retries > 0`, it must be re-queued "
            "(decrementing remaining retries) instead of immediately failing.\n"
            "3. When a task permanently fails (retries exhausted), ALL transitive downstream dependents "
            "must be marked `'cancelled'` (and NEVER executed!), while independent branches still run.\n"
            "4. `run()` returns `{task_id: status}` where status is `'done'`, `'failed'`, or `'cancelled'`.\n"
            "Fix `src/scheduler.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/scheduler.py": (
                "from dataclasses import dataclass, field\n"
                "from typing import Callable, Dict, List\n\n"
                "@dataclass\n"
                "class Task:\n"
                "    task_id: str\n"
                "    fn: Callable[[], None]\n"
                "    deps: List[str] = field(default_factory=list)\n"
                "    priority: int = 0\n"
                "    retries: int = 0\n\n"
                "class DAGScheduler:\n"
                "    def __init__(self):\n"
                "        self.tasks: Dict[str, Task] = {}\n"
                "        self.execution_log: List[str] = []\n\n"
                "    def add(self, task: Task) -> None:\n"
                "        self.tasks[task.task_id] = task\n\n"
                "    def run(self) -> Dict[str, str]:\n"
                "        status: Dict[str, str] = {}\n"
                "        for tid, task in self.tasks.items():\n"
                "            self.execution_log.append(tid)\n"
                "            try:\n"
                "                task.fn()\n"
                "                status[tid] = 'done'\n"
                "            except Exception:\n"
                "                status[tid] = 'failed'\n"
                "        return status\n"
            ),
            "tests/test_smoke.py": (
                "from src.scheduler import DAGScheduler, Task\n\n"
                "def test_smoke():\n"
                "    s = DAGScheduler()\n"
                "    s.add(Task('a', lambda: None))\n"
                "    assert s.run() == {'a': 'done'}\n"
            ),
        },
        "reference_files": {
            "src/scheduler.py": (
                "import heapq\n"
                "from dataclasses import dataclass, field\n"
                "from typing import Callable, Dict, List, Set\n\n"
                "@dataclass\n"
                "class Task:\n"
                "    task_id: str\n"
                "    fn: Callable[[], None]\n"
                "    deps: List[str] = field(default_factory=list)\n"
                "    priority: int = 0\n"
                "    retries: int = 0\n\n"
                "class DAGScheduler:\n"
                "    def __init__(self):\n"
                "        self.tasks: Dict[str, Task] = {}\n"
                "        self.execution_log: List[str] = []\n\n"
                "    def add(self, task: Task) -> None:\n"
                "        self.tasks[task.task_id] = task\n\n"
                "    def run(self) -> Dict[str, str]:\n"
                "        adj: Dict[str, Set[str]] = {tid: set() for tid in self.tasks}\n"
                "        indeg: Dict[str, int] = {tid: 0 for tid in self.tasks}\n"
                "        for tid, task in self.tasks.items():\n"
                "            for d in set(task.deps):\n"
                "                if d not in self.tasks:\n"
                "                    raise KeyError(f'unknown dep: {d}')\n"
                "                adj[d].add(tid)\n"
                "                indeg[tid] += 1\n\n"
                "        rem_retries = {tid: max(0, t.retries) for tid, t in self.tasks.items()}\n"
                "        status: Dict[str, str] = {}\n"
                "        heap = [(-self.tasks[tid].priority, tid) for tid, deg in indeg.items() if deg == 0]\n"
                "        heapq.heapify(heap)\n\n"
                "        def cancel_downstream(start: str) -> None:\n"
                "            stack = list(adj[start])\n"
                "            while stack:\n"
                "                u = stack.pop()\n"
                "                if u in status:\n"
                "                    continue\n"
                "                status[u] = 'cancelled'\n"
                "                stack.extend(adj[u])\n\n"
                "        while heap:\n"
                "            _, tid = heapq.heappop(heap)\n"
                "            if tid in status:\n"
                "                continue\n"
                "            task = self.tasks[tid]\n"
                "            self.execution_log.append(tid)\n"
                "            try:\n"
                "                task.fn()\n"
                "                status[tid] = 'done'\n"
                "                for nxt in adj[tid]:\n"
                "                    indeg[nxt] -= 1\n"
                "                    if indeg[nxt] == 0 and nxt not in status:\n"
                "                        heapq.heappush(heap, (-self.tasks[nxt].priority, nxt))\n"
                "            except Exception:\n"
                "                if rem_retries[tid] > 0:\n"
                "                    rem_retries[tid] -= 1\n"
                "                    heapq.heappush(heap, (-task.priority, tid))\n"
                "                else:\n"
                "                    status[tid] = 'failed'\n"
                "                    cancel_downstream(tid)\n"
                "        return status\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_sched.py": (
                "from src.scheduler import DAGScheduler, Task\n\n"
                "def test_priority_retry_and_cancel_propagation():\n"
                "    attempts = {'flaky': 0}\n"
                "    def flaky():\n"
                "        attempts['flaky'] += 1\n"
                "        if attempts['flaky'] < 2:\n"
                "            raise RuntimeError('transient')\n"
                "    def boom():\n"
                "        raise RuntimeError('perm')\n\n"
                "    s = DAGScheduler()\n"
                "    s.add(Task('low', lambda: None, priority=1))\n"
                "    s.add(Task('high', lambda: None, priority=10))\n"
                "    s.add(Task('flaky', flaky, deps=['high'], priority=5, retries=1))\n"
                "    s.add(Task('bad', boom, priority=8, retries=1))\n"
                "    s.add(Task('child', lambda: None, deps=['bad'], priority=99))\n"
                "    s.add(Task('grandchild', lambda: None, deps=['child'], priority=99))\n"
                "    res = s.run()\n"
                "    assert res == {\n"
                "        'high': 'done', 'low': 'done', 'flaky': 'done',\n"
                "        'bad': 'failed', 'child': 'cancelled', 'grandchild': 'cancelled',\n"
                "    }\n"
                "    assert s.execution_log[0] == 'high'\n"
                "    assert 'child' not in s.execution_log and 'grandchild' not in s.execution_log\n"
                "    assert s.execution_log.count('bad') == 2\n"
                "    assert s.execution_log.count('flaky') == 2\n"
            ),
        },
    },
    {
        "task_id": "agent/hard-stack-vm",
        "difficulty": "hard",
        "title": "Fix stack bytecode VM recursive function calls, frame locals, and conditional jumps",
        "issue": (
            "Bug report in `src/vm.py`:\n"
            "The bytecode VM supports instructions:\n"
            "- `('PUSH', val)`, `('ADD',)`, `('SUB',)`, `('MUL',)`, `('LT',)`, `('EQ',)`\n"
            "- `('LOAD', name)`, `('STORE', name)` (in current call frame's locals!)\n"
            "- `('JMP', addr)`, `('JMP_IF_FALSE', addr)`\n"
            "- `('CALL', addr, nargs)`: pops `nargs` args from stack (pushed left-to-right; first arg becomes `arg0`, "
            "second `arg1`, etc. in callee's FRESH local frame), saves return IP and previous frame, jumps to `addr`.\n"
            "- `('RET',)`: pops return value, restores caller's frame & IP, pushes return value onto stack.\n"
            "- `('HALT',)`: stops and returns top of stack.\n"
            "Currently `CALL`/`RET` share a single global dict (clobbering recursive calls!), `CALL` reverses argument "
            "order, and `JMP_IF_FALSE` doesn't pop the condition. Fix `src/vm.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/vm.py": (
                "from typing import Any, Dict, List, Tuple\n\n"
                "def run_vm(code: List[Tuple]) -> Any:\n"
                "    stack: List[Any] = []\n"
                "    locals_env: Dict[str, Any] = {}\n"
                "    call_stack: List[int] = []\n"
                "    ip = 0\n"
                "    while ip < len(code):\n"
                "        ins = code[ip]\n"
                "        op = ins[0]\n"
                "        ip += 1\n"
                "        if op == 'PUSH': stack.append(ins[1])\n"
                "        elif op == 'ADD': b, a = stack.pop(), stack.pop(); stack.append(a + b)\n"
                "        elif op == 'SUB': b, a = stack.pop(), stack.pop(); stack.append(a - b)\n"
                "        elif op == 'MUL': b, a = stack.pop(), stack.pop(); stack.append(a * b)\n"
                "        elif op == 'LT': b, a = stack.pop(), stack.pop(); stack.append(1 if a < b else 0)\n"
                "        elif op == 'EQ': b, a = stack.pop(), stack.pop(); stack.append(1 if a == b else 0)\n"
                "        elif op == 'LOAD': stack.append(locals_env[ins[1]])\n"
                "        elif op == 'STORE': locals_env[ins[1]] = stack.pop()\n"
                "        elif op == 'JMP': ip = ins[1]\n"
                "        elif op == 'JMP_IF_FALSE':\n"
                "            if not stack[-1]:\n"
                "                ip = ins[1]\n"
                "        elif op == 'CALL':\n"
                "            addr, nargs = ins[1], ins[2]\n"
                "            call_stack.append(ip)\n"
                "            for i in range(nargs):\n"
                "                locals_env[f'arg{i}'] = stack.pop()\n"
                "            ip = addr\n"
                "        elif op == 'RET':\n"
                "            ip = call_stack.pop()\n"
                "        elif op == 'HALT':\n"
                "            return stack[-1] if stack else None\n"
                "        else:\n"
                "            raise ValueError(f'unknown op: {op}')\n"
                "    return stack[-1] if stack else None\n"
            ),
            "tests/test_smoke.py": (
                "from src.vm import run_vm\n\n"
                "def test_arith():\n"
                "    assert run_vm([('PUSH', 2), ('PUSH', 3), ('ADD',), ('HALT',)]) == 5\n"
            ),
        },
        "reference_files": {
            "src/vm.py": (
                "from typing import Any, Dict, List, Tuple\n\n"
                "def run_vm(code: List[Tuple]) -> Any:\n"
                "    stack: List[Any] = []\n"
                "    locals_env: Dict[str, Any] = {}\n"
                "    call_stack: List[Tuple[int, Dict[str, Any]]] = []\n"
                "    ip = 0\n"
                "    while ip < len(code):\n"
                "        ins = code[ip]\n"
                "        op = ins[0]\n"
                "        ip += 1\n"
                "        if op == 'PUSH':\n"
                "            stack.append(ins[1])\n"
                "        elif op == 'ADD':\n"
                "            b, a = stack.pop(), stack.pop(); stack.append(a + b)\n"
                "        elif op == 'SUB':\n"
                "            b, a = stack.pop(), stack.pop(); stack.append(a - b)\n"
                "        elif op == 'MUL':\n"
                "            b, a = stack.pop(), stack.pop(); stack.append(a * b)\n"
                "        elif op == 'LT':\n"
                "            b, a = stack.pop(), stack.pop(); stack.append(1 if a < b else 0)\n"
                "        elif op == 'EQ':\n"
                "            b, a = stack.pop(), stack.pop(); stack.append(1 if a == b else 0)\n"
                "        elif op == 'LOAD':\n"
                "            stack.append(locals_env[ins[1]])\n"
                "        elif op == 'STORE':\n"
                "            locals_env[ins[1]] = stack.pop()\n"
                "        elif op == 'JMP':\n"
                "            ip = ins[1]\n"
                "        elif op == 'JMP_IF_FALSE':\n"
                "            cond = stack.pop()\n"
                "            if not cond:\n"
                "                ip = ins[1]\n"
                "        elif op == 'CALL':\n"
                "            addr, nargs = ins[1], ins[2]\n"
                "            args = [stack.pop() for _ in range(nargs)][::-1]\n"
                "            call_stack.append((ip, locals_env))\n"
                "            locals_env = {f'arg{i}': v for i, v in enumerate(args)}\n"
                "            ip = addr\n"
                "        elif op == 'RET':\n"
                "            ret_val = stack.pop()\n"
                "            ip, locals_env = call_stack.pop()\n"
                "            stack.append(ret_val)\n"
                "        elif op == 'HALT':\n"
                "            return stack[-1] if stack else None\n"
                "        else:\n"
                "            raise ValueError(f'unknown op: {op}')\n"
                "    return stack[-1] if stack else None\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_vm.py": (
                "from src.vm import run_vm\n\n"
                "def test_arg_order_and_recursive_factorial():\n"
                "    # sub(10, 3) == 7\n"
                "    sub_prog = [\n"
                "        ('PUSH', 10), ('PUSH', 3), ('CALL', 4, 2), ('HALT',),\n"
                "        ('LOAD', 'arg0'), ('LOAD', 'arg1'), ('SUB',), ('RET',),\n"
                "    ]\n"
                "    assert run_vm(sub_prog) == 7\n\n"
                "    # fact(6) == 720\n"
                "    fact_prog = [\n"
                "        ('PUSH', 6), ('CALL', 3, 1), ('HALT',),\n"
                "        # 3: if arg0 < 2: return 1\n"
                "        ('LOAD', 'arg0'), ('PUSH', 2), ('LT',), ('JMP_IF_FALSE', 9),\n"
                "        ('PUSH', 1), ('RET',),\n"
                "        # 9: return arg0 * fact(arg0 - 1)\n"
                "        ('LOAD', 'arg0'), ('LOAD', 'arg0'), ('PUSH', 1), ('SUB',),\n"
                "        ('CALL', 3, 1), ('MUL',), ('RET',),\n"
                "    ]\n"
                "    assert run_vm(fact_prog) == 720\n"
            ),
        },
    },
    {
        "task_id": "agent/hard-mini-orm-tx",
        "difficulty": "hard",
        "title": "Fix transactional store savepoints, rollback isolation, and nested commits",
        "issue": (
            "Bug report in `src/tx_store.py`:\n"
            "`TxStore` supports `get(k)`, `set(k, v)`, `delete(k)`, `begin()`, `commit()`, `rollback()` "
            "with arbitrarily nested transactions (savepoints).\n"
            "Currently:\n"
            "1. `delete()` inside a transaction does not shadow a key committed in an outer transaction "
            "(`get()` falls through to the outer dict and returns the old value!).\n"
            "2. `commit()` merges into root instead of the immediate parent transaction, breaking nested rollback.\n"
            "3. `commit()` or `rollback()` with no active transaction should raise `RuntimeError`.\n"
            "4. `keys()` must return sorted live keys visible in the current transaction (excluding shadowed deletes).\n"
            "Fix `src/tx_store.py`."
        ),
        "starter_files": {
            "src/__init__.py": "",
            "src/tx_store.py": (
                "from typing import Any, Dict, List\n\n"
                "class TxStore:\n"
                "    def __init__(self):\n"
                "        self._base: Dict[str, Any] = {}\n"
                "        self._stack: List[Dict[str, Any]] = []\n\n"
                "    def begin(self) -> None:\n"
                "        self._stack.append({})\n\n"
                "    def set(self, k: str, v: Any) -> None:\n"
                "        target = self._stack[-1] if self._stack else self._base\n"
                "        target[k] = v\n\n"
                "    def delete(self, k: str) -> None:\n"
                "        target = self._stack[-1] if self._stack else self._base\n"
                "        target.pop(k, None)\n\n"
                "    def get(self, k: str, default: Any = None) -> Any:\n"
                "        for layer in reversed(self._stack):\n"
                "            if k in layer:\n"
                "                return layer[k]\n"
                "        return self._base.get(k, default)\n\n"
                "    def commit(self) -> None:\n"
                "        if self._stack:\n"
                "            self._base.update(self._stack.pop())\n\n"
                "    def rollback(self) -> None:\n"
                "        if self._stack:\n"
                "            self._stack.pop()\n\n"
                "    def keys(self) -> List[str]:\n"
                "        merged = dict(self._base)\n"
                "        for layer in self._stack:\n"
                "            merged.update(layer)\n"
                "        return sorted(merged.keys())\n"
            ),
            "tests/test_smoke.py": (
                "from src.tx_store import TxStore\n\n"
                "def test_smoke():\n"
                "    s = TxStore()\n"
                "    s.set('a', 1)\n"
                "    assert s.get('a') == 1\n"
            ),
        },
        "reference_files": {
            "src/tx_store.py": (
                "from typing import Any, Dict, List\n\n"
                "_TOMBSTONE = object()\n\n"
                "class TxStore:\n"
                "    def __init__(self):\n"
                "        self._base: Dict[str, Any] = {}\n"
                "        self._stack: List[Dict[str, Any]] = []\n\n"
                "    def begin(self) -> None:\n"
                "        self._stack.append({})\n\n"
                "    def set(self, k: str, v: Any) -> None:\n"
                "        if self._stack:\n"
                "            self._stack[-1][k] = v\n"
                "        else:\n"
                "            self._base[k] = v\n\n"
                "    def delete(self, k: str) -> None:\n"
                "        if self._stack:\n"
                "            self._stack[-1][k] = _TOMBSTONE\n"
                "        else:\n"
                "            self._base.pop(k, None)\n\n"
                "    def get(self, k: str, default: Any = None) -> Any:\n"
                "        for layer in reversed(self._stack):\n"
                "            if k in layer:\n"
                "                val = layer[k]\n"
                "                return default if val is _TOMBSTONE else val\n"
                "        return self._base.get(k, default)\n\n"
                "    def commit(self) -> None:\n"
                "        if not self._stack:\n"
                "            raise RuntimeError('no active transaction')\n"
                "        top = self._stack.pop()\n"
                "        if self._stack:\n"
                "            self._stack[-1].update(top)\n"
                "        else:\n"
                "            for k, v in top.items():\n"
                "                if v is _TOMBSTONE:\n"
                "                    self._base.pop(k, None)\n"
                "                else:\n"
                "                    self._base[k] = v\n\n"
                "    def rollback(self) -> None:\n"
                "        if not self._stack:\n"
                "            raise RuntimeError('no active transaction')\n"
                "        self._stack.pop()\n\n"
                "    def keys(self) -> List[str]:\n"
                "        merged = dict(self._base)\n"
                "        for layer in self._stack:\n"
                "            for k, v in layer.items():\n"
                "                if v is _TOMBSTONE:\n"
                "                    merged.pop(k, None)\n"
                "                else:\n"
                "                    merged[k] = v\n"
                "        return sorted(merged.keys())\n"
            ),
        },
        "hidden_tests": {
            "tests/test_hidden_tx.py": (
                "import pytest\n"
                "from src.tx_store import TxStore\n\n"
                "def test_nested_delete_commit_and_rollback():\n"
                "    s = TxStore()\n"
                "    s.set('a', 1)\n"
                "    s.set('b', 2)\n"
                "    s.begin()\n"
                "    s.delete('a')\n"
                "    assert s.get('a') is None\n"
                "    assert s.keys() == ['b']\n"
                "    s.begin()\n"
                "    s.set('c', 3)\n"
                "    s.set('a', 99)\n"
                "    s.commit()  # commits into outer tx, NOT base!\n"
                "    assert s.get('a') == 99 and s.keys() == ['a', 'b', 'c']\n"
                "    s.rollback()  # rolls back outer tx too\n"
                "    assert s.get('a') == 1 and s.get('c') is None and s.keys() == ['a', 'b']\n\n"
                "def test_commit_delete_and_errors():\n"
                "    s = TxStore()\n"
                "    s.set('x', None)\n"
                "    s.begin()\n"
                "    s.delete('x')\n"
                "    s.commit()\n"
                "    assert s.keys() == []\n"
                "    with pytest.raises(RuntimeError):\n"
                "        s.commit()\n"
                "    with pytest.raises(RuntimeError):\n"
                "        s.rollback()\n"
            ),
        },
    },
]


def load_agentic_tasks(
    *,
    difficulties: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[dict]:
    diff_filter = {d.strip().lower() for d in (difficulties or []) if d.strip()}
    tasks = [t for t in AGENTIC_TASKS if not diff_filter or t["difficulty"] in diff_filter]
    if limit and limit < len(tasks):
        # Balanced round-robin across easy/medium/hard
        by_diff: Dict[str, List[dict]] = {}
        for t in tasks:
            by_diff.setdefault(t["difficulty"], []).append(t)
        keys = [k for k in ("easy", "medium", "hard") if k in by_diff]
        chosen: List[dict] = []
        idx = 0
        while len(chosen) < limit:
            progressed = False
            for k in keys:
                if idx < len(by_diff[k]) and len(chosen) < limit:
                    chosen.append(by_diff[k][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return chosen
    return tasks
