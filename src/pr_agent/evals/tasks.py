"""10-task Mini SWE-bench evaluation suite with held-out hidden grading tests."""

from typing import Literal

from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard"]


class EvalTask(BaseModel):
    """A self-contained benchmark scenario with visible repo files and hidden grader tests."""

    id: str
    title: str
    category: str
    difficulty: Difficulty
    issue_description: str
    repo_files: dict[str, str] = Field(default_factory=dict)
    hidden_tests: str
    test_command: str = "pytest"


EVAL_TASKS: list[EvalTask] = [
    # 1. Validation / bounds
    EvalTask(
        id="01_discount_bounds",
        title="Validate percentage bounds in apply_discount",
        category="validation",
        difficulty="easy",
        issue_description=(
            "Bug: `apply_discount(price, percent)` in `pricing.py` allows `percent < 0` "
            "(which inflates the price) and `percent > 100` (which produces negative prices). "
            "Raise `ValueError` whenever `percent` is outside `[0, 100]` inclusive, while keeping "
            "existing behavior for valid inputs (including 0 and 100)."
        ),
        repo_files={
            "pricing.py": (
                "def apply_discount(price: float, percent: float) -> float:\n"
                '    """Apply percentage discount (0-100) to a non-negative price."""\n'
                "    if price < 0:\n"
                '        raise ValueError("price must be non-negative")\n'
                "    return round(price - (price * percent / 100.0), 2)\n"
            ),
            "test_pricing.py": (
                "from pricing import apply_discount\n\n"
                "def test_basic_discount():\n"
                "    assert apply_discount(100.0, 20.0) == 80.0\n"
            ),
        },
        hidden_tests=(
            "import pytest\n"
            "from pricing import apply_discount\n\n"
            "def test_valid_boundaries():\n"
            "    assert apply_discount(100.0, 0.0) == 100.0\n"
            "    assert apply_discount(100.0, 100.0) == 0.0\n"
            "    assert apply_discount(0.0, 50.0) == 0.0\n\n"
            "def test_rejects_out_of_range_percent():\n"
            "    with pytest.raises(ValueError):\n"
            "        apply_discount(100.0, -0.01)\n"
            "    with pytest.raises(ValueError):\n"
            "        apply_discount(100.0, 100.01)\n"
            "    with pytest.raises(ValueError):\n"
            "        apply_discount(-10.0, 10.0)\n"
        ),
    ),
    # 2. Data structures / LRU Cache
    EvalTask(
        id="02_lru_cache_eviction",
        title="Refresh recency on existing key updates in LRUCache",
        category="data-structures",
        difficulty="medium",
        issue_description=(
            "Bug in `cache.py`: `LRUCache.put(key, value)` evicts the wrong item when updating "
            "an existing key or when `get(key)` is called before eviction. Both `get` on an "
            "existing key and `put` updating an existing key must mark that key as most recently "
            "used, and updating an existing key when the cache is full must NOT evict another key."
        ),
        repo_files={
            "cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity <= 0:\n"
                '            raise ValueError("capacity must be positive")\n'
                "        self.capacity = capacity\n"
                "        self._data: OrderedDict[str, object] = OrderedDict()\n\n"
                "    def get(self, key: str) -> object | None:\n"
                "        return self._data.get(key)\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if len(self._data) >= self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = value\n"
            ),
            "test_cache.py": (
                "from cache import LRUCache\n\n"
                "def test_basic_put_get():\n"
                "    c = LRUCache(2)\n"
                '    c.put("a", 1)\n'
                '    assert c.get("a") == 1\n'
            ),
        },
        hidden_tests=(
            "from cache import LRUCache\n\n"
            "def test_get_refreshes_recency():\n"
            "    c = LRUCache(2)\n"
            '    c.put("a", 1)\n'
            '    c.put("b", 2)\n'
            '    assert c.get("a") == 1\n'
            '    c.put("c", 3)\n'
            '    assert c.get("b") is None\n'
            '    assert c.get("a") == 1\n'
            '    assert c.get("c") == 3\n\n'
            "def test_update_existing_key_does_not_evict_and_refreshes():\n"
            "    c = LRUCache(2)\n"
            '    c.put("a", 1)\n'
            '    c.put("b", 2)\n'
            '    c.put("a", 10)\n'
            '    assert c.get("b") == 2\n'
            '    c.put("a", 100)\n'
            '    c.put("c", 3)\n'
            '    assert c.get("b") is None\n'
            '    assert c.get("a") == 100\n'
            '    assert c.get("c") == 3\n'
        ),
    ),
    # 3. Security / Path traversal + prefix collision
    EvalTask(
        id="03_path_traversal_guard",
        title="Fix path traversal and sibling-prefix bypass in safe_join",
        category="security",
        difficulty="medium",
        issue_description=(
            "Security bug in `storage.py`: `safe_join(base_dir, user_path)` uses naive "
            "`startswith(str(base))` string matching, which allows sibling-directory prefix "
            "bypasses (e.g. `/tmp/uploads` matching `/tmp/uploads_evil/file.txt`) and absolute "
            "`user_path` overrides. Fix `safe_join` to reliably reject any path escaping "
            "`base_dir` (raising `ValueError`) and return a resolved `Path` inside `base_dir`."
        ),
        repo_files={
            "storage.py": (
                "from pathlib import Path\n\n"
                "def safe_join(base_dir: Path, user_path: str) -> Path:\n"
                "    base = base_dir.resolve()\n"
                "    candidate = (base / user_path).resolve()\n"
                "    if not str(candidate).startswith(str(base)):\n"
                '        raise ValueError("Path escapes base_dir")\n'
                "    return candidate\n"
            ),
            "test_storage.py": (
                "from pathlib import Path\n"
                "from storage import safe_join\n\n"
                "def test_valid_nested_path(tmp_path: Path):\n"
                '    res = safe_join(tmp_path, "sub/file.txt")\n'
                '    assert res == (tmp_path / "sub" / "file.txt").resolve()\n'
            ),
        },
        hidden_tests=(
            "from pathlib import Path\n"
            "import pytest\n"
            "from storage import safe_join\n\n"
            "def test_blocks_parent_traversal(tmp_path: Path):\n"
            '    base = tmp_path / "uploads"\n'
            "    base.mkdir()\n"
            "    with pytest.raises(ValueError):\n"
            '        safe_join(base, "../secret.txt")\n\n'
            "def test_blocks_sibling_prefix_bypass(tmp_path: Path):\n"
            '    base = tmp_path / "uploads"\n'
            '    evil = tmp_path / "uploads_evil"\n'
            "    base.mkdir()\n"
            "    evil.mkdir()\n"
            "    with pytest.raises(ValueError):\n"
            '        safe_join(base, "../uploads_evil/pwn.txt")\n\n'
            "def test_blocks_absolute_path_escape(tmp_path: Path):\n"
            '    base = tmp_path / "uploads"\n'
            "    base.mkdir()\n"
            '    other = tmp_path / "other.txt"\n'
            "    with pytest.raises(ValueError):\n"
            "        safe_join(base, str(other))\n\n"
            "def test_allows_base_and_children(tmp_path: Path):\n"
            '    base = tmp_path / "uploads"\n'
            "    base.mkdir()\n"
            '    assert safe_join(base, "a/b.txt") == (base / "a" / "b.txt").resolve()\n'
        ),
    ),
    # 4. Algorithms / Sliding-window rate limiter
    EvalTask(
        id="04_sliding_rate_limiter",
        title="Fix sliding-window expiration and off-by-one in RateLimiter",
        category="algorithms",
        difficulty="medium",
        issue_description=(
            "Bug in `limiter.py`: `SlidingWindowLimiter(max_requests, window_seconds)` has two "
            "defects:\n"
            "1. It allows `max_requests + 1` requests instead of `max_requests` per window.\n"
            "2. Rejected requests are still appended to the timestamp log, unfairly blocking "
            "future requests even after legitimate requests expire.\n"
            "3. A request arriving at `t == old_t + window_seconds` should consider `old_t` "
            "expired (exclusive lower bound `now - window_seconds`)."
        ),
        repo_files={
            "limiter.py": (
                "from collections import defaultdict\n\n"
                "class SlidingWindowLimiter:\n"
                "    def __init__(self, max_requests: int, window_seconds: float) -> None:\n"
                "        self.max_requests = max_requests\n"
                "        self.window_seconds = window_seconds\n"
                "        self._hits: dict[str, list[float]] = defaultdict(list)\n\n"
                "    def allow(self, key: str, now: float) -> bool:\n"
                "        cutoff = now - self.window_seconds\n"
                "        self._hits[key] = [t for t in self._hits[key] if t >= cutoff]\n"
                "        self._hits[key].append(now)\n"
                "        return len(self._hits[key]) <= self.max_requests + 1\n"
            ),
            "test_limiter.py": (
                "from limiter import SlidingWindowLimiter\n\n"
                "def test_first_request_allowed():\n"
                "    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)\n"
                '    assert lim.allow("u1", 0.0) is True\n'
            ),
        },
        hidden_tests=(
            "from limiter import SlidingWindowLimiter\n\n"
            "def test_enforces_exact_limit_and_window_expiry():\n"
            "    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)\n"
            '    assert lim.allow("u1", 0.0) is True\n'
            '    assert lim.allow("u1", 5.0) is True\n'
            '    assert lim.allow("u1", 6.0) is False\n'
            '    assert lim.allow("u1", 9.0) is False\n'
            "    # At t=10.0, t=0.0 is expired; rejected hits at 6.0/9.0 must NOT count!\n"
            '    assert lim.allow("u1", 10.0) is True\n'
            '    assert lim.allow("u1", 11.0) is False\n'
            '    assert lim.allow("u1", 15.0) is True\n\n'
            "def test_keys_are_isolated():\n"
            "    lim = SlidingWindowLimiter(max_requests=1, window_seconds=5.0)\n"
            '    assert lim.allow("a", 0.0) is True\n'
            '    assert lim.allow("b", 0.0) is True\n'
            '    assert lim.allow("a", 1.0) is False\n'
        ),
    ),
    # 5. Parsing / CSV quoted fields
    EvalTask(
        id="05_csv_quoted_parser",
        title="Handle quoted commas and escaped double quotes in parse_csv_line",
        category="parsing",
        difficulty="medium",
        issue_description=(
            "Bug in `csv_utils.py`: `parse_csv_line(line)` naively splits on `,`, breaking "
            "fields wrapped in double quotes that contain commas (e.g. `\"Smith, Jane\"`) or "
            "escaped double quotes (`\"\"`). Update `parse_csv_line` to properly parse standard "
            "CSV lines including quoted commas, escaped quotes (`\"\"` -> `\"`), and empty fields."
        ),
        repo_files={
            "csv_utils.py": (
                "def parse_csv_line(line: str) -> list[str]:\n"
                '    """Parse a single CSV line into field strings."""\n'
                "    if not line:\n"
                "        return []\n"
                '    return line.split(",")\n'
            ),
            "test_csv_utils.py": (
                "from csv_utils import parse_csv_line\n\n"
                "def test_simple_csv():\n"
                '    assert parse_csv_line("a,b,c") == ["a", "b", "c"]\n'
            ),
        },
        hidden_tests=(
            "from csv_utils import parse_csv_line\n\n"
            "def test_quoted_commas():\n"
            '    assert parse_csv_line(\'1,"Smith, Jane",42\') == ["1", "Smith, Jane", "42"]\n\n'
            "def test_escaped_quotes():\n"
            '    assert parse_csv_line(\'"He said ""hi""",ok\') == [\'He said "hi"\', "ok"]\n\n'
            "def test_empty_fields_and_empty_line():\n"
            '    assert parse_csv_line("a,,c,") == ["a", "", "c", ""]\n'
            '    assert parse_csv_line("") == []\n'
        ),
    ),
    # 6. Multi-file bug
    EvalTask(
        id="06_multi_file_invoice",
        title="Fix tax-exempt items and line-item rounding across tax.py and invoice.py",
        category="multi-file",
        difficulty="medium",
        issue_description=(
            "Multi-file bug in `tax.py` and `invoice.py`:\n"
            "1. In `invoice.py`, items with `tax_exempt=True` are still being taxed when "
            "calculating `Invoice.total()`.\n"
            "2. In `tax.py`, `calculate_tax(amount, rate)` expects a decimal rate like `0.08` "
            "for 8%, but divides by 100 again (`amount * rate / 100`), making tax 100x too small!\n"
            "Fix both modules so `calculate_tax(100.0, 0.08) == 8.0` and `Invoice.total()` "
            "sums taxable items with tax plus tax-exempt items without tax, rounded to 2 decimals."
        ),
        repo_files={
            "tax.py": (
                "def calculate_tax(amount: float, rate: float) -> float:\n"
                '    """Calculate tax for an amount given a decimal rate (e.g. 0.08)."""\n'
                "    if rate < 0:\n"
                '        raise ValueError("tax rate cannot be negative")\n'
                "    return round(amount * rate / 100.0, 2)\n"
            ),
            "invoice.py": (
                "from dataclasses import dataclass\n"
                "from tax import calculate_tax\n\n"
                "@dataclass\n"
                "class LineItem:\n"
                "    name: str\n"
                "    unit_price: float\n"
                "    quantity: int = 1\n"
                "    tax_exempt: bool = False\n\n"
                "class Invoice:\n"
                "    def __init__(self, items: list[LineItem], tax_rate: float) -> None:\n"
                "        self.items = items\n"
                "        self.tax_rate = tax_rate\n\n"
                "    def subtotal(self) -> float:\n"
                "        return round(sum(i.unit_price * i.quantity for i in self.items), 2)\n\n"
                "    def total_tax(self) -> float:\n"
                "        return calculate_tax(self.subtotal(), self.tax_rate)\n\n"
                "    def total(self) -> float:\n"
                "        return round(self.subtotal() + self.total_tax(), 2)\n"
            ),
            "test_invoice.py": (
                "from invoice import Invoice, LineItem\n\n"
                "def test_subtotal():\n"
                '    inv = Invoice([LineItem("Book", 10.0, 2)], tax_rate=0.1)\n'
                "    assert inv.subtotal() == 20.0\n"
            ),
        },
        hidden_tests=(
            "import pytest\n"
            "from invoice import Invoice, LineItem\n"
            "from tax import calculate_tax\n\n"
            "def test_calculate_tax_decimal_rate():\n"
            "    assert calculate_tax(100.0, 0.08) == 8.0\n"
            "    assert calculate_tax(50.0, 0.0) == 0.0\n"
            "    with pytest.raises(ValueError):\n"
            "        calculate_tax(100.0, -0.05)\n\n"
            "def test_invoice_skips_tax_exempt_items():\n"
            "    items = [\n"
            '        LineItem("Laptop", 100.0, 1, tax_exempt=False),\n'
            '        LineItem("Groceries", 50.0, 2, tax_exempt=True),\n'
            "    ]\n"
            "    inv = Invoice(items, tax_rate=0.10)\n"
            "    assert inv.subtotal() == 200.0\n"
            "    assert inv.total_tax() == 10.0\n"
            "    assert inv.total() == 210.0\n"
        ),
    ),
    # 7. Reliability / Retry backoff cap
    EvalTask(
        id="07_retry_backoff_cap",
        title="Cap exponential backoff delay and propagate final error in retry_call",
        category="reliability",
        difficulty="medium",
        issue_description=(
            "Bug in `retry.py`: `retry_call(fn, max_attempts, base_delay, max_delay, sleep_fn)` "
            "has three bugs:\n"
            "1. Delays grow exponentially without being capped at `max_delay`.\n"
            "2. It calls `sleep_fn` even after the final failed attempt (should only sleep "
            "between retries, i.e., `max_attempts - 1` times on total failure).\n"
            "3. When all attempts fail, it returns `None` instead of re-raising the last exception."
        ),
        repo_files={
            "retry.py": (
                "import time\n"
                "from collections.abc import Callable\n"
                "from typing import TypeVar\n\n"
                "T = TypeVar('T')\n\n"
                "def retry_call(\n"
                "    fn: Callable[[], T],\n"
                "    *, \n"
                "    max_attempts: int = 3,\n"
                "    base_delay: float = 1.0,\n"
                "    max_delay: float = 10.0,\n"
                "    sleep_fn: Callable[[float], None] = time.sleep,\n"
                ") -> T | None:\n"
                "    for attempt in range(max_attempts):\n"
                "        try:\n"
                "            return fn()\n"
                "        except Exception:\n"
                "            delay = base_delay * (2 ** attempt)\n"
                "            sleep_fn(delay)\n"
                "    return None\n"
            ),
            "test_retry.py": (
                "from retry import retry_call\n\n"
                "def test_succeeds_first_try():\n"
                "    assert retry_call(lambda: 42, sleep_fn=lambda _: None) == 42\n"
            ),
        },
        hidden_tests=(
            "import pytest\n"
            "from retry import retry_call\n\n"
            "def test_backoff_is_capped_and_no_trailing_sleep():\n"
            "    sleeps: list[float] = []\n"
            "    calls = 0\n"
            "    def always_fail():\n"
            "        nonlocal calls\n"
            "        calls += 1\n"
            '        raise RuntimeError(f"boom {calls}")\n\n'
            '    with pytest.raises(RuntimeError, match="boom 4"):\n'
            "        retry_call(\n"
            "            always_fail,\n"
            "            max_attempts=4,\n"
            "            base_delay=2.0,\n"
            "            max_delay=5.0,\n"
            "            sleep_fn=sleeps.append,\n"
            "        )\n"
            "    assert calls == 4\n"
            "    assert sleeps == [2.0, 4.0, 5.0]\n\n"
            "def test_recovers_on_second_attempt():\n"
            "    sleeps: list[float] = []\n"
            "    state = {'n': 0}\n"
            "    def flaky():\n"
            "        state['n'] += 1\n"
            "        if state['n'] < 2:\n"
            '            raise ValueError("temp")\n'
            '        return "ok"\n\n'
            "    res = retry_call(flaky, max_attempts=3, base_delay=0.5, sleep_fn=sleeps.append)\n"
            '    assert res == "ok"\n'
            "    assert sleeps == [0.5]\n"
        ),
    ),
    # 8. String processing / Markdown TOC slugs
    EvalTask(
        id="08_markdown_toc_slugs",
        title="Deduplicate Markdown heading slugs and strip punctuation",
        category="strings",
        difficulty="medium",
        issue_description=(
            "Bug in `toc.py`: `generate_slugs(headings)` should convert Markdown heading strings "
            "into GitHub-style anchor slugs:\n"
            "- Lowercase, remove punctuation "
            "(anything other than alphanumeric, spaces, or hyphens)\n"
            "- Collapse whitespace/hyphens into single `-` and strip leading/trailing `-`\n"
            "- Duplicate slugs must be disambiguated by appending `-1`, `-2`, etc. "
            "(e.g. `['Setup', 'Setup', 'Setup']` -> `['setup', 'setup-1', 'setup-2']`)."
        ),
        repo_files={
            "toc.py": (
                "def generate_slugs(headings: list[str]) -> list[str]:\n"
                '    """Generate GitHub-style unique anchor slugs for Markdown headings."""\n'
                '    return [h.strip().lower().replace(" ", "-") for h in headings]\n'
            ),
            "test_toc.py": (
                "from toc import generate_slugs\n\n"
                "def test_simple_heading():\n"
                '    assert generate_slugs(["Hello World"]) == ["hello-world"]\n'
            ),
        },
        hidden_tests=(
            "from toc import generate_slugs\n\n"
            "def test_strips_punctuation_and_collapses_hyphens():\n"
            '    out = generate_slugs(["API: Getting Started! (v2)"])\n'
            '    assert out == ["api-getting-started-v2"]\n'
            '    assert generate_slugs(["  Foo   --  Bar  "]) == ["foo-bar"]\n\n'
            "def test_deduplicates_repeated_headings():\n"
            '    assert generate_slugs(["Setup", "Usage", "Setup", "Setup!"]) == [\n'
            '        "setup",\n'
            '        "usage",\n'
            '        "setup-1",\n'
            '        "setup-2",\n'
            "    ]\n"
        ),
    ),
    # 9. Config deep merge (mutation + falsy value bugs)
    EvalTask(
        id="09_config_deep_merge",
        title="Fix in-place mutation and falsy override handling in merge_configs",
        category="config",
        difficulty="hard",
        issue_description=(
            "Bug in `config_merge.py`: `merge_configs(defaults, overrides)` has two subtle bugs:\n"
            "1. It mutates the `defaults` dictionary (including nested dicts) in place.\n"
            "2. It uses `if val:` before applying an override, which silently drops valid falsy "
            "override values like `False`, `0`, or `\"\"` (while `None` should still mean 'keep "
            "default' ONLY if `ignore_none=True`, which defaults to `True`).\n"
            "Fix `merge_configs` so nested dicts are recursively deep-merged without mutating "
            "either input dict, and falsy overrides (`False`, `0`, `\"\"`, `[]`) are respected."
        ),
        repo_files={
            "config_merge.py": (
                "from typing import Any\n\n"
                "def merge_configs(\n"
                "    defaults: dict[str, Any],\n"
                "    overrides: dict[str, Any],\n"
                "    *, \n"
                "    ignore_none: bool = True,\n"
                ") -> dict[str, Any]:\n"
                "    result = defaults\n"
                "    for key, val in overrides.items():\n"
                "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
                "            result[key] = merge_configs(\n"
                "                result[key], val, ignore_none=ignore_none\n"
                "            )\n"
                "        elif val:\n"
                "            result[key] = val\n"
                "    return result\n"
            ),
            "test_config_merge.py": (
                "from config_merge import merge_configs\n\n"
                "def test_basic_override():\n"
                '    out = merge_configs({"a": 1, "b": 2}, {"b": 9})\n'
                '    assert out == {"a": 1, "b": 9}\n'
            ),
        },
        hidden_tests=(
            "from config_merge import merge_configs\n\n"
            "def test_does_not_mutate_inputs():\n"
            '    defaults = {"db": {"host": "localhost", "port": 5432}, "debug": True}\n'
            '    overrides = {"db": {"port": 6432}, "extra": {"k": [1]}}\n'
            "    merged = merge_configs(defaults, overrides)\n"
            '    assert merged["db"] == {"host": "localhost", "port": 6432}\n'
            '    assert defaults["db"]["port"] == 5432\n'
            '    merged["extra"]["k"].append(2)\n'
            '    assert overrides["extra"]["k"] == [1]\n\n'
            "def test_preserves_falsy_overrides_and_handles_none():\n"
            '    defaults = {"debug": True, "retries": 3, "prefix": "v1", "tag": "keep"}\n'
            '    overrides = {"debug": False, "retries": 0, "prefix": "", "tag": None}\n'
            "    merged = merge_configs(defaults, overrides, ignore_none=True)\n"
            '    assert merged == {"debug": False, "retries": 0, "prefix": "", "tag": "keep"}\n'
            "    merged2 = merge_configs(defaults, overrides, ignore_none=False)\n"
            '    assert merged2["tag"] is None\n'
        ),
    ),
    # 10. Async concurrency & ordering
    EvalTask(
        id="10_async_batch_order",
        title="Preserve input order and enforce concurrency cap in map_concurrent",
        category="concurrency",
        difficulty="hard",
        issue_description=(
            "Bug in `batch.py`: `async def map_concurrent(items, worker, max_concurrency=4)` "
            "processes items concurrently, but:\n"
            "1. It appends results as tasks complete, so the output order gets scrambled whenever "
            "earlier items take longer than later items. Output MUST preserve exact input order.\n"
            "2. It does not actually enforce `max_concurrency` (raises `ValueError` if "
            "`max_concurrency <= 0`).\n"
            "Fix `map_concurrent` so it preserves input order, limits concurrent worker executions "
            "to `max_concurrency`, and returns `[]` for empty input."
        ),
        repo_files={
            "batch.py": (
                "import asyncio\n"
                "from collections.abc import Awaitable, Callable\n"
                "from typing import TypeVar\n\n"
                "T = TypeVar('T')\n"
                "R = TypeVar('R')\n\n"
                "async def map_concurrent(\n"
                "    items: list[T],\n"
                "    worker: Callable[[T], Awaitable[R]],\n"
                "    *, \n"
                "    max_concurrency: int = 4,\n"
                ") -> list[R]:\n"
                "    results: list[R] = []\n"
                "    async def _run(item: T) -> None:\n"
                "        results.append(await worker(item))\n"
                "    await asyncio.gather(*(_run(item) for item in items))\n"
                "    return results\n"
            ),
            "test_batch.py": (
                "import asyncio\n"
                "from batch import map_concurrent\n\n"
                "def test_basic_map():\n"
                "    async def double(x: int) -> int:\n"
                "        return x * 2\n"
                "    assert asyncio.run(map_concurrent([1, 2, 3], double)) == [2, 4, 6]\n"
            ),
        },
        hidden_tests=(
            "import asyncio\n"
            "import pytest\n"
            "from batch import map_concurrent\n\n"
            "def test_preserves_order_and_respects_concurrency_limit():\n"
            "    active = 0\n"
            "    peak = 0\n"
            "    async def worker(delay_and_val: tuple[float, str]) -> str:\n"
            "        nonlocal active, peak\n"
            "        delay, val = delay_and_val\n"
            "        active += 1\n"
            "        peak = max(peak, active)\n"
            "        try:\n"
            "            await asyncio.sleep(delay)\n"
            "            return val.upper()\n"
            "        finally:\n"
            "            active -= 1\n\n"
            '    inputs = [(0.05, "first"), (0.01, "second"), (0.03, "third"), (0.0, "fourth")]\n'
            "    out = asyncio.run(map_concurrent(inputs, worker, max_concurrency=2))\n"
            '    assert out == ["FIRST", "SECOND", "THIRD", "FOURTH"]\n'
            "    assert peak <= 2\n\n"
            "def test_empty_and_invalid_concurrency():\n"
            "    async def identity(x: int) -> int:\n"
            "        return x\n"
            "    assert asyncio.run(map_concurrent([], identity, max_concurrency=2)) == []\n"
            "    with pytest.raises(ValueError):\n"
            "        asyncio.run(map_concurrent([1], identity, max_concurrency=0))\n"
        ),
    ),
]


def get_eval_tasks(task_ids: list[str] | None = None) -> list[EvalTask]:
    """Return all tasks or a filtered subset by task id."""
    if not task_ids:
        return list(EVAL_TASKS)
    wanted = set(task_ids)
    selected = [t for t in EVAL_TASKS if t.id in wanted]
    missing = wanted - {t.id for t in selected}
    if missing:
        raise ValueError(f"Unknown eval task IDs: {', '.join(sorted(missing))}")
    return selected
