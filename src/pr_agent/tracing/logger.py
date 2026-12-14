"""Lightweight JSON trace recorder for observability across agent runs."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def save_trace(trace_dir: Path, run_type: str, payload: dict[str, Any]) -> Path:
    """Persist a structured execution trace as a JSON file under trace_dir."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_type = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in run_type)
    path = trace_dir / f"{ts}_{safe_type}.json"
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "run_type": run_type,
        **payload,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
