#!/usr/bin/env python
"""Convenience wrapper around the benchmark suite."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chronos.experiments import run_benchmark  # noqa: E402


if __name__ == "__main__":
    tiers = sys.argv[1:] or ["small", "medium", "large"]
    run_benchmark(
        tiers=tiers,
        seed=2026,
        budget_ms=180_000.0,
        output=str(ROOT / "results" / "benchmark.json"),
        figures=str(ROOT / "results" / "figures"),
        include_extreme="extreme" in tiers,
    )
