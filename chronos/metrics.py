"""Instrumentation shared by every algorithmic component."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List
import ctypes
import os
import time
import tracemalloc


def peak_process_memory_mb() -> float:
    """Peak resident/working-set memory of this process, in MiB.

    The OS high-water mark is used because tracemalloc instruments every Python
    allocation and would distort the runtime being benchmarked.  Windows uses
    ``GetProcessMemoryInfo``; POSIX uses ``getrusage``.
    """
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            psapi = ctypes.WinDLL("psapi.dll")
            kernel32 = ctypes.WinDLL("kernel32.dll")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if os.name == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        if tracemalloc.is_tracing():
            _cur, peak = tracemalloc.get_traced_memory()
            return peak / (1024.0 * 1024.0)
    return 0.0


@dataclass
class Metrics:
    route_queries: int = 0
    route_cache_hits: int = 0
    route_cache_misses: int = 0
    nodes_expanded: int = 0
    edges_relaxed: int = 0
    duplicate_states: int = 0
    pareto_labels_generated: int = 0
    pareto_labels_pruned: int = 0
    schedule_candidates: int = 0
    schedule_states: int = 0
    schedule_backtracks: int = 0
    flow_augmentations: int = 0
    flow_states: int = 0
    knapsack_states: int = 0
    cache_invalidations: int = 0
    events_handled: int = 0
    replanning_times_ms: List[float] = field(default_factory=list)
    replanning_scope: List[Dict[str, Any]] = field(default_factory=list)
    phase_times_ms: Dict[str, float] = field(default_factory=dict)
    phase_calls: Dict[str, int] = field(default_factory=dict)
    algorithm_runs: Dict[str, int] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    total_seconds: float = 0.0

    @contextmanager
    def timer(self, phase: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            self.phase_times_ms[phase] = self.phase_times_ms.get(phase, 0.0) + dt
            self.phase_calls[phase] = self.phase_calls.get(phase, 0) + 1

    def bump(self, name: str, amount: int = 1) -> None:
        self.algorithm_runs[name] = self.algorithm_runs.get(name, 0) + amount

    def record_replan(self, elapsed_ms: float, **scope: Any) -> None:
        self.replanning_times_ms.append(elapsed_ms)
        self.replanning_scope.append({"elapsed_ms": round(elapsed_ms, 3), **scope})

    def avg_replan_ms(self) -> float:
        xs = self.replanning_times_ms
        return sum(xs) / len(xs) if xs else 0.0

    def search_reduction_pct(self, graph_nodes: int) -> float:
        """Fraction of the per-query node universe never inspected.

        This is a deliberately simple, reproducible proxy: the naive baseline is
        assumed to enumerate every node for every route query.
        """
        denom = max(1, graph_nodes * max(1, self.route_queries))
        return max(0.0, 100.0 * (1.0 - self.nodes_expanded / denom))

    def as_dict(self, graph_nodes: int = 0) -> Dict[str, Any]:
        return {
            "route_queries": self.route_queries,
            "route_cache_hits": self.route_cache_hits,
            "route_cache_misses": self.route_cache_misses,
            "cache_hit_rate": round(
                self.route_cache_hits / max(1, self.route_queries), 4
            ),
            "nodes_expanded": self.nodes_expanded,
            "edges_relaxed": self.edges_relaxed,
            "duplicate_states": self.duplicate_states,
            "pareto_labels_generated": self.pareto_labels_generated,
            "pareto_labels_pruned": self.pareto_labels_pruned,
            "schedule_candidates": self.schedule_candidates,
            "schedule_states": self.schedule_states,
            "schedule_backtracks": self.schedule_backtracks,
            "flow_augmentations": self.flow_augmentations,
            "flow_states": self.flow_states,
            "knapsack_states": self.knapsack_states,
            "cache_invalidations": self.cache_invalidations,
            "events_handled": self.events_handled,
            "replans": len(self.replanning_times_ms),
            "avg_replan_ms": round(self.avg_replan_ms(), 3),
            "max_replan_ms": round(max(self.replanning_times_ms, default=0.0), 3),
            "replanning_scope": self.replanning_scope,
            "phase_times_ms": {k: round(v, 3) for k, v in self.phase_times_ms.items()},
            "phase_calls": dict(self.phase_calls),
            "algorithm_runs": dict(self.algorithm_runs),
            "peak_memory_mb": round(self.peak_memory_mb, 3),
            "total_seconds": round(self.total_seconds, 4),
            "search_space_reduction_pct": round(self.search_reduction_pct(graph_nodes), 3),
            "search_space_reduction_definition": (
                "100 * (1 - nodes_expanded / (|V| * route_queries)); "
                "naive baseline expands every node per query"
            ),
        }


class MemoryTracker:
    """Context manager that records the peak tracemalloc allocation."""

    def __init__(self, metrics: Metrics, enabled: bool = True) -> None:
        self.metrics = metrics
        self.enabled = enabled
        self._started = False

    def __enter__(self) -> "MemoryTracker":
        if self.enabled and not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started = True
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.enabled:
            _cur, peak = tracemalloc.get_traced_memory()
            self.metrics.peak_memory_mb = max(
                self.metrics.peak_memory_mb, peak / (1024.0 * 1024.0)
            )
            if self._started:
                tracemalloc.stop()


class DeadlineBudget:
    """Soft wall-clock budget with cooperative degradation.

    The engine checks this object between phases and lowers the search effort of
    later phases rather than aborting a plan.  This is what lets the same binary
    run under a hidden competition budget.
    """

    def __init__(self, budget_ms: float) -> None:
        self.budget_ms = max(100.0, float(budget_ms))
        self.t0 = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def remaining_ms(self) -> float:
        return self.budget_ms - self.elapsed_ms()

    def fraction_used(self) -> float:
        return self.elapsed_ms() / self.budget_ms

    def pressure(self) -> float:
        """0.0 = relaxed, 1.0 = at budget."""
        return min(1.0, max(0.0, self.fraction_used()))

    def allow(self, extra_ms: float) -> bool:
        return self.elapsed_ms() + extra_ms < self.budget_ms
