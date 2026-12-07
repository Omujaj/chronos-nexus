"""Meta-optimization layer.

The controller does not hard-code one algorithm per module.  It selects a
portfolio member from problem size, fleet size, urgency, event impact and the
remaining wall-clock budget, then degrades search effort as the budget is
consumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time

from .metrics import DeadlineBudget, Metrics
from .model import Config, Scenario


@dataclass
class Strategy:
    route_strategy: str = "astar"
    route_expansions: int = 120_000
    route_cache_size: int = 40_000
    allocation_strategy: str = "auto"
    scheduling_strategy: str = "auto"
    infrastructure_strategy: str = "auto"
    max_craft_candidates: int = 8
    max_allocation_sinks: int = 80
    max_donors_per_sink: int = 8
    max_infra_candidates: int = 600
    local_search: bool = True
    replan_full_threshold: float = 0.35
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "route_strategy": self.route_strategy,
            "route_expansions": self.route_expansions,
            "route_cache_size": self.route_cache_size,
            "allocation_strategy": self.allocation_strategy,
            "scheduling_strategy": self.scheduling_strategy,
            "infrastructure_strategy": self.infrastructure_strategy,
            "max_craft_candidates": self.max_craft_candidates,
            "max_allocation_sinks": self.max_allocation_sinks,
            "max_donors_per_sink": self.max_donors_per_sink,
            "max_infra_candidates": self.max_infra_candidates,
            "local_search": self.local_search,
            "replan_full_threshold": self.replan_full_threshold,
            "note": self.note,
        }


class MetaController:
    def __init__(self, config: Config, metrics: Metrics, scenario: Scenario) -> None:
        self.config = config
        self.metrics = metrics
        self.scenario = scenario
        self.decisions: List[Dict[str, Any]] = []
        self.strategy = self._base_strategy()

    # ------------------------------------------------------------------ policy
    def _base_strategy(self) -> Strategy:
        n = len(self.scenario.planets)
        m = len(self.scenario.routes)
        fleet = len(self.scenario.spacecraft)
        policy = self.config.policy
        if policy == "baseline":
            return Strategy(
                route_strategy="tree",
                route_expansions=1,
                route_cache_size=800,
                allocation_strategy="cwaf",
                scheduling_strategy="greedy",
                infrastructure_strategy="greedy",
                max_craft_candidates=4,
                max_allocation_sinks=40,
                max_donors_per_sink=3,
                max_infra_candidates=120,
                local_search=False,
                note="baseline: cheapest search effort",
            )
        if policy == "exact":
            return Strategy(
                route_strategy="astar",
                route_expansions=500_000,
                route_cache_size=80_000,
                allocation_strategy="mcmf",
                scheduling_strategy="bnb" if len(self.scenario.missions) <= 8 else "beam",
                infrastructure_strategy="dp",
                max_craft_candidates=14,
                max_allocation_sinks=200,
                max_donors_per_sink=14,
                max_infra_candidates=1000,
                local_search=True,
                note="exact: maximum quality, no budget adaptation",
            )
        # Adaptive / meta policy.
        if n <= 1_200 and m <= 20_000:
            route = "astar"
            exp = 120_000
            cache = 40_000
        elif n <= 2_500 and m <= 30_000:
            route = "astar"
            exp = 30_000
            cache = 30_000
        else:
            # The 10k/100k and larger tiers use capacity-filtered spanning-tree
            # routing.  A* is reserved for small/medium graphs and emergency
            # retries; this is the difference between minutes and seconds.
            route = "tree"
            exp = 2_000 if n <= 20_000 else 1
            cache = 12_000 if n <= 20_000 else 20_000
        if n <= 2_500:
            alloc = "mcmf"
        else:
            alloc = "cwaf"
        if len(self.scenario.missions) <= 8 and fleet <= 4:
            sched = "bnb"
        elif len(self.scenario.missions) <= 140 and fleet <= 40:
            sched = "beam"
        elif len(self.scenario.missions) <= 900 and fleet <= 240:
            sched = "greedy_ls"
        else:
            sched = "greedy"
        infra = "bnb" if n <= 200 else "dp" if n <= 2_500 else "greedy"
        return Strategy(
            route_strategy=route,
            route_expansions=exp,
            route_cache_size=cache,
            allocation_strategy=alloc,
            scheduling_strategy=sched,
            infrastructure_strategy=infra,
            max_craft_candidates=10 if n <= 1_200 else 8 if n <= 15_000 else 6 if n <= 40_000 else 3,
            max_allocation_sinks=120 if n <= 1_200 else 80 if n <= 15_000 else 30,
            max_donors_per_sink=10 if n <= 1_200 else 4,
            max_infra_candidates=800 if n <= 1_200 else 500 if n <= 15_000 else 180,
            local_search=n <= 15_000,
            note="meta: size-aware portfolio",
        )

    # ------------------------------------------------------------------ update
    def choose(
        self,
        phase: str,
        budget: DeadlineBudget,
        now: float = 0.0,
        urgency: float = 0.0,
        event_impact: Optional[Any] = None,
        pending_jobs: int = 0,
    ) -> Strategy:
        s = Strategy(**self.strategy.as_dict())
        base = self._base_strategy()
        s.route_strategy = base.route_strategy
        s.route_expansions = base.route_expansions
        s.route_cache_size = base.route_cache_size
        s.allocation_strategy = base.allocation_strategy
        s.scheduling_strategy = base.scheduling_strategy
        s.infrastructure_strategy = base.infrastructure_strategy
        s.max_craft_candidates = base.max_craft_candidates
        s.max_allocation_sinks = base.max_allocation_sinks
        s.max_donors_per_sink = base.max_donors_per_sink
        s.max_infra_candidates = base.max_infra_candidates
        s.local_search = base.local_search
        pressure = budget.pressure()
        # Degrade search effort under budget pressure.
        if pressure > 0.55:
            s.route_expansions = max(1, int(s.route_expansions * 0.5))
            s.max_craft_candidates = max(2, s.max_craft_candidates - 2)
            s.local_search = False
            if pressure > 0.82 and s.route_strategy == "astar":
                s.route_strategy = "tree"
        # Urgent event: favour safer/faster route profiles, more candidate ships.
        if urgency > 0.75:
            s.max_craft_candidates = min(14, s.max_craft_candidates + 2)
        if event_impact is not None:
            affected = (
                len(getattr(event_impact, "affected_edges", ()))
                + len(getattr(event_impact, "affected_nodes", ()))
                + len(getattr(event_impact, "affected_crafts", ()))
            )
            if affected == 0 and getattr(event_impact, "new_missions", None):
                s.max_craft_candidates = min(14, s.max_craft_candidates + 2)
            s.note = f"{base.note}; event-scoped"
        # Pending-job pressure: use beam only when fleet/job ratio is favourable.
        if pending_jobs > 250 and s.scheduling_strategy in ("beam", "bnb"):
            s.scheduling_strategy = "greedy_ls"
        self.strategy = s
        self.decisions.append(
            {
                "phase": phase,
                "now": round(now, 3),
                "pressure": round(pressure, 3),
                "urgency": round(urgency, 3),
                "strategy": s.as_dict(),
            }
        )
        self.metrics.bump("meta_choice")
        return s

    def as_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.as_dict(),
            "decisions": self.decisions,
        }
