"""Proactive shortage prediction.

For every (planet, resource) the predictor computes the projected stock at the
end of the planning horizon, the day on which the safety reserve is breached, the
size of the deficit, and a criticality score.  Scheduled in-transit deliveries are
credited so the same shortage is not ordered twice.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple
import math

from .metrics import Metrics
from .model import (
    Assignment,
    Config,
    Prediction,
    RESOURCE_IMPORTANCE,
    RESOURCES,
    RESOURCE_INDEX,
    Scenario,
)


class Predictor:
    def __init__(self, metrics: Metrics, config: Config) -> None:
        self.metrics = metrics
        self.config = config

    def predict(
        self,
        scenario: Scenario,
        now: float,
        horizon: float,
        assignments: Optional[Iterable[Assignment]] = None,
        min_deficit: float = 1.0,
    ) -> List[Prediction]:
        incoming: Dict[Tuple[int, int], float] = defaultdict(float)
        if assignments:
            for a in assignments:
                if a.status in ("planned", "in_transit") and a.arrival <= now + horizon:
                    idx = RESOURCE_INDEX[a.resource]
                    incoming[(a.destination, idx)] += a.cargo
        out: List[Prediction] = []
        with self.metrics.timer("prediction"):
            for pid in range(len(scenario.planets)):
                planet = scenario.planets.get(pid)
                if planet is None or not planet.alive:
                    continue
                for ri, res in enumerate(RESOURCES):
                    stock = planet.stock[ri]
                    prod = planet.production[ri]
                    cons = planet.consumption[ri]
                    if cons <= 0.0 and prod <= 0.0 and stock <= 0.0:
                        continue
                    reserve = cons * planet.reserve_days
                    # Uncertainty: production is taken at a 15th-percentile-like
                    # haircut when it is positive.  This is deterministic and
                    # cheap; the report explains the assumption.
                    prod_eff = prod * (0.85 if self.config.uncertainty else 1.0)
                    net = prod_eff - cons
                    projected = stock + net * horizon + incoming.get((pid, ri), 0.0)
                    deficit = max(0.0, reserve - projected)
                    if deficit < min_deficit:
                        continue
                    if net < -1.0e-9:
                        days = max(0.0, (stock - reserve) / (-net))
                    elif stock < reserve:
                        days = 0.0
                    else:
                        days = float("inf")
                    urgency = 1.0 / (1.0 + max(0.0, days) / 3.0)
                    size = min(4.0, 0.5 + deficit / max(1.0, cons * 3.0))
                    criticality = (
                        RESOURCE_IMPORTANCE.get(res, 0.5)
                        * (0.35 + 0.65 * planet.strategic)
                        * urgency
                        * size
                    )
                    confidence = 0.92 / (1.0 + 0.01 * math.sqrt(max(0.0, horizon)))
                    out.append(
                        Prediction(
                            planet_id=pid,
                            resource=res,
                            stock=stock,
                            net_rate=net,
                            reserve=reserve,
                            days_to_shortage=days,
                            deficit=deficit,
                            criticality=criticality,
                            horizon=horizon,
                            confidence=confidence,
                            in_transit=incoming.get((pid, ri), 0.0),
                        )
                    )
        out.sort(key=lambda p: (-p.criticality, p.days_to_shortage, p.planet_id))
        return out

    def predict_nodes(
        self,
        scenario: Scenario,
        node_ids: Iterable[int],
        now: float,
        horizon: float,
        assignments: Optional[Iterable[Assignment]] = None,
        min_deficit: float = 1.0,
    ) -> List[Prediction]:
        """Scoped prediction used by incremental replanning.

        Only the affected planets are swept.  This is the O(k*R) counterpart of
        the full O(V*R) predictor.
        """
        nodes = set(int(x) for x in node_ids)
        incoming: Dict[Tuple[int, int], float] = defaultdict(float)
        if assignments:
            for a in assignments:
                if a.destination in nodes and a.status in ("planned", "in_transit") and a.arrival <= now + horizon:
                    incoming[(a.destination, RESOURCE_INDEX[a.resource])] += a.cargo
        out: List[Prediction] = []
        with self.metrics.timer("prediction_scoped"):
            for pid in nodes:
                planet = scenario.planets.get(pid)
                if planet is None or not planet.alive:
                    continue
                for ri, res in enumerate(RESOURCES):
                    stock = planet.stock[ri]
                    prod = planet.production[ri]
                    cons = planet.consumption[ri]
                    if cons <= 0.0 and prod <= 0.0 and stock <= 0.0:
                        continue
                    reserve = cons * planet.reserve_days
                    prod_eff = prod * (0.85 if self.config.uncertainty else 1.0)
                    net = prod_eff - cons
                    projected = stock + net * horizon + incoming.get((pid, ri), 0.0)
                    deficit = max(0.0, reserve - projected)
                    if deficit < min_deficit:
                        continue
                    days = (
                        max(0.0, (stock - reserve) / (-net))
                        if net < -1.0e-9
                        else (0.0 if stock < reserve else float("inf"))
                    )
                    urgency = 1.0 / (1.0 + max(0.0, days) / 3.0)
                    size = min(4.0, 0.5 + deficit / max(1.0, cons * 3.0))
                    criticality = (
                        RESOURCE_IMPORTANCE.get(res, 0.5)
                        * (0.35 + 0.65 * planet.strategic)
                        * urgency
                        * size
                    )
                    out.append(
                        Prediction(
                            planet_id=pid,
                            resource=res,
                            stock=stock,
                            net_rate=net,
                            reserve=reserve,
                            days_to_shortage=days,
                            deficit=deficit,
                            criticality=criticality,
                            horizon=horizon,
                            confidence=0.92 / (1.0 + 0.01 * math.sqrt(max(0.0, horizon))),
                            in_transit=incoming.get((pid, ri), 0.0),
                        )
                    )
        out.sort(key=lambda p: (-p.criticality, p.days_to_shortage, p.planet_id))
        return out


def surplus_vector(scenario: Scenario, pid: int, horizon: float, safety_multiplier: float = 1.25) -> List[float]:
    """Resource quantities that a planet can export without hurting itself."""
    planet = scenario.planets[pid]
    out = [0.0] * len(RESOURCES)
    for ri in range(len(RESOURCES)):
        reserve = planet.consumption[ri] * planet.reserve_days
        projected = planet.stock[ri] + (planet.production[ri] - planet.consumption[ri]) * horizon
        out[ri] = max(0.0, projected - reserve * safety_multiplier)
    return out


def demand_vector(scenario: Scenario, pid: int, horizon: float) -> List[float]:
    planet = scenario.planets[pid]
    out = [0.0] * len(RESOURCES)
    for ri in range(len(RESOURCES)):
        reserve = planet.consumption[ri] * planet.reserve_days
        projected = planet.stock[ri] + (planet.production[ri] - planet.consumption[ri]) * horizon
        out[ri] = max(0.0, reserve - projected)
    return out
