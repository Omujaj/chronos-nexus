"""Integrated optimizer and incremental replanner.

The initial plan is a full pipeline:

    predict -> allocate -> generate proactive missions -> schedule -> build

An event enters through :class:`chronos.events.EventImpact`.  The replanner:
1. invalidates cached routes that contain affected edges/nodes;
2. fails or releases only assignments that depend on the impact;
3. freezes every unaffected in-flight or planned assignment;
4. reschedules only missions whose cargo is no longer covered;
5. refreshes predictions/infrastructure only when the event changes them.

A full rebuild is deliberately used only when the impacted fraction exceeds the
meta-controller threshold or the graph grew by a node insertion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math
import time

from .allocation import AllocationEngine, AllocationResult
from .events import EventImpact
from .graph import GalaxyGraph
from .infrastructure import InfrastructurePlanner, InfrastructureResult
from .meta import MetaController, Strategy
from .metrics import DeadlineBudget, Metrics
from .model import (
    Assignment,
    Config,
    Event,
    FacilityOption,
    Mission,
    RESOURCE_IMPORTANCE,
    RESOURCE_INDEX,
    Scenario,
)
from .prediction import Predictor
from .routing import RoutePlanner
from .scheduling import ScheduleResult, Scheduler


@dataclass
class Plan:
    version: int
    now: float
    assignments: List[Assignment]
    predictions: List[Any]
    allocation: AllocationResult
    infrastructure: InfrastructureResult
    schedule: ScheduleResult
    strategy: Strategy
    replans: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0
    algorithm_log: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self, include_paths: bool = True, max_predictions: int = 200) -> Dict[str, Any]:
        return {
            "version": self.version,
            "now": round(self.now, 3),
            "created_at": round(self.created_at, 4),
            "assignments": [a.as_dict(include_path=include_paths) for a in self.assignments],
            "predictions": [p.as_dict() for p in self.predictions[:max_predictions]],
            "prediction_count": len(self.predictions),
            "allocation": self.allocation.as_dict(),
            "infrastructure": self.infrastructure.as_dict(),
            "schedule": self.schedule.as_dict(),
            "strategy": self.strategy.as_dict(),
            "replans": self.replans,
            "algorithm_log": self.algorithm_log,
        }


class CivilizationOptimizer:
    def __init__(
        self,
        scenario: Scenario,
        config: Optional[Config] = None,
        graph: Optional[GalaxyGraph] = None,
        budget: Optional[DeadlineBudget] = None,
    ) -> None:
        self.config = config or Config(horizon_days=scenario.horizon_days, seed=scenario.seed)
        self.scenario = scenario
        self.metrics = Metrics()
        self.graph = graph or GalaxyGraph(scenario)
        self.budget = budget or DeadlineBudget(self.config.budget_ms)
        self.meta = MetaController(self.config, self.metrics, scenario)
        self.strategy = self.meta.strategy
        self._configure(self.strategy)
        self.planner = RoutePlanner(
            self.graph, self.metrics, self.config, cache_size=self.strategy.route_cache_size
        )
        self.predictor = Predictor(self.metrics, self.config)
        self.allocator = AllocationEngine(scenario, self.graph, self.planner, self.metrics, self.config)
        self.scheduler = Scheduler(scenario, self.graph, self.planner, self.metrics, self.config)
        self.infrastructure = InfrastructurePlanner(self.metrics, self.config)
        self.plan: Optional[Plan] = None
        self._version = 0
        self._proactive_keys: Set[Tuple[int, str]] = set()
        self._proactive_count = 0
        self._committed_options: List[FacilityOption] = []
        self._remaining_budget = scenario.budget
        self._last_replan_scope: Dict[str, Any] = {}
        self._last_allocation_at = -1.0e9
        self._infra_result = InfrastructureResult()
        self._initial_graph_edges = len(scenario.routes)
        self._initial_graph_nodes = len(scenario.planets)

    # ------------------------------------------------------------------ config
    def _configure(self, strategy: Strategy) -> None:
        self.strategy = strategy
        self.config.max_route_expansions = strategy.route_expansions
        if hasattr(self, "planner"):
            self.planner.config.max_route_expansions = strategy.route_expansions
            self.planner.set_capacity(strategy.route_cache_size)

    # ------------------------------------------------------------------- boot
    def full_plan(self, now: float = 0.0, create_proactive: bool = True) -> Plan:
        t0 = time.perf_counter()
        strategy = self.meta.choose(
            "bootstrap",
            self.budget,
            now=now,
            urgency=0.0,
            pending_jobs=len(self.scenario.missions),
        )
        self._configure(strategy)
        with self.metrics.timer("bootstrap_full"):
            predictions = self.predictor.predict(self.scenario, now, self.scenario.horizon_days)
            allocation = self.allocator.allocate(
                predictions,
                now,
                self.scenario.horizon_days,
                strategy=strategy.allocation_strategy,
                max_sinks=strategy.max_allocation_sinks,
                max_donors_per_sink=strategy.max_donors_per_sink,
                route_strategy=strategy.route_strategy,
            )
            proactive = self._create_proactive_missions(
                predictions, allocation, now, self.config.proactive_limit
            ) if create_proactive else []
            schedule = self.scheduler.schedule(
                [m for m in self.scenario.missions if m.status not in ("complete", "failed")],
                now,
                fixed=[],
                strategy=strategy.scheduling_strategy,
                route_strategy=strategy.route_strategy,
                route_limit=strategy.route_expansions,
                local_search=strategy.local_search,
                max_craft_candidates=strategy.max_craft_candidates,
                budget=DeadlineBudget(max(1_000.0, self.budget.remaining_ms() * 0.68)),
            )
            infra = self.infrastructure.plan(
                self.scenario,
                predictions,
                now,
                self.scenario.budget,
                strategy=strategy.infrastructure_strategy,
                max_candidates=strategy.max_infra_candidates,
            )
        self._infra_result = infra
        self._last_allocation_at = now
        self._committed_options = [d.option for d in infra.decisions]
        self._remaining_budget = max(0.0, self.scenario.budget - infra.total_cost)
        self._mark_assigned(schedule.assignments)
        self._version += 1
        self.plan = Plan(
            version=self._version,
            now=now,
            assignments=schedule.assignments,
            predictions=predictions,
            allocation=allocation,
            infrastructure=infra,
            schedule=schedule,
            strategy=strategy,
            algorithm_log=[
                {"phase": "bootstrap", "elapsed": round(time.perf_counter() - t0, 4),
                 "proactive_missions": len(proactive)},
            ],
            created_at=time.perf_counter() - t0,
        )
        return self.plan

    # --------------------------------------------------------------- periodic
    def periodic(self, now: float, limit: int = 8) -> Plan:
        """Rolling-horizon proactive refresh without discarding valid work."""
        if self.plan is None:
            return self.full_plan(now)
        t0 = time.perf_counter()
        strategy = self.meta.choose(
            "periodic", self.budget, now=now, urgency=0.2,
            pending_jobs=len(self.scenario.missions),
        )
        self._configure(strategy)
        with self.metrics.timer("periodic_replan"):
            fixed = [
                a for a in self.plan.assignments
                if a.status in ("planned", "in_transit")
            ]
            predictions = self.predictor.predict(
                self.scenario, now, self.scenario.horizon_days, self.plan.assignments
            )
            allocation = self.allocator.allocate(
                predictions, now, self.scenario.horizon_days,
                strategy=strategy.allocation_strategy,
                max_sinks=strategy.max_allocation_sinks,
                max_donors_per_sink=strategy.max_donors_per_sink,
                route_strategy=strategy.route_strategy,
            )
            self._last_allocation_at = now
            new_missions = self._create_proactive_missions(predictions, allocation, now, limit)
            if new_missions:
                schedule = self.scheduler.schedule(
                    new_missions,
                    now,
                    fixed=fixed,
                    strategy=strategy.scheduling_strategy,
                    route_strategy=strategy.route_strategy,
                    route_limit=strategy.route_expansions,
                    local_search=strategy.local_search,
                    max_craft_candidates=strategy.max_craft_candidates,
                    budget=DeadlineBudget(max(1_000.0, self.budget.remaining_ms() * 0.68)),
                )
                assignments = self.plan.assignments + schedule.assignments
                self._mark_assigned(schedule.assignments)
            else:
                schedule = self.plan.schedule
                assignments = self.plan.assignments
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_replan(
            elapsed_ms, mode="periodic", new_missions=len(new_missions),
            preserved=len(fixed), event="periodic",
        )
        self._version += 1
        record = {
            "version": self._version,
            "time": round(now, 3),
            "event": "periodic",
            "type": "rolling_horizon",
            "mode": "periodic",
            "preserved_assignments": len(fixed),
            "new_missions": len(new_missions),
            "recomputed_missions": len(new_missions),
            "elapsed_ms": round(elapsed_ms, 3),
        }
        self.plan = Plan(
            version=self._version,
            now=now,
            assignments=assignments,
            predictions=predictions,
            allocation=allocation,
            infrastructure=self._infra_result,
            schedule=schedule,
            strategy=strategy,
            replans=self.plan.replans + [record],
            created_at=self.plan.created_at,
            algorithm_log=self.plan.algorithm_log + [
                {"phase": "periodic", "new_missions": len(new_missions),
                 "elapsed": round(elapsed_ms / 1000.0, 4)}
            ],
        )
        return self.plan

    # ------------------------------------------------------------- proactive
    def _create_proactive_missions(
        self,
        predictions,
        allocation: AllocationResult,
        now: float,
        limit: int,
    ) -> List[Mission]:
        if limit <= 0:
            return []
        pred_map = {(p.planet_id, p.resource): p for p in predictions}
        flows = sorted(allocation.flows, key=lambda f: -f.criticality)
        created: List[Mission] = []
        for flow in flows:
            key = (flow.destination, flow.resource)
            if key in self._proactive_keys:
                continue
            if flow.amount < 5.0:
                continue
            self._proactive_keys.add(key)
            pred = pred_map.get(key)
            days = pred.days_to_shortage if pred is not None else self.scenario.horizon_days * 0.5
            if not math.isfinite(days):
                days = self.scenario.horizon_days * 0.5
            deadline = now + max(0.75, min(self.scenario.horizon_days * 0.85, days * 0.8))
            amount = min(600.0, flow.amount)
            self._proactive_count += 1
            mission = Mission(
                id=f"PR-{self._proactive_count:05d}",
                origin=flow.source,
                destination=flow.destination,
                resource=flow.resource,
                amount=amount,
                deadline=deadline,
                priority=7.5 if flow.resource != "medicine" else 9.0,
                importance=max(0.5, min(1.0, flow.criticality)),
                required={"medical"} if flow.resource == "medicine" else set(),
                created_at=now,
                kind="proactive",
            )
            self.scenario.missions.append(mission)
            created.append(mission)
            if len(created) >= limit:
                break
        return created

    # ------------------------------------------------------------------ status
    def _mark_assigned(self, assignments: Sequence[Assignment]) -> None:
        ids = {a.mission_id for a in assignments}
        for m in self.scenario.missions:
            if m.id in ids and m.status in ("pending",):
                m.status = "assigned"

    def _mission(self, mission_id: str) -> Optional[Mission]:
        for m in self.scenario.missions:
            if m.id == mission_id:
                return m
        return None

    def _fail_assignment(self, a: Assignment, reason: str) -> None:
        if a.status in ("delivered", "failed", "cancelled"):
            return
        a.status = "failed"
        m = self._mission(a.mission_id)
        if m is not None:
            m.failed_amount += a.cargo
            remaining = m.amount - m.delivered - m.failed_amount
            if remaining <= 1.0e-6:
                m.status = "failed" if m.delivered <= 1.0e-6 else "partial"
            a.note = reason

    # ----------------------------------------------------------------- public
    def handle_event(self, impact: EventImpact, now: float) -> Plan:
        t0 = time.perf_counter()
        urgency = 1.0 if impact.new_missions else min(1.0, len(impact.affected_edges) / 2.0)
        strategy = self.meta.choose(
            "replan",
            self.budget,
            now=now,
            urgency=urgency,
            event_impact=impact,
            pending_jobs=len(self.scenario.missions),
        )
        if len(self.scenario.planets) != self._initial_graph_nodes:
            self.planner.sync_graph()
            self.predictor = Predictor(self.metrics, self.config)
            self._initial_graph_nodes = len(self.scenario.planets)
        self._configure(strategy)
        if self.plan is None:
            return self.full_plan(now)
        with self.metrics.timer("replan_total"):
            invalidated = 0
            for eid in impact.affected_edges:
                invalidated += self.planner.invalidate_edge(eid)
            for node in impact.affected_nodes:
                invalidated += self.planner.invalidate_node(node)
            # Craft loss: fail cargo that cannot continue.
            for a in list(self.plan.assignments):
                if a.craft_id in impact.affected_crafts and a.status in ("in_transit",):
                    self._fail_assignment(a, "craft_lost_in_transit")
            pending_before = [
                a for a in self.plan.assignments if a.status == "planned"
            ]
            invalid_pending: List[Assignment] = []
            preserved_pending: List[Assignment] = []
            for a in pending_before:
                if self._invalid_assignment(a, impact):
                    invalid_pending.append(a)
                else:
                    preserved_pending.append(a)
            in_transit = [
                a for a in self.plan.assignments if a.status == "in_transit"
            ]
            impacted_ids: Set[str] = {a.mission_id for a in invalid_pending}
            impacted_ids.update(impact.new_missions)
            # A destroyed/delayed craft also releases planned cargo.
            for cid in impact.affected_crafts:
                impacted_ids.update(
                    a.mission_id for a in pending_before
                    if a.craft_id == cid
                )
            pending_count = max(1, len(pending_before))
            affected_fraction = len(invalid_pending) / pending_count
            full = affected_fraction >= strategy.replan_full_threshold
            if full:
                fixed = in_transit
                impacted_ids = {
                    m.id for m in self.scenario.missions
                    if m.status not in ("complete", "failed")
                }
                invalidated_assignments = len(self.plan.assignments) - len(in_transit)
            else:
                fixed = in_transit + preserved_pending
                invalidated_assignments = len(invalid_pending)
            missions_to_schedule = [
                m for m in self.scenario.missions
                if m.id in impacted_ids and m.status not in ("complete", "failed")
            ]
            # Newly created missions are appended to the scenario and need the
            # same treatment even if their id was not in the old plan.
            if not missions_to_schedule and impact.new_missions:
                missions_to_schedule = [
                    m for m in self.scenario.missions
                    if m.id in impact.new_missions and m.status not in ("complete", "failed")
                ]
            schedule = self.scheduler.schedule(
                missions_to_schedule,
                now,
                fixed=fixed,
                strategy=strategy.scheduling_strategy,
                route_strategy=strategy.route_strategy,
                route_limit=strategy.route_expansions,
                local_search=strategy.local_search,
                max_craft_candidates=strategy.max_craft_candidates,
                budget=DeadlineBudget(max(1_000.0, self.budget.remaining_ms() * 0.68)),
            )
            # Discard superseded pending assignments, keep fixed + new.
            kept_existing = [
                a for a in self.plan.assignments
                if a.status in ("in_transit", "delivered")
                or (not full and a not in invalid_pending and a.status == "planned")
            ]
            # Avoid double-booking: an assignment may have been fixed and also
            # appear in schedule.assignments only if the scheduler was asked to
            # reschedule it; it was not, so the union is disjoint.
            assignments = kept_existing + schedule.assignments
            # Refresh prediction/allocation on a full replan or when resources
            # changed.  On small scoped events we retain unaffected predictions.
            if full:
                predictions = self.predictor.predict(
                    self.scenario, now, self.scenario.horizon_days, assignments
                )
            elif impact.affected_nodes:
                predictions = self._patch_predictions(
                    self.plan.predictions, impact.affected_nodes, assignments, now
                )
            else:
                # Route-only events do not change production or demand.  Keeping
                # the cached forecast avoids a redundant O(V*R) sweep.
                predictions = self.plan.predictions
            allocation = self.plan.allocation
            if full or impact.new_missions or (now - self._last_allocation_at) >= 5.0:
                allocation = self.allocator.allocate(
                    predictions,
                    now,
                    self.scenario.horizon_days,
                    strategy=strategy.allocation_strategy,
                    max_sinks=strategy.max_allocation_sinks,
                    max_donors_per_sink=strategy.max_donors_per_sink,
                    route_strategy=strategy.route_strategy,
                )
                self._last_allocation_at = now
            infra = self.plan.infrastructure
            if impact.infrastructure_dirty and self._remaining_budget > 5.0:
                infra = self._replan_infrastructure(predictions, now, strategy)
            self._mark_assigned(schedule.assignments)
            self._version += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            record = {
                "version": self._version,
                "time": round(now, 3),
                "event": impact.event.id,
                "type": impact.event.type,
                "mode": "full" if full else "incremental",
                "affected_fraction": round(affected_fraction, 4),
                "affected_edges": len(impact.affected_edges),
                "affected_nodes": len(impact.affected_nodes),
                "affected_crafts": len(impact.affected_crafts),
                "invalidated_assignments": invalidated_assignments,
                "preserved_assignments": len(fixed),
                "recomputed_missions": len(missions_to_schedule),
                "new_missions": len(impact.new_missions),
                "route_cache_invalidations": invalidated,
                "elapsed_ms": round(elapsed_ms, 3),
            }
            self.metrics.record_replan(
                elapsed_ms,
                mode=record["mode"],
                invalidated=invalidated_assignments,
                preserved=len(fixed),
                recomputed_missions=len(missions_to_schedule),
                event=impact.event.type,
            )
            self.plan = Plan(
                version=self._version,
                now=now,
                assignments=assignments,
                predictions=predictions,
                allocation=allocation,
                infrastructure=infra,
                schedule=schedule,
                strategy=strategy,
                replans=(self.plan.replans if self.plan else []) + [record],
                created_at=self.plan.created_at if self.plan else 0.0,
                algorithm_log=(self.plan.algorithm_log if self.plan else []) + [
                    {
                        "phase": "replan",
                        "mode": record["mode"],
                        "event": impact.event.type,
                        "elapsed": round(elapsed_ms / 1000.0, 4),
                    }
                ],
            )
        return self.plan

    # ------------------------------------------------------------------ helpers
    def _invalid_assignment(self, a: Assignment, impact: EventImpact) -> bool:
        if a.status != "planned":
            return False
        if a.craft_id in impact.affected_crafts:
            return True
        if impact.affected_edges and any(e in impact.affected_edges for e in a.path_edges):
            return True
        for node in impact.affected_nodes:
            if node in (a.origin, a.destination):
                planet = self.scenario.planets.get(node)
                if planet is None or not planet.alive:
                    return True
        return False

    def _patch_predictions(
        self,
        old,
        affected_nodes: Set[int],
        assignments: Sequence[Assignment],
        now: float,
    ):
        """Cheap scoped refresh: keep unaffected predictions, recompute touched worlds.

        The simulation's daily production/consumption changes every stock, but a
        replan is triggered by an event; re-running a full O(V*R) sweep for one
        blocked lane would defeat the point of incremental planning.  The next
        scheduled full refresh (or the infrastructure event path) corrects drift.
        """
        if not affected_nodes:
            return old
        fresh = self.predictor.predict_nodes(
            self.scenario, affected_nodes, now, self.scenario.horizon_days, assignments
        )
        out = [p for p in old if p.planet_id not in affected_nodes]
        out.extend(fresh)
        out.sort(key=lambda p: (-p.criticality, p.days_to_shortage, p.planet_id))
        return out

    def _replan_infrastructure(self, predictions, now: float, strategy: Strategy) -> InfrastructureResult:
        committed_ids = {o.id for o in self._committed_options}
        result = self.infrastructure.plan(
            self.scenario,
            predictions,
            now,
            self._remaining_budget,
            strategy=strategy.infrastructure_strategy,
            max_candidates=strategy.max_infra_candidates,
        )
        new_decisions = [d for d in result.decisions if d.option.id not in committed_ids]
        if not new_decisions:
            return self._infra_result
        for d in new_decisions:
            committed_ids.add(d.option.id)
            self._committed_options.append(d.option)
            self._remaining_budget -= d.option.cost
        combined = InfrastructureResult(
            decisions=self._infra_result.decisions + new_decisions,
            total_cost=self._infra_result.total_cost + sum(d.option.cost for d in new_decisions),
            total_value=self._infra_result.total_value + sum(d.option.value for d in new_decisions),
            algorithm=self._infra_result.algorithm,
            states=self._infra_result.states + result.states,
            candidates=self._infra_result.candidates + result.candidates,
            upper_bound=self._infra_result.upper_bound + result.upper_bound,
            optimality_gap=result.optimality_gap,
        )
        self._infra_result = combined
        return combined
