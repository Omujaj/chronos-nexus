"""Discrete-time civilization simulation and evaluation harness.

The simulator executes the optimizer's assignments, samples travel-time noise and
route failures, applies production/consumption, dispatches builds, injects the
event stream, and calls the incremental replanner.  It is deterministic for a
given scenario + seed.
"""
from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math
import random
import time

from .events import Event, EventEngine, EventImpact
from .metrics import Metrics, peak_process_memory_mb
from .model import (
    Assignment,
    BuildDecision,
    Config,
    Mission,
    RESOURCE_INDEX,
    RESOURCES,
    Scenario,
)
from .optimizer import CivilizationOptimizer
from .scoring import score_simulation


class Simulator:
    def __init__(self, scenario: Scenario, config: Optional[Config] = None) -> None:
        self.scenario = scenario
        self.config = config or Config(horizon_days=scenario.horizon_days, seed=scenario.seed)
        self.rng = random.Random(self.config.seed * 31 + 17)
        self.optimizer = CivilizationOptimizer(scenario, self.config)
        self.metrics = self.optimizer.metrics
        self.event_engine = EventEngine(
            scenario, self.optimizer.graph, self.metrics, seed=self.config.seed + 101
        )
        self.assignment_map: Dict[str, Assignment] = {}
        self.in_flight: List[Tuple[float, int, str, bool]] = []
        self.flight_seq = 0
        self.build_queue: List[BuildDecision] = []
        self.build_seen: Set[str] = set()
        self.events_done = 0
        self.event_records: List[Dict[str, Any]] = []
        self.daily: List[Dict[str, Any]] = []
        self.new_colonies = 0
        self.total_distance = 0.0
        self.total_fuel = 0.0
        self.total_risk = 0.0
        self.transport_cost = 0.0
        self.delivered_amount = 0.0
        self.waste_amount = 0.0
        self.total_production = 0.0
        self.total_demand = 0.0
        self.met_demand = 0.0
        self.shortage_amount = 0.0
        self.builds_completed = 0
        self.research_builds = 0
        self.build_plan_count = 0
        self.dispatched = 0
        self.failures = 0
        self.arrival_waste = 0.0

    # ------------------------------------------------------------------ setup
    def _initial_snapshot(self) -> Dict[str, Any]:
        sc = self.scenario
        return {
            "population": sc.total_population(),
            "stock": sum(p.total_stock() for p in sc.planets.values() if p.alive),
            "tech": sc.average_tech(),
            "missions": len(sc.missions),
        }

    def _sync_plan(self) -> None:
        plan = self.optimizer.plan
        if plan is None:
            return
        new_ids = {a.id for a in plan.assignments}
        for aid, a in self.assignment_map.items():
            if a.status == "planned" and aid not in new_ids:
                a.status = "cancelled"
        for a in plan.assignments:
            self.assignment_map[a.id] = a
        self.build_plan_count = len(plan.infrastructure.decisions)
        for d in plan.infrastructure.decisions:
            if d.option.id not in self.build_seen:
                self.build_seen.add(d.option.id)
                self.build_queue.append(d)
        self._refresh_mission_map()

    # ----------------------------------------------------------------- events
    def _event_step(self, t: float) -> None:
        while self.events_done < len(self.scenario.events):
            ev = self.scenario.events[self.events_done]
            if ev.time > t + 1.0e-9:
                break
            self.events_done += 1
            impact = self.event_engine.apply(ev, ev.time)
            self.optimizer.handle_event(impact, t)
            self._sync_plan()
            if ev.type == "new_colony":
                self.new_colonies += 1
            rec = {
                "time": round(t, 3),
                "event_time": round(ev.time, 3),
                "type": ev.type,
                "summary": impact.summary,
                "severity": ev.severity,
                "affected_edges": len(impact.affected_edges),
                "affected_nodes": len(impact.affected_nodes),
                "affected_crafts": len(impact.affected_crafts),
                "new_missions": len(impact.new_missions),
                "replan": self.optimizer.plan.replans[-1] if self.optimizer.plan and self.optimizer.plan.replans else {},
            }
            self.event_records.append(rec)

    # -------------------------------------------------------------- dispatch
    def _fail(self, a: Assignment, reason: str) -> None:
        if a.status in ("delivered", "failed", "cancelled"):
            return
        a.status = "failed"
        a.note = reason
        m = self._mission(a.mission_id)
        if m is not None:
            m.failed_amount += a.cargo
            if m.delivered + m.failed_amount >= m.amount - 1.0e-6:
                m.status = "failed" if m.delivered <= 1.0e-6 else "partial"
        self.failures += 1

    def _mission(self, mid: str) -> Optional[Mission]:
        if not hasattr(self, "_mission_map"):
            self._mission_map = {m.id: m for m in self.scenario.missions}
        return self._mission_map.get(mid)

    def _refresh_mission_map(self) -> None:
        self._mission_map = {m.id: m for m in self.scenario.missions}

    def _dispatch(self, t: float) -> None:
        for a in list(self.assignment_map.values()):
            if a.status != "planned" or a.departure > t + 1.0e-9:
                continue
            craft = self.scenario.spacecraft.get(a.craft_id)
            if craft is None or not craft.alive:
                self._fail(a, "craft_unavailable")
                continue
            origin = self.scenario.planets.get(a.origin)
            dest = self.scenario.planets.get(a.destination)
            if origin is None or dest is None or not origin.alive or not dest.alive:
                self._fail(a, "endpoint_unavailable")
                continue
            if craft.available_at > a.departure + 1.0e-9:
                shift = craft.available_at - a.departure
                a.departure += shift
                a.arrival += shift
                a.note = (a.note + ";retimed").strip(";")
                if a.departure > t + 1.0e-9:
                    a.status = "planned"
                    continue
            need = a.fuel
            if craft.fuel + 1.0e-9 < need:
                topup = need - craft.fuel
                fuel_idx = RESOURCE_INDEX["fuel"]
                if origin.stock[fuel_idx] + 1.0e-9 < topup:
                    self._fail(a, "insufficient_fuel")
                    continue
                origin.stock[fuel_idx] -= topup
                craft.fuel += topup
            craft.fuel = max(0.0, craft.fuel - need)
            base_duration = max(0.05, a.arrival - a.departure)
            if self.config.uncertainty:
                mult = min(1.65, max(0.70, self.rng.lognormvariate(0.0, 0.11)))
            else:
                mult = 1.0
            actual_arrival = max(t, a.departure + base_duration * mult)
            failure = self.rng.random() < max(0.0, min(0.99, 1.0 - a.success_prob))
            a.status = "in_transit"
            a.actual_arrival = actual_arrival
            craft.available_at = actual_arrival
            craft.location = a.destination
            self.flight_seq += 1
            heappush(self.in_flight, (actual_arrival, self.flight_seq, a.id, failure))
            self.dispatched += 1
            self.total_distance += a.distance + a.deadhead_distance
            self.total_fuel += need
            self.total_risk += a.risk
            opcost = craft.operating_cost * max(0.01, a.time)
            a_cost = 0.01 * (a.distance + a.deadhead_distance) + 0.05 * need + opcost
            self.transport_cost += a_cost
            mission = self._mission(a.mission_id)
            if mission is not None and mission.status in ("pending", "assigned"):
                mission.status = "in_transit"

    # --------------------------------------------------------------- arrivals
    def _arrivals(self, t: float) -> None:
        while self.in_flight and self.in_flight[0][0] <= t + 1.0e-9:
            arrival, _seq, aid, failure = heappop(self.in_flight)
            a = self.assignment_map.get(aid)
            if a is None or a.status in ("cancelled", "failed", "delivered"):
                continue
            craft = self.scenario.spacecraft.get(a.craft_id)
            mission = self._mission(a.mission_id)
            if failure:
                a.status = "failed"
                a.note = "route_failure"
                if mission is not None:
                    mission.failed_amount += a.cargo
                    mission.status = "failed" if mission.delivered <= 1.0e-6 else "partial"
                self.failures += 1
                if craft is not None and self.rng.random() < 0.18:
                    craft.alive = False
                self.event_records.append(
                    {
                        "time": round(t, 3),
                        "event_time": round(t, 3),
                        "type": "mission_failure",
                        "summary": f"{a.mission_id} lost on route to {a.destination}",
                        "severity": a.risk,
                    }
                )
                continue
            dest = self.scenario.planets.get(a.destination)
            if dest is None or not dest.alive:
                self._fail(a, "destination_lost")
                continue
            ri = RESOURCE_INDEX[a.resource]
            space = max(0.0, dest.storage[ri] - dest.stock[ri])
            delivered = min(a.cargo, space)
            spilled = a.cargo - delivered
            dest.stock[ri] += delivered
            a.delivered_amount = delivered
            a.status = "delivered"
            self.delivered_amount += delivered
            self.waste_amount += spilled
            self.arrival_waste += spilled
            if mission is not None:
                mission.delivered += delivered
                mission.failed_amount += spilled
                secured = mission.delivered + mission.failed_amount
                if secured >= mission.amount - 1.0e-6:
                    mission.status = "complete" if mission.failed_amount <= 1.0e-6 else "partial"
                elif mission.status == "in_transit":
                    mission.status = "assigned"
            if craft is not None and craft.alive:
                craft.location = a.destination
                craft.available_at = max(craft.available_at, t)
                # Refuel from the destination's fuel stock when available.
                fuel_idx = RESOURCE_INDEX["fuel"]
                refuel = min(craft.fuel_capacity - craft.fuel, dest.stock[fuel_idx])
                if refuel > 0:
                    dest.stock[fuel_idx] -= refuel
                    craft.fuel += refuel

    # ---------------------------------------------------------------- builds
    def _apply_build(self, d: BuildDecision) -> None:
        planet = self.scenario.planets.get(d.option.planet_id)
        if planet is None or not planet.alive:
            d.status = "complete"
            return
        for key, val in d.option.impacts.items():
            if key.startswith("prod_"):
                name = key[5:]
                if name.endswith("_use"):
                    res = name[:-4]
                    idx = RESOURCE_INDEX.get(res)
                    if idx is not None:
                        planet.consumption[idx] += abs(val)
                else:
                    idx = RESOURCE_INDEX.get(name)
                    if idx is not None:
                        planet.production[idx] += val
            elif key.startswith("storage_"):
                res = key[8:]
                idx = RESOURCE_INDEX.get(res)
                if idx is not None:
                    planet.storage[idx] += val
            elif key == "tech":
                planet.tech += val
            elif key == "defense":
                planet.defense += val
            elif key == "strategic":
                planet.strategic = min(1.0, planet.strategic + val)
            elif key == "pop_capacity":
                planet.population_capacity += val
        d.status = "complete"
        self.builds_completed += 1
        if d.option.kind in ("research", "spaceport"):
            self.research_builds += 1
        self.event_records.append(
            {
                "time": round(self._t, 3),
                "event_time": round(self._t, 3),
                "type": "build_complete",
                "summary": f"completed {d.option.name}",
                "severity": 0.0,
            }
        )

    def _builds(self, t: float) -> None:
        for d in self.build_queue:
            if d.status == "complete":
                continue
            if d.finish <= t + 1.0e-9:
                self._apply_build(d)

    # ------------------------------------------------------------- economics
    def _daily_step(self, t: float, dt: float) -> None:
        self._t = t
        dead = []
        fuel_idx = RESOURCE_INDEX["fuel"]
        for pid, planet in self.scenario.planets.items():
            if not planet.alive:
                continue
            food_idx = RESOURCE_INDEX["food"]
            water_idx = RESOURCE_INDEX["water"]
            med_idx = RESOURCE_INDEX["medicine"]
            food_short = 0.0
            water_short = 0.0
            med_short = 0.0
            for ri in range(len(RESOURCES)):
                prod = planet.production[ri] * dt
                self.total_production += prod
                if prod > 0:
                    planet.stock[ri] += prod
                    if planet.stock[ri] > planet.storage[ri]:
                        overflow = planet.stock[ri] - planet.storage[ri]
                        planet.stock[ri] = planet.storage[ri]
                        self.waste_amount += overflow
                demand = planet.consumption[ri] * dt
                if demand <= 0:
                    continue
                met = min(planet.stock[ri], demand)
                planet.stock[ri] -= met
                short = demand - met
                self.total_demand += demand
                self.met_demand += met
                self.shortage_amount += short
                if demand > 0:
                    ratio = short / demand
                    if ri == food_idx:
                        food_short = ratio
                    elif ri == water_idx:
                        water_short = ratio
                    elif ri == med_idx:
                        med_short = ratio
            deaths = planet.population * (
                0.0045 * food_short + 0.0035 * water_short + 0.0015 * med_short
            ) * dt
            deaths = min(deaths, planet.population * 0.01 * dt)
            planet.population = max(0.0, planet.population - deaths)
            if food_short < 0.02 and water_short < 0.02 and planet.population < planet.population_capacity:
                planet.population *= 1.0 + 0.00035 * dt
            if planet.population < 1.0:
                planet.alive = False
                dead.append(pid)
        # Remove dead worlds from future optimisation implicitly through alive flags.

    # -------------------------------------------------------------- periodic
    def _periodic(self, t: float) -> None:
        if self.config.replan_interval <= 0:
            return
        self.optimizer.periodic(t, limit=5)
        self._sync_plan()
        rec = self.optimizer.plan.replans[-1] if self.optimizer.plan and self.optimizer.plan.replans else {}
        self.event_records.append(
            {
                "time": round(t, 3),
                "event_time": round(t, 3),
                "type": "proactive_refresh",
                "summary": "rolling-horizon shortage refresh",
                "new_missions": rec.get("new_missions", 0),
                "replan": rec,
                "severity": 0.0,
            }
        )

    # ------------------------------------------------------------------- run
    def run(self) -> Dict[str, Any]:
        wall0 = time.perf_counter()
        initial_memory = peak_process_memory_mb()
        initial = self._initial_snapshot()
        plan = self.optimizer.full_plan(0.0)
        self._refresh_mission_map()
        self._sync_plan()
        self._t = 0.0
        self._dispatch(0.0)
        horizon = int(math.ceil(self.scenario.horizon_days))
        next_periodic = self.config.replan_interval if self.config.replan_interval > 0 else float("inf")
        prev_t = 0.0
        for day in range(1, horizon + 1):
            t = float(min(day, self.scenario.horizon_days))
            self._event_step(t)
            self._dispatch(t)
            self._daily_step(t, max(0.0, t - prev_t))
            self._arrivals(t)
            self._builds(t)
            if t >= next_periodic and t < self.scenario.horizon_days - 0.5:
                self._periodic(t)
                next_periodic += max(1.0, self.config.replan_interval)
            self.daily.append(
                {
                    "day": round(t, 2),
                    "population": round(self.scenario.total_population(), 2),
                    "stock": round(
                        sum(p.total_stock() for p in self.scenario.planets.values() if p.alive), 2
                    ),
                    "delivered": round(self.delivered_amount, 2),
                    "shortage": round(self.shortage_amount, 2),
                    "completed_missions": sum(
                        1 for m in self.scenario.missions if m.status == "complete"
                    ),
                    "active_craft": sum(1 for s in self.scenario.spacecraft.values() if s.alive),
                    "events": self.events_done,
                }
            )
            prev_t = t
        # Flush builds and events that fall exactly at the horizon.
        self._builds(self.scenario.horizon_days + 1.0e-9)
        self._arrivals(self.scenario.horizon_days + 1.0e-9)
        self._refresh_mission_map()
        metrics = self.metrics
        metrics.total_seconds = time.perf_counter() - wall0
        metrics.peak_memory_mb = max(initial_memory, peak_process_memory_mb())
        final_pop = self.scenario.total_population()
        final_stock = sum(p.total_stock() for p in self.scenario.planets.values() if p.alive)
        final_tech = self.scenario.average_tech()
        completed = 0
        failed = 0
        weighted_success = 0.0
        weighted_total = 0.0
        delivered_by_resource: Dict[str, float] = defaultdict(float)
        for m in self.scenario.missions:
            weight = (0.5 + m.priority) * m.importance
            weighted_total += weight
            ratio = 0.0 if m.amount <= 0 else min(1.0, m.delivered / m.amount)
            weighted_success += weight * ratio
            if m.delivered >= m.amount - 1.0e-6:
                completed += 1
            elif m.status in ("failed", "partial") or m.delivered + m.failed_amount >= m.amount - 1.0e-6:
                failed += 1
            else:
                failed += 0  # still pending at horizon; reported separately
            delivered_by_resource[m.resource] += m.delivered
        pending = sum(
            1 for m in self.scenario.missions
            if m.status not in ("complete", "failed", "partial")
        )
        total_assignments = sum(1 for a in self.assignment_map.values() if a.status != "cancelled")
        sim = {
            "initial_population": round(initial["population"], 2),
            "final_population": round(final_pop, 2),
            "initial_stock": round(initial["stock"], 2),
            "final_stock": round(final_stock, 2),
            "initial_tech": round(initial["tech"], 4),
            "final_tech": round(final_tech, 4),
            "total_demand": round(self.total_demand, 2),
            "met_demand": round(self.met_demand, 2),
            "shortage_amount": round(self.shortage_amount, 2),
            "delivered_amount": round(self.delivered_amount, 2),
            "delivered_by_resource": {k: round(v, 2) for k, v in delivered_by_resource.items()},
            "waste_amount": round(self.waste_amount, 2),
            "total_production": round(self.total_production, 2),
            "missions_completed": completed,
            "missions_failed": failed,
            "missions_pending": pending,
            "missions_total": len(self.scenario.missions),
            "weighted_mission_success": round(weighted_success, 3),
            "weighted_mission_total": round(weighted_total, 3),
            "assignments": total_assignments,
            "dispatched": self.dispatched,
            "route_failures": self.failures,
            "total_distance": round(self.total_distance, 2),
            "total_fuel": round(self.total_fuel, 2),
            "total_risk": round(self.total_risk, 5),
            "transport_cost": round(self.transport_cost, 2),
            "builds_completed": self.builds_completed,
            "research_builds": self.research_builds,
            "build_plan": list(range(self.build_plan_count)),
            "new_colonies": self.new_colonies,
            "events_handled": self.metrics.events_handled,
            "log_entries": len(self.event_records),
            "peak_memory_mb": round(metrics.peak_memory_mb, 2),
            "execution_seconds": round(metrics.total_seconds, 3),
        }
        sim["score"] = score_simulation(
            sim, self.scenario, initial, self.config, metrics
        )
        # Serialisable plan snapshot.  Paths can be suppressed for huge outputs by
        # the caller through write_result().
        result = {
            "scenario": self.scenario.summary(),
            "config": self.config.as_dict(),
            "strategy": self.optimizer.strategy.as_dict(),
            "meta": self.optimizer.meta.as_dict(),
            "plan": self.optimizer.plan.as_dict(include_paths=self.config.write_paths),
            "simulation": sim,
            "events": self.event_records,
            "timeline": self.daily,
            "statistics": metrics.as_dict(len(self.scenario.planets)),
            "route_cache": self.optimizer.planner.cache_stats(),
            "graph": self.optimizer.graph.stats(),
            "planet_snapshot": self._planet_snapshot(),
        }
        return result

    def _planet_snapshot(self, limit: int = 200) -> List[Dict[str, Any]]:
        planets = sorted(
            (p for p in self.scenario.planets.values() if p.alive),
            key=lambda p: -p.strategic,
        )[:limit]
        return [
            {
                "id": p.id,
                "name": p.name,
                "x": round(p.x, 2),
                "y": round(p.y, 2),
                "population": round(p.population, 1),
                "tech": round(p.tech, 3),
                "defense": round(p.defense, 2),
                "strategic": round(p.strategic, 3),
                "stock_total": round(p.total_stock(), 1),
            }
            for p in planets
        ]


def run_simulation(scenario: Scenario, config: Optional[Config] = None) -> Dict[str, Any]:
    return Simulator(scenario, config).run()
