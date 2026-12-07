"""Dynamic event application and impact extraction.

Every event returns an :class:`EventImpact` that names exactly which graph
objects and decisions may be invalid.  The replanner consumes this set; it does
not rescan the whole galaxy.  This separation keeps event semantics independent
from optimization policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math
import random

from .graph import GalaxyGraph
from .metrics import Metrics
from .model import (
    Event,
    Mission,
    Planet,
    RESOURCE_INDEX,
    RESOURCES,
    Route,
    Scenario,
    Spacecraft,
    clamp,
    zero_vec,
)


@dataclass
class EventImpact:
    event: Event
    affected_edges: Set[int] = field(default_factory=set)
    affected_nodes: Set[int] = field(default_factory=set)
    affected_crafts: Set[str] = field(default_factory=set)
    new_missions: List[str] = field(default_factory=list)
    infrastructure_dirty: bool = False
    assignment_dirty: bool = False
    summary: str = ""
    severity: float = 1.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event.as_dict(),
            "affected_edges": sorted(self.affected_edges),
            "affected_nodes": sorted(self.affected_nodes),
            "affected_crafts": sorted(self.affected_crafts),
            "new_missions": list(self.new_missions),
            "infrastructure_dirty": self.infrastructure_dirty,
            "assignment_dirty": self.assignment_dirty,
            "summary": self.summary,
            "severity": self.severity,
        }


class EventEngine:
    def __init__(self, scenario: Scenario, graph: GalaxyGraph, metrics: Metrics, seed: int = 7) -> None:
        self.scenario = scenario
        self.graph = graph
        self.metrics = metrics
        self.rng = random.Random(seed)
        self._serial = 0

    # ------------------------------------------------------------------ helpers
    def _edge_from_target(self, target: Any) -> Optional[int]:
        if isinstance(target, int):
            if target in self.scenario.routes:
                return target
            return None
        if isinstance(target, dict):
            u = target.get("u", target.get("source"))
            v = target.get("v", target.get("target"))
            if u is not None and v is not None:
                for eid in self.graph.out_edges(int(u)):
                    route = self.scenario.routes[eid]
                    if route.v == int(v):
                        return eid
        return None

    def _planet_id(self, target: Any) -> Optional[int]:
        if isinstance(target, int) and target in self.scenario.planets:
            return target
        if isinstance(target, dict):
            pid = target.get("planet", target.get("id"))
            if pid in self.scenario.planets:
                return int(pid)
        return None

    def _new_mission(
        self,
        origin: int,
        destination: int,
        resource: str,
        amount: float,
        deadline: float,
        priority: float,
        importance: float,
        kind: str,
        now: float,
        required: Optional[Set[str]] = None,
    ) -> Mission:
        self._serial += 1
        mission = Mission(
            id=f"EV-{self._serial:05d}",
            origin=origin,
            destination=destination,
            resource=resource,
            amount=amount,
            deadline=deadline,
            priority=priority,
            importance=importance,
            required=set(required or ()),
            created_at=now,
            kind=kind,
        )
        self.scenario.missions.append(mission)
        return mission

    def _medical_donor(self, destination: int) -> int:
        target = self.scenario.planets[destination]
        ri = RESOURCE_INDEX["medicine"]
        candidates = list(self.scenario.planets.values())
        # Sampling bounded work on 100k-planet galaxies.
        if len(candidates) > 300:
            candidates = self.rng.sample(candidates, 300) + [target]
        best = None
        best_score = float("inf")
        for p in candidates:
            if not p.alive or p.id == destination:
                continue
            surplus = p.stock[ri] - p.consumption[ri] * p.reserve_days * 1.2
            if surplus <= 0:
                continue
            score = (p.x - target.x) ** 2 + (p.y - target.y) ** 2 - min(surplus, 500) * 2.0
            if score < best_score:
                best_score = score
                best = p.id
        if best is None:
            alive = [p.id for p in candidates if p.alive and p.id != destination]
            best = self.rng.choice(alive) if alive else destination
        return int(best)

    def _add_colony(self, target: Any, now: float) -> int:
        if isinstance(target, dict):
            x = float(target.get("x", self.rng.uniform(50, 950)))
            y = float(target.get("y", self.rng.uniform(50, 950)))
        else:
            x = self.rng.uniform(50, 950)
            y = self.rng.uniform(50, 950)
        new_id = len(self.scenario.planets)
        pop = self.rng.uniform(400, 8_000)
        stock = zero_vec()
        storage = zero_vec()
        production = zero_vec()
        consumption = zero_vec()
        for ri in range(len(RESOURCES)):
            consumption[ri] = pop * (0.0015 if ri in (0, 1) else 0.0002)
            production[ri] = consumption[ri] * self.rng.uniform(0.2, 1.4)
            stock[ri] = max(100.0, consumption[ri] * self.rng.uniform(10, 40))
            storage[ri] = max(1000.0, consumption[ri] * 150)
        planet = Planet(
            id=new_id,
            name=f"C-{new_id:06d}-NEW",
            x=clamp(x, 0, 1000),
            y=clamp(y, 0, 1000),
            kind="colony",
            population=pop,
            population_capacity=pop * 3.0,
            tech=self.rng.uniform(0.7, 1.8),
            defense=self.rng.uniform(1.0, 8.0),
            strategic=self.rng.uniform(0.2, 0.65),
            stock=stock,
            production=production,
            consumption=consumption,
            storage=storage,
            reserve_days=7.0,
        )
        self.graph.add_node(planet)
        # Connect to two nearby existing worlds using a bounded sample.
        existing = list(range(new_id))
        sample = self.rng.sample(existing, min(80, len(existing)))
        sample.sort(key=lambda pid: (self.scenario.planets[pid].x - x) ** 2 + (self.scenario.planets[pid].y - y) ** 2)
        next_eid = max(self.scenario.routes.keys(), default=-1) + 1
        for pid in sample[:2]:
            for u, v in ((new_id, pid), (pid, new_id)):
                distance = math.hypot(
                    self.scenario.planets[u].x - self.scenario.planets[v].x,
                    self.scenario.planets[u].y - self.scenario.planets[v].y,
                ) + 1.0
                route = Route(
                    id=next_eid,
                    u=u,
                    v=v,
                    distance=distance,
                    travel_time=distance / self.rng.uniform(80, 140),
                    fuel=distance * self.rng.uniform(0.07, 0.16),
                    risk=self.rng.uniform(0.004, 0.05),
                    capacity=self.rng.choice((300, 500, 800)),
                    reliability=self.rng.uniform(0.97, 0.999),
                    kind="emergency",
                )
                self.scenario.routes[next_eid] = route
                self.graph.add_route(route)
                next_eid += 1
        return new_id

    # -------------------------------------------------------------------- apply
    def apply(self, event: Event, now: float) -> EventImpact:
        impact = EventImpact(event=event, summary=event.type, severity=event.severity)
        self.metrics.events_handled += 1
        sev = clamp(float(event.severity), 0.0, 1.0)
        etype = event.type
        if etype in ("route_unavailable", "wormhole_collapse"):
            eid = self._edge_from_target(event.target)
            if eid is None:
                wormholes = [e for e, r in self.scenario.routes.items() if r.kind == "wormhole"]
                eid = self.rng.choice(wormholes) if wormholes else self.rng.choice(list(self.scenario.routes))
            self.graph.set_edge_available(eid, False)
            impact.affected_edges.add(eid)
            impact.assignment_dirty = True
            impact.summary = f"route {eid} unavailable ({event.type})"
        elif etype in ("pirate_blockade", "route_risk_increase"):
            eid = self._edge_from_target(event.target)
            if eid is None:
                eid = self.rng.choice(list(self.scenario.routes))
            route = self.scenario.routes[eid]
            route.risk = clamp(route.risk + 0.12 + 0.25 * sev, 0.0, 1.0)
            route.reliability = clamp(route.reliability - 0.02 - 0.05 * sev, 0.05, 1.0)
            if etype == "pirate_blockade":
                route.capacity = max(1.0, route.capacity * (1.0 - 0.45 * sev))
            self.graph.touch_edge(eid)
            impact.affected_edges.add(eid)
            impact.assignment_dirty = True
            impact.summary = f"route {eid} risk increased"
        elif etype in ("spacecraft_destroyed", "mechanical_failure"):
            cid = str(event.target) if event.target is not None else self.rng.choice(list(self.scenario.spacecraft))
            sc = self.scenario.spacecraft.get(cid)
            if sc is not None:
                if etype == "spacecraft_destroyed":
                    sc.alive = False
                    impact.summary = f"spacecraft {cid} destroyed"
                else:
                    sc.available_at = max(sc.available_at, now + 1.0 + 4.0 * sev)
                    sc.fuel *= max(0.05, 1.0 - 0.6 * sev)
                    sc.reliability = max(0.4, sc.reliability - 0.08 * sev)
                    impact.summary = f"spacecraft {cid} mechanical failure"
                impact.affected_crafts.add(cid)
                impact.assignment_dirty = True
        elif etype == "medical_emergency":
            pid = self._planet_id(event.target)
            if pid is None:
                pid = self.rng.randrange(len(self.scenario.planets))
            donor = self._medical_donor(pid)
            planet = self.scenario.planets[pid]
            amount = max(80.0, planet.population * 0.0015)
            deadline = now + max(1.0, 3.5 * (1.0 - 0.5 * sev))
            m = self._new_mission(
                donor, pid, "medicine", amount, deadline, 10.0, 1.0,
                "emergency", now, {"medical"},
            )
            impact.new_missions.append(m.id)
            impact.affected_nodes.add(pid)
            impact.infrastructure_dirty = True
            impact.assignment_dirty = True
            impact.summary = f"medical emergency on {pid}"
        elif etype == "production_drop":
            pid = self._planet_id(event.target)
            if pid is None:
                pid = self.rng.randrange(len(self.scenario.planets))
            res = str(event.payload.get("resource") or self.rng.choice(RESOURCES)).lower()
            if res not in RESOURCE_INDEX:
                res = "food"
            planet = self.scenario.planets[pid]
            ri = RESOURCE_INDEX[res]
            planet.production[ri] *= max(0.0, 1.0 - 0.6 * sev - 0.1)
            impact.affected_nodes.add(pid)
            impact.infrastructure_dirty = True
            impact.assignment_dirty = True
            impact.summary = f"production of {res} fell on {pid}"
        elif etype == "population_surge":
            pid = self._planet_id(event.target)
            if pid is None:
                pid = self.rng.randrange(len(self.scenario.planets))
            planet = self.scenario.planets[pid]
            planet.population *= 1.0 + 0.75 * sev
            planet.population_capacity = max(planet.population_capacity, planet.population * 1.2)
            impact.affected_nodes.add(pid)
            impact.infrastructure_dirty = True
            impact.assignment_dirty = True
            impact.summary = f"population surge on {pid}"
        elif etype == "resource_unavailable":
            pid = self._planet_id(event.target)
            if pid is None:
                pid = self.rng.randrange(len(self.scenario.planets))
            res = str(event.payload.get("resource") or self.rng.choice(RESOURCES)).lower()
            if res not in RESOURCE_INDEX:
                res = "materials"
            ri = RESOURCE_INDEX[res]
            planet = self.scenario.planets[pid]
            planet.production[ri] *= max(0.0, 1.0 - sev)
            impact.affected_nodes.add(pid)
            impact.infrastructure_dirty = True
            impact.assignment_dirty = True
            impact.summary = f"{res} production unavailable on {pid}"
        elif etype == "new_colony":
            pid = self._add_colony(event.target, now)
            impact.affected_nodes.add(pid)
            impact.infrastructure_dirty = True
            impact.assignment_dirty = True
            impact.summary = f"new colony {pid} discovered"
        elif etype == "high_priority_mission":
            if isinstance(event.target, dict):
                origin = int(event.target.get("origin", self.rng.randrange(len(self.scenario.planets))))
                dest = int(event.target.get("destination", self.rng.randrange(len(self.scenario.planets))))
            else:
                origin = self.rng.randrange(len(self.scenario.planets))
                dest = self.rng.randrange(len(self.scenario.planets))
            resource = str(event.payload.get("resource", "medicine")).lower()
            amount = float(event.payload.get("amount", 300.0))
            m = self._new_mission(
                origin, dest, resource, amount, now + 2.0 + 3.0 * (1.0 - sev),
                9.5, 0.95, "emergency", now, {"medical"} if resource == "medicine" else set(),
            )
            impact.new_missions.append(m.id)
            impact.affected_nodes.update((origin, dest))
            impact.assignment_dirty = True
            impact.summary = f"high-priority mission {m.id}"
        else:
            impact.summary = f"ignored unknown event {etype}"
        return impact
