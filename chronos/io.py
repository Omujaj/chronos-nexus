"""Scenario JSON I/O with tolerant field aliases.

The canonical schema is documented in README.md.  Loaders accept dictionaries or
vectors for resource fields and common aliases from the problem statement
(``cargo_type``, ``cargo_amount``, ``required_capabilities``, ...).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import gzip
import json
import os
import tempfile

from .model import (
    Config,
    Event,
    Mission,
    Planet,
    RESOURCES,
    Route,
    Scenario,
    Spacecraft,
    vec_from,
)


def _open_text(path: Path, mode: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with _open_text(p, "r") as fh:
        return json.load(fh)


def write_json(path: str | Path, data: Any, indent: Optional[int] = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if str(p).endswith(".gz"):
        tmp_gz = p.with_name(p.name + ".tmp")
        try:
            with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
                json.dump(data, fh, indent=indent, separators=(",", ":") if indent is None else None)
                fh.write("\n")
            os.replace(tmp_gz, p)
        finally:
            if os.path.exists(tmp_gz):
                try:
                    os.remove(tmp_gz)
                except OSError:
                    pass
        return
    fd, tmp = tempfile.mkstemp(prefix=".chronos-", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=indent, separators=(",", ":") if indent is None else None)
            fh.write("\n")
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def scenario_from_dict(data: Dict[str, Any], default_seed: int = 2026) -> Scenario:
    planets_raw = data.get("planets", data.get("nodes", []))
    routes_raw = data.get("routes", data.get("edges", []))
    crafts_raw = data.get("spacecraft", data.get("ships", []))
    missions_raw = data.get("missions", [])
    events_raw = data.get("events", [])

    # Normalise planet ids to 0..n-1 and remember the mapping.
    old_ids = [p.get("id", i) for i, p in enumerate(planets_raw)]
    mapping = {old: i for i, old in enumerate(old_ids)}
    planets: Dict[int, Planet] = {}
    for i, raw in enumerate(planets_raw):
        pid = i
        stock = raw.get("stock", raw.get("resources", {}))
        production = raw.get("production", raw.get("production_rate", {}))
        consumption = raw.get("consumption", raw.get("consumption_rate", {}))
        storage = raw.get("storage", raw.get("storage_capacity", {}))
        if isinstance(storage, (int, float)):
            storage = {r: float(storage) for r in RESOURCES}
        planet = Planet(
            id=pid,
            name=str(raw.get("name", f"P-{pid:05d}")),
            x=float(raw.get("x", 500.0)),
            y=float(raw.get("y", 500.0)),
            kind=str(raw.get("kind", raw.get("type", "planet"))),
            population=float(raw.get("population", 0.0)),
            population_capacity=float(
                raw.get("population_capacity", raw.get("population", 0.0) * 2.0)
            ),
            tech=float(raw.get("tech", raw.get("technology", raw.get("technology_level", 1.0)))),
            defense=float(raw.get("defense", raw.get("defense_level", 0.0))),
            strategic=float(raw.get("strategic", raw.get("strategic_importance", 0.5))),
            stock=vec_from(stock),
            production=vec_from(production),
            consumption=vec_from(consumption),
            storage=vec_from(storage, default=1.0e12),
            reserve_days=float(raw.get("reserve_days", 7.0)),
            alive=bool(raw.get("alive", True)),
            metadata=raw.get("metadata", {}),
        )
        planets[pid] = planet

    routes: Dict[int, Route] = {}
    next_eid = 0
    for raw in routes_raw:
        u = mapping.get(raw.get("u", raw.get("source")), raw.get("u", 0))
        v = mapping.get(raw.get("v", raw.get("target")), raw.get("v", 0))
        if u == v:
            continue
        route = Route(
            id=next_eid,
            u=int(u),
            v=int(v),
            distance=float(raw.get("distance", 1.0)),
            travel_time=float(raw.get("travel_time", raw.get("time", 1.0))),
            fuel=float(raw.get("fuel", raw.get("fuel_cost", raw.get("fuel_consumption", 0.0)))),
            risk=float(raw.get("risk", raw.get("risk_level", 0.0))),
            capacity=float(raw.get("capacity", raw.get("max_capacity", 1000.0))),
            reliability=float(raw.get("reliability", 1.0 - float(raw.get("risk", 0.0)))),
            available=bool(raw.get("available", raw.get("availability", True))),
            kind=str(raw.get("kind", "wormhole" if raw.get("wormhole") else "lane")),
            metadata=raw.get("metadata", {}),
        )
        routes[next_eid] = route
        next_eid += 1

    crafts: Dict[str, Spacecraft] = {}
    for i, raw in enumerate(crafts_raw):
        sid = str(raw.get("id", f"SC-{i:04d}"))
        loc = mapping.get(raw.get("location", raw.get("current_location", 0)), 0)
        cap = float(raw.get("cargo_capacity", raw.get("capacity", 200.0)))
        fcap = float(raw.get("fuel_capacity", raw.get("max_fuel", 300.0)))
        sc = Spacecraft(
            id=sid,
            name=str(raw.get("name", sid)),
            location=int(loc),
            cargo_capacity=cap,
            fuel_capacity=fcap,
            speed=float(raw.get("speed", 1.0)),
            fuel=float(raw.get("fuel", raw.get("current_fuel", fcap))),
            available_at=float(raw.get("available_at", raw.get("availability", 0.0))),
            reliability=float(raw.get("reliability", 0.98)),
            operating_cost=float(raw.get("operating_cost", raw.get("cost", 1.0))),
            capabilities=set(
                raw.get("capabilities", raw.get("required_capabilities", [])) or []
            ),
            alive=bool(raw.get("alive", True)),
            metadata=raw.get("metadata", {}),
        )
        crafts[sid] = sc

    missions: List[Mission] = []
    for i, raw in enumerate(missions_raw):
        resource = raw.get("resource", raw.get("cargo_type", raw.get("cargo", "materials")))
        origin = mapping.get(raw.get("origin", raw.get("source", 0)), 0)
        dest = mapping.get(raw.get("destination", raw.get("target", 0)), 0)
        mission = Mission(
            id=str(raw.get("id", f"M-{i:06d}")),
            origin=int(origin),
            destination=int(dest),
            resource=str(resource),
            amount=float(raw.get("amount", raw.get("cargo_amount", 100.0))),
            deadline=float(raw.get("deadline", 10.0)),
            priority=float(raw.get("priority", 5.0)),
            importance=float(raw.get("importance", 0.7)),
            required=set(raw.get("required", raw.get("required_capabilities", [])) or []),
            created_at=float(raw.get("created_at", 0.0)),
            kind=str(raw.get("kind", "cargo")),
            metadata=raw.get("metadata", {}),
        )
        missions.append(mission)

    events: List[Event] = []
    for i, raw in enumerate(events_raw):
        events.append(
            Event(
                id=str(raw.get("id", f"E-{i:03d}")),
                time=float(raw.get("time", 1.0)),
                type=str(raw.get("type", "route_unavailable")),
                target=raw.get("target", raw.get("object")),
                severity=float(raw.get("severity", 1.0)),
                payload=raw.get("payload", {}),
            )
        )
    events.sort(key=lambda e: e.time)

    return Scenario(
        name=str(data.get("name", "imported-galaxy")),
        seed=int(data.get("seed", default_seed)),
        planets=planets,
        routes=routes,
        spacecraft=crafts,
        missions=missions,
        events=events,
        budget=float(data.get("budget", 1200.0)),
        horizon_days=float(data.get("horizon_days", 30.0)),
        metadata=data.get("metadata", {}),
    )


def scenario_to_dict(scenario: Scenario) -> Dict[str, Any]:
    return {
        "name": scenario.name,
        "seed": scenario.seed,
        "horizon_days": scenario.horizon_days,
        "budget": scenario.budget,
        "metadata": scenario.metadata,
        "planets": [scenario.planets[i].as_dict() for i in sorted(scenario.planets)],
        "routes": [scenario.routes[i].as_dict() for i in sorted(scenario.routes)],
        "spacecraft": [scenario.spacecraft[k].as_dict() for k in sorted(scenario.spacecraft)],
        "missions": [m.as_dict() for m in scenario.missions],
        "events": [e.as_dict() for e in scenario.events],
    }


def load_scenario(path: str | Path) -> Scenario:
    return scenario_from_dict(read_json(path))


def save_scenario(scenario: Scenario, path: str | Path, compact: bool = False) -> None:
    write_json(path, scenario_to_dict(scenario), indent=None if compact else 2)
