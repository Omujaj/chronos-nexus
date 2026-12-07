"""Core data model for Chronos Nexus.

The model is deliberately dependency-free (Python standard library only) and uses
``__slots__`` dataclasses because a 100k-planet / 1M-route galaxy can otherwise
spend most of its memory on per-object dictionaries.

All per-resource vectors use the canonical order in :data:`RESOURCES`.  JSON input
may use either dictionaries keyed by resource name or lists in that order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math

RESOURCES: Tuple[str, ...] = (
    "food",
    "water",
    "energy",
    "fuel",
    "medicine",
    "minerals",
    "materials",
)
RESOURCE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(RESOURCES)}
R = len(RESOURCES)

# Importance is used by shortage criticality and by the allocation objective.
RESOURCE_IMPORTANCE: Dict[str, float] = {
    "food": 1.00,
    "water": 1.00,
    "energy": 0.72,
    "fuel": 0.68,
    "medicine": 0.92,
    "minerals": 0.46,
    "materials": 0.44,
}
ESSENTIAL = {"food", "water", "energy", "medicine"}

DEFAULT_RESERVE_DAYS = 7.0
DEFAULT_STORAGE_DAYS = 60.0


def zero_vec() -> List[float]:
    return [0.0] * R


def vec_from(value: Any, default: float = 0.0) -> List[float]:
    """Convert a resource mapping/list to a canonical vector."""
    if value is None:
        return [float(default)] * R
    if isinstance(value, (list, tuple)):
        out = [float(default)] * R
        for i, v in enumerate(value[:R]):
            out[i] = float(v)
        return out
    out = [float(default)] * R
    for key, v in value.items():
        idx = RESOURCE_INDEX.get(str(key).lower())
        if idx is not None:
            out[idx] = float(v)
    return out


def clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


@dataclass(slots=True)
class Planet:
    id: int
    name: str
    x: float
    y: float
    kind: str = "planet"          # planet | colony | station
    population: float = 0.0
    population_capacity: float = 0.0
    tech: float = 1.0
    defense: float = 0.0
    strategic: float = 1.0
    stock: List[float] = field(default_factory=zero_vec)
    production: List[float] = field(default_factory=zero_vec)
    consumption: List[float] = field(default_factory=zero_vec)
    storage: List[float] = field(default_factory=zero_vec)
    reserve_days: float = DEFAULT_RESERVE_DAYS
    alive: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.stock = vec_from(self.stock)
        self.production = vec_from(self.production)
        self.consumption = vec_from(self.consumption)
        self.storage = vec_from(self.storage, default=1.0e12)

    def reserve(self, resource: str) -> float:
        i = RESOURCE_INDEX[resource]
        return self.consumption[i] * self.reserve_days

    def total_stock(self) -> float:
        return sum(self.stock)

    def net_rate(self, resource: str) -> float:
        i = RESOURCE_INDEX[resource]
        return self.production[i] - self.consumption[i]

    def is_deficit(self, resource: str, horizon: float = 0.0) -> bool:
        i = RESOURCE_INDEX[resource]
        projected = self.stock[i] + (self.production[i] - self.consumption[i]) * horizon
        return projected < self.reserve(resource)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "kind": self.kind,
            "population": self.population,
            "population_capacity": self.population_capacity,
            "tech": self.tech,
            "defense": self.defense,
            "strategic": self.strategic,
            "stock": {r: round(self.stock[i], 3) for i, r in enumerate(RESOURCES)},
            "production": {r: round(self.production[i], 3) for i, r in enumerate(RESOURCES)},
            "consumption": {r: round(self.consumption[i], 3) for i, r in enumerate(RESOURCES)},
            "storage": {r: round(self.storage[i], 3) for i, r in enumerate(RESOURCES)},
            "reserve_days": self.reserve_days,
            "alive": self.alive,
        }


@dataclass(slots=True)
class Route:
    id: int
    u: int
    v: int
    distance: float
    travel_time: float
    fuel: float
    risk: float
    capacity: float
    reliability: float
    available: bool = True
    kind: str = "lane"             # lane | wormhole | emergency
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.distance = max(0.0, float(self.distance))
        self.travel_time = max(1.0e-6, float(self.travel_time))
        self.fuel = max(0.0, float(self.fuel))
        self.risk = clamp(float(self.risk), 0.0, 1.0)
        self.capacity = max(0.0, float(self.capacity))
        self.reliability = clamp(float(self.reliability), 0.0, 1.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "u": self.u,
            "v": self.v,
            "distance": round(self.distance, 4),
            "travel_time": round(self.travel_time, 4),
            "fuel": round(self.fuel, 4),
            "risk": round(self.risk, 5),
            "capacity": self.capacity,
            "reliability": round(self.reliability, 6),
            "available": self.available,
            "kind": self.kind,
        }


@dataclass(slots=True)
class Spacecraft:
    id: str
    name: str
    location: int
    cargo_capacity: float
    fuel_capacity: float
    speed: float = 1.0
    fuel: float = 0.0
    available_at: float = 0.0
    reliability: float = 0.98
    operating_cost: float = 1.0
    capabilities: Set[str] = field(default_factory=set)
    alive: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.capabilities = set(self.capabilities)
        self.fuel = clamp(float(self.fuel), 0.0, float(self.fuel_capacity))
        self.reliability = clamp(float(self.reliability), 0.0, 1.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "location": self.location,
            "cargo_capacity": self.cargo_capacity,
            "fuel_capacity": self.fuel_capacity,
            "speed": self.speed,
            "fuel": self.fuel,
            "available_at": self.available_at,
            "reliability": self.reliability,
            "operating_cost": self.operating_cost,
            "capabilities": sorted(self.capabilities),
            "alive": self.alive,
        }


@dataclass(slots=True)
class Mission:
    id: str
    origin: int
    destination: int
    resource: str
    amount: float
    deadline: float
    priority: float = 5.0
    importance: float = 0.7
    required: Set[str] = field(default_factory=set)
    created_at: float = 0.0
    kind: str = "cargo"            # cargo | emergency | proactive
    status: str = "pending"        # pending | assigned | in_transit | complete | failed | partial
    delivered: float = 0.0
    failed_amount: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.resource = str(self.resource).lower()
        if self.resource not in RESOURCE_INDEX:
            self.resource = "materials"
        self.amount = max(0.0, float(self.amount))
        self.required = set(self.required)
        self.priority = clamp(float(self.priority), 0.0, 10.0)
        self.importance = clamp(float(self.importance), 0.0, 1.0)

    def urgency(self, now: float) -> float:
        slack = max(0.25, self.deadline - now)
        return (0.35 + self.priority) * (0.25 + self.importance) / math.sqrt(slack + 1.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "origin": self.origin,
            "destination": self.destination,
            "resource": self.resource,
            "amount": round(self.amount, 3),
            "deadline": round(self.deadline, 3),
            "priority": self.priority,
            "importance": self.importance,
            "required": sorted(self.required),
            "created_at": self.created_at,
            "kind": self.kind,
            "status": self.status,
            "delivered": round(self.delivered, 3),
            "failed_amount": round(self.failed_amount, 3),
        }


@dataclass(slots=True)
class FacilityOption:
    id: str
    planet_id: int
    kind: str
    name: str
    cost: float
    build_time: float
    impacts: Dict[str, float] = field(default_factory=dict)
    value: float = 0.0
    group: str = "facility"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "planet_id": self.planet_id,
            "kind": self.kind,
            "name": self.name,
            "cost": round(self.cost, 3),
            "build_time": self.build_time,
            "impacts": {k: round(v, 4) for k, v in self.impacts.items()},
            "value": round(self.value, 4),
            "group": self.group,
        }


@dataclass(slots=True)
class Event:
    time: float
    type: str
    target: Any = None
    severity: float = 1.0
    payload: Dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "time": round(self.time, 4),
            "type": self.type,
            "target": self.target,
            "severity": self.severity,
            "payload": self.payload,
        }


@dataclass(slots=True)
class Assignment:
    id: str
    mission_id: str
    chunk: int
    craft_id: str
    origin: int
    destination: int
    cargo: float
    resource: str
    departure: float
    arrival: float
    path_nodes: Tuple[int, ...]
    path_edges: Tuple[int, ...]
    distance: float
    time: float
    time_std: float
    fuel: float
    risk: float
    success_prob: float
    min_capacity: float
    deadhead_distance: float = 0.0
    status: str = "planned"        # planned | in_transit | delivered | failed | cancelled
    actual_arrival: Optional[float] = None
    delivered_amount: float = 0.0
    note: str = ""

    def as_dict(self, include_path: bool = True) -> Dict[str, Any]:
        out = {
            "id": self.id,
            "mission_id": self.mission_id,
            "chunk": self.chunk,
            "craft_id": self.craft_id,
            "origin": self.origin,
            "destination": self.destination,
            "cargo": round(self.cargo, 3),
            "resource": self.resource,
            "departure": round(self.departure, 4),
            "arrival": round(self.arrival, 4),
            "distance": round(self.distance + self.deadhead_distance, 3),
            "time": round(self.time, 3),
            "time_std": round(self.time_std, 3),
            "fuel": round(self.fuel, 3),
            "risk": round(self.risk, 5),
            "success_prob": round(self.success_prob, 5),
            "min_capacity": round(self.min_capacity, 3),
            "status": self.status,
            "delivered": round(self.delivered_amount, 3),
        }
        if include_path:
            out["path_nodes"] = list(self.path_nodes)
            out["path_edges"] = list(self.path_edges)
        return out


@dataclass(slots=True)
class Flow:
    resource: str
    source: int
    destination: int
    amount: float
    path_nodes: Tuple[int, ...]
    path_edges: Tuple[int, ...]
    cost: float
    risk: float
    criticality: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "resource": self.resource,
            "source": self.source,
            "destination": self.destination,
            "amount": round(self.amount, 3),
            "path_nodes": list(self.path_nodes),
            "path_edges": list(self.path_edges),
            "cost": round(self.cost, 4),
            "risk": round(self.risk, 5),
            "criticality": round(self.criticality, 4),
        }


@dataclass(slots=True)
class Prediction:
    planet_id: int
    resource: str
    stock: float
    net_rate: float
    reserve: float
    days_to_shortage: float
    deficit: float
    criticality: float
    horizon: float
    confidence: float = 0.9
    in_transit: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "planet_id": self.planet_id,
            "resource": self.resource,
            "stock": round(self.stock, 3),
            "net_rate": round(self.net_rate, 3),
            "reserve": round(self.reserve, 3),
            "days_to_shortage": (
                None if math.isinf(self.days_to_shortage) else round(self.days_to_shortage, 3)
            ),
            "deficit": round(self.deficit, 3),
            "criticality": round(self.criticality, 4),
            "horizon": self.horizon,
            "confidence": round(self.confidence, 3),
            "in_transit": round(self.in_transit, 3),
        }


@dataclass(slots=True)
class BuildDecision:
    option: FacilityOption
    start: float
    finish: float
    status: str = "planned"        # planned | building | complete

    def as_dict(self) -> Dict[str, Any]:
        return {
            "option": self.option.as_dict(),
            "start": round(self.start, 3),
            "finish": round(self.finish, 3),
            "status": self.status,
        }


@dataclass
class Scenario:
    name: str
    seed: int
    planets: Dict[int, Planet]
    routes: Dict[int, Route]
    spacecraft: Dict[str, Spacecraft]
    missions: List[Mission]
    events: List[Event] = field(default_factory=list)
    budget: float = 1200.0
    horizon_days: float = 30.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.horizon_days = float(self.horizon_days)
        self.budget = float(self.budget)

    def planet(self, pid: int) -> Planet:
        return self.planets[int(pid)]

    def total_population(self) -> float:
        return sum(p.population for p in self.planets.values() if p.alive)

    def average_tech(self) -> float:
        alive = [p for p in self.planets.values() if p.alive]
        return sum(p.tech for p in alive) / max(1, len(alive))

    def summary(self) -> Dict[str, Any]:
        wormholes = sum(1 for e in self.routes.values() if e.kind == "wormhole")
        return {
            "name": self.name,
            "tier": self.metadata.get("tier", "custom"),
            "planets": len(self.planets),
            "routes": len(self.routes),
            "wormholes": wormholes,
            "spacecraft": len(self.spacecraft),
            "missions": len(self.missions),
            "events": len(self.events),
            "population": round(self.total_population(), 3),
            "budget": self.budget,
            "horizon_days": self.horizon_days,
            "seed": self.seed,
        }


@dataclass
class Config:
    horizon_days: float = 30.0
    seed: int = 2026
    budget_ms: float = 90_000.0
    memory_mb: float = 4096.0
    events: int = 12
    proactive_limit: int = 60
    replan_interval: float = 7.0
    max_route_expansions: int = 120_000
    max_pareto_labels: int = 8
    write_paths: bool = True
    policy: str = "meta"
    uncertainty: bool = True
    verbose: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "horizon_days": self.horizon_days,
            "seed": self.seed,
            "budget_ms": self.budget_ms,
            "memory_mb": self.memory_mb,
            "events": self.events,
            "proactive_limit": self.proactive_limit,
            "replan_interval": self.replan_interval,
            "max_route_expansions": self.max_route_expansions,
            "max_pareto_labels": self.max_pareto_labels,
            "policy": self.policy,
            "uncertainty": self.uncertainty,
        }
