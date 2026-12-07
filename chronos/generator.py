"""Deterministic synthetic galaxy generator.

The generator builds clustered, connected galaxies whose edge count matches the
four benchmark tiers.  It is deterministic for a given ``(scale, seed)`` pair, so
every experiment in the README is reproducible without shipping gigabyte files.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import random

from .model import (
    Event,
    Mission,
    Planet,
    RESOURCES,
    RESOURCE_IMPORTANCE,
    Route,
    Scenario,
    Spacecraft,
    clamp,
    zero_vec,
)


@dataclass(frozen=True, slots=True)
class Tier:
    name: str
    planets: int
    routes: int
    missions: int
    spacecraft: int
    budget: float = 1200.0

    @property
    def links(self) -> int:
        return self.routes // 2


TIERS: Dict[str, Tier] = {
    "small": Tier("small", 100, 500, 50, 24, 900.0),
    "medium": Tier("medium", 1_000, 10_000, 500, 140, 1800.0),
    "large": Tier("large", 10_000, 100_000, 5_000, 1_500, 4200.0),
    "extreme": Tier("extreme", 100_000, 1_000_000, 50_000, 10_000, 9000.0),
}

EVENT_TYPES = (
    "route_unavailable",
    "wormhole_collapse",
    "pirate_blockade",
    "spacecraft_destroyed",
    "medical_emergency",
    "production_drop",
    "population_surge",
    "resource_unavailable",
    "high_priority_mission",
    "route_risk_increase",
    "mechanical_failure",
    "new_colony",
)


def scale_tier(scale: str | Tier) -> Tier:
    if isinstance(scale, Tier):
        return scale
    if scale not in TIERS:
        raise ValueError(f"unknown tier {scale!r}; choose from {sorted(TIERS)}")
    return TIERS[scale]


def _cluster_layout(n: int, rng: random.Random) -> Tuple[List[float], List[float], List[int], int]:
    """Place nodes in a ring of dense clusters.  Returns x, y, cluster, hub list."""
    clusters = max(4, min(256, n // 90))
    if n < 40:
        clusters = max(2, n // 10)
    size = int(math.ceil(n / clusters))
    xs = [0.0] * n
    ys = [0.0] * n
    cid = [0] * n
    hub = [0] * clusters
    for c in range(clusters):
        angle = 2.0 * math.pi * c / clusters
        cx = 500.0 + 360.0 * math.cos(angle) + rng.uniform(-25.0, 25.0)
        cy = 500.0 + 360.0 * math.sin(angle) + rng.uniform(-25.0, 25.0)
        start = c * size
        end = min(n, start + size)
        if start >= n:
            break
        hub[c] = rng.randrange(start, end)
        spread = 78.0 / max(1.0, math.sqrt(max(1, end - start))) * 3.2
        for i in range(start, end):
            cid[i] = c
            xs[i] = clamp(cx + rng.gauss(0.0, spread), 0.0, 1000.0)
            ys[i] = clamp(cy + rng.gauss(0.0, spread), 0.0, 1000.0)
    return xs, ys, cid, hub


def _add_link(
    routes: Dict[int, Route],
    u: int,
    v: int,
    xs: List[float],
    ys: List[float],
    rng: random.Random,
    kind: str = "lane",
    next_id: int = 0,
) -> int:
    if u == v:
        return next_id
    dx = xs[u] - xs[v]
    dy = ys[u] - ys[v]
    base = math.hypot(dx, dy) + 1.0
    if kind == "wormhole":
        distance = max(1.0, base * rng.uniform(0.08, 0.25))
        travel_time = distance / rng.uniform(170.0, 280.0) + 0.05
        fuel = distance * rng.uniform(0.045, 0.11)
        risk = rng.uniform(0.01, 0.07)
        reliability = rng.uniform(0.955, 0.995)
        capacity = rng.choice((80, 120, 160, 240))
    else:
        distance = base * rng.uniform(0.92, 1.12)
        speed = rng.uniform(170.0, 280.0)
        travel_time = distance / speed
        fuel = distance * rng.uniform(0.045, 0.11)
        risk = rng.uniform(0.0006, 0.022)
        reliability = rng.uniform(0.988, 0.9999)
        capacity = rng.choice((300, 500, 800, 1200, 2000, 4000))
    for uu, vv in ((u, v), (v, u)):
        if next_id >= 0:
            route = Route(
                id=next_id,
                u=uu,
                v=vv,
                distance=distance * rng.uniform(0.98, 1.02),
                travel_time=travel_time * rng.uniform(0.98, 1.04),
                fuel=fuel * rng.uniform(0.96, 1.05),
                risk=clamp(risk * rng.uniform(0.9, 1.1), 0.0, 1.0),
                capacity=capacity,
                reliability=clamp(reliability * rng.uniform(0.995, 1.0), 0.0, 1.0),
                kind=kind,
            )
            routes[next_id] = route
            next_id += 1
    return next_id


def generate_scenario(
    scale: str | Tier = "small",
    seed: int = 2026,
    horizon_days: float = 30.0,
    event_count: int = 12,
    target_missions: Optional[int] = None,
) -> Scenario:
    tier = scale_tier(scale)
    n = tier.planets
    m = tier.routes
    rng = random.Random(seed * 1_000_003 + n)
    xs, ys, cid, hub = _cluster_layout(n, rng)

    planets: Dict[int, Planet] = {}
    for i in range(n):
        kind_roll = rng.random()
        kind = "station" if kind_roll < 0.05 else "colony" if kind_roll < 0.30 else "planet"
        pop_base = 10.0 ** rng.uniform(3.35, 6.05)
        if kind == "station":
            pop = max(150.0, pop_base * 0.04)
        elif kind == "colony":
            pop = max(500.0, pop_base * 0.35)
        else:
            pop = pop_base
        # Consumption is per day.  The constants are calibrated so a mid-size
        # world needs tens to hundreds of tonnes of food/water per day.
        cons = zero_vec()
        cons[0] = pop * rng.uniform(0.0011, 0.0018)      # food
        cons[1] = pop * rng.uniform(0.0015, 0.0024)      # water
        cons[2] = pop * rng.uniform(0.0004, 0.0009)      # energy
        cons[3] = pop * rng.uniform(0.00002, 0.00008)    # fuel
        cons[4] = pop * rng.uniform(0.00002, 0.00006)    # medicine
        cons[5] = pop * rng.uniform(0.00001, 0.00004)    # minerals
        cons[6] = pop * rng.uniform(0.00002, 0.00006)    # materials
        prod = zero_vec()
        specialities = rng.sample(range(7), rng.randint(2, 4))
        for r in specialities:
            factor = rng.uniform(0.35, 2.4)
            prod[r] = cons[r] * factor
        if rng.random() < 0.18:
            prod[3] += cons[3] * rng.uniform(0.4, 2.0)   # fuel-rich
        if rng.random() < 0.10:
            prod[4] += cons[4] * rng.uniform(0.2, 1.2)   # medical world
        # A small baseline food/water production keeps most worlds alive between
        # deliveries while still creating predictable deficits.
        prod[0] += cons[0] * rng.uniform(0.25, 0.8)
        prod[1] += cons[1] * rng.uniform(0.35, 0.9)
        stock = zero_vec()
        storage = zero_vec()
        for r in range(7):
            stock[r] = max(20.0, cons[r] * rng.uniform(6.0, 70.0) + rng.uniform(50, 400))
            storage[r] = max(stock[r] * rng.uniform(1.5, 3.5), cons[r] * 90.0 + 800.0)
        tech = rng.uniform(0.55, 2.8) + (0.5 if kind == "planet" else 0.0)
        defense = rng.uniform(2.0, 35.0) + pop / 180_000.0
        strategic = clamp(
            0.15 + 0.35 * (pop / 2_000_000.0) ** 0.35 + 0.15 * (tech / 3.0)
            + 0.1 * (defense / 40.0), 0.0, 1.0
        )
        planets[i] = Planet(
            id=i,
            name=f"{'P' if kind == 'planet' else 'C' if kind == 'colony' else 'S'}-{i:06d}",
            x=xs[i],
            y=ys[i],
            kind=kind,
            population=pop,
            population_capacity=pop * rng.uniform(1.4, 4.0),
            tech=tech,
            defense=defense,
            strategic=strategic,
            stock=stock,
            production=prod,
            consumption=cons,
            storage=storage,
            reserve_days=rng.uniform(4.5, 9.0),
        )

    # ------------------------------------------------------------- topology
    routes: Dict[int, Route] = {}
    next_id = 0
    link_target = tier.links
    # Intra-cluster rings + hub spokes: guarantees connectivity.
    cluster_members: Dict[int, List[int]] = {}
    for i, c in enumerate(cid):
        cluster_members.setdefault(c, []).append(i)
    selected: List[Tuple[int, int, str]] = []
    for c, members in cluster_members.items():
        if not members:
            continue
        h = hub[c] if c < len(hub) and hub[c] in members else members[0]
        for j, node in enumerate(members):
            if node != h:
                selected.append((node, h, "lane"))
            nxt = members[(j + 1) % len(members)]
            if nxt != node:
                selected.append((node, nxt, "lane"))
    cluster_ids = sorted(cluster_members)
    for idx, c in enumerate(cluster_ids):
        a = hub[c] if c < len(hub) else cluster_members[c][0]
        c2 = cluster_ids[(idx + 1) % len(cluster_ids)]
        b = hub[c2] if c2 < len(hub) else cluster_members[c2][0]
        selected.append((a, b, "lane"))
    # Truncate deterministic base links if needed.
    if len(selected) > link_target:
        selected = selected[:link_target]
    for u, v, kind in selected:
        next_id = _add_link(routes, u, v, xs, ys, rng, kind, next_id)

    # Fill remaining links with local random edges and occasional wormholes.
    attempts = 0
    while next_id < tint_edges(m) and attempts < 30 * max(1, link_target):
        attempts += 1
        u = rng.randrange(n)
        cluster = cid[u]
        members = cluster_members.get(cluster, ())
        if len(members) > 1 and rng.random() < 0.88:
            v = members[rng.randrange(len(members))]
        else:
            v = rng.randrange(n)
        if u == v:
            continue
        kind = "wormhole" if rng.random() < 0.035 else "lane"
        next_id = _add_link(routes, u, v, xs, ys, rng, kind, next_id)
    # If the random fill was too slow (tiny n), connect remaining nodes.
    while next_id < tint_edges(m):
        u = rng.randrange(n)
        v = rng.randrange(n)
        next_id = _add_link(routes, u, v, xs, ys, rng, "lane", next_id)

    # ----------------------------------------------------------- spacecraft
    spacecraft: Dict[str, Spacecraft] = {}
    capabilities = ["medical", "heavy", "survey", "fast", "hazmat"]
    for j in range(tier.spacecraft):
        cap = rng.choice((120, 180, 260, 360, 520, 760, 1100))
        fcap = rng.uniform(120.0, 520.0)
        loc = rng.randrange(n)
        caps = set(rng.sample(capabilities, rng.randint(0, 2)))
        # The civilization always keeps a minimal medical and hazmat reserve;
        # otherwise emergency missions would be provably infeasible.
        if j % 6 == 3:
            caps.add("medical")
        if j % 8 == 5:
            caps.add("hazmat")
        sc = Spacecraft(
            id=f"SC-{j:04d}",
            name=f"Vessel {j:04d}",
            location=loc,
            cargo_capacity=cap,
            fuel_capacity=fcap,
            speed=rng.uniform(0.88, 1.18),
            fuel=fcap * rng.uniform(0.65, 1.0),
            available_at=0.0,
            reliability=rng.uniform(0.93, 0.999),
            operating_cost=rng.uniform(0.6, 2.4),
            capabilities=caps,
        )
        spacecraft[sc.id] = sc

    # ------------------------------------------------------------- missions
    mission_count = target_missions if target_missions is not None else tier.missions
    missions: List[Mission] = []
    for j in range(mission_count):
        emergency = rng.random() < 0.12
        resource = "medicine" if emergency else rng.choice(RESOURCES)
        origin = rng.randrange(n)
        dest = rng.randrange(n)
        while dest == origin:
            dest = rng.randrange(n)
        amount = rng.uniform(25.0, 260.0)
        if rng.random() < 0.05:
            amount *= rng.uniform(3.0, 6.0)
        deadline = rng.uniform(0.75, max(1.5, horizon_days * 0.92)) if emergency else rng.uniform(
            2.0, max(3.0, horizon_days * 0.95)
        )
        priority = rng.uniform(8.5, 10.0) if emergency else rng.uniform(1.5, 8.2)
        required = {"medical"} if emergency else set()
        if rng.random() < 0.06:
            required.add("hazmat")
        missions.append(
            Mission(
                id=f"M-{j:06d}",
                origin=origin,
                destination=dest,
                resource=resource,
                amount=amount,
                deadline=deadline,
                priority=priority,
                importance=rng.uniform(0.35, 1.0),
                required=required,
                created_at=0.0,
                kind="emergency" if emergency else "cargo",
            )
        )

    # --------------------------------------------------------------- events
    events: List[Event] = []
    if event_count > 0:
        wormholes = [eid for eid, r in routes.items() if r.kind == "wormhole"]
        for j in range(event_count):
            t = rng.uniform(1.2, max(2.0, horizon_days * 0.9))
            etype = rng.choices(
                EVENT_TYPES,
                weights=[12, 5, 8, 5, 9, 8, 5, 4, 10, 8, 5, 3],
                k=1,
            )[0]
            target: Any
            payload: Dict[str, Any] = {}
            if etype == "wormhole_collapse":
                target = rng.choice(wormholes) if wormholes else rng.choice(list(routes))
            elif etype in ("route_unavailable", "pirate_blockade", "route_risk_increase"):
                target = rng.choice(list(routes))
            elif etype in ("spacecraft_destroyed", "mechanical_failure"):
                target = rng.choice(list(spacecraft))
            elif etype in ("production_drop", "resource_unavailable"):
                target = rng.randrange(n)
                payload["resource"] = rng.choice(RESOURCES)
            elif etype in ("population_surge", "medical_emergency"):
                target = rng.randrange(n)
                payload["resource"] = "medicine" if etype == "medical_emergency" else None
            elif etype == "new_colony":
                target = {"x": rng.uniform(50, 950), "y": rng.uniform(50, 950)}
            elif etype == "high_priority_mission":
                target = {"origin": rng.randrange(n), "destination": rng.randrange(n)}
                payload["resource"] = rng.choice(RESOURCES)
                payload["amount"] = rng.uniform(120, 500)
            else:
                target = rng.randrange(n)
            severity = rng.uniform(0.35, 1.0)
            events.append(
                Event(
                    id=f"E-{j:03d}",
                    time=t,
                    type=etype,
                    target=target,
                    severity=severity,
                    payload=payload,
                )
            )
        events.sort(key=lambda e: e.time)

    scenario = Scenario(
        name=f"synth-{tier.name}-{seed}",
        seed=seed,
        planets=planets,
        routes=routes,
        spacecraft=spacecraft,
        missions=missions,
        events=events,
        budget=tier.budget,
        horizon_days=horizon_days,
        metadata={
            "tier": tier.name,
            "requested_routes": m,
            "generated_routes": len(routes),
            "generator": "clustered-ring-v1",
        },
    )
    return scenario


def tint_edges(m: int) -> int:
    """Directed-edge target; link pairs are added atomically."""
    return m
