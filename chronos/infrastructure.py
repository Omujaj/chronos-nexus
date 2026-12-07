"""Infrastructure selection under a limited budget.

The decision is a 0/1 knapsack over candidate facility options.  Three solvers
are implemented:

* ``dp``      -- exact pseudo-polynomial dynamic program, O(nB) time / O(nB) bits
                 for reconstruction;
* ``bnb``     -- depth-first branch and bound with the fractional-knapsack upper
                 bound, exact and often much faster on small n;
* ``greedy``  -- value-density construction used when n or B is very large.

The value model combines predicted shortage relief, population, strategic
importance, technology, defense and logistics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math

from .metrics import Metrics
from .model import (
    BuildDecision,
    Config,
    FacilityOption,
    Planet,
    RESOURCE_IMPORTANCE,
    RESOURCES,
    RESOURCE_INDEX,
    Scenario,
)


@dataclass(frozen=True, slots=True)
class FacilitySpec:
    kind: str
    name: str
    cost: float
    build_time: float
    base_value: float
    impacts: Dict[str, float]


FACILITIES: Dict[str, FacilitySpec] = {
    "farm": FacilitySpec(
        "farm", "Hydroponic Farm", 78.0, 4.0, 1.0,
        {"prod_food": 1.0, "pop_capacity": 900.0},
    ),
    "water": FacilitySpec(
        "water", "Water Reclaimer", 82.0, 4.0, 0.95,
        {"prod_water": 1.0},
    ),
    "energy": FacilitySpec(
        "energy", "Fusion Energy Plant", 135.0, 6.0, 1.2,
        {"prod_energy": 1.0, "defense": 2.0},
    ),
    "hospital": FacilitySpec(
        "hospital", "Frontier Hospital", 112.0, 5.0, 1.25,
        {"prod_medicine": 1.0, "pop_capacity": 1200.0},
    ),
    "mine": FacilitySpec(
        "mine", "Asteroid Mining Rig", 101.0, 5.0, 0.9,
        {"prod_minerals": 1.0},
    ),
    "factory": FacilitySpec(
        "factory", "Orbital Factory", 158.0, 7.0, 1.05,
        {"prod_materials": 1.0, "prod_energy_use": 1.0},
    ),
    "defense": FacilitySpec(
        "defense", "Planetary Defense Grid", 142.0, 6.0, 1.15,
        {"defense": 18.0, "strategic": 0.10},
    ),
    "research": FacilitySpec(
        "research", "Research Institute", 176.0, 8.0, 1.3,
        {"tech": 0.35, "strategic": 0.05},
    ),
    "spaceport": FacilitySpec(
        "spaceport", "Deep-Space Port", 205.0, 9.0, 1.35,
        {"strategic": 0.12, "pop_capacity": 1500.0, "tech": 0.10},
    ),
    "fuel": FacilitySpec(
        "fuel", "Fuel Refinery", 118.0, 5.0, 1.1,
        {"prod_fuel": 1.0, "storage_fuel": 900.0},
    ),
}

RESOURCE_FACILITY = {
    "food": "farm",
    "water": "water",
    "energy": "energy",
    "medicine": "hospital",
    "minerals": "mine",
    "materials": "factory",
    "fuel": "fuel",
}


@dataclass
class InfrastructureResult:
    decisions: List[BuildDecision] = field(default_factory=list)
    total_cost: float = 0.0
    total_value: float = 0.0
    algorithm: str = ""
    states: int = 0
    candidates: int = 0
    upper_bound: float = 0.0
    optimality_gap: float = 0.0
    science_quota: bool = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "decisions": [d.as_dict() for d in self.decisions],
            "total_cost": round(self.total_cost, 3),
            "total_value": round(self.total_value, 4),
            "states": self.states,
            "candidates": self.candidates,
            "upper_bound": round(self.upper_bound, 4),
            "optimality_gap": round(self.optimality_gap, 5),
            "science_quota": self.science_quota,
        }


class InfrastructurePlanner:
    def __init__(self, metrics: Metrics, config: Config) -> None:
        self.metrics = metrics
        self.config = config

    # ------------------------------------------------------------- candidates
    def build_candidates(
        self,
        scenario: Scenario,
        predictions,
        now: float,
        budget: float,
        max_candidates: int = 600,
    ) -> List[FacilityOption]:
        deficits: Dict[int, Dict[str, float]] = {}
        for p in predictions:
            d = deficits.setdefault(p.planet_id, {})
            d[p.resource] = max(d.get(p.resource, 0.0), p.deficit)
        ranked = sorted(
            scenario.planets.values(),
            key=lambda p: (
                -(
                    p.strategic * 2.0
                    + math.log10(max(10.0, p.population)) / 6.0
                    + sum(
                        deficits.get(p.id, {}).get(r, 0.0)
                        * RESOURCE_IMPORTANCE[r]
                        for r in RESOURCES
                    )
                    / (1.0 + 0.002 * max(1.0, p.population))
                )
            ),
        )
        options: List[FacilityOption] = []
        for planet in ranked:
            if not planet.alive:
                continue
            planet_deficits = deficits.get(planet.id, {})
            # At most two options per planet keeps the candidate set focused and
            # models the political reality of one major project per world.
            kinds: List[str] = []
            for res, _amount in sorted(
                planet_deficits.items(), key=lambda kv: -RESOURCE_IMPORTANCE.get(kv[0], 0.5)
            ):
                k = RESOURCE_FACILITY.get(res)
                if k and k not in kinds:
                    kinds.append(k)
            if planet.strategic > 0.62:
                kinds.append("defense")
            if planet.tech < 1.9:
                kinds.append("research")
            if planet.strategic > 0.72:
                kinds.append("spaceport")
            seen = set()
            for kind in kinds:
                if kind in seen:
                    continue
                seen.add(kind)
                spec = FACILITIES[kind]
                if spec.cost > budget:
                    continue
                option = self._make_option(scenario, planet, spec, planet_deficits, now)
                options.append(option)
                if len(options) >= max_candidates:
                    break
            if len(options) >= max_candidates:
                break
        # Reserve a small set of science/defence candidates even when the cap was
        # filled by food/water projects.  Long-run development is part of the
        # civilization objective, not a post-processing afterthought.
        have = {o.kind for o in options}
        for kind in ("spaceport", "defense"):
            if kind in have:
                continue
            spec = FACILITIES[kind]
            for planet in ranked:
                if not planet.alive:
                    continue
                options.append(
                    self._make_option(scenario, planet, spec, deficits.get(planet.id, {}), now)
                )
                have.add(kind)
                break
        # One research institute per ~1,000 worlds (capped at 12 candidates),
        # so the science component remains reachable at every scale.
        research_target = max(1, min(12, len(scenario.planets) // 1_000))
        research_have = sum(1 for o in options if o.kind == "research")
        existing_ids = {o.id for o in options}
        if research_have < research_target:
            spec = FACILITIES["research"]
            for planet in ranked:
                if not planet.alive or planet.tech > 3.0:
                    continue
                opt = self._make_option(
                    scenario, planet, spec, deficits.get(planet.id, {}), now
                )
                if opt.id in existing_ids:
                    continue
                options.append(opt)
                existing_ids.add(opt.id)
                research_have += 1
                if research_have >= research_target:
                    break
        options.sort(key=lambda o: -o.value / max(1.0, o.cost))
        return options

    def _make_option(
        self,
        scenario: Scenario,
        planet: Planet,
        spec: FacilitySpec,
        deficits: Dict[str, float],
        now: float,
    ) -> FacilityOption:
        impacts: Dict[str, float] = {}
        need_value = 0.0
        for key, coeff in spec.impacts.items():
            if key.startswith("prod_"):
                res = key[5:]
                if res.endswith("_use"):
                    res = res[:-4]
                    impacts[key] = -planet.consumption[RESOURCE_INDEX[res]] * 0.25
                    continue
                if res not in RESOURCE_INDEX:
                    continue
                ri = RESOURCE_INDEX[res]
                amount = max(15.0, planet.consumption[ri] * 1.05)
                impacts[key] = amount * coeff
                need = deficits.get(res, 0.0)
                need_value += min(5.0, need / max(1.0, planet.consumption[ri] * 20.0))
            elif key == "pop_capacity":
                impacts[key] = coeff
                need_value += 0.3
            else:
                impacts[key] = coeff
        value = (
            spec.base_value * 4.0
            + 9.0 * need_value
            + 4.0 * planet.strategic
            + 1.5 * math.log10(max(10.0, planet.population)) / 6.0
            + 0.6 * (planet.tech / 3.0)
        )
        if "defense" in impacts:
            value += 2.0 * planet.strategic
        return FacilityOption(
            id=f"F-{planet.id:06d}-{spec.kind}",
            planet_id=planet.id,
            kind=spec.kind,
            name=f"{spec.name} @ {planet.name}",
            cost=spec.cost,
            build_time=spec.build_time,
            impacts=impacts,
            value=round(value, 4),
        )

    # ------------------------------------------------------------------- plan
    def plan(
        self,
        scenario: Scenario,
        predictions,
        now: float,
        budget: float,
        strategy: str = "auto",
        max_candidates: int = 600,
        enforce_science: bool = True,
    ) -> InfrastructureResult:
        options = self.build_candidates(scenario, predictions, now, budget, max_candidates)
        if not options or budget <= 0:
            return InfrastructureResult(algorithm=strategy, candidates=len(options))
        if strategy == "auto":
            if len(options) <= 34 and budget <= 1500:
                strategy = "bnb"
            elif len(options) * int(budget) <= 8_000_000:
                strategy = "dp"
            else:
                strategy = "greedy"
        with self.metrics.timer("infrastructure_" + strategy):
            if strategy == "bnb":
                result = self._bnb(options, budget, now)
            elif strategy == "greedy":
                result = self._greedy(options, budget, now)
            else:
                result = self._dp(options, budget, now)
        if enforce_science:
            result = self._enforce_science_quota(result, options, budget, now)
        self.metrics.bump("infrastructure_" + result.algorithm)
        self.metrics.knapsack_states += result.states
        return result

    def _enforce_science_quota(
        self,
        result: InfrastructureResult,
        options: List[FacilityOption],
        budget: float,
        now: float,
    ) -> InfrastructureResult:
        """Guarantee one research project when a feasible candidate exists.

        Pure knapsack maximisation discounts century-scale science because its
        short-horizon value density is low.  The civilization objective explicitly
        rewards scientific progress, so the portfolio reserves room for one
        research institute, replacing the lowest-value discretionary project if
        necessary.
        """
        if any(d.option.kind in ("research", "spaceport") for d in result.decisions):
            return result
        research = sorted(
            (o for o in options if o.kind == "research"), key=lambda o: -o.value
        )
        if not research:
            return result
        chosen = research[0]
        selected = list(result.decisions)
        total_cost = sum(d.option.cost for d in selected)
        total_value = sum(d.option.value for d in selected)
        while total_cost + chosen.cost > budget + 1.0e-9 and selected:
            removable = min(
                (d for d in selected if d.option.kind != "research"),
                key=lambda d: d.option.value,
                default=None,
            )
            if removable is None:
                return result
            selected.remove(removable)
            total_cost -= removable.option.cost
            total_value -= removable.option.value
        if total_cost + chosen.cost > budget + 1.0e-9:
            return result
        selected.append(BuildDecision(option=chosen, start=now, finish=now + chosen.build_time))
        return InfrastructureResult(
            decisions=selected,
            total_cost=total_cost + chosen.cost,
            total_value=total_value + chosen.value,
            algorithm=result.algorithm,
            states=result.states,
            candidates=result.candidates,
            upper_bound=result.upper_bound,
            optimality_gap=result.optimality_gap,
            science_quota=True,
        )

    def _make_decisions(self, options: Sequence[FacilityOption], now: float) -> List[BuildDecision]:
        return [
            BuildDecision(option=o, start=now, finish=now + o.build_time, status="planned")
            for o in options
        ]

    # -------------------------------------------------------------------- DP
    def _dp(self, options: List[FacilityOption], budget: float, now: float) -> InfrastructureResult:
        B = int(max(1, math.floor(budget)))
        items: List[Tuple[int, float, FacilityOption]] = []
        for o in options:
            c = int(round(o.cost))
            if c <= 0 or c > B:
                continue
            items.append((c, o.value, o))
        dp = [0.0] * (B + 1)
        choices: List[bytearray] = []
        states = 0
        for c, v, _opt in items:
            take = bytearray(B + 1)
            for j in range(B, c - 1, -1):
                nv = dp[j - c] + v
                if nv > dp[j] + 1.0e-12:
                    dp[j] = nv
                    take[j] = 1
                states += 1
            choices.append(take)
        j = B
        selected: List[FacilityOption] = []
        for i in range(len(items) - 1, -1, -1):
            if choices[i][j]:
                c, v, o = items[i]
                selected.append(o)
                j -= c
        selected.reverse()
        decisions = self._make_decisions(selected, now)
        return InfrastructureResult(
            decisions=decisions,
            total_cost=sum(o.cost for o in selected),
            total_value=sum(o.value for o in selected),
            algorithm="dp",
            states=states,
            candidates=len(options),
            upper_bound=sum(o.value for o in selected),
        )

    # ------------------------------------------------------------------- B&B
    def _bnb(self, options: List[FacilityOption], budget: float, now: float) -> InfrastructureResult:
        items = [
            (int(round(o.cost)), o.value, o)
            for o in options
            if 0 < int(round(o.cost)) <= budget
        ]
        items.sort(key=lambda x: -(x[1] / max(1, x[0])))
        n = len(items)
        best_value = 0.0
        best_set: List[FacilityOption] = []
        states = 0

        def bound(i: int, cap: int) -> float:
            total = 0.0
            for j in range(i, n):
                c, v, _ = items[j]
                if c <= cap:
                    total += v
                    cap -= c
                else:
                    if cap > 0:
                        total += v * cap / c
                    break
            return total

        def dfs(i: int, cap: int, value: float, chosen: List[FacilityOption]) -> None:
            nonlocal best_value, best_set, states
            states += 1
            if value > best_value:
                best_value = value
                best_set = list(chosen)
            if i >= n:
                return
            if value + bound(i, cap) <= best_value + 1.0e-12:
                return
            c, v, o = items[i]
            if c <= cap:
                chosen.append(o)
                dfs(i + 1, cap - c, value + v, chosen)
                chosen.pop()
            dfs(i + 1, cap, value, chosen)

        dfs(0, int(math.floor(budget)), 0.0, [])
        decisions = self._make_decisions(best_set, now)
        return InfrastructureResult(
            decisions=decisions,
            total_cost=sum(o.cost for o in best_set),
            total_value=best_value,
            algorithm="bnb",
            states=states,
            candidates=len(options),
            upper_bound=best_value,
        )

    # ---------------------------------------------------------------- Greedy
    def _greedy(self, options: List[FacilityOption], budget: float, now: float) -> InfrastructureResult:
        ranked = sorted(options, key=lambda o: (-o.value / max(1.0, o.cost), -o.value))
        remaining = budget
        selected: List[FacilityOption] = []
        states = 0
        for o in ranked:
            states += 1
            if o.cost <= remaining + 1.0e-9:
                selected.append(o)
                remaining -= o.cost
        decisions = self._make_decisions(selected, now)
        # Fractional upper bound for reporting the approximation gap.
        upper = 0.0
        cap = budget
        for o in ranked:
            if o.cost <= cap:
                upper += o.value
                cap -= o.cost
            else:
                upper += o.value * cap / max(1.0, o.cost)
                break
        value = sum(o.value for o in selected)
        return InfrastructureResult(
            decisions=decisions,
            total_cost=sum(o.cost for o in selected),
            total_value=value,
            algorithm="greedy",
            states=states,
            candidates=len(options),
            upper_bound=upper,
            optimality_gap=(upper - value) / max(1.0, upper),
        )
