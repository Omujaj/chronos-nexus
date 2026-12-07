"""Civilization objective and competition efficiency score.

Quality is a bounded 0..100 blend of six strategic components.  Penalties are
subtracted after the strategic blend so a civilization cannot buy a high score
purely by burning fuel or taking risk.

    Quality = 30*Population + 24*ResourceSecurity + 14*Economy
            + 10*Science + 7*Expansion + 15*MissionSuccess
            - 10*Shortage - 4*Waste - 4*Transport - 4*Risk

The competition score adds the computational-efficiency terms:

    Score = Quality - 12*T/budget - 8*M/memory_budget - 10*RiskIndex
            - 4*TransportIndex

Coefficients, assumptions and sensitivity are discussed in README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .metrics import Metrics
from .model import Config, Scenario


WEIGHTS = {
    "population": 30.0,
    "resource_security": 24.0,
    "economy": 14.0,
    "science": 10.0,
    "expansion": 7.0,
    "mission_success": 15.0,
    "shortage_penalty": 10.0,
    "waste_penalty": 4.0,
    "transport_penalty": 4.0,
    "risk_penalty": 4.0,
}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def score_simulation(
    sim: Dict[str, Any],
    scenario: Scenario,
    initial: Dict[str, Any],
    config: Config,
    metrics: Metrics,
) -> Dict[str, Any]:
    initial_pop = max(1.0, float(initial.get("population", scenario.total_population())))
    final_pop = float(sim.get("final_population", initial_pop))
    survival = _clamp01(final_pop / initial_pop)

    demand = max(1.0, float(sim.get("total_demand", 1.0)))
    met = float(sim.get("met_demand", 0.0))
    security = _clamp01(met / demand)
    shortage = _clamp01(float(sim.get("shortage_amount", 0.0)) / demand)

    initial_stock = max(1.0, float(initial.get("stock", 1.0)))
    final_stock = max(0.0, float(sim.get("final_stock", 0.0)))
    delivered = float(sim.get("delivered_amount", 0.0))
    economy = _clamp01((final_stock + 0.35 * delivered) / (1.15 * initial_stock))

    initial_tech = max(0.1, float(initial.get("tech", scenario.average_tech())))
    final_tech = max(0.0, float(sim.get("final_tech", initial_tech)))
    # Science has two observable channels: measured tech uplift and completed
    # research institutions.  Averaging tech across 100k worlds makes a single
    # institute invisible, so the institutional channel is reported separately.
    tech_part = _clamp01((final_tech - initial_tech) / 0.005)
    research_target = max(1.0, len(scenario.planets) / 5_000.0)
    research_part = _clamp01(float(sim.get("research_builds", 0)) / research_target)
    science = _clamp01(0.55 * tech_part + 0.45 * research_part)

    builds = int(sim.get("builds_completed", 0))
    new_colonies = int(sim.get("new_colonies", 0))
    expansion = _clamp01((builds / max(1.0, len(sim.get("build_plan", [])) * 0.7)) * 0.65 + new_colonies * 0.1)

    weighted_success = float(sim.get("weighted_mission_success", 0.0))
    weighted_total = max(1.0, float(sim.get("weighted_mission_total", 1.0)))
    mission_success = _clamp01(weighted_success / weighted_total)

    production = max(1.0, float(sim.get("total_production", 1.0)))
    waste = _clamp01(float(sim.get("waste_amount", 0.0)) / production)
    transport_index = _clamp01(
        float(sim.get("transport_cost", 0.0))
        / max(1.0, delivered + 1.0) * 0.01
    )
    risk_index = _clamp01(float(sim.get("total_risk", 0.0)) / max(1.0, sim.get("assignments", 1)))

    strategic = (
        WEIGHTS["population"] * survival
        + WEIGHTS["resource_security"] * security
        + WEIGHTS["economy"] * economy
        + WEIGHTS["science"] * science
        + WEIGHTS["expansion"] * expansion
        + WEIGHTS["mission_success"] * mission_success
    )
    penalties = (
        WEIGHTS["shortage_penalty"] * shortage
        + WEIGHTS["waste_penalty"] * waste
        + WEIGHTS["transport_penalty"] * transport_index
        + WEIGHTS["risk_penalty"] * risk_index
    )
    quality = max(0.0, min(100.0, strategic - penalties))

    t_norm = float(metrics.total_seconds) * 1000.0 / max(1.0, config.budget_ms)
    m_norm = float(metrics.peak_memory_mb) / max(1.0, config.memory_mb)
    competition = (
        quality
        - 12.0 * _clamp01(t_norm)
        - 8.0 * _clamp01(m_norm)
        - 10.0 * risk_index
        - 4.0 * transport_index
    )
    return {
        "quality_score": round(quality, 4),
        "competition_score": round(competition, 4),
        "strategic_points": round(strategic, 4),
        "penalties": round(penalties, 4),
        "components": {
            "population_survival": round(survival * WEIGHTS["population"], 4),
            "resource_security": round(security * WEIGHTS["resource_security"], 4),
            "economic_growth": round(economy * WEIGHTS["economy"], 4),
            "scientific_progress": round(science * WEIGHTS["science"], 4),
            "territorial_expansion": round(expansion * WEIGHTS["expansion"], 4),
            "mission_success": round(mission_success * WEIGHTS["mission_success"], 4),
        },
        "normalized": {
            "population_survival_rate": round(survival, 5),
            "resource_security": round(security, 5),
            "economy": round(economy, 5),
            "science": round(science, 5),
            "expansion": round(expansion, 5),
            "mission_success": round(mission_success, 5),
            "shortage": round(shortage, 5),
            "waste": round(waste, 5),
            "transport_index": round(transport_index, 5),
            "risk_index": round(risk_index, 5),
            "time_norm": round(t_norm, 5),
            "memory_norm": round(m_norm, 5),
        },
        "weights": WEIGHTS,
        "formula": (
            "quality=30*pop+24*security+14*economy+10*science+7*expansion"
            "+15*mission_success-10*shortage-4*waste-4*transport-4*risk; "
            "competition=quality-12*time-8*memory-10*risk-4*transport"
        ),
    }
