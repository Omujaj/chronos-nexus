from __future__ import annotations

import random
import unittest

from chronos.generator import generate_scenario
from chronos.graph import GalaxyGraph
from chronos.infrastructure import InfrastructurePlanner
from chronos.metrics import Metrics
from chronos.model import Config, FacilityOption
from chronos.prediction import Predictor
from chronos.routing import RoutePlanner


class InfrastructureTests(unittest.TestCase):
    def test_dp_matches_branch_and_bound(self):
        rng = random.Random(3)
        options = []
        for i in range(18):
            cost = rng.randint(8, 60)
            options.append(
                FacilityOption(
                    id=f"o{i}",
                    planet_id=i % 6,
                    kind="farm",
                    name=f"option {i}",
                    cost=float(cost),
                    build_time=3.0,
                    impacts={},
                    value=round(rng.uniform(1.0, 50.0), 4),
                )
            )
        planner = InfrastructurePlanner(Metrics(), Config())
        dp = planner._dp(options, 240.0, 0.0)
        bnb = planner._bnb(options, 240.0, 0.0)
        self.assertAlmostEqual(dp.total_value, bnb.total_value, places=6)

    def test_greedy_is_at_most_exact(self):
        scenario = generate_scenario("small", seed=7)
        graph = GalaxyGraph(scenario)
        metrics = Metrics()
        cfg = Config()
        planner = RoutePlanner(graph, metrics, cfg)
        preds = Predictor(metrics, cfg).predict(scenario, 0.0, 30.0)
        infra = InfrastructurePlanner(metrics, cfg)
        greedy = infra.plan(scenario, preds, 0.0, scenario.budget, strategy="greedy", enforce_science=False)
        exact = infra.plan(scenario, preds, 0.0, scenario.budget, strategy="dp", enforce_science=False)
        self.assertLessEqual(greedy.total_cost, scenario.budget + 1e-6)
        self.assertLessEqual(exact.total_cost, scenario.budget + 1e-6)
        self.assertGreaterEqual(exact.total_value + 1e-6, greedy.total_value)
        self.assertLessEqual(greedy.optimality_gap, 1.0)


if __name__ == "__main__":
    unittest.main()
