from __future__ import annotations

import unittest

from chronos.generator import generate_scenario
from chronos.graph import GalaxyGraph
from chronos.metrics import Metrics
from chronos.model import Config, Planet, Scenario
from chronos.prediction import Predictor
from chronos.simulate import run_simulation


class PredictionTests(unittest.TestCase):
    def test_shortage_day_formula(self):
        p = Planet(
            id=0,
            name="A",
            x=0,
            y=0,
            population=1000,
            stock={"food": 10000},
            consumption={"food": 700},
            production={"food": 300},
            reserve_days=0.0,
        )
        scenario = Scenario(
            name="t", seed=1, planets={0: p}, routes={}, spacecraft={}, missions=[]
        )
        preds = Predictor(Metrics(), Config(uncertainty=False)).predict(scenario, 0.0, 30.0)
        food = next(x for x in preds if x.resource == "food")
        self.assertAlmostEqual(food.days_to_shortage, 25.0, places=3)
        self.assertAlmostEqual(food.net_rate, -400.0, places=3)
        self.assertGreater(food.deficit, 0.0)


class IntegrationTests(unittest.TestCase):
    def test_small_run_is_deterministic_and_complete(self):
        def run():
            scenario = generate_scenario("small", seed=7, event_count=4)
            cfg = Config(
                horizon_days=20,
                seed=7,
                events=4,
                budget_ms=60_000,
                proactive_limit=12,
                replan_interval=7.0,
                write_paths=False,
            )
            return run_simulation(scenario, cfg)

        a = run()
        b = run()
        for key in ("missions_completed", "missions_failed", "delivered_amount", "shortage_amount"):
            self.assertEqual(a["simulation"][key], b["simulation"][key])
        self.assertIn("quality_score", a["simulation"]["score"])
        self.assertIn("statistics", a)
        self.assertGreater(a["simulation"]["assignments"], 0)
        self.assertGreaterEqual(a["simulation"]["peak_memory_mb"], 0.0)
        self.assertEqual(a["statistics"]["events_handled"], 4)


if __name__ == "__main__":
    unittest.main()
