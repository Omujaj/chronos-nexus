from __future__ import annotations

import unittest

from chronos.events import Event, EventEngine
from chronos.generator import generate_scenario
from chronos.metrics import Metrics
from chronos.model import Config
from chronos.optimizer import CivilizationOptimizer


class DynamicTests(unittest.TestCase):
    def test_route_event_replans_only_dependent_work(self):
        scenario = generate_scenario("small", seed=7, event_count=0)
        cfg = Config(horizon_days=30, seed=7, budget_ms=60_000, write_paths=True)
        opt = CivilizationOptimizer(scenario, cfg)
        plan = opt.full_plan(0.0)
        self.assertGreater(len(plan.assignments), 0)
        assignment = next(a for a in plan.assignments if a.status == "planned")
        edge = assignment.path_edges[0]
        engine = EventEngine(scenario, opt.graph, opt.metrics, seed=1)
        event = Event(id="TEST-E", time=1.0, type="route_unavailable", target=edge, severity=1.0)
        before = plan.version
        impact = engine.apply(event, 1.0)
        new_plan = opt.handle_event(impact, 1.0)
        self.assertGreater(new_plan.version, before)
        self.assertTrue(any(e == edge for e in impact.affected_edges))
        self.assertEqual(new_plan.replans[-1]["mode"], "incremental")
        self.assertGreaterEqual(new_plan.replans[-1]["invalidated_assignments"], 0)
        # No duplicate assignment ids in the merged plan.
        ids = [a.id for a in new_plan.assignments]
        self.assertEqual(len(ids), len(set(ids)))

    def test_new_colony_resizes_planner(self):
        scenario = generate_scenario("small", seed=7, event_count=0)
        cfg = Config(horizon_days=20, seed=7, budget_ms=60_000)
        opt = CivilizationOptimizer(scenario, cfg)
        opt.full_plan(0.0)
        n0 = len(scenario.planets)
        engine = EventEngine(scenario, opt.graph, opt.metrics, seed=3)
        event = Event(
            id="COL", time=2.0, type="new_colony", target={"x": 300.0, "y": 400.0}, severity=0.8
        )
        impact = engine.apply(event, 2.0)
        self.assertEqual(len(scenario.planets), n0 + 1)
        opt.handle_event(impact, 2.0)
        self.assertEqual(len(opt.planner._g), n0 + 1)
        # The new node must be routable to the old graph.
        r = opt.planner.route(n0, 0, strategy="astar", use_cache=False)
        self.assertTrue(r.found)


if __name__ == "__main__":
    unittest.main()
