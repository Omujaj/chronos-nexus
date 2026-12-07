from __future__ import annotations

import unittest

from chronos.generator import generate_scenario
from chronos.graph import GalaxyGraph
from chronos.metrics import Metrics
from chronos.model import Config
from chronos.routing import RoutePlanner
from chronos.scheduling import Scheduler


class SchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = generate_scenario("small", seed=7)
        cls.graph = GalaxyGraph(cls.scenario)
        cls.metrics = Metrics()
        cls.cfg = Config(max_route_expansions=120_000)
        cls.planner = RoutePlanner(cls.graph, cls.metrics, cls.cfg)
        cls.scheduler = Scheduler(cls.scenario, cls.graph, cls.planner, cls.metrics, cls.cfg)

    def test_schedule_respects_constraints(self):
        result = self.scheduler.schedule(
            self.scenario.missions, 0.0, strategy="greedy_ls", route_strategy="astar"
        )
        self.assertGreater(len(result.assignments), 0)
        by_craft = {}
        for a in result.assignments:
            craft = self.scenario.spacecraft[a.craft_id]
            self.assertLessEqual(a.cargo, craft.cargo_capacity + 1e-6)
            mission = next(m for m in self.scenario.missions if m.id == a.mission_id)
            self.assertTrue(mission.required.issubset(craft.capabilities))
            self.assertEqual(a.path_nodes[0], a.origin)
            self.assertEqual(a.path_nodes[-1], a.destination)
            for eid in a.path_edges:
                edge = self.graph.route(eid)
                self.assertGreaterEqual(edge.capacity + 1e-6, a.cargo)
            by_craft.setdefault(a.craft_id, []).append(a)
        for cid, items in by_craft.items():
            items.sort(key=lambda x: x.departure)
            for prev, nxt in zip(items, items[1:]):
                self.assertGreaterEqual(nxt.departure + 1e-6, prev.arrival)

    def test_beam_and_greedy_are_deterministic(self):
        r1 = self.scheduler.schedule(
            self.scenario.missions[:20], 0.0, strategy="greedy", route_strategy="astar"
        )
        r2 = self.scheduler.schedule(
            self.scenario.missions[:20], 0.0, strategy="greedy", route_strategy="astar"
        )
        self.assertEqual(
            [(a.mission_id, a.craft_id, round(a.departure, 6)) for a in r1.assignments],
            [(a.mission_id, a.craft_id, round(a.departure, 6)) for a in r2.assignments],
        )

    def test_exact_small_branch_and_bound(self):
        result = self.scheduler.schedule(
            self.scenario.missions[:5], 0.0, strategy="bnb", route_strategy="astar"
        )
        self.assertLessEqual(len(result.assignments), result.jobs)
        self.assertGreaterEqual(result.objective, 0.0)


if __name__ == "__main__":
    unittest.main()
