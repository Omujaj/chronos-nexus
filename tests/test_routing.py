from __future__ import annotations

import math
import random
import unittest

from chronos.generator import generate_scenario
from chronos.graph import GalaxyGraph
from chronos.metrics import Metrics
from chronos.model import Config
from chronos.routing import RoutePlanner


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = generate_scenario("small", seed=7)
        cls.graph = GalaxyGraph(cls.scenario)
        cls.metrics = Metrics()
        cls.planner = RoutePlanner(cls.graph, cls.metrics, Config(max_route_expansions=200_000))

    def test_path_is_physically_connected(self):
        for a, b in ((0, 99), (12, 71), (45, 3)):
            r = self.planner.route(a, b, strategy="astar", use_cache=False)
            self.assertTrue(r.found, r.reason)
            self.assertEqual(r.nodes[0], a)
            self.assertEqual(r.nodes[-1], b)
            cur = a
            for eid in r.edges:
                edge = self.graph.route(eid)
                self.assertEqual(edge.u, cur)
                self.assertTrue(self.graph.edge_available(eid))
                cur = edge.v
            self.assertEqual(cur, b)
            self.assertGreaterEqual(r.distance, 0.0)
            self.assertGreaterEqual(r.success_prob, 0.0)
            self.assertLessEqual(r.success_prob, 1.0)

    def test_astar_matches_dijkstra(self):
        rng = random.Random(11)
        for _ in range(8):
            a = rng.randrange(len(self.scenario.planets))
            b = rng.randrange(len(self.scenario.planets))
            if a == b:
                continue
            r1 = self.planner.route(a, b, profile="balanced", strategy="astar", use_cache=False)
            r2 = self.planner.route(a, b, profile="balanced", strategy="dijkstra", use_cache=False)
            self.assertTrue(r1.found)
            self.assertTrue(r2.found)
            self.assertAlmostEqual(r1.score, r2.score, places=7)

    def test_pareto_front_is_nondominated(self):
        front = self.planner.pareto(0, 99, "balanced", max_expansions=30_000)
        self.assertGreaterEqual(len(front), 1)
        vectors = [(m.distance, m.time, m.fuel, m.risk) for m in front]
        for i, a in enumerate(vectors):
            for j, b in enumerate(vectors):
                if i == j:
                    continue
                self.assertFalse(all(x <= y + 1e-9 for x, y in zip(a, b)) and a != b)

    def test_cache_hit_and_invalidation(self):
        p = RoutePlanner(self.graph, Metrics(), Config(), cache_size=100)
        r = p.route(0, 99, strategy="astar")
        self.assertTrue(r.found)
        r2 = p.route(0, 99, strategy="astar")
        self.assertTrue(r2.cached)
        edge = r.edges[len(r.edges) // 2]
        removed = p.invalidate_edge(edge)
        self.assertGreaterEqual(removed, 1)
        r3 = p.route(0, 99, strategy="astar")
        self.assertTrue(r3.found)


if __name__ == "__main__":
    unittest.main()
