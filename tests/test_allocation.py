from __future__ import annotations

import itertools
import unittest

from chronos.allocation import MinCostFlow
from chronos.generator import generate_scenario
from chronos.graph import GalaxyGraph
from chronos.metrics import Metrics
from chronos.model import Config
from chronos.routing import RoutePlanner
from chronos.allocation import AllocationEngine
from chronos.prediction import Predictor


class MinCostFlowTests(unittest.TestCase):
    def test_known_flow_and_cost(self):
        mcf = MinCostFlow(4)
        handles = [
            mcf.add_edge(0, 1, 3, 1),
            mcf.add_edge(0, 2, 2, 2),
            mcf.add_edge(1, 3, 2, 1),
            mcf.add_edge(2, 3, 3, 1),
        ]
        flow, cost = mcf.min_cost_flow(0, 3, 5.0)
        # Maximum flow is 4 because a->t is capped at 2 and b->t at 2 after
        # b's source capacity is only 2.
        self.assertAlmostEqual(flow, 4.0)
        self.assertAlmostEqual(cost, 10.0)
        self.assertAlmostEqual(mcf.flow_of(handles[0]), 2.0)
        self.assertAlmostEqual(mcf.flow_of(handles[1]), 2.0)

    def test_min_cost_picks_cheap_path(self):
        mcf = MinCostFlow(4)
        mcf.add_edge(0, 1, 10, 0.0)   # source -> A
        mcf.add_edge(0, 2, 10, 0.0)   # source -> B
        mcf.add_edge(1, 3, 10, 1.0)   # A -> sink cheap
        mcf.add_edge(2, 3, 10, 5.0)   # B -> sink expensive
        flow, cost = mcf.min_cost_flow(0, 3, 6.0)
        self.assertEqual(flow, 6.0)
        self.assertAlmostEqual(cost, 6.0)


class AllocationIntegrationTests(unittest.TestCase):
    def test_allocation_returns_feasible_paths(self):
        scenario = generate_scenario("small", seed=7)
        graph = GalaxyGraph(scenario)
        metrics = Metrics()
        cfg = Config()
        planner = RoutePlanner(graph, metrics, cfg)
        preds = Predictor(metrics, cfg).predict(scenario, 0.0, 30.0)
        engine = AllocationEngine(scenario, graph, planner, metrics, cfg)
        for strategy in ("mcmf", "cwaf"):
            res = engine.allocate(preds, 0.0, 30.0, strategy=strategy, max_sinks=30)
            self.assertEqual(res.algorithm, strategy)
            self.assertGreater(res.total_transferred, 0.0)
            for flow in res.flows:
                self.assertGreater(flow.amount, 0.0)
                self.assertEqual(flow.path_nodes[0], flow.source)
                self.assertEqual(flow.path_nodes[-1], flow.destination)


if __name__ == "__main__":
    unittest.main()
