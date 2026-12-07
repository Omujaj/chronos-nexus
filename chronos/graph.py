"""Dynamic graph storage for the galaxy.

The layout is a forward-star (CSR) adjacency structure over integer node indices
plus a tiny overlay for edges inserted after construction.  1M routes therefore
need four compact integer arrays for topology rather than 1M Python lists.
Route attributes live in :class:`chronos.model.Route` objects indexed by edge id.

Availability and attribute changes are O(1); they never rebuild the CSR.  The
routing layer combines this with lazy path validation and dependency-indexed cache
invalidation (see :mod:`chronos.routing`).
"""
from __future__ import annotations

from array import array
from collections import deque
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .model import Planet, Route, Scenario


class GalaxyGraph:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.n = len(scenario.planets)
        self.m = len(scenario.routes)
        self.edge_stamp: array = array("i", [0]) * self.m
        self.stamp: int = 1
        self._out_start: array = array("i")
        self._out_edges: array = array("i")
        self._in_start: array = array("i")
        self._in_edges: array = array("i")
        self._overlay_out: Dict[int, List[int]] = {}
        self._overlay_in: Dict[int, List[int]] = {}
        self._tree = None
        self._trees: Dict[float, "SpanningTree"] = {}
        self.rebuild_calls = 0
        self.rebuild()

    # ------------------------------------------------------------------ build
    def rebuild(self) -> None:
        """Rebuild CSR arrays.  Called on construction and rare node insertions."""
        n = len(self.scenario.planets)
        m = len(self.scenario.routes)
        # Normalise ids to 0..n-1.  Loaders guarantee this, but dynamic insertion
        # or hand-written scenarios may not.
        self.n = n
        self.m = m
        out_deg = [0] * n
        in_deg = [0] * n
        routes: List[Optional[Route]] = [None] * m
        for edge_id, route in self.scenario.routes.items():
            if 0 <= route.u < n and 0 <= route.v < n and edge_id < m:
                routes[edge_id] = route
                out_deg[route.u] += 1
                in_deg[route.v] += 1
        self._out_start = array("i", [0]) * (n + 1)
        self._in_start = array("i", [0]) * (n + 1)
        for i in range(n):
            self._out_start[i + 1] = self._out_start[i] + out_deg[i]
            self._in_start[i + 1] = self._in_start[i] + in_deg[i]
        self._out_edges = array("i", [-1]) * m
        self._in_edges = array("i", [-1]) * m
        outp = list(self._out_start[:-1])
        inp = list(self._in_start[:-1])
        for edge_id, route in enumerate(routes):
            if route is None:
                continue
            self._out_edges[outp[route.u]] = edge_id
            outp[route.u] += 1
            self._in_edges[inp[route.v]] = edge_id
            inp[route.v] += 1
        self._overlay_out.clear()
        self._overlay_in.clear()
        self.edge_stamp = array("i", [0]) * m
        self._tree = None
        self._trees.clear()
        self.rebuild_calls += 1
        self.stamp += 1

    # --------------------------------------------------------------- topology
    @property
    def node_count(self) -> int:
        return self.n

    @property
    def edge_count(self) -> int:
        return self.m

    def route(self, edge_id: int) -> Route:
        return self.scenario.routes[edge_id]

    def out_edges(self, node: int) -> Iterator[int]:
        start = self._out_start[node]
        end = self._out_start[node + 1]
        edges = self._out_edges
        for i in range(start, end):
            yield edges[i]
        extra = self._overlay_out.get(node)
        if extra:
            yield from extra

    def in_edges(self, node: int) -> Iterator[int]:
        start = self._in_start[node]
        end = self._in_start[node + 1]
        edges = self._in_edges
        for i in range(start, end):
            yield edges[i]
        extra = self._overlay_in.get(node)
        if extra:
            yield from extra

    def degree(self, node: int) -> int:
        return self._out_start[node + 1] - self._out_start[node] + len(
            self._overlay_out.get(node, ())
        )

    def node_alive(self, node: int) -> bool:
        if node < 0 or node >= self.n:
            return False
        planet = self.scenario.planets.get(node)
        return planet is not None and planet.alive

    def edge_available(self, edge_id: int) -> bool:
        if edge_id < 0 or edge_id >= self.m:
            return False
        route = self.scenario.routes.get(edge_id)
        if route is None or not route.available:
            return False
        return self.node_alive(route.u) and self.node_alive(route.v)

    def find_reverse_edge(self, edge_id: int) -> int:
        """Find an edge v->u for a u->v edge, or -1.  Degree is small in practice."""
        route = self.scenario.routes[edge_id]
        for other in self.out_edges(route.v):
            candidate = self.scenario.routes[other]
            if candidate.u == route.v and candidate.v == route.u and candidate.available:
                return other
        return -1

    # ---------------------------------------------------------------- mutation
    def touch_edge(self, edge_id: int) -> None:
        if 0 <= edge_id < self.m:
            self.edge_stamp[edge_id] += 1
            self.stamp += 1

    def set_edge_available(self, edge_id: int, available: bool) -> None:
        route = self.scenario.routes[edge_id]
        route.available = bool(available)
        self.touch_edge(edge_id)
        for tree in self._trees.values():
            tree.mark_dirty()

    def update_edge(self, edge_id: int, **changes: float) -> None:
        route = self.scenario.routes[edge_id]
        for key, value in changes.items():
            if hasattr(route, key):
                setattr(route, key, value)
        self.touch_edge(edge_id)
        for tree in self._trees.values():
            tree.mark_dirty()

    def add_route(self, route: Route) -> int:
        """Insert a dynamic route.  The overlay keeps this O(1)."""
        if route.id in self.scenario.routes:
            route.id = self.m
        while route.id > len(self.edge_stamp):
            self.edge_stamp.append(0)
        if route.id == len(self.edge_stamp):
            self.edge_stamp.append(0)
        self.scenario.routes[route.id] = route
        self._overlay_out.setdefault(route.u, []).append(route.id)
        self._overlay_in.setdefault(route.v, []).append(route.id)
        self.m = max(self.m, route.id + 1)
        self.stamp += 1
        for tree in self._trees.values():
            tree.mark_dirty()
        return route.id

    def disable_node(self, node: int) -> None:
        planet = self.scenario.planets.get(node)
        if planet is None:
            return
        planet.alive = False
        self.stamp += 1
        for tree in self._trees.values():
            tree.mark_dirty()

    def add_node(self, planet: Planet) -> None:
        """Add a node and rebuild.  Node insertion is rare; edge updates are not."""
        if planet.id != len(self.scenario.planets):
            planet.id = len(self.scenario.planets)
        self.scenario.planets[planet.id] = planet
        self.rebuild()

    # ------------------------------------------------------------------ trees
    def tree(self, min_capacity: float = 0.0):
        key = float(min_capacity)
        tree = self._trees.get(key)
        if tree is None:
            tree = SpanningTree(self, min_capacity=min_capacity)
            self._trees[key] = tree
        return tree

    # ------------------------------------------------------------------ stats
    def stats(self) -> Dict[str, float]:
        degree_sum = 0
        for node in range(self.n):
            degree_sum += self.degree(node)
        return {
            "nodes": self.n,
            "edges": self.m,
            "average_out_degree": round(degree_sum / max(1, self.n), 4),
            "rebuild_calls": self.rebuild_calls,
        }


class SpanningTree:
    """BFS spanning tree with binary-lifting LCA.

    This is a deliberately cheap fallback for the extreme tier: an O(log V) tree
    route is much less accurate than A*, but it keeps 50k missions inside the
    budget when a 100k/1M graph cannot support a fresh search per mission.
    """

    def __init__(self, graph: GalaxyGraph, root: int = 0, min_capacity: float = 0.0) -> None:
        self.graph = graph
        if graph.node_alive(root):
            self.root = root
        else:
            self.root = next(
                (pid for pid, p in graph.scenario.planets.items() if p.alive), -1
            )
        self.min_capacity = float(min_capacity)
        self.dirty = True
        self.parent = array("i", [-1]) * graph.n
        self.parent_edge = array("i", [-1]) * graph.n
        self.up_edge = array("i", [-1]) * graph.n
        self.depth = array("i", [0]) * graph.n
        self.up: List[array] = []
        self._build()

    def mark_dirty(self) -> None:
        self.dirty = True

    def _build(self) -> None:
        g = self.graph
        n = g.n
        self.parent = array("i", [-1]) * n
        self.parent_edge = array("i", [-1]) * n
        self.up_edge = array("i", [-1]) * n
        self.depth = array("i", [0]) * n
        if self.root < 0 or not g.node_alive(self.root):
            self.dirty = False
            return
        q: Deque[int] = deque([self.root])
        seen = bytearray(n)
        seen[self.root] = 1
        while q:
            u = q.popleft()
            for eid in g.out_edges(u):
                if not g.edge_available(eid):
                    continue
                if self.min_capacity > 0.0 and g.route(eid).capacity + 1.0e-9 < self.min_capacity:
                    continue
                v = g.route(eid).v
                if not seen[v]:
                    seen[v] = 1
                    self.parent[v] = u
                    self.parent_edge[v] = eid
                    # Precompute the reverse arc v->parent so later path queries
                    # are O(path length), not O(path length * degree).
                    rev = -1
                    for back in g.out_edges(v):
                        br = g.scenario.routes.get(back)
                        if br is not None and br.u == v and br.v == u and br.available:
                            rev = back
                            break
                    self.up_edge[v] = rev
                    self.depth[v] = self.depth[u] + 1
                    q.append(v)
        size = max(1, n.bit_length())
        self.up = [array("i", [-1]) * n for _ in range(size)]
        ups = self.up
        for v in range(n):
            ups[0][v] = self.parent[v]
        for k in range(1, size):
            prev = ups[k - 1]
            cur = ups[k]
            for v in range(n):
                p = prev[v]
                cur[v] = -1 if p < 0 else prev[p]
        self.dirty = False

    def _lift(self, v: int, steps: int) -> int:
        k = 0
        while steps:
            if steps & 1:
                v = self.up[k][v]
                if v < 0:
                    return -1
            steps >>= 1
            k += 1
        return v

    def lca(self, a: int, b: int) -> int:
        if self.depth[a] < self.depth[b]:
            a, b = b, a
        a = self._lift(a, self.depth[a] - self.depth[b])
        if a == b:
            return a
        for k in range(len(self.up) - 1, -1, -1):
            if self.up[k][a] != self.up[k][b]:
                a = self.up[k][a]
                b = self.up[k][b]
        return self.parent[a]

    def path(self, src: int, dst: int) -> Optional[Tuple[List[int], List[int]]]:
        if self.dirty:
            self._build()
        if self.root < 0 or self.parent[src] < 0 and src != self.root:
            return None
        if self.parent[dst] < 0 and dst != self.root:
            return None
        ancestor = self.lca(src, dst)
        if ancestor < 0:
            return None
        left_edges: List[int] = []
        x = src
        while x != ancestor:
            rev = self.up_edge[x]
            if rev < 0:
                return None
            left_edges.append(rev)
            x = self.parent[x]
        right_edges: List[int] = []
        x = dst
        while x != ancestor:
            eid = self.parent_edge[x]
            if eid < 0:
                return None
            right_edges.append(eid)
            x = self.parent[x]
        right_edges.reverse()
        edges = left_edges + right_edges
        nodes = [src]
        cur = src
        for eid in edges:
            cur = self.graph.route(eid).v
            nodes.append(cur)
        if cur != dst:
            return None
        return nodes, edges
