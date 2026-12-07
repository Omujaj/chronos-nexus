"""Multi-objective, dynamic route planning.

Four route engines are implemented from scratch:

* ``astar`` -- admissible A* over a scalarised five-term objective
  (distance, fuel, time, risk, reliability).  The heuristic only uses great-circle
  distance, so it is admissible for every non-negative weight profile.
* ``bidirectional`` -- bidirectional Dijkstra for the distance-oriented baseline.
* ``pareto`` -- bounded Pareto label-setting over (distance, time, fuel, risk).
  Pareto labels are pruned by dominance and a per-node label cap.
* ``tree`` -- O(log V) spanning-tree fallback for extreme tiers.

All engines share a dependency-indexed LRU path cache.  Edge updates invalidate
exactly the cached paths that contain the edge; unrelated paths survive.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
import math

from .graph import GalaxyGraph
from .metrics import Metrics
from .model import Config, Mission, RESOURCE_INDEX


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RouteProfile:
    name: str
    w_distance: float
    w_fuel: float
    w_time: float
    w_risk: float
    w_reliability: float
    max_failure: float = 0.60
    ref_distance: float = 50.0
    ref_fuel: float = 30.0
    ref_time: float = 20.0
    ref_risk: float = 0.20
    ref_reliability: float = 0.05
    z: float = 1.644

    def link_cost(
        self, distance: float, fuel: float, time: float, risk: float, reliability: float
    ) -> float:
        return (
            self.w_distance * distance / self.ref_distance
            + self.w_fuel * fuel / self.ref_fuel
            + self.w_time * time / self.ref_time
            + self.w_risk * risk / self.ref_risk
            + self.w_reliability * (-math.log(max(1.0e-12, reliability))) / self.ref_reliability
        )

    def score(self, m: "RouteMetrics") -> float:
        return (
            self.w_distance * m.distance / self.ref_distance
            + self.w_fuel * m.fuel / self.ref_fuel
            + self.w_time * m.time / self.ref_time
            + self.w_risk * m.risk / self.ref_risk
            + self.w_reliability
            * (-math.log(max(1.0e-12, 1.0 - m.failure_prob)))
            / self.ref_reliability
        )


CAPACITY_BUCKETS: Tuple[float, ...] = (0.0, 80.0, 120.0, 160.0, 240.0, 300.0, 500.0, 800.0, 1200.0, 2000.0, 4000.0)


def capacity_bucket(required: float) -> float:
    """Quantise cargo requirements so routing artifacts can be shared.

    A 213-tonne load and a 230-tonne load both use the 240-tonne tree/cache
    variant.  This turns hundreds of distinct spanning trees into at most ten.
    """
    if required <= 0.0:
        return 0.0
    for bucket in CAPACITY_BUCKETS:
        if required <= bucket + 1.0e-9:
            return bucket
    return float("inf")


PROFILES: Dict[str, RouteProfile] = {
    "emergency": RouteProfile("emergency", 0.05, 0.05, 0.40, 0.25, 0.25, max_failure=0.35),
    "balanced": RouteProfile("balanced", 0.25, 0.20, 0.25, 0.15, 0.15),
    "bulk": RouteProfile("bulk", 0.15, 0.45, 0.10, 0.10, 0.20),
    "safe": RouteProfile("safe", 0.05, 0.10, 0.15, 0.35, 0.35, max_failure=0.25),
    "distance": RouteProfile("distance", 1.00, 0.00, 0.00, 0.00, 0.00),
}


def profile_for_mission(mission: Mission) -> RouteProfile:
    if mission.kind == "emergency" or mission.resource == "medicine" or mission.priority >= 8.5:
        return PROFILES["emergency"]
    if mission.amount >= 400 or mission.resource in ("minerals", "materials", "fuel"):
        return PROFILES["bulk"]
    if mission.priority >= 6.5:
        return PROFILES["safe"]
    return PROFILES["balanced"]


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------
@dataclass
class RouteMetrics:
    source: int
    destination: int
    nodes: Tuple[int, ...] = ()
    edges: Tuple[int, ...] = ()
    distance: float = 0.0
    time: float = 0.0
    time_std: float = 0.0
    fuel: float = 0.0
    risk: float = 0.0
    failure_prob: float = 0.0
    success_prob: float = 1.0
    min_capacity: float = float("inf")
    score: float = 0.0
    found: bool = False
    algorithm: str = ""
    profile: str = ""
    expanded: int = 0
    cached: bool = False
    reason: str = ""

    @property
    def reliability(self) -> float:
        return 1.0 - self.failure_prob

    def as_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "destination": self.destination,
            "path_nodes": list(self.nodes),
            "path_edges": list(self.edges),
            "distance": round(self.distance, 3),
            "time": round(self.time, 3),
            "time_std": round(self.time_std, 3),
            "fuel": round(self.fuel, 3),
            "risk": round(self.risk, 5),
            "failure_prob": round(self.failure_prob, 5),
            "success_prob": round(self.success_prob, 5),
            "min_capacity": (
                None if math.isinf(self.min_capacity) else round(self.min_capacity, 3)
            ),
            "score": round(self.score, 4),
            "found": self.found,
            "algorithm": self.algorithm,
            "profile": self.profile,
            "expanded": self.expanded,
            "cached": self.cached,
            "reason": self.reason,
        }


def deadline_probability(deadline: float, expected_arrival: float, std: float) -> float:
    if std <= 1.0e-9:
        return 1.0 if expected_arrival <= deadline else 0.0
    z = (deadline - expected_arrival) / std
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Cache entry
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _CacheEntry:
    key: Tuple[Any, ...]
    result: RouteMetrics


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class RoutePlanner:
    def __init__(
        self,
        graph: GalaxyGraph,
        metrics: Metrics,
        config: Optional[Config] = None,
        cache_size: int = 40_000,
    ) -> None:
        self.graph = graph
        self.metrics = metrics
        self.config = config or Config()
        self.cache_size = max(0, cache_size)
        self._cache: "OrderedDict[Tuple[Any, ...], RouteMetrics]" = OrderedDict()
        self._edge_index: Dict[int, Set[Tuple[Any, ...]]] = defaultdict(set)
        self._node_index: Dict[int, Set[Tuple[Any, ...]]] = defaultdict(set)
        n = graph.n
        self._g = [float("inf")] * n
        self._parent_node = [-1] * n
        self._parent_edge = [-1] * n
        self._seen = [0] * n
        self._closed = [0] * n
        self._stamp = 0
        self._xs = [0.0] * n
        self._ys = [0.0] * n
        for pid, planet in graph.scenario.planets.items():
            if 0 <= pid < n:
                self._xs[pid] = planet.x
                self._ys[pid] = planet.y

    # ------------------------------------------------------------------ utils
    def _new_stamp(self) -> int:
        self._stamp += 1
        if self._stamp >= 2_000_000_000:
            for arr in (self._seen, self._closed):
                for i in range(len(arr)):
                    arr[i] = 0
            self._stamp = 1
        return self._stamp

    def _heuristic(self, node: int, dst: int, profile: RouteProfile) -> float:
        if profile.w_distance == 0.0:
            return 0.0
        dx = self._xs[node] - self._xs[dst]
        dy = self._ys[node] - self._ys[dst]
        return profile.w_distance * math.hypot(dx, dy) / profile.ref_distance

    def _route_from_edges(
        self,
        src: int,
        dst: int,
        edges: Sequence[int],
        profile: RouteProfile,
        algorithm: str,
        expanded: int = 0,
    ) -> RouteMetrics:
        nodes: List[int] = [src]
        distance = time = fuel = 0.0
        var = 0.0
        risk_fail = 0.0
        survive = 1.0
        min_cap = float("inf")
        score = 0.0
        cur = src
        for eid in edges:
            route = self.graph.route(eid)
            if route.u != cur:
                return RouteMetrics(src, dst, found=False, reason="disconnected_path", algorithm=algorithm)
            nodes.append(route.v)
            distance += route.distance
            time += route.travel_time
            var += (0.12 * route.travel_time) ** 2
            fuel += route.fuel
            risk_fail = 1.0 - (1.0 - risk_fail) * (1.0 - route.risk)
            survive *= route.reliability
            min_cap = min(min_cap, route.capacity)
            score += profile.link_cost(
                route.distance, route.fuel, route.travel_time, route.risk, route.reliability
            )
            cur = route.v
        if cur != dst:
            return RouteMetrics(src, dst, found=False, reason="wrong_endpoint", algorithm=algorithm)
        return RouteMetrics(
            source=src,
            destination=dst,
            nodes=tuple(nodes),
            edges=tuple(edges),
            distance=distance,
            time=time,
            time_std=math.sqrt(var),
            fuel=fuel,
            risk=risk_fail,
            failure_prob=1.0 - survive,
            success_prob=survive,
            min_capacity=min_cap,
            score=score,
            found=True,
            algorithm=algorithm,
            profile=profile.name,
            expanded=expanded,
        )

    def _zero_route(self, src: int, profile: RouteProfile, algorithm: str) -> RouteMetrics:
        return RouteMetrics(
            source=src,
            destination=src,
            nodes=(src,),
            edges=(),
            distance=0.0,
            time=0.0,
            time_std=0.0,
            fuel=0.0,
            risk=0.0,
            failure_prob=0.0,
            success_prob=1.0,
            min_capacity=float("inf"),
            score=0.0,
            found=True,
            algorithm=algorithm,
            profile=profile.name,
        )

    # ----------------------------------------------------------------- public
    def route(
        self,
        src: int,
        dst: int,
        profile: str | RouteProfile = "balanced",
        strategy: str = "astar",
        max_expansions: Optional[int] = None,
        use_cache: bool = True,
        avoid_edges: Optional[Set[int]] = None,
        avoid_nodes: Optional[Set[int]] = None,
        min_capacity: float = 0.0,
    ) -> RouteMetrics:
        if isinstance(profile, str):
            prof = PROFILES.get(profile, PROFILES["balanced"])
        else:
            prof = profile
        if src == dst:
            self.metrics.route_queries += 1
            return self._zero_route(src, prof, strategy)
        if not self.graph.node_alive(src) or not self.graph.node_alive(dst):
            self.metrics.route_queries += 1
            return RouteMetrics(src, dst, found=False, reason="node_down", profile=prof.name)
        key = (src, dst, prof.name, strategy)
        if avoid_edges:
            key = key + ("e", tuple(sorted(avoid_edges)))
        if avoid_nodes:
            key = key + ("n", tuple(sorted(avoid_nodes)))
        if min_capacity > 0.0:
            min_capacity = capacity_bucket(min_capacity)
            key = key + ("c", min_capacity)
        self.metrics.route_queries += 1
        if use_cache and self.cache_size:
            cached = self._cache_get(key)
            if cached is not None:
                self.metrics.route_cache_hits += 1
                cached.cached = True
                return cached
            self.metrics.route_cache_misses += 1

        limit = max_expansions if max_expansions is not None else self.config.max_route_expansions
        result: RouteMetrics
        if strategy == "pareto":
            front = self.pareto(src, dst, prof, max_expansions=limit)
            result = front[0] if front else self._astar(
                src, dst, prof, limit, avoid_edges, avoid_nodes, min_capacity=min_capacity
            )
            if result.found and result.min_capacity + 1.0e-9 < min_capacity:
                result = self._astar(
                    src, dst, prof, limit, avoid_edges, avoid_nodes, min_capacity=min_capacity
                )
        elif strategy == "tree":
            result = self._tree_route(src, dst, prof, min_capacity)
            if not result.found:
                result = self._astar(
                    src, dst, prof, limit, avoid_edges, avoid_nodes, min_capacity=min_capacity
                )
        elif strategy == "bidirectional":
            result = self._bidirectional(src, dst, prof)
        elif strategy == "dijkstra":
            result = self._astar(
                src, dst, prof, limit, avoid_edges, avoid_nodes,
                zero_heuristic=True, min_capacity=min_capacity,
            )
        else:
            result = self._astar(
                src, dst, prof, limit, avoid_edges, avoid_nodes, min_capacity=min_capacity
            )
            if not result.found and strategy != "astar_strict":
                tree = self._tree_route(src, dst, prof, min_capacity)
                if tree.found:
                    tree.reason = "astar_budget_fallback_tree"
                    result = tree
        if use_cache and self.cache_size and result.found:
            self._cache_put(key, result)
        return result

    def pareto(
        self,
        src: int,
        dst: int,
        profile: str | RouteProfile = "balanced",
        max_expansions: int = 20_000,
        max_labels_per_node: Optional[int] = None,
    ) -> List[RouteMetrics]:
        """Return a bounded Pareto front for (distance, time, fuel, risk)."""
        if isinstance(profile, str):
            prof = PROFILES.get(profile, PROFILES["balanced"])
        else:
            prof = profile
        if src == dst:
            return [self._zero_route(src, prof, "pareto")]
        cap = max_labels_per_node or self.config.max_pareto_labels
        if not self.graph.node_alive(src) or not self.graph.node_alive(dst):
            return []
        labels: Dict[int, List[_Label]] = defaultdict(list)
        start = _Label(src, (0.0, 0.0, 0.0, 0.0), None, -1, 0, 0.0)
        labels[src].append(start)
        heap: List[Tuple[float, int, _Label]] = [(0.0, 0, start)]
        counter = 1
        expanded = 0
        while heap and expanded < max_expansions:
            _, _, lab = heappop(heap)
            if not lab.active:
                continue
            expanded += 1
            if lab.node == dst:
                continue
            for eid in self.graph.out_edges(lab.node):
                if not self.graph.edge_available(eid):
                    continue
                edge = self.graph.route(eid)
                vec = (
                    lab.vec[0] + edge.distance,
                    lab.vec[1] + edge.travel_time,
                    lab.vec[2] + edge.fuel,
                    lab.vec[3] + edge.risk,
                )
                scalar = (
                    prof.w_distance * vec[0] / prof.ref_distance
                    + prof.w_time * vec[1] / prof.ref_time
                    + prof.w_fuel * vec[2] / prof.ref_fuel
                    + prof.w_risk * vec[3] / prof.ref_risk
                )
                new = _Label(edge.v, vec, lab, eid, lab.depth + 1, scalar)
                self.metrics.pareto_labels_generated += 1
                bucket = labels[edge.v]
                dominated = False
                survivors: List[_Label] = []
                for old in bucket:
                    if old.active and _dominates(old.vec, vec):
                        dominated = True
                        break
                    if old.active and _dominates(vec, old.vec):
                        old.active = False
                        self.metrics.pareto_labels_pruned += 1
                    else:
                        survivors.append(old)
                if dominated:
                    self.metrics.pareto_labels_pruned += 1
                    continue
                bucket[:] = survivors
                bucket.append(new)
                if len(bucket) > cap:
                    # Keep the labels with the best scalar guide value.
                    bucket.sort(key=lambda x: x.scalar)
                    for dropped in bucket[cap:]:
                        dropped.active = False
                        self.metrics.pareto_labels_pruned += 1
                    del bucket[cap:]
                heappush(heap, (new.scalar, counter, new))
                counter += 1
        front_labels = [x for x in labels.get(dst, []) if x.active]
        front: List[RouteMetrics] = []
        for lab in front_labels:
            edges: List[int] = []
            cur = lab
            while cur.prev is not None:
                edges.append(cur.edge)
                cur = cur.prev
            edges.reverse()
            m = self._route_from_edges(src, dst, edges, prof, "pareto", expanded)
            if m.found:
                front.append(m)
        front.sort(key=prof.score)
        self.metrics.nodes_expanded += expanded
        return front

    # ------------------------------------------------------------------- A*
    def _astar(
        self,
        src: int,
        dst: int,
        profile: RouteProfile,
        max_expansions: int,
        avoid_edges: Optional[Set[int]] = None,
        avoid_nodes: Optional[Set[int]] = None,
        zero_heuristic: bool = False,
        min_capacity: float = 0.0,
    ) -> RouteMetrics:
        stamp = self._new_stamp()
        g = self._g
        pn = self._parent_node
        pe = self._parent_edge
        seen = self._seen
        closed = self._closed
        g[src] = 0.0
        seen[src] = stamp
        pn[src] = -1
        pe[src] = -1
        h0 = 0.0 if zero_heuristic else self._heuristic(src, dst, profile)
        heap: List[Tuple[float, float, int]] = [(h0, 0.0, src)]
        expanded = 0
        found = False
        while heap:
            f, gc, u = heappop(heap)
            if closed[u] == stamp:
                continue
            if seen[u] == stamp and gc > g[u] + 1.0e-12:
                self.metrics.duplicate_states += 1
                continue
            closed[u] = stamp
            expanded += 1
            self.metrics.nodes_expanded += 1
            if u == dst:
                found = True
                break
            if expanded >= max_expansions:
                break
            for eid in self.graph.out_edges(u):
                if avoid_edges and eid in avoid_edges:
                    continue
                edge = self.graph.route(eid)
                v = edge.v
                if avoid_nodes and v in avoid_nodes:
                    continue
                if not edge.available:
                    continue
                if min_capacity > 0.0 and edge.capacity + 1.0e-9 < min_capacity:
                    continue
                if not self.graph.node_alive(v):
                    continue
                self.metrics.edges_relaxed += 1
                step = profile.link_cost(
                    edge.distance, edge.fuel, edge.travel_time, edge.risk, edge.reliability
                )
                ng = gc + step
                if seen[v] != stamp or ng + 1.0e-12 < g[v]:
                    seen[v] = stamp
                    g[v] = ng
                    pn[v] = u
                    pe[v] = eid
                    h = 0.0 if zero_heuristic else self._heuristic(v, dst, profile)
                    heappush(heap, (ng + h, ng, v))
        if not found:
            return RouteMetrics(
                src,
                dst,
                found=False,
                algorithm="astar",
                profile=profile.name,
                expanded=expanded,
                reason="unreachable_or_budget",
            )
        edges: List[int] = []
        cur = dst
        guard = 0
        while cur != src:
            eid = pe[cur]
            if eid < 0:
                return RouteMetrics(
                    src, dst, found=False, algorithm="astar", profile=profile.name,
                    expanded=expanded, reason="parent_chain_broken",
                )
            edges.append(eid)
            cur = pn[cur]
            guard += 1
            if guard > self.graph.n + 2:
                return RouteMetrics(
                    src, dst, found=False, algorithm="astar", profile=profile.name,
                    expanded=expanded, reason="cycle_in_parent_chain",
                )
        edges.reverse()
        return self._route_from_edges(src, dst, edges, profile, "astar", expanded)

    # ---------------------------------------------------------- bidirectional
    def _bidirectional(self, src: int, dst: int, profile: RouteProfile) -> RouteMetrics:
        """Bidirectional Dijkstra.  Uses distance only, intended as a baseline."""
        if not self.graph.node_alive(src) or not self.graph.node_alive(dst):
            return RouteMetrics(src, dst, found=False, profile=profile.name)
        df: Dict[int, float] = {src: 0.0}
        db: Dict[int, float] = {dst: 0.0}
        pf: Dict[int, Tuple[int, int]] = {}
        pb: Dict[int, Tuple[int, int]] = {}
        hf: List[Tuple[float, int]] = [(0.0, src)]
        hb: List[Tuple[float, int]] = [(0.0, dst)]
        closed_f: Set[int] = set()
        closed_b: Set[int] = set()
        best = float("inf")
        meet = -1
        expanded = 0
        while hf and hb:
            if hf[0][0] + hb[0][0] >= best:
                break
            if hf[0][0] <= hb[0][0]:
                d, u = heappop(hf)
                if u in closed_f or d > df.get(u, float("inf")):
                    continue
                closed_f.add(u)
                expanded += 1
                self.metrics.nodes_expanded += 1
                for eid in self.graph.out_edges(u):
                    if not self.graph.edge_available(eid):
                        continue
                    edge = self.graph.route(eid)
                    v = edge.v
                    nd = d + edge.distance
                    if nd < df.get(v, float("inf")):
                        df[v] = nd
                        pf[v] = (u, eid)
                        heappush(hf, (nd, v))
                    if v in db:
                        cand = nd + db[v]
                        if cand < best:
                            best = cand
                            meet = v
            else:
                d, u = heappop(hb)
                if u in closed_b or d > db.get(u, float("inf")):
                    continue
                closed_b.add(u)
                expanded += 1
                self.metrics.nodes_expanded += 1
                for eid in self.graph.in_edges(u):
                    if not self.graph.edge_available(eid):
                        continue
                    edge = self.graph.route(eid)
                    x = edge.u
                    nd = d + edge.distance
                    if nd < db.get(x, float("inf")):
                        db[x] = nd
                        pb[x] = (u, eid)
                        heappush(hb, (nd, x))
                    if x in df:
                        cand = df[x] + nd
                        if cand < best:
                            best = cand
                            meet = x
        if meet < 0:
            return RouteMetrics(
                src, dst, found=False, algorithm="bidirectional", profile=profile.name,
                expanded=expanded, reason="unreachable",
            )
        left: List[int] = []
        cur = meet
        while cur != src:
            if cur not in pf:
                return RouteMetrics(src, dst, found=False, algorithm="bidirectional", profile=profile.name)
            prev, eid = pf[cur]
            left.append(eid)
            cur = prev
        left.reverse()
        right: List[int] = []
        cur = meet
        while cur != dst:
            if cur not in pb:
                return RouteMetrics(src, dst, found=False, algorithm="bidirectional", profile=profile.name)
            nxt, eid = pb[cur]
            right.append(eid)
            cur = nxt
        return self._route_from_edges(src, dst, left + right, profile, "bidirectional", expanded)

    # --------------------------------------------------------------- tree
    def _tree_route(
        self, src: int, dst: int, profile: RouteProfile, min_capacity: float = 0.0
    ) -> RouteMetrics:
        path = self.graph.tree(min_capacity).path(src, dst)
        if path is None:
            return RouteMetrics(src, dst, found=False, algorithm="tree", profile=profile.name,
                                reason="not_in_spanning_tree")
        nodes, edges = path
        result = self._route_from_edges(src, dst, edges, profile, "tree")
        if result.found and min_capacity > 0.0 and result.min_capacity + 1.0e-9 < min_capacity:
            return RouteMetrics(
                src, dst, found=False, algorithm="tree", profile=profile.name,
                reason="tree_capacity_too_low",
            )
        return result

    # --------------------------------------------------------------- cache
    def _cache_get(self, key: Tuple[Any, ...]) -> Optional[RouteMetrics]:
        result = self._cache.get(key)
        if result is None:
            return None
        # Lazy validation catches scenarios that mutate Route.available directly.
        for eid in result.edges:
            if not self.graph.edge_available(eid):
                self._cache_remove(key)
                return None
        self._cache.move_to_end(key)
        return result

    def _cache_put(self, key: Tuple[Any, ...], result: RouteMetrics) -> None:
        if key in self._cache:
            self._cache_remove(key)
        self._cache[key] = result
        for eid in result.edges:
            self._edge_index[eid].add(key)
        for node in result.nodes:
            self._node_index[node].add(key)
        while len(self._cache) > self.cache_size:
            old_key, _ = self._cache.popitem(last=False)
            self._remove_dependencies(old_key, _)

    def _remove_dependencies(self, key: Tuple[Any, ...], result: RouteMetrics) -> None:
        for eid in result.edges:
            bucket = self._edge_index.get(eid)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._edge_index.pop(eid, None)
        for node in result.nodes:
            bucket = self._node_index.get(node)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._node_index.pop(node, None)

    def _cache_remove(self, key: Tuple[Any, ...]) -> None:
        result = self._cache.pop(key, None)
        if result is not None:
            self._remove_dependencies(key, result)

    def invalidate_edge(self, edge_id: int) -> int:
        keys = list(self._edge_index.get(edge_id, ()))
        for key in keys:
            self._cache_remove(key)
        if keys:
            self.metrics.cache_invalidations += len(keys)
        return len(keys)

    def invalidate_node(self, node: int) -> int:
        keys = list(self._node_index.get(node, ()))
        for key in keys:
            self._cache_remove(key)
        if keys:
            self.metrics.cache_invalidations += len(keys)
        return len(keys)

    def invalidate_all(self) -> None:
        self.metrics.cache_invalidations += len(self._cache)
        self._cache.clear()
        self._edge_index.clear()
        self._node_index.clear()

    def sync_graph(self) -> None:
        """Resize workspaces after a dynamic node insertion and clear stale paths."""
        n = self.graph.n
        if n != len(self._g):
            self._g = [float("inf")] * n
            self._parent_node = [-1] * n
            self._parent_edge = [-1] * n
            self._seen = [0] * n
            self._closed = [0] * n
            self._xs = [0.0] * n
            self._ys = [0.0] * n
            for pid, planet in self.graph.scenario.planets.items():
                if 0 <= pid < n:
                    self._xs[pid] = planet.x
                    self._ys[pid] = planet.y
            self._stamp = 0
        self.invalidate_all()

    def set_capacity(self, capacity: int) -> None:
        self.cache_size = max(0, int(capacity))
        while len(self._cache) > self.cache_size:
            old_key, old = self._cache.popitem(last=False)
            self._remove_dependencies(old_key, old)

    def cache_stats(self) -> Dict[str, float]:
        return {
            "entries": len(self._cache),
            "capacity": self.cache_size,
            "edge_dependencies": len(self._edge_index),
            "node_dependencies": len(self._node_index),
            "hit_rate": self.metrics.route_cache_hits
            / max(1, self.metrics.route_queries),
        }


@dataclass(slots=True)
class _Label:
    node: int
    vec: Tuple[float, float, float, float]
    prev: Optional["_Label"]
    edge: int
    depth: int
    scalar: float
    active: bool = True


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    strictly = False
    for x, y in zip(a, b):
        if x > y + 1.0e-12:
            return False
        if x + 1.0e-12 < y:
            strictly = True
    return strictly
