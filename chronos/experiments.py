"""Reproducible benchmark and figure generator.

Runs the full civilization pipeline at increasing scale, then isolates the
routing, allocation, infrastructure and scheduling components for head-to-head
comparison.  Charts are drawn with Pillow; no plotting dependency is required.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json
import math
import random
import time

from .allocation import AllocationEngine
from .events import Event, EventEngine
from .generator import TIERS, generate_scenario
from .graph import GalaxyGraph
from .infrastructure import InfrastructurePlanner
from .metrics import Metrics
from .model import Config
from .optimizer import CivilizationOptimizer
from .prediction import Predictor
from .routing import PROFILES, RoutePlanner
from .scheduling import Scheduler
from .simulate import run_simulation


def _summary(result: Dict[str, Any], policy: str) -> Dict[str, Any]:
    sim = result["simulation"]
    stats = result["statistics"]
    scope = stats.get("replanning_scope", [])
    preserved = sum(int(x.get("preserved", 0)) for x in scope)
    invalidated = sum(int(x.get("invalidated", 0)) for x in scope)
    recomputed = sum(int(x.get("recomputed_missions", 0)) for x in scope)
    full_replans = sum(1 for x in scope if x.get("mode") == "full")
    incremental_replans = sum(1 for x in scope if x.get("mode") == "incremental")
    return {
        "policy": policy,
        "scenario": result["scenario"],
        "strategy": result["strategy"],
        "quality": sim["score"]["quality_score"],
        "competition": sim["score"]["competition_score"],
        "components": sim["score"]["components"],
        "normalized": sim["score"]["normalized"],
        "missions_completed": sim["missions_completed"],
        "missions_failed": sim["missions_failed"],
        "missions_pending": sim["missions_pending"],
        "missions_total": sim["missions_total"],
        "delivered": sim["delivered_amount"],
        "shortage": sim["shortage_amount"],
        "waste": sim["waste_amount"],
        "assignments": sim["assignments"],
        "builds_completed": sim["builds_completed"],
        "route_failures": sim["route_failures"],
        "execution_seconds": sim["execution_seconds"],
        "peak_memory_mb": sim["peak_memory_mb"],
        "events": stats["events_handled"],
        "replans": stats["replans"],
        "avg_replan_ms": stats["avg_replan_ms"],
        "max_replan_ms": stats["max_replan_ms"],
        "route_queries": stats["route_queries"],
        "cache_hit_rate": stats["cache_hit_rate"],
        "nodes_expanded": stats["nodes_expanded"],
        "schedule_candidates": stats["schedule_candidates"],
        "search_reduction": stats["search_space_reduction_pct"],
        "cache_invalidations": stats.get("cache_invalidations", 0),
        "replan_preserved": preserved,
        "replan_invalidated": invalidated,
        "replan_recomputed_missions": recomputed,
        "full_replans": full_replans,
        "incremental_replans": incremental_replans,
        "incremental_preservation": round(
            preserved / max(1, preserved + invalidated), 4
        ),
        "replan_scope": stats["replanning_scope"][-6:],
    }


def _run_policy(tier: str, policy: str, seed: int, budget_ms: float) -> Dict[str, Any]:
    scenario = generate_scenario(
        tier, seed=seed, horizon_days=30.0, event_count=12
    )
    config = Config(
        horizon_days=30.0,
        seed=seed,
        budget_ms=budget_ms,
        memory_mb=4096.0,
        events=12,
        proactive_limit=40,
        policy=policy,
        replan_interval=7.0,
        write_paths=False,
    )
    result = run_simulation(scenario, config)
    return _summary(result, policy)


# ---------------------------------------------------------------------------
# Component benchmarks
# ---------------------------------------------------------------------------
def routing_benchmark(seed: int, queries: int = 24) -> Dict[str, Any]:
    scenario = generate_scenario("small", seed=seed)
    graph = GalaxyGraph(scenario)
    metrics = Metrics()
    planner = RoutePlanner(graph, metrics, Config(max_route_expansions=200_000))
    rng = random.Random(seed + 5)
    pairs = []
    while len(pairs) < queries:
        a = rng.randrange(len(scenario.planets))
        b = rng.randrange(len(scenario.planets))
        if a != b:
            pairs.append((a, b))
    strategies = ["astar", "dijkstra", "bidirectional", "tree"]
    out: Dict[str, Any] = {}
    for strategy in strategies:
        t0 = time.perf_counter()
        total_dist = total_time = total_risk = 0.0
        found = 0
        expanded0 = metrics.nodes_expanded
        queries0 = metrics.route_queries
        for a, b in pairs:
            r = planner.route(a, b, profile="balanced", strategy=strategy, use_cache=False)
            if r.found:
                found += 1
                total_dist += r.distance
                total_time += r.time
                total_risk += r.risk
        dt = time.perf_counter() - t0
        out[strategy] = {
            "queries": queries,
            "found": found,
            "avg_ms": round(dt / queries * 1000.0, 4),
            "avg_distance": round(total_dist / max(1, found), 3),
            "avg_time": round(total_time / max(1, found), 3),
            "avg_risk": round(total_risk / max(1, found), 5),
            "nodes_expanded": metrics.nodes_expanded - expanded0,
            "route_queries": metrics.route_queries - queries0,
        }
    # Pareto front size on a smaller sample (labels are deliberately bounded).
    pareto_queries = min(10, queries)
    t0 = time.perf_counter()
    sizes = []
    for a, b in pairs[:pareto_queries]:
        front = planner.pareto(a, b, "balanced", max_expansions=30_000)
        sizes.append(len(front))
    dt = time.perf_counter() - t0
    out["pareto"] = {
        "queries": pareto_queries,
        "avg_front_size": round(sum(sizes) / max(1, len(sizes)), 3),
        "max_front_size": max(sizes) if sizes else 0,
        "avg_ms": round(dt / max(1, pareto_queries) * 1000.0, 4),
        "labels_generated": metrics.pareto_labels_generated,
        "labels_pruned": metrics.pareto_labels_pruned,
    }
    out["cache"] = planner.cache_stats()
    return out


def allocation_benchmark(seed: int) -> Dict[str, Any]:
    scenario = generate_scenario("small", seed=seed)
    graph = GalaxyGraph(scenario)
    metrics = Metrics()
    cfg = Config()
    planner = RoutePlanner(graph, metrics, cfg)
    predictions = Predictor(metrics, cfg).predict(
        scenario, 0.0, scenario.horizon_days
    )
    engine = AllocationEngine(scenario, graph, planner, metrics, cfg)
    out: Dict[str, Any] = {}
    for strategy in ("mcmf", "cwaf"):
        t0 = time.perf_counter()
        res = engine.allocate(
            predictions,
            0.0,
            scenario.horizon_days,
            strategy=strategy,
            max_sinks=60,
            max_donors_per_sink=8,
            route_strategy="astar",
        )
        out[strategy] = {
            "seconds": round(time.perf_counter() - t0, 4),
            "flows": len(res.flows),
            "transferred": round(res.total_transferred, 2),
            "cost": round(res.total_cost, 4),
            "unmet": len(res.unmet),
            "candidates": res.candidates_evaluated,
        }
    out["mcmf"]["augmentations"] = metrics.flow_augmentations
    return out


def infrastructure_benchmark(seed: int) -> Dict[str, Any]:
    scenario = generate_scenario("small", seed=seed)
    graph = GalaxyGraph(scenario)
    metrics = Metrics()
    cfg = Config()
    planner = RoutePlanner(graph, metrics, cfg)
    predictions = Predictor(metrics, cfg).predict(scenario, 0.0, 30.0)
    engine = InfrastructurePlanner(metrics, cfg)
    out: Dict[str, Any] = {}
    for strategy in ("greedy", "dp", "bnb"):
        t0 = time.perf_counter()
        res = engine.plan(scenario, predictions, 0.0, scenario.budget, strategy=strategy, enforce_science=False)
        out[strategy] = {
            "seconds": round(time.perf_counter() - t0, 4),
            "projects": len(res.decisions),
            "cost": round(res.total_cost, 2),
            "value": round(res.total_value, 3),
            "states": res.states,
            "optimality_gap": round(res.optimality_gap, 5),
        }
    return out


def scheduling_benchmark(seed: int) -> Dict[str, Any]:
    scenario = generate_scenario("small", seed=seed)
    graph = GalaxyGraph(scenario)
    metrics = Metrics()
    cfg = Config(max_route_expansions=120_000)
    planner = RoutePlanner(graph, metrics, cfg)
    scheduler = Scheduler(scenario, graph, planner, metrics, cfg)
    out: Dict[str, Any] = {}
    for strategy in ("greedy", "greedy_ls", "beam"):
        t0 = time.perf_counter()
        r = scheduler.schedule(
            scenario.missions, 0.0, strategy=strategy, route_strategy="astar"
        )
        out[strategy] = {
            "seconds": round(time.perf_counter() - t0, 4),
            "assignments": len(r.assignments),
            "unassigned": len(r.unassigned),
            "on_time": r.on_time,
            "delayed": r.delayed,
            "objective": round(r.objective, 2),
            "states": r.states,
            "candidates": r.candidates,
        }
    # Exact B&B on a tiny prefix with a reduced fleet demonstrates the exponential
    # regime and is not intended to scale to thousands of missions.
    tiny = scenario.missions[:7]
    t0 = time.perf_counter()
    rb = scheduler.schedule(tiny, 0.0, strategy="bnb", route_strategy="astar")
    out["bnb_7_missions"] = {
        "seconds": round(time.perf_counter() - t0, 4),
        "assignments": len(rb.assignments),
        "objective": round(rb.objective, 2),
        "states": rb.states,
        "candidates": rb.candidates,
    }
    return out


def dynamic_replan_benchmark(seed: int, collapses: int = 7) -> Dict[str, Any]:
    """Measure event-scoped repair against a cold full replan.

    Each trial disables an edge that lies on a different planned assignment, so
    the invalidation dependency actually fires.  A cold full plan is measured on
    a freshly generated equivalent galaxy for comparison.
    """
    scenario = generate_scenario("small", seed=seed, event_count=0)
    cfg = Config(
        horizon_days=30,
        seed=seed,
        events=0,
        proactive_limit=0,
        replan_interval=0,
        budget_ms=120_000,
        write_paths=False,
    )
    opt = CivilizationOptimizer(scenario, cfg)
    plan = opt.full_plan(0.0, create_proactive=False)
    engine = EventEngine(scenario, opt.graph, opt.metrics, seed=seed + 77)
    records = []
    used_edges = set()
    for i in range(collapses):
        target = None
        for a in opt.plan.assignments:
            if a.status != "planned":
                continue
            for eid in a.path_edges:
                if eid not in used_edges:
                    target = (a, eid)
                    break
            if target:
                break
        if target is None:
            break
        a, eid = target
        used_edges.add(eid)
        ev = Event(
            id=f"R{i}",
            time=0.5 + i * 0.4,
            type="route_unavailable",
            target=eid,
            severity=1.0,
        )
        impact = engine.apply(ev, 0.5 + i * 0.4)
        t0 = time.perf_counter()
        opt.handle_event(impact, 0.5 + i * 0.4)
        elapsed = (time.perf_counter() - t0) * 1000.0
        rec = opt.plan.replans[-1]
        records.append(
            {
                "event": i,
                "edge": eid,
                "invalidated": rec.get("invalidated_assignments", 0),
                "preserved": rec.get("preserved_assignments", 0),
                "recomputed_missions": rec.get("recomputed_missions", 0),
                "cache_invalidations": rec.get("route_cache_invalidations", 0),
                "elapsed_ms": round(elapsed, 3),
                "mode": rec.get("mode"),
            }
        )
    # Cold full-plan baseline, averaged over three independent galaxies.
    cold_times = []
    for k in range(3):
        sc = generate_scenario("small", seed=seed + k, event_count=0)
        o = CivilizationOptimizer(
            sc,
            Config(
                horizon_days=30,
                seed=seed + k,
                events=0,
                proactive_limit=0,
                replan_interval=0,
                budget_ms=120_000,
                write_paths=False,
            ),
        )
        t0 = time.perf_counter()
        o.full_plan(0.0, create_proactive=False)
        cold_times.append((time.perf_counter() - t0) * 1000.0)
    cold = sum(cold_times) / max(1, len(cold_times))
    avg = sum(r["elapsed_ms"] for r in records) / max(1, len(records))
    preserved = sum(r["preserved"] for r in records)
    invalidated = sum(r["invalidated"] for r in records)
    return {
        "trials": records,
        "avg_incremental_ms": round(avg, 3),
        "avg_cold_full_ms": round(cold, 3),
        "speedup": round(cold / max(1.0, avg), 3),
        "preserved_assignments": preserved,
        "invalidated_assignments": invalidated,
        "preservation_rate": round(preserved / max(1, preserved + invalidated), 4),
        "full_modes": sum(1 for r in records if r["mode"] == "full"),
    }


# ---------------------------------------------------------------------------
# Chart primitives (Pillow)
# ---------------------------------------------------------------------------
def _pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
        return Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Pillow is required to render benchmark figures") from exc


def _font(size: int = 16):
    _, _, ImageFont = _pil()
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _line_chart(
    path: Path,
    title: str,
    labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[float], str]],
    ylabel: str,
    logy: bool = False,
) -> None:
    Image, ImageDraw, _ = _pil()
    W, H = 1000, 560
    img = Image.new("RGB", (W, H), (8, 14, 26))
    d = ImageDraw.Draw(img)
    d.text((34, 24), title, fill=(225, 237, 255), font=_font(24))
    left, right, top, bottom = 92, 48, 92, 74
    plotw, ploth = W - left - right, H - top - bottom
    all_vals = [v for _, vals, _ in series for v in vals if v > 0] or [1.0]
    if logy:
        ymin = math.floor(math.log10(min(all_vals)))
        ymax = math.ceil(math.log10(max(all_vals)))
        if ymax == ymin:
            ymax += 1

        def ypos(v: float) -> float:
            v = max(1e-9, v)
            return top + ploth * (1.0 - (math.log10(v) - ymin) / (ymax - ymin))

        for k in range(ymin, ymax + 1):
            y = ypos(10**k)
            d.line((left, y, W - right, y), fill=(34, 50, 79))
            d.text((left - 10, y - 8), f"1e{k}", fill=(127, 147, 183), font=_font(12), anchor="ra")
    else:
        vmax = max(all_vals) * 1.12
        vmin = 0.0

        def ypos(v: float) -> float:
            return top + ploth * (1.0 - (v - vmin) / max(1e-9, vmax - vmin))

        for i in range(6):
            v = vmax * i / 5
            y = ypos(v)
            d.line((left, y, W - right, y), fill=(34, 50, 79))
            d.text((left - 10, y - 8), f"{v:,.2f}", fill=(127, 147, 183), font=_font(12), anchor="ra")
    d.line((left, H - bottom, W - right, H - bottom), fill=(60, 84, 121), width=2)
    d.line((left, top, left, H - bottom), fill=(60, 84, 121), width=2)
    n = len(labels)
    for i, lab in enumerate(labels):
        x = left + (i + 0.5) / max(1, n) * plotw
        d.text((x, H - bottom + 16), lab, fill=(171, 190, 218), font=_font(13), anchor="ma")
    for name, vals, color in series:
        pts = []
        for i, v in enumerate(vals):
            x = left + (i + 0.5) / max(1, n) * plotw
            pts.append((x, ypos(v)))
            d.ellipse((x - 5, ypos(v) - 5, x + 5, ypos(v) + 5), fill=color)
        if len(pts) >= 2:
            d.line(pts, fill=color, width=3, joint="curve")
        d.text((pts[-1][0] + 10, pts[-1][1] - 8), f"{vals[-1]:,.2f}", fill=color, font=_font(13))
    # Legend
    lx = left
    for name, vals, color in series:
        d.line((lx, 62, lx + 26, 62), fill=color, width=4)
        d.text((lx + 34, 54), name, fill=(200, 216, 238), font=_font(13))
        lx += 210
    d.text((left, H - 34), ylabel, fill=(127, 147, 183), font=_font(13))
    img.save(path)


def _stacked_bar(
    path: Path,
    title: str,
    labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[float], str]],
    ylabel: str,
) -> None:
    Image, ImageDraw, _ = _pil()
    W, H = 1000, 560
    img = Image.new("RGB", (W, H), (8, 14, 26))
    d = ImageDraw.Draw(img)
    d.text((34, 24), title, fill=(225, 237, 255), font=_font(24))
    left, right, top, bottom = 92, 48, 92, 82
    plotw, ploth = W - left - right, H - top - bottom
    totals = [sum(s[1][i] for s in series) for i in range(len(labels))]
    vmax = max(totals or [1]) * 1.12
    for i in range(6):
        v = vmax * i / 5
        y = top + ploth * (1 - v / vmax)
        d.line((left, y, W - right, y), fill=(34, 50, 79))
        d.text((left - 10, y - 8), f"{v:,.0f}", fill=(127, 147, 183), font=_font(12), anchor="ra")
    n = len(labels)
    bw = plotw / max(1, n) * 0.58
    for i, lab in enumerate(labels):
        x = left + (i + 0.5) / max(1, n) * plotw - bw / 2
        base = H - bottom
        for name, vals, color in series:
            h = (vals[i] / vmax) * ploth
            d.rectangle((x, base - h, x + bw, base), fill=color)
            if h > 18:
                d.text((x + bw / 2, base - h / 2), f"{vals[i]:,.0f}", fill=(8, 14, 26), font=_font(11), anchor="mm")
            base -= h
        d.text((x + bw / 2, H - bottom + 16), lab, fill=(171, 190, 218), font=_font(13), anchor="ma")
    lx = left
    for name, vals, color in series:
        d.rectangle((lx, 54, lx + 18, 70), fill=color)
        d.text((lx + 24, 54), name, fill=(200, 216, 238), font=_font(13))
        lx += 190
    d.text((left, H - 34), ylabel, fill=(127, 147, 183), font=_font(13))
    img.save(path)


def _bar_chart(
    path: Path,
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    ylabel: str,
    color: str = "#54e6ff",
) -> None:
    Image, ImageDraw, _ = _pil()
    W, H = 1000, 520
    img = Image.new("RGB", (W, H), (8, 14, 26))
    d = ImageDraw.Draw(img)
    d.text((34, 24), title, fill=(225, 237, 255), font=_font(24))
    left, right, top, bottom = 92, 48, 86, 82
    plotw, ploth = W - left - right, H - top - bottom
    vmax = max(values or [1]) * 1.18
    for i in range(6):
        v = vmax * i / 5
        y = top + ploth * (1 - v / vmax)
        d.line((left, y, W - right, y), fill=(34, 50, 79))
        d.text((left - 10, y - 8), f"{v:,.2f}", fill=(127, 147, 183), font=_font(12), anchor="ra")
    n = len(labels)
    bw = plotw / max(1, n) * 0.56
    for i, lab in enumerate(labels):
        x = left + (i + 0.5) / max(1, n) * plotw - bw / 2
        h = values[i] / vmax * ploth
        d.rectangle((x, H - bottom - h, x + bw, H - bottom), fill=color)
        d.text((x + bw / 2, H - bottom - h - 18), f"{values[i]:,.3f}", fill=(225, 237, 255), font=_font(12), anchor="ma")
        d.text((x + bw / 2, H - bottom + 16), lab, fill=(171, 190, 218), font=_font(13), anchor="ma")
    d.text((left, H - 34), ylabel, fill=(127, 147, 183), font=_font(13))
    img.save(path)


def _hex(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i:i+2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------
def run_benchmark(
    tiers: Sequence[str] = ("small", "medium", "large"),
    seed: int = 2026,
    budget_ms: float = 180_000.0,
    output: str = "results/benchmark.json",
    figures: str = "results/figures",
    include_extreme: bool = False,
) -> Dict[str, Any]:
    tiers = list(tiers)
    if include_extreme and "extreme" not in tiers:
        tiers.append("extreme")
    results_dir = Path(output).parent
    results_dir.mkdir(parents=True, exist_ok=True)
    figdir = Path(figures)
    figdir.mkdir(parents=True, exist_ok=True)
    runs: List[Dict[str, Any]] = []
    for tier in tiers:
        print(f"[benchmark] {tier}: meta policy", flush=True)
        runs.append(_run_policy(tier, "meta", seed, budget_ms))
        if tier in ("small", "medium"):
            print(f"[benchmark] {tier}: baseline policy", flush=True)
            runs.append(_run_policy(tier, "baseline", seed, budget_ms))
    print("[benchmark] component benchmarks", flush=True)
    routing = routing_benchmark(seed)
    allocation = allocation_benchmark(seed)
    infrastructure = infrastructure_benchmark(seed)
    scheduling = scheduling_benchmark(seed)
    dynamic = dynamic_replan_benchmark(seed)
    payload = {
        "generated_by": "chronos-nexus",
        "seed": seed,
        "budget_ms": budget_ms,
        "tiers": tiers,
        "runs": runs,
        "algorithm_comparison": {
            "routing": routing,
            "allocation": allocation,
            "infrastructure": infrastructure,
            "scheduling": scheduling,
            "dynamic_replanning": dynamic,
        },
        "figures": [],
    }
    # Figures from the meta-policy runs at each tier.
    meta_runs = [r for r in runs if r["policy"] == "meta"]
    meta_runs.sort(key=lambda r: r["scenario"]["planets"])
    labels = [f"{r['scenario']['planets']:,}/{r['scenario']['routes']:,}" for r in meta_runs]
    _line_chart(
        figdir / "scalability_runtime.png",
        "Execution time vs galaxy size",
        labels,
        [("wall seconds", [r["execution_seconds"] for r in meta_runs], "#54e6ff")],
        "lower is better · x: planets / routes",
        logy=True,
    )
    _line_chart(
        figdir / "scalability_quality.png",
        "Civilization quality and resource security",
        labels,
        [
            ("quality", [r["quality"] for r in meta_runs], "#9ef27a"),
            ("resource security ×100", [r["normalized"]["resource_security"] * 100 for r in meta_runs], "#ffcc66"),
        ],
        "score / percentage",
    )
    _line_chart(
        figdir / "scalability_memory.png",
        "Peak traced memory",
        labels,
        [("peak MB", [r["peak_memory_mb"] for r in meta_runs], "#b18cff")],
        "tracemalloc peak · lower is better",
    )
    _stacked_bar(
        figdir / "mission_outcomes.png",
        "Mission outcomes by tier",
        [r["scenario"]["tier"] if "tier" in r["scenario"] else str(r["scenario"]["planets"]) for r in meta_runs],
        [
            ("completed", [r["missions_completed"] for r in meta_runs], "#9ef27a"),
            ("failed/partial", [r["missions_failed"] for r in meta_runs], "#ff6b7a"),
            ("pending at horizon", [r["missions_pending"] for r in meta_runs], "#ffcc66"),
        ],
        "missions",
    )
    route_labels = ["A*", "Dijkstra", "Bidir.", "Tree", "Pareto"]
    route_values = [
        routing.get("astar", {}).get("avg_ms", 0),
        routing.get("dijkstra", {}).get("avg_ms", 0),
        routing.get("bidirectional", {}).get("avg_ms", 0),
        routing.get("tree", {}).get("avg_ms", 0),
        routing.get("pareto", {}).get("avg_ms", 0),
    ]
    _bar_chart(
        figdir / "routing_runtime.png",
        "Route engine query time (small galaxy)",
        route_labels,
        route_values,
        "milliseconds per query",
        "#54e6ff",
    )
    sched_labels = ["Greedy", "Greedy+LS", "Beam"]
    sched_values = [
        scheduling["greedy"]["objective"],
        scheduling["greedy_ls"]["objective"],
        scheduling["beam"]["objective"],
    ]
    _bar_chart(
        figdir / "scheduling_objective.png",
        "Scheduling objective (higher is better)",
        sched_labels,
        sched_values,
        "55 chunks · 24 ships · beam trades runtime for quality",
        "#9ef27a",
    )
    _bar_chart(
        figdir / "allocation_transfer.png",
        "Resource allocation: transferred tonnage",
        ["MCMF", "CWAF"],
        [allocation["mcmf"]["transferred"], allocation["cwaf"]["transferred"]],
        "tonnes",
        "#b18cff",
    )
    _bar_chart(
        figdir / "infrastructure_value.png",
        "Infrastructure plan value",
        ["Greedy", "DP", "B&B"],
        [infrastructure["greedy"]["value"], infrastructure["dp"]["value"], infrastructure["bnb"]["value"]],
        "value",
        "#ffcc66",
    )
    _bar_chart(
        figdir / "replan_latency.png",
        "Incremental re-plan latency",
        ["avg", "max"],
        [
            meta_runs[-1]["avg_replan_ms"] if meta_runs else 0,
            meta_runs[-1]["max_replan_ms"] if meta_runs else 0,
        ],
        "milliseconds (largest tested tier)",
        "#ff9f6b",
    )
    _bar_chart(
        figdir / "incremental_vs_cold.png",
        "Event-scoped repair vs cold full plan",
        ["Incremental", "Cold full"],
        [dynamic["avg_incremental_ms"], dynamic["avg_cold_full_ms"]],
        "milliseconds · 7 route-collapse trials",
        "#54e6ff",
    )
    payload["figures"] = sorted(str(p) for p in figdir.glob("*.png"))

    # Markdown report for the README.
    lines = ["# Benchmark results", "", f"Seed `{seed}`, budget `{budget_ms} ms`.", ""]
    lines.append("| Tier | Planets | Routes | Missions | Quality | Competition | Completed | Failed | Time (s) | Peak MB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in meta_runs:
        sc = r["scenario"]
        lines.append(
            f"| {sc.get('tier','custom')} | {sc['planets']:,} | {sc['routes']:,} | {r['missions_total']:,} | "
            f"{r['quality']:.2f} | {r['competition']:.2f} | {r['missions_completed']} | {r['missions_failed']} | "
            f"{r['execution_seconds']:.2f} | {r['peak_memory_mb']:.1f} |"
        )
    lines += [
        "",
        "| Tier | Policy | Quality | Competition | Completed | Time (s) | Peak MB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        sc = r["scenario"]
        lines.append(
            f"| {sc.get('tier','custom')} | {r['policy']} | {r['quality']:.2f} | {r['competition']:.2f} | "
            f"{r['missions_completed']} | {r['execution_seconds']:.2f} | {r['peak_memory_mb']:.1f} |"
        )
    lines += [
        "",
        "| Tier | Replans | Incremental | Full | Preserved assignments | Invalidated | Preserved % | Avg ms | Max ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in meta_runs:
        sc = r["scenario"]
        lines.append(
            f"| {sc.get('tier','custom')} | {r['replans']} | {r['incremental_replans']} | {r['full_replans']} | "
            f"{r['replan_preserved']:,} | {r['replan_invalidated']:,} | {100*r['incremental_preservation']:.1f}% | "
            f"{r['avg_replan_ms']:.1f} | {r['max_replan_ms']:.1f} |"
        )
    lines += [
        "",
        "## Algorithm comparison",
        "",
        "| Routing | avg ms | avg distance | avg risk | nodes |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("astar", "dijkstra", "bidirectional", "tree"):
        v = routing[k]
        lines.append(f"| {k} | {v['avg_ms']:.3f} | {v['avg_distance']:.1f} | {v['avg_risk']:.4f} | {v['nodes_expanded']:,} |")
    lines.append(
        f"| pareto | {routing['pareto']['avg_ms']:.3f} | n/a | n/a | "
        f"{routing['pareto']['labels_generated']:,} labels, {routing['pareto']['labels_pruned']:,} pruned |"
    )
    lines += [
        "",
        "| Allocation | transferred | cost | unmet | seconds |",
        "|---|---:|---:|---:|---:|",
        f"| MCMF | {allocation['mcmf']['transferred']:,.0f} | {allocation['mcmf']['cost']:.2f} | {allocation['mcmf']['unmet']} | {allocation['mcmf']['seconds']:.3f} |",
        f"| CWAF | {allocation['cwaf']['transferred']:,.0f} | {allocation['cwaf']['cost']:.2f} | {allocation['cwaf']['unmet']} | {allocation['cwaf']['seconds']:.3f} |",
        "",
        "| Infrastructure | value | cost | states | gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("greedy", "dp", "bnb"):
        v = infrastructure[k]
        lines.append(f"| {k} | {v['value']:.2f} | {v['cost']:.0f} | {v['states']:,} | {v['optimality_gap']:.4f} |")
    lines += [
        "",
        "| Scheduler | assignments | delayed | objective | seconds | states |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("greedy", "greedy_ls", "beam"):
        v = scheduling[k]
        lines.append(f"| {k} | {v['assignments']} | {v['delayed']} | {v['objective']:.1f} | {v['seconds']:.3f} | {v['states']:,} |")
    lines += [
        "",
        "## Incremental vs cold replanning",
        "",
        f"Seven planned-assignment route collapses were injected. Average incremental "
        f"repair **{dynamic['avg_incremental_ms']:.1f} ms** vs cold full plan "
        f"**{dynamic['avg_cold_full_ms']:.1f} ms** ({dynamic['speedup']:.1f}x). "
        f"Preserved {dynamic['preserved_assignments']} assignments; invalidated "
        f"{dynamic['invalidated_assignments']}; preservation rate "
        f"{100*dynamic['preservation_rate']:.1f}%.",
        "",
        "| Trial | Invalidated | Preserved | Recomputed | Cache invalidations | ms | Mode |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for t in dynamic["trials"]:
        lines.append(
            f"| {t['event']} | {t['invalidated']} | {t['preserved']} | {t['recomputed_missions']} | "
            f"{t['cache_invalidations']} | {t['elapsed_ms']:.1f} | {t['mode']} |"
        )
    (results_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["markdown"] = str(results_dir / "benchmark.md")
    Path(output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[benchmark] wrote {output} and {len(payload['figures'])} figures", flush=True)
    return payload
