"""Command-line interface for Chronos Nexus."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import argparse
import json
import sys
import time

from . import __version__
from .generator import TIERS, generate_scenario, scale_tier
from .io import load_scenario, save_scenario, write_json
from .model import Config
from .simulate import Simulator


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chronos",
        description="Chronos Nexus: autonomous interstellar civilization optimization",
    )
    p.add_argument("--version", action="version", version=f"chronos-nexus {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate/load a galaxy, plan, simulate and score")
    run.add_argument("--tier", choices=list(TIERS), default="small")
    run.add_argument("--input", type=str, default=None, help="scenario JSON/JSON.GZ")
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--horizon", type=float, default=30.0)
    run.add_argument("--events", type=int, default=12)
    run.add_argument("--budget-ms", type=float, default=90_000.0)
    run.add_argument("--memory-mb", type=float, default=4096.0)
    run.add_argument("--proactive", type=int, default=60)
    run.add_argument("--replan-interval", type=float, default=7.0)
    run.add_argument("--policy", choices=["meta", "baseline", "exact"], default="meta")
    run.add_argument("--output", type=str, default=None)
    run.add_argument("--html", type=str, default=None, help="write self-contained dashboard HTML")
    run.add_argument("--no-paths", action="store_true", help="omit per-assignment edge paths")
    run.add_argument("--quiet", action="store_true")

    gen = sub.add_parser("generate", help="write a deterministic synthetic dataset")
    gen.add_argument("--tier", choices=list(TIERS) + ["all"], default="small")
    gen.add_argument("--seed", type=int, default=2026)
    gen.add_argument("--horizon", type=float, default=30.0)
    gen.add_argument("--events", type=int, default=12)
    gen.add_argument("--output", type=str, default=None)
    gen.add_argument("--dir", type=str, default="datasets")
    gen.add_argument("--compact", action="store_true")

    viz = sub.add_parser("dashboard", help="build a self-contained HTML dashboard from a result")
    viz.add_argument("result", type=str)
    viz.add_argument("--output", type=str, default=None)

    bench = sub.add_parser("benchmark", help="run the reproducible benchmark suite")
    bench.add_argument("--tiers", nargs="+", default=["small", "medium", "large"])
    bench.add_argument("--seed", type=int, default=2026)
    bench.add_argument("--budget-ms", type=float, default=180_000.0)
    bench.add_argument("--output", type=str, default="results/benchmark.json")
    bench.add_argument("--figures", type=str, default="results/figures")
    bench.add_argument("--include-extreme", action="store_true")

    return p


def _config(args: argparse.Namespace, scenario) -> Config:
    return Config(
        horizon_days=args.horizon,
        seed=args.seed,
        budget_ms=args.budget_ms,
        memory_mb=args.memory_mb,
        events=args.events,
        proactive_limit=args.proactive,
        replan_interval=args.replan_interval,
        policy=args.policy,
        write_paths=not args.no_paths,
    )


def cmd_run(args: argparse.Namespace) -> int:
    if args.input:
        scenario = load_scenario(args.input)
        if args.tier not in TIERS:
            args.tier = "small"
    else:
        scenario = generate_scenario(
            args.tier, seed=args.seed, horizon_days=args.horizon, event_count=args.events
        )
    config = _config(args, scenario)
    # Keep large outputs manageable unless paths were explicitly requested.
    if args.tier in ("large", "extreme") and not args.no_paths:
        config.write_paths = False
    sim = Simulator(scenario, config)
    t0 = time.perf_counter()
    result = sim.run()
    result["wall_seconds"] = round(time.perf_counter() - t0, 4)
    output = args.output or f"results/run_{args.tier}_{args.seed}.json"
    write_json(output, result, indent=None if args.tier in ("large", "extreme") else 2)
    html = args.html
    if args.html is None: # nese don me i qit veq small edhe medium ne html (if args.html is None and args.tier in ("small", "medium"): )
        html = str(Path(output).with_suffix(".html"))
    if html:
        from .visualize import write_dashboard

        write_dashboard(result, html)
    if not args.quiet:
        s = result["simulation"]
        sc = s["score"]
        print(f"Chronos Nexus {__version__} | {scenario.name}")
        print(f"  planets={scenario.summary()['planets']:,} routes={scenario.summary()['routes']:,} "
              f"missions={s['missions_total']:,} fleet={len(scenario.spacecraft):,}")
        print(f"  quality={sc['quality_score']:.2f} competition={sc['competition_score']:.2f} "
              f"completed={s['missions_completed']} failed={s['missions_failed']} pending={s['missions_pending']}")
        print(f"  delivered={s['delivered_amount']:,.1f} shortage={s['shortage_amount']:,.1f} "
              f"events={result['statistics']['events_handled']} replans={result['statistics']['replans']}")
        print(f"  time={s['execution_seconds']:.2f}s peak={s['peak_memory_mb']:.1f}MB "
              f"nodes_expanded={result['statistics']['nodes_expanded']:,}")
        print(f"  output={output}" + (f" dashboard={html}" if html else ""))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    tiers = list(TIERS) if args.tier == "all" else [args.tier]
    outdir = Path(args.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {"generator": "clustered-ring-v1", "seed": args.seed, "datasets": []}
    for tier in tiers:
        scenario = generate_scenario(
            tier, seed=args.seed, horizon_days=args.horizon, event_count=args.events
        )
        target = args.output if args.output and len(tiers) == 1 else str(outdir / f"{tier}_{args.seed}.json")
        save_scenario(scenario, target, compact=args.compact)
        manifest["datasets"].append(
            {
                "tier": tier,
                "path": target,
                "summary": scenario.summary(),
            }
        )
        print(f"wrote {target} ({scenario.summary()})")
    write_json(outdir / "manifest.json", manifest)
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.result).read_text(encoding="utf-8"))
    from .visualize import write_dashboard

    output = args.output or str(Path(args.result).with_suffix(".html"))
    write_dashboard(data, output)
    print(f"wrote {output}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .experiments import run_benchmark

    run_benchmark(
        tiers=args.tiers,
        seed=args.seed,
        budget_ms=args.budget_ms,
        output=args.output,
        figures=args.figures,
        include_extreme=args.include_extreme,
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "generate":
        return cmd_generate(args)
    if args.command == "dashboard":
        return cmd_dashboard(args)
    if args.command == "benchmark":
        return cmd_benchmark(args)
    parser.print_help()
    return 2
