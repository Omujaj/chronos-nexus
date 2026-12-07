"""Self-contained operations dashboard for a Chronos Nexus result.

No CDN, no external JavaScript, no build step: the output is one portable HTML
file with inline SVG and data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import html
import json
import math


BG = "#050914"
PANEL = "#0b1426"
PANEL2 = "#0f1b31"
GRID = "#22324f"
TEXT = "#d9e7ff"
MUTED = "#7f93b7"
CYAN = "#54e6ff"
LIME = "#9ef27a"
AMBER = "#ffcc66"
RED = "#ff6b7a"
VIOLET = "#b18cff"


def fmt(x: Any, digits: int = 0) -> str:
    try:
        v = float(x)
    except Exception:
        return str(x)
    if abs(v) >= 1e9:
        return f"{v/1e9:.2f}B"
    if abs(v) >= 1e6:
        return f"{v/1e6:.2f}M"
    if abs(v) >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{v:,.{digits}f}"


def esc(s: Any) -> str:
    return html.escape(str(s))


def _bar(value: float, maximum: float, color: str, width: int = 360) -> str:
    frac = 0.0 if maximum <= 0 else max(0.0, min(1.0, value / maximum))
    return (
        f'<rect x="0" y="0" width="{width}" height="10" rx="5" fill="{GRID}"/>'
        f'<rect x="0" y="0" width="{max(2, frac*width):.1f}" height="10" rx="5" fill="{color}"/>'
    )


def _galaxy_map(data: Dict[str, Any], w: int = 760, h: int = 500) -> str:
    planets = data.get("planet_snapshot", [])
    assignments = data.get("plan", {}).get("assignments", [])
    coords = {int(p["id"]): (float(p["x"]), float(p["y"])) for p in planets}
    popmax = max([float(p.get("population", 0)) for p in planets] or [1.0])
    lines: List[str] = []
    seen = 0
    for a in assignments:
        if seen >= 90:
            break
        nodes = a.get("path_nodes") or []
        pts = [coords[n] for n in nodes if n in coords]
        if len(pts) < 2:
            continue
        seen += 1
        color = RED if a.get("status") == "failed" else CYAN
        opacity = 0.17 if a.get("status") != "failed" else 0.35
        d = "M " + " L ".join(f"{x/1000*w:.1f},{h-y/1000*h:.1f}" for x, y in pts)
        lines.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="0.8" opacity="{opacity}"/>'
        )
    dots: List[str] = []
    for p in planets:
        x = float(p["x"]) / 1000.0 * w
        y = h - float(p["y"]) / 1000.0 * h
        pop = float(p.get("population", 0))
        r = 1.8 + 4.6 * (max(pop, 1.0) / max(popmax, 1.0)) ** 0.28
        strategic = float(p.get("strategic", 0.5))
        color = CYAN if strategic < 0.35 else VIOLET if strategic < 0.62 else AMBER
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="{color}" opacity="0.82">'
            f'<title>{esc(p.get("name","?"))} · pop {fmt(pop)} · tech {p.get("tech",0):.2f}</title></circle>'
        )
    return f"""
    <svg viewBox="0 0 {w} {h}" class="galaxy" role="img" aria-label="Galaxy map">
      <defs>
        <radialGradient id="core" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#1b3d66" stop-opacity="0.55"/>
          <stop offset="100%" stop-color="#050914" stop-opacity="0"/>
        </radialGradient>
        <pattern id="stars" width="46" height="46" patternUnits="userSpaceOnUse">
          <circle cx="6" cy="12" r="0.7" fill="#7f93b7" opacity="0.45"/>
          <circle cx="30" cy="35" r="0.5" fill="#54e6ff" opacity="0.35"/>
        </pattern>
      </defs>
      <rect width="{w}" height="{h}" fill="{BG}"/>
      <rect width="{w}" height="{h}" fill="url(#stars)"/>
      <circle cx="{w/2}" cy="{h/2}" r="{w*0.48}" fill="url(#core)"/>
      <g>{"".join(lines)}</g>
      <g>{"".join(dots)}</g>
      <g font-size="11" fill="{MUTED}">
        <circle cx="24" cy="24" r="4" fill="{CYAN}"/><text x="34" y="28">low strategic</text>
        <circle cx="150" cy="24" r="4" fill="{VIOLET}"/><text x="160" y="28">medium</text>
        <circle cx="245" cy="24" r="4" fill="{AMBER}"/><text x="255" y="28">high strategic</text>
      </g>
    </svg>"""


def _timeline(data: Dict[str, Any], w: int = 880, h: int = 390) -> str:
    assignments = sorted(
        data.get("plan", {}).get("assignments", []),
        key=lambda a: float(a.get("departure", 0)),
    )[:64]
    horizon = max(1.0, float(data.get("scenario", {}).get("horizon_days", 30)))
    left, right, top, bottom = 130, 24, 30, 34
    plotw = w - left - right
    ploth = h - top - bottom
    rows = max(1, len(assignments))
    rh = max(4.0, ploth / rows)
    grid = []
    for d in range(0, int(horizon) + 1, max(1, int(horizon // 6) or 1)):
        x = left + d / horizon * plotw
        grid.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{h-bottom}" stroke="{GRID}" stroke-width="0.6"/>')
        grid.append(f'<text x="{x:.1f}" y="{h-12}" fill="{MUTED}" font-size="10" text-anchor="middle">d{d}</text>')
    bars = []
    for i, a in enumerate(assignments):
        dep = max(0.0, min(horizon, float(a.get("departure", 0))))
        arr = max(dep + 0.25, min(horizon + 0.5, float(a.get("arrival", dep + 1))))
        x = left + dep / horizon * plotw
        bw = max(2.0, (arr - dep) / horizon * plotw)
        y = top + i * rh
        note = str(a.get("note", ""))
        p_on = 1.0
        if "p_on_time=" in note:
            try:
                p_on = float(note.split("p_on_time=")[1].split()[0])
            except Exception:
                p_on = 1.0
        color = RED if a.get("status") == "failed" else (LIME if p_on >= 0.55 else AMBER)
        bars.append(
            f'<rect x="{x:.1f}" y="{y+0.4:.1f}" width="{bw:.1f}" height="{max(2.2,rh-1.4):.1f}" rx="2" fill="{color}" opacity="0.82">'
            f'<title>{esc(a.get("mission_id"))} → {esc(a.get("destination"))} · {esc(a.get("craft_id"))} · {fmt(a.get("cargo"),1)}t · p_on={p_on:.2f}</title></rect>'
        )
        if i < 38:
            bars.append(
                f'<text x="{left-8}" y="{y+rh*0.72:.1f}" fill="{MUTED}" font-size="9.5" text-anchor="end">{esc(a.get("mission_id"))} · {esc(a.get("craft_id"))}</text>'
            )
    return f"""
    <svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Mission schedule">
      <rect width="{w}" height="{h}" fill="{BG}"/>
      {''.join(grid)}
      <text x="{left}" y="16" fill="{TEXT}" font-size="12" font-weight="600">MISSION EXECUTION WINDOW</text>
      <text x="{w-right}" y="16" fill="{MUTED}" font-size="10" text-anchor="end">green on-time · amber risk/late · red failure</text>
      {''.join(bars)}
    </svg>"""


def _sparkline(values: Sequence[float], w: int = 360, h: int = 100, color: str = CYAN) -> str:
    if not values:
        return ""
    vmin, vmax = min(values), max(values)
    span = max(1e-9, vmax - vmin)
    pts = []
    for i, v in enumerate(values):
        x = i / max(1, len(values) - 1) * (w - 8) + 4
        y = h - 8 - (v - vmin) / span * (h - 20)
        pts.append(f"{x:.1f},{y:.1f}")
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>'


def _replan_chart(data: Dict[str, Any], w: int = 400, h: int = 180) -> str:
    reps = data.get("plan", {}).get("replans", [])
    values = [float(r.get("elapsed_ms", 0)) for r in reps][-18:]
    labels = [str(r.get("event", ""))[:12] for r in reps][-18:]
    if not values:
        return f'<svg viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="{BG}"/><text x="20" y="40" fill="{MUTED}" font-size="12">no replans</text></svg>'
    vmax = max(values + [1.0])
    bw = (w - 50) / max(1, len(values))
    bars = []
    for i, v in enumerate(values):
        bh = (v / vmax) * (h - 60)
        x = 36 + i * bw
        y = h - 32 - bh
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*0.72:.1f}" height="{bh:.1f}" rx="2" fill="{VIOLET}" opacity="0.82">'
            f'<title>{esc(labels[i])}: {v:.1f} ms</title></rect>'
        )
    return f"""
    <svg viewBox="0 0 {w} {h}" class="chart">
      <rect width="{w}" height="{h}" fill="{BG}"/>
      <text x="18" y="18" fill="{TEXT}" font-size="12" font-weight="600">RE-PLAN LATENCY (ms)</text>
      <line x1="30" y1="{h-32}" x2="{w-8}" y2="{h-32}" stroke="{GRID}"/>
      {''.join(bars)}
      <text x="{w-8}" y="{h-10}" fill="{MUTED}" font-size="9" text-anchor="end">last {len(values)} replans · max {vmax:.0f} ms</text>
    </svg>"""


def _quality_bars(score: Dict[str, Any]) -> str:
    comps = score.get("components", {})
    maxima = {
        "population_survival": 30,
        "resource_security": 24,
        "economic_growth": 14,
        "scientific_progress": 10,
        "territorial_expansion": 7,
        "mission_success": 15,
    }
    colors = [LIME, CYAN, VIOLET, AMBER, "#ff9f6b", "#6be3c2"]
    rows = []
    for i, (k, v) in enumerate(comps.items()):
        rows.append(
            f'<div class="qrow"><div class="qlabel">{esc(k.replace("_"," ").title())}</div>'
            f'<div class="qbar"><svg viewBox="0 0 360 10" width="100%" height="10">{_bar(float(v), maxima.get(k,1), colors[i%len(colors)])}</svg></div>'
            f'<div class="qval">{float(v):.1f}<span>/{maxima.get(k,1)}</span></div></div>'
        )
    return "".join(rows)


def _event_rows(data: Dict[str, Any], limit: int = 16) -> str:
    rows = []
    for e in data.get("events", [])[-limit:][::-1]:
        typ = str(e.get("type", ""))
        color = RED if typ in ("mission_failure", "spacecraft_destroyed") else (
            AMBER if "route" in typ or "block" in typ else CYAN
        )
        replan = e.get("replan", {}) or {}
        rows.append(
            f'<tr><td class="mono">{e.get("time","")}</td>'
            f'<td><span class="tag" style="color:{color};border-color:{color}44">{esc(typ)}</span></td>'
            f'<td>{esc(e.get("summary",""))}</td>'
            f'<td class="mono">{replan.get("mode","—")}</td>'
            f'<td class="mono">{replan.get("recomputed_missions","—")}</td></tr>'
        )
    return "".join(rows)


def _algorithm_cards(strategy: Dict[str, Any]) -> str:
    cards = [
        ("Route Planning", str(strategy.get("route_strategy", "—")).upper(),
         f"budget {strategy.get('route_expansions','—')} expansions"),
        ("Resource Flow", str(strategy.get("allocation_strategy", "—")).upper(),
         f"{strategy.get('max_allocation_sinks','—')} sinks"),
        ("Mission Scheduling", str(strategy.get("scheduling_strategy", "—")).upper(),
         f"{strategy.get('max_craft_candidates','—')} candidate ships"),
        ("Infrastructure", str(strategy.get("infrastructure_strategy", "—")).upper(),
         f"{strategy.get('max_infra_candidates','—')} candidates"),
    ]
    return "".join(
        f'<div class="algo"><div class="algo-k">{esc(k)}</div><div class="algo-v">{esc(v)}</div>'
        f'<div class="algo-s">{esc(s)}</div></div>'
        for k, v, s in cards
    )


def build_dashboard(data: Dict[str, Any]) -> str:
    sc = data.get("scenario", {})
    sim = data.get("simulation", {})
    score = sim.get("score", {})
    st = data.get("statistics", {})
    strategy = data.get("strategy", {})
    timeline = data.get("timeline", [])
    infrastructure = data.get("plan", {}).get("infrastructure", {})
    allocation = data.get("plan", {}).get("allocation", {})
    quality = float(score.get("quality_score", 0))
    competition = float(score.get("competition_score", 0))
    surv = score.get("normalized", {}).get("population_survival_rate", 0) * 100
    sec = score.get("normalized", {}).get("resource_security", 0) * 100
    mission_rate = 100.0 * sim.get("missions_completed", 0) / max(1, sim.get("missions_total", 1))
    pop_series = [float(x.get("population", 0)) for x in timeline]
    stock_series = [float(x.get("stock", 0)) for x in timeline]
    delivered_series = [float(x.get("delivered", 0)) for x in timeline]
    shortage_series = [float(x.get("shortage", 0)) for x in timeline]
    payload = {
        "scenario": sc,
        "simulation": {k: sim.get(k) for k in (
            "initial_population", "final_population", "delivered_amount", "shortage_amount",
            "missions_completed", "missions_failed", "missions_pending", "missions_total",
            "assignments", "total_distance", "total_fuel", "total_risk", "waste_amount",
            "builds_completed", "new_colonies", "execution_seconds", "peak_memory_mb",
        )},
        "score": score,
        "events": data.get("events", [])[-80:],
        "assignments": data.get("plan", {}).get("assignments", [])[:120],
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Chronos Nexus · {esc(sc.get("name","Galaxy"))}</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:{BG}; color:{TEXT}; font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }}
.mono {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace; }}
header {{ position:relative; overflow:hidden; padding:34px 36px 22px; border-bottom:1px solid {GRID};
  background: radial-gradient(900px 280px at 15% -20%, #12345c 0%, transparent 70%),
              radial-gradient(700px 300px at 90% 0%, #2a1747 0%, transparent 65%), #071021; }}
header:after {{ content:""; position:absolute; inset:0; background-image:radial-gradient(#ffffff18 0.7px, transparent 0.8px); background-size: 34px 34px; opacity:.5; }}
h1 {{ margin:0; font-size:clamp(26px,4vw,46px); letter-spacing:.08em; font-weight:750; }}
h1 span {{ color:{CYAN}; }}
.sub {{ margin-top:8px; color:{MUTED}; font-size:13px; letter-spacing:.14em; text-transform:uppercase; }}
.sweep {{ position:absolute; right:24px; top:28px; width:180px; height:180px; border:1px solid {CYAN}33; border-radius:50%; }}
.sweep:before {{ content:""; position:absolute; left:50%; top:50%; width:88px; height:1px; background:linear-gradient(90deg,{CYAN},transparent); transform-origin:left; animation:spin 8s linear infinite; }}
@keyframes spin {{ to {{ transform:rotate(360deg); }} }}
main {{ padding:22px 28px 50px; max-width:1560px; margin:0 auto; }}
.kpis {{ display:grid; grid-template-columns:repeat(8, minmax(110px,1fr)); gap:10px; margin-bottom:18px; }}
.kpi {{ background:linear-gradient(160deg,{PANEL2},{PANEL}); border:1px solid {GRID}; padding:13px 14px; border-radius:12px; position:relative; overflow:hidden; }}
.kpi:before {{ content:""; position:absolute; left:0; top:0; width:3px; height:100%; background:{CYAN}; opacity:.7; }}
.kpi .k {{ color:{MUTED}; font-size:10px; letter-spacing:.12em; text-transform:uppercase; }}
.kpi .v {{ font-size:22px; font-weight:720; margin-top:5px; letter-spacing:.02em; }}
.kpi .s {{ color:{MUTED}; font-size:10px; margin-top:3px; }}
.grid2 {{ display:grid; grid-template-columns:1.55fr 1fr; gap:16px; }}
.grid3 {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; }}
.panel {{ background:{PANEL}; border:1px solid {GRID}; border-radius:14px; padding:14px; min-width:0; }}
.panel h2 {{ font-size:12px; letter-spacing:.13em; text-transform:uppercase; color:{TEXT}; margin:0 0 12px; font-weight:650; }}
.panel h2 span {{ color:{MUTED}; font-weight:400; letter-spacing:.04em; text-transform:none; margin-left:8px; }}
.galaxy, .chart {{ width:100%; height:auto; border-radius:9px; display:block; }}
.qrow {{ display:grid; grid-template-columns:150px 1fr 56px; gap:10px; align-items:center; margin:10px 0; }}
.qlabel {{ color:{MUTED}; font-size:11px; text-transform:capitalize; }}
.qval {{ text-align:right; font-variant-numeric:tabular-nums; font-weight:650; }}
.qval span {{ color:{MUTED}; font-size:10px; font-weight:400; }}
.algos {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }}
.algo {{ background:{PANEL2}; border:1px solid {GRID}; border-radius:11px; padding:12px; }}
.algo-k {{ color:{MUTED}; font-size:10px; letter-spacing:.12em; text-transform:uppercase; }}
.algo-v {{ color:{CYAN}; font-size:16px; font-weight:720; margin:6px 0; }}
.algo-s {{ color:{MUTED}; font-size:10px; }}
table {{ width:100%; border-collapse:collapse; font-size:11px; }}
th {{ color:{MUTED}; text-align:left; font-weight:500; padding:6px 7px; border-bottom:1px solid {GRID}; letter-spacing:.05em; }}
td {{ padding:6px 7px; border-bottom:1px solid #14233c; vertical-align:top; }}
.tag {{ border:1px solid; border-radius:999px; padding:2px 7px; font-size:9.5px; white-space:nowrap; }}
.mini {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.statline {{ display:flex; justify-content:space-between; border-bottom:1px dashed #1b2a45; padding:7px 0; font-size:12px; }}
.statline b {{ font-variant-numeric:tabular-nums; }}
.footer {{ color:{MUTED}; font-size:10px; margin-top:22px; display:flex; justify-content:space-between; gap:20px; }}
@media (max-width:1100px) {{ .kpis {{ grid-template-columns:repeat(4,1fr); }} .grid2,.grid3 {{ grid-template-columns:1fr; }} .algos {{ grid-template-columns:1fr 1fr; }} }}
@media (max-width:650px) {{ main {{ padding:14px; }} .kpis {{ grid-template-columns:1fr 1fr; }} .algos {{ grid-template-columns:1fr; }} .qrow {{ grid-template-columns:110px 1fr 52px; }} }}
</style></head>
<body>
<header>
  <div class="sweep"></div>
  <h1>CHRONOS <span>NEXUS</span></h1>
  <div class="sub">{esc(sc.get("name","Synthetic Galaxy"))} · seed {esc(sc.get("seed","—"))} · {fmt(sc.get("planets",0))} worlds · {fmt(sc.get("routes",0))} routes · {fmt(sc.get("missions",0))} missions</div>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><div class="k">Quality</div><div class="v" style="color:{LIME}">{quality:.1f}</div><div class="s">of 100</div></div>
    <div class="kpi"><div class="k">Competition</div><div class="v">{competition:.1f}</div><div class="s">quality − cost</div></div>
    <div class="kpi"><div class="k">Survival</div><div class="v">{surv:.1f}%</div><div class="s">population</div></div>
    <div class="kpi"><div class="k">Resource Security</div><div class="v">{sec:.1f}%</div><div class="s">demand met</div></div>
    <div class="kpi"><div class="k">Missions</div><div class="v">{sim.get("missions_completed",0):,}</div><div class="s">{mission_rate:.1f}% of {sim.get("missions_total",0):,}</div></div>
    <div class="kpi"><div class="k">Delivered</div><div class="v">{fmt(sim.get("delivered_amount",0))}</div><div class="s">tonnes</div></div>
    <div class="kpi"><div class="k">Compute</div><div class="v">{float(sim.get("execution_seconds",0)):.1f}s</div><div class="s">{fmt(sim.get("peak_memory_mb",0),1)} MB peak</div></div>
    <div class="kpi"><div class="k">Replans</div><div class="v">{st.get("replans",0)}</div><div class="s">{st.get("avg_replan_ms",0):.0f} ms avg</div></div>
  </section>

  <div class="grid2">
    <section class="panel"><h2>Galaxy Operations Map <span>mission paths · strategic value</span></h2>{_galaxy_map(data)}</section>
    <section class="panel"><h2>Civilization Quality <span>{score.get("strategic_points",0):.1f} strategic − {score.get("penalties",0):.1f} penalty</span></h2>
      {_quality_bars(score)}
      <div class="mini" style="margin-top:18px">
        <div><div class="statline"><span>Population</span><b>{fmt(sim.get("initial_population",0))} → {fmt(sim.get("final_population",0))}</b></div>
          <div class="statline"><span>Stock</span><b>{fmt(sim.get("final_stock",0))}</b></div>
          <div class="statline"><span>Shortage</span><b style="color:{AMBER}">{fmt(sim.get("shortage_amount",0))}</b></div>
          <div class="statline"><span>Waste</span><b>{fmt(sim.get("waste_amount",0))}</b></div></div>
        <div><div class="statline"><span>Distance</span><b>{fmt(sim.get("total_distance",0))}</b></div>
          <div class="statline"><span>Fuel</span><b>{fmt(sim.get("total_fuel",0))}</b></div>
          <div class="statline"><span>Risk</span><b>{sim.get("total_risk",0):.2f}</b></div>
          <div class="statline"><span>Builds</span><b>{sim.get("builds_completed",0)}</b></div></div>
      </div>
    </section>
  </div>

  <div class="grid2" style="margin-top:16px">
    <section class="panel"><h2>Mission Timeline <span>top {min(64,len(data.get("plan",{}).get("assignments",[])))} assignments</span></h2>{_timeline(data)}</section>
    <section class="panel"><h2>Re-planning <span>incremental scope</span></h2>{_replan_chart(data)}
      <div class="mini" style="margin-top:6px">
        <div><div class="statline"><span>Cache hit rate</span><b>{float(st.get("cache_hit_rate",0))*100:.1f}%</b></div>
          <div class="statline"><span>Nodes expanded</span><b>{fmt(st.get("nodes_expanded",0))}</b></div></div>
        <div><div class="statline"><span>Search reduction</span><b>{st.get("search_space_reduction_pct",0):.1f}%</b></div>
          <div class="statline"><span>Route queries</span><b>{fmt(st.get("route_queries",0))}</b></div></div>
      </div>
    </section>
  </div>

  <section class="panel" style="margin-top:16px"><h2>Selected Algorithm Portfolio <span>meta-controller</span></h2>
    <div class="algos">{_algorithm_cards(strategy)}</div>
  </section>

  <div class="grid3" style="margin-top:16px">
    <section class="panel"><h2>Population Trend</h2><svg viewBox="0 0 360 100" width="100%" height="100"><rect width="360" height="100" fill="{BG}"/>{_sparkline(pop_series, color=LIME)}</svg>
      <div class="statline"><span>peak / final</span><b>{fmt(max(pop_series or [0]))} / {fmt(pop_series[-1] if pop_series else 0)}</b></div></section>
    <section class="panel"><h2>Delivered Cargo</h2><svg viewBox="0 0 360 100" width="100%" height="100"><rect width="360" height="100" fill="{BG}"/>{_sparkline(delivered_series, color=CYAN)}</svg>
      <div class="statline"><span>total delivered</span><b>{fmt(sim.get("delivered_amount",0))}</b></div></section>
    <section class="panel"><h2>Resource Flow Plan</h2>
      <div class="statline"><span>transfers</span><b>{len(allocation.get("flows",[]))}</b></div>
      <div class="statline"><span>transferred</span><b>{fmt(allocation.get("total_transferred",0))}</b></div>
      <div class="statline"><span>unmet entries</span><b>{len(allocation.get("unmet",[]))}</b></div>
      <div class="statline"><span>infrastructure</span><b>{len(infrastructure.get("decisions",[]))} projects</b></div>
    </section>
  </div>

  <section class="panel" style="margin-top:16px"><h2>Event / Re-plan Log <span>latest first</span></h2>
    <table><thead><tr><th>Day</th><th>Type</th><th>Summary</th><th>Mode</th><th>Missions recomputed</th></tr></thead>
    <tbody>{_event_rows(data)}</tbody></table>
  </section>

  <div class="footer"><span>Chronos Nexus · deterministic seed · all algorithms implemented in-repo</span><span class="mono">Q {quality:.2f} · C {competition:.2f} · {st.get("total_seconds",0):.2f}s · {st.get("peak_memory_mb",0):.1f}MB</span></div>
</main>
<script>
const DATA = {payload_json};
// Lightweight hover readout; the page is fully functional without it.
document.querySelectorAll('circle, rect').forEach(el => {{
  el.addEventListener('mouseenter', () => {{ document.body.style.cursor='crosshair'; }});
  el.addEventListener('mouseleave', () => {{ document.body.style.cursor='default'; }});
}});
</script>
</body></html>"""


def write_dashboard(data: Dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_dashboard(data), encoding="utf-8")
