# Chronos Nexus

**Autonomous interstellar civilization optimization on a dynamic weighted galaxy graph.**

Chronos Nexus is a runnable research prototype for the *Chronos Nexus* problem. It decomposes the civilization problem into coupled subproblems, solves each with a different algorithmic family, and re-plans only the part of the plan invalidated by a dynamic event.

- **No third-party runtime dependencies** — Python 3.11+ standard library only.
- **Five algorithm families implemented from scratch**: dynamic A*/Dijkstra/Pareto search, minimum-cost flow, branch-and-bound, DP/knapsack, greedy/beam/local search, plus an event-scoped incremental replanner.
- **Scale-tested**: 100 → 100,000 planets, 500 → 1,000,000 directed routes, 50 → 50,000 missions.
- **Reproducible**: deterministic generator, committed small/medium datasets, benchmark harness, 16 unit/integration tests.
- **Portable dashboard**: one self-contained HTML file, no CDN or browser build.

---

## 1. Quick start

### Requirements

| Requirement | Version / note |
|---|---|
| Python | 3.11+ (tested on 3.13.7, Windows 11) |
| Runtime packages | none |
| Optional | Pillow, only to regenerate benchmark PNGs |
| OS | Any; Windows, Linux and macOS code paths |

No installation is required:

```powershell
cd chronos-nexus
python -m chronos run --tier small --seed 2026
```

This writes:

- `results/run_small_2026.json` — full plan + simulation + statistics
- `results/run_small_2026.html` — self-contained operations dashboard

### Run a saved dataset

```powershell
python -m chronos run --input datasets/small_2026.json --seed 2026 --output results/demo.json
python -m chronos run --input datasets/medium_2026.json.gz --seed 2026 --output results/demo_medium.json --no-paths
```

### Run the test suite

```powershell
python -m unittest discover -s tests -v
```

Expected: **16 tests, OK** (about 3–6 seconds).

### Run the benchmark and regenerate figures

```powershell
python -m chronos benchmark --tiers small medium large --seed 2026 --budget-ms 180000
```

Outputs `results/benchmark.json`, `results/benchmark.md`, and 10 PNGs under `results/figures/`.

### Optional editable install

```powershell
python -m pip install -e .
chronos run --tier small --seed 2026
```

### Windows helper

```powershell
.\run.ps1 -Tier small -Seed 2026
```

---

## 2. Problem decomposition

The civilization problem is not one optimization problem. Chronos Nexus decomposes it into six coupled decisions:

```
                         ┌──────────────────────────────┐
                         │      META-CONTROLLER         │
                         │ size · urgency · budget ·    │
                         │ uncertainty · event impact   │
                         └──────────────┬───────────────┘
                                        │ selects portfolio
        ┌────────────────┬──────────────┼───────────────┬─────────────────┐
        ▼                ▼              ▼               ▼                 ▼
   ROUTE PLANNER    RESOURCE FLOW   SCHEDULER       INFRASTRUCTURE    REPLANNER
   A* / bidir.      min-cost flow   greedy/beam/    DP/B&B/greedy     dependency-
   Pareto/tree      / CWAF          B&B/local       + science floor   indexed CAESR
        │                │              │               │                 │
        └────────────────┴──────────────┴───────────────┴─────────────────┘
                                        │
                              SIMULATION + SCORING
                     production · consumption · travel · uncertainty
                     events · shortage prediction · civilization score
```

The initial pipeline is:

```
prediction → allocation → proactive missions → scheduling → infrastructure
```

The incremental pipeline is:

```
event → impact set → invalidate cache paths → release dependent assignments
      → freeze unaffected assignments → reschedule lost cargo
      → refresh scoped forecasts → merge plan
```

---

## 3. Formal problem definition

### 3.1 Galaxy graph

Let

$$G=(V,E),\quad |V|=n,\quad |E|=m$$

be a directed weighted graph. Vertex `v` is a planet, colony or station. Edge `e=(u,v)` is a directed route with

$$e=(d_e,\; t_e,\; f_e,\; \rho_e,\; c_e,\; r_e,\; a_e)$$

where:

| Symbol | Meaning |
|---|---|
| $d_e$ | distance |
| $t_e$ | expected travel time |
| $f_e$ | fuel consumption |
| $\rho_e\in[0,1]$ | incident risk level |
| $c_e$ | maximum cargo per traversal |
| $r_e\in[0,1]$ | reliability (success probability) |
| $a_e\in\{0,1\}$ | current availability |

The graph is dynamic: edges may disappear, risk/capacity may change, nodes may die, and new nodes/edges may appear.

### 3.2 Planet and resource state

For planet `p` and resource `r`:

- `stock[p,r]`, `production[p,r]`, `consumption[p,r]`, `storage[p,r]`
- `population[p]`, `tech[p]`, `defense[p]`, `strategic[p]`
- `reserve_days[p]` defines the safety stock \(R_{p,r}=\text{consumption}_{p,r}\cdot\text{reserve\_days}_p\).

Resources are

```
food, water, energy, fuel, medicine, minerals, materials
```

Every resource has an importance weight (food/water highest, medicine near highest).

### 3.3 Spacecraft and missions

A spacecraft has location, cargo capacity, fuel capacity/current fuel, speed, availability time, reliability, operating cost and capability tags.

A mission has origin, destination, cargo type/amount, deadline, priority, importance, required capabilities and creation time. Missions are chunked into loads of at most 300 tonnes (or fleet capacity if smaller), so one mission can be carried by several ships.

### 3.4 Decision variables

- route `P` for each mission chunk;
- ship assignment `s`, departure time `τ`, cargo load `q`;
- resource transfer flows `$x_{ij}^r$`;
- facility binaries `y_f`;
- proactive missions generated from predicted shortages.

### 3.5 Objectives

The route objective is a scalarized five-term cost:

$$J(P)=w_d\frac{D(P)}{D_0}+w_f\frac{F(P)}{F_0}+w_t\frac{T(P)}{T_0}+w_\rho\frac{\rho(P)}{\rho_0}+w_r\frac{-\ln R(P)}{R_0}$$

where $D,F,T$ are path sums, $\rho(P)=1-\prod_e(1-\rho_e)$, $R(P)=\prod_e r_e$, and the denominators are reference scales. Four profiles are built in:

| Profile | Distance | Fuel | Time | Risk | Reliability | Use |
|---|---:|---:|---:|---:|---:|---|
| `emergency` | .05 | .05 | .40 | .25 | .25 | medicine, priority ≥ 8.5 |
| `balanced` | .25 | .20 | .25 | .15 | .15 | general cargo |
| `bulk` | .15 | .45 | .10 | .10 | .20 | fuel/minerals/materials |
| `safe` | .05 | .10 | .15 | .35 | .35 | high-value fragile cargo |

The resource allocation objective is

$$ \min \sum_{r}\sum_{(i,j)} \kappa_{ij}^r x_{ij}^r + \lambda\sum_{p,r}\text{unmet}_{p,r} + \mu\sum_{e}\text{waste}_e $$
 

subject to source supply, sink demand, route capacity, spacecraft capacity and non-negativity. Transportation cost includes distance, fuel, time, risk and an operating-cost proxy.

The mission scheduling objective is

$$
\max \sum_{k} v_k \, \mathbb{P}(\text{on time}_k) \, \mathbb{P}(\text{success}_k) - \text{transport cost} - \text{lateness penalty}
$$


subject to ship availability, capability, cargo, fuel, route capacity and deadline constraints.

The infrastructure objective is a 0/1 knapsack:

$$
\max \sum_f v_f y_f
\quad\text{s.t.}\quad
\sum_f c_f y_f\le B,\; y_f\in\{0,1\}
$$

with a strategic science floor (Section 8.4).

### 3.6 Civilization score

Quality is a bounded 0–100 blend:

$$
\begin{aligned}
Q &= 30\,S_{\text{pop}} + 24\,S_{\text{res}} + 14\,S_{\text{econ}} + 10\,S_{\text{sci}} \\
  &\quad + 7\,S_{\text{exp}} + 15\,S_{\text{mission}} - 10\,P_{\text{short}} - 4\,P_{\text{waste}} - 4\,P_{\text{transport}} - 4\,P_{\text{risk}}
\end{aligned}
$$


where each component is normalized to `[0,1]`.

| Component | Definition | Why this weight |
|---|---|---|
| Population survival | final / initial population, clipped | survival is lexicographically first |
| Resource security | met demand / total demand | food/water/medicine failures cause deaths |
| Economic growth | final stock + delivered / initial stock | rewards productive logistics |
| Scientific progress | tech uplift and research institutions | long-run capability |
| Territorial expansion | completed builds and new colonies | controlled expansion, not sprawl |
| Mission success | priority×importance-weighted delivered fraction | mission value is heterogeneous |

The competition score adds efficiency:

$$\text{Score}=Q-12\,\frac{T}{T_{budget}}-8\,\frac{M}{M_{budget}}-10\,R_{index}-4\,C_{transport}$$

with each normalized ratio clipped to `[0,1]`. This directly implements the suggested `αQ − βT − γM − δR` model.

Science uses two channels because a single research station is invisible in a 100,000-world arithmetic mean:

$$S_{sci}=0.55\min(1,\Delta tech/0.005)+0.45\min(1,\text{research builds}/(n/5000)).$$

---

## 4. Assumptions

1. A time unit is one day; routes are available for the whole traversal once departed.
2. Resources are continuous tonnage; storage overflow is waste; unmet demand is shortage.
3. Route risk events are independent across edges; path success is the product of edge reliabilities.
4. Ships may refuel at origin/destination from local fuel stock; cargo/route capacity is enforced per traversal.
5. In-transit missions cannot be rerouted; they can only complete or fail.
6. New colonies become reachable through two new bidirectional emergency lanes.
7. Production and consumption are deterministic daily rates; uncertainty enters through a 15% production haircut in prediction, travel-time lognormal noise and probabilistic route failure.
8. Scores are scenario-relative; they are not comparable across different galaxy generators.
9. Candidate generation (donor pruning, ship pruning, route cap) is an explicit approximation; exactness is only claimed for the generated candidate model.
10. No interplanetary communication delay, currency market or crew morale is modeled.

---

## 5. Architecture and source map

| Module | Responsibility |
|---|---|
| `chronos/model.py` | slot dataclasses: Planet, Route, Spacecraft, Mission, Event, Assignment, Flow, Prediction, Scenario, Config |
| `chronos/graph.py` | CSR forward-star graph, dynamic edge overlay, availability, spanning trees, binary-lifting LCA |
| `chronos/routing.py` | A*, bidirectional Dijkstra, bounded Pareto labels, tree routing, profiles, dependency-indexed LRU cache |
| `chronos/allocation.py` | min-cost max-flow, transportation candidate network, custom CWAF flow |
| `chronos/scheduling.py` | greedy, beam, bounded B&B, local search, spacecraft spatial index, capacity/fuel/deadline constraints |
| `chronos/infrastructure.py` | 0/1 knapsack DP, branch and bound, greedy, science quota |
| `chronos/prediction.py` | full and scoped shortage forecasts |
| `chronos/events.py` | 12 event types + impact extraction |
| `chronos/optimizer.py` | integrated initial plan and CAESR incremental replanner |
| `chronos/meta.py` | adaptive algorithm portfolio |
| `chronos/simulate.py` | daily simulation, uncertainty, scoring |
| `chronos/scoring.py` | civilization/competition score |
| `chronos/experiments.py` | benchmark suite + Pillow charts |
| `chronos/visualize.py` | self-contained HTML dashboard |
| `chronos/generator.py` | deterministic clustered-ring galaxy generator |
| `chronos/io.py` | schema-tolerant JSON / JSON.GZ I/O with arbitrary-id remapping |

### 5.1 Core data structures

- **CSR forward-star**: `out_start`, `out_edges`, `in_start`, `in_edges` are `array('i')`; 1M routes use ~16 MB of topology instead of 1M Python lists.
- **Dynamic overlay**: edge insertions go into `overlay_out/overlay_in`; availability and attribute updates are O(1) and never rebuild the graph.
- **Path cache**: `OrderedDict[(src,dst,profile,strategy,constraints)] -> RouteMetrics`, plus `edge -> keys` and `node -> keys` reverse indexes. An edge update removes exactly the paths containing it.
- **Lazy tree**: a `SpanningTree` per capacity bucket, with parent, `up_edge` (precomputed reverse arc), depth and binary-lifting ancestors.
- **Ship spatial index**: 40×40 buckets; a move updates two buckets; a query expands rings until enough candidates are collected.
- **Schedule timeline**: per-ship ordered `Assignment` list, availability, fuel and a cached 2-D bucket.
- **Knapsack DP**: one `float` row of size `B+1` and one `bytearray` decision row per item; reconstruction is O(n).
- **Heaps**: A*/Dijkstra open lists, arrival min-heap, branch-and-bound bounds.

---

## 6. Algorithms

### 6.1 Route planning

#### A* (primary, small/medium)

A* uses the admissible heuristic

$$h(v)=w_d\frac{\lVert x_v-x_t\rVert_2}{D_0}$$

The remaining terms (fuel, time, risk, reliability) are non-negative, and path distance is at least Euclidean distance, so `h` never overestimates. With `w_d=0` it degenerates to Dijkstra. The implementation uses generation-stamped arrays, so each query is O(V+E) space without clearing O(V) state per call.

#### Bidirectional Dijkstra

Two frontiers from source and target over forward/in-edges, meeting at the best `dist_f[v] + dist_b[v]`. Used as a distance-oriented baseline and in experiments.

#### Bounded Pareto label setting

Labels are vectors `(distance, time, fuel, risk)`. A label is pruned if another label is no worse in all four components and strictly better in one. A per-node cap (default 8) and an expansion cap keep the front bounded; the front is best-first by the scalar profile. This is the **multi-objective** engine, not a single shortest path.

#### Capacity-bucketed spanning-tree routing (large/extreme)

At 10k+ planets, per-mission A* is not affordable. Chronos builds a BFS spanning tree on edges that satisfy a quantised cargo-capacity bucket, precomputes the reverse arc for every parent edge, and answers any route in O(path length) using binary-lifting LCA. Tree routes are longer than A* routes (measured +48% distance on the small galaxy) but cost O(log V) topology work and zero node expansions. A* is still used for tiny graphs, and as a fallback if the tree is disconnected or capacity-infeasible.

#### Capacity buckets

A 213-tonne load and a 230-tonne load share the 240-tonne tree/cache variant. The bucket set is

```
0, 80, 120, 160, 240, 300, 500, 800, 1200, 2000, 4000
```

This turns hundreds of distinct trees into at most ten and raises cache reuse.

#### Profiles

Route profile selection is mission-aware: emergency medicine prioritises time and reliability; bulk fuel/minerals prioritise fuel; default cargo balances all five terms. The same path engine supports all profiles.

### 6.2 Resource allocation

#### Exact min-cost flow on the candidate transportation network

`MinCostFlow` is a successive-shortest-augmenting-path solver with Johnson potentials. All forward costs are non-negative; reverse arcs become available only after flow is sent; reduced-cost Dijkstra remains valid. It is exact for the generated source→sink network and can be verified against small brute-force instances.

The candidate network is built by:
1. sorting predicted deficits by criticality;
2. selecting up to 120 sinks;
3. for each sink, choosing the nearest donors by Euclidean distance and then querying actual routes;
4. adding source supply, sink demand, route capacity and arc cost.

#### CWAF — Criticality-Weighted Adaptive Flow (custom)

CWAF is the large-scale fallback and a designed extension of greedy transportation:

- residual capacity is tracked **per route edge** across all resources;
- deficits are served in criticality order;
- donors are pre-ranked by a bounded `nsmallest` spatial scan;
- each flow is capped by residual route bottleneck, remaining source surplus and remaining demand;
- higher-criticality medicine/food can consume scarce capacity before minerals/materials.

CWAF is O(D·K·route_query) and preserves the shared-capacity constraint that the candidate MCMF network intentionally abstracts.

### 6.3 Mission scheduling

The scheduling problem is a flexible job-shop with sequence-dependent deadhead travel, release times, deadlines, capabilities and cargo capacity. It contains parallel-machine scheduling with deadlines as a special case and is NP-hard.

#### Greedy construction

Missions are processed in urgency order. For each chunk, the scheduler evaluates a bounded set of ships near the origin, queries deadhead and loaded routes, and chooses the action maximising

```
priority × importance × success × (on-time probability)
− route/deadhead cost − lateness penalty
```

It applies the assignment to the ship timeline and continues. Chunks that cannot beat the unassigned alternative are left pending; high-priority medicine is allowed to accept a negative marginal action.

#### Beam search

For small instances, a beam of width 8 keeps the best partial schedules across three ship choices plus deliberate delay per mission. Beam search explores 100–400 schedule states versus a combinatorial space and preserves the best complete plan.

#### Branch and bound

For tiny instances (≤8 chunks, ≤4 ships), bounded DFS explores ship choices plus delay. The upper bound is the current score plus the sum of remaining mission values. The default node cap is 120,000; if the cap is reached it is a heuristic, not an exact proof.

#### Local search

For medium instances, the scheduler evaluates four dispatch permutations (urgency, deadline, value, amount) and keeps the best schedule. This is a local search over the neighbourhood of dispatch orders. It improves the small benchmark objective from 16,458 to 16,583 at 1.4× runtime.

#### Spacecraft spatial index

Scanning 10,000 ships for 50,000 missions is 500M checks. The 40×40 bucket index returns ~64 nearby ships per job, reducing candidate work by orders of magnitude while keeping capability/capacity filters exact over the returned pool.

### 6.4 Infrastructure

Three solvers are implemented:

| Solver | Method | Guarantee | Use |
|---|---|---|---|
| `dp` | 0/1 knapsack, O(nB), bytearray reconstruction | exact for discretised costs | small/medium |
| `bnb` | depth-first with fractional upper bound | exact if search completes | small instances |
| `greedy` | value-density construction | 1/2-type bound for fractional, heuristic for 0/1 | large/extreme |

Value combines predicted deficit relief, population, strategic importance, technology and defence. A **science quota** guarantees one research/spaceport project when feasible, because pure short-horizon knapsack undervalues science. The quota is applied after the pure solver and reported as `science_quota: true`; component benchmarks disable it so DP/B&B/greedy can be compared fairly.

### 6.5 Prediction

For every `(planet, resource)`:

$$
\text{projected} = stock + (0.85\,production - consumption)\cdot H + inTransit
$$

$$
deficit = \max(0, reserve - projected)
$$

$$
\text{daysToShortage} = \begin{cases} 
\dfrac{\text{stock} - \text{reserve}}{\text{consumption} - 0.85 \cdot \text{production}} & \text{if net} > 0 \\
0 & \text{if stock} \le \text{reserve} \\
\infty & \text{otherwise} 
\end{cases}
$$


Criticality = resource importance × planet strategic value × urgency × deficit size. Predictions are sorted and top flows become proactive missions with deadlines before the predicted breach.

### 6.6 Meta-optimization

The meta-controller selects the portfolio from:

- number of planets/routes, fleet size, mission count;
- current wall-clock budget pressure;
- urgency (new emergency mission);
- event impact size.

Selection examples:

| Context | Route | Allocation | Schedule | Infrastructure |
|---|---|---|---|---|
| small, ≤140 missions | A* | MCMF | beam | DP/B&B |
| medium, ≤900 missions | A* | MCMF | greedy + local search | DP |
| large, >900 missions | tree | CWAF | greedy | greedy |
| extreme | tree | CWAF | greedy + ship index | greedy |

Under budget pressure it halves route expansions, drops two candidate ships, disables local search, and finally switches A* to tree. Scheduling itself checks a wall-clock budget every job and leaves the rest as `unassigned: computational_budget`.

### 6.7 CAESR — Criticality-Aware Event-Scoped Replanner (designed algorithm)

CAESR is the custom dynamic algorithm. Its inputs are the current plan, an event, and the event's impact set:

```
CAESR(plan, event, now):
  impact ← impact_set(event)                    # edges, nodes, ships, new missions
  for e in impact.edges: cache.invalidate_edge(e)
  for v in impact.nodes: cache.invalidate_node(v)

  for a in plan.assignments:
     if a.craft in impact.crafts and a.status == in_transit:
        fail(a); release cargo
     elif a.status == planned and depends(a, impact):
        release(a)
     else:
        freeze(a)

  if released / planned > threshold or graph changed:
      schedule all pending against in-transit fixed work
  else:
      schedule only missions whose cargo is no longer covered,
      around the frozen timelines

  update predictions only for touched planets, unless full replan
  refresh allocation only for new demand or every 5 days
  return merged plan
```

Key properties:

- **Soundness** — a frozen assignment is only retained if its ship, path edges, endpoints and availability are unaffected. Every released cargo amount becomes part of a scheduled mission.
- **Completeness** — any mission whose fixed cargo coverage falls below its amount is in the recomputed set; all other missions retain their existing assignments.
- **Locality** — cost is proportional to affected assignments, not total assignments. The route cache invalidates only paths containing the changed edge/node.
- **Bounded degradation** — if the affected fraction exceeds 0.35, it falls back to a full replan; this is rare and logged.

### 6.8 Hybrid optimization

The complete hybrid is:

```
prediction → criticality flow → proactive missions
          → urgency greedy → beam/local repair → constraint checks
          → science-floor knapsack → simulation
          → event-scoped CAESR → rolling-horizon refresh
```

It is hybrid not because a single loop combines all solvers, but because the meta-controller composes them with explicit interfaces, shared constraints and measurable hand-offs.

---

## 7. Pseudocode

### 7.1 A*

```
A*(s,t,profile):
  g[s] ← 0; heap ← {(h(s), 0, s)}
  while heap:
    (f,gc,u) ← pop
    if closed[u]: continue
    if u == t: return reconstruct
    closed[u] ← true
    for e in out(u):
      if not available or capacity < required: continue
      ng ← gc + link_cost(e)
      if ng < g[v]:
        g[v] ← ng; parent[v] ← (u,e)
        push(ng + h(v), ng, v)
  return infeasible
```

### 7.2 Pareto labels

```
labels[s] ← {(0,0,0,0)}
while heap and expansions < cap:
  L ← pop
  for e in out(L.node):
    L' ← L + vector(e)
    if any label in labels[v] dominates L': prune
    remove labels dominated by L'
    if len(labels[v]) > cap: drop worst scalar
    push L'
return non-dominated labels at t
```

### 7.3 MCMF

```
for each resource in criticality order:
  build residual graph: S→sources, sources→sinks, sinks→T
  potentials ← 0
  while demand remains:
    Dijkstra with reduced costs c + pot[u] − pot[v]
    if no path: break
    augment bottleneck
    update potentials
```

### 7.4 Greedy / beam / B&B scheduling

```
for each chunk in urgency order:
  actions ← evaluate nearby ships
  pick best action or deliberate delay

beam:
  for each chunk:
    for each state in beam:
      expand top-3 ship choices + delay
    keep best 8 states

bnb:
  DFS(chunk i, state):
    if state.score + remaining upper bound ≤ best: prune
    branch top-3 actions + delay
```

### 7.5 Knapsack DP

```
dp[0..B] ← 0
for each item i:
  take[i] ← bytearray(B+1)
  for j = B down to cost[i]:
    if dp[j−cost[i]] + value[i] > dp[j]:
       dp[j] ← ...; take[i][j] ← 1
reconstruct from B backwards
```

### 7.6 CAESR

See Section 6.7; implemented in `CivilizationOptimizer.handle_event`.

---

## 8. Correctness analysis

### 8.1 A* optimality

For a fixed profile, all edge costs are non-negative and `h(v)` is a lower bound on the remaining distance term. Since fuel, time, risk and reliability terms are non-negative, `h(v) ≤ J(remaining path)`. With a consistent non-negative heuristic and an admissible goal test, A* returns an optimal path **when it completes within the expansion budget**. If the budget is exhausted, the result is explicitly marked `unreachable_or_budget` and the planner may fall back to a tree route.

### 8.2 Bidirectional Dijkstra

The algorithm terminates when the sum of frontier minima is at least the best meeting distance. Forward and backward Dijkstra are exact for the additive distance metric used here. It is not a multi-objective solver; the returned path can have higher risk than an A* path under a risk-aware profile, as the benchmark shows.

### 8.3 Pareto dominance

A label is discarded only when another label is no worse in every objective and strictly better in one. Therefore all returned labels are pairwise non-dominated with respect to the explored label set. The per-node cap can discard a label that would later have led to a destination label, so the front is **bounded/incomplete** by design. This is reported, not hidden.

### 8.4 Minimum-cost flow

Successive shortest augmenting paths with feasible potentials is a standard exact algorithm for min-cost flow with real capacities and non-negative initial costs. The implementation:
- starts with zero potentials, valid because all forward costs are non-negative;
- updates potentials by shortest distances, preserving non-negative reduced costs;
- augments along the shortest residual path until demand is met or no path exists.

It is exact for the **candidate transportation network**. It does not enforce a single shared capacity per galaxy edge across commodities; CWAF is the capacity-aware alternative. This is a deliberate decomposition trade-off.

### 8.5 Knapsack

The DP examines every item once per capacity and records the item that improved each capacity. Reverse reconstruction is therefore exact for integer-discounted costs. B&B uses the fractional-knapsack upper bound; if `value + bound ≤ best` the branch cannot improve, so pruning is safe. The science quota is a policy constraint applied after the solver, so pure-knapsack optimality is explicitly not claimed when the quota fires.

### 8.6 Scheduling

Constraints enforced before an action is accepted:

- ship alive, available, correct location chain;
- cargo amount ≤ ship capacity;
- required capabilities ⊆ ship capabilities;
- each route edge capacity ≥ cargo amount;
- deadhead fuel and loaded fuel ≤ tank capacity;
- route exists between consecutive locations;
- departure respects the ship's previous arrival and unload time.

The scheduler is a heuristic. It has no global optimality guarantee; beam width, candidate ships and branch caps are explicit approximations. B&B is exact only if its node cap is not reached.

### 8.7 CAESR soundness and completeness

- **Sound**: frozen planned assignments are those not in the impact set. A path is considered invalid if any of its edges is in `impact.affected_edges`, its endpoint node died, or its ship is affected. Route attribute changes call `touch_edge` and are included in the impact set. In-transit work is never silently rerouted; lost ships fail the cargo.
- **Complete**: the scheduler receives every mission whose fixed cargo coverage is less than its remaining amount. `_make_jobs` subtracts the cargo of all fixed `planned`/`in_transit` assignments from the mission amount. An unaffected mission therefore keeps full coverage and is not rescheduled; an affected mission has a positive residual and is scheduled.
- **Assumption**: a planned assignment's validity depends on its craft, path edges and endpoints, not on unmodeled interactions such as a future ship fuel state. Fuel is revalidated at dispatch in the simulator.

### 8.8 Heuristic failure modes

| Algorithm | Can fail when | Mitigation |
|---|---|---|
| A* | expansion cap or disconnected graph | tree fallback, explicit reason |
| Pareto | label cap prunes a useful trade-off | reported bounded front, 8-label cap |
| Tree routing | sparse/disconnected capacity-feasible graph | A* fallback |
| CWAF | myopic criticality order locks capacity | criticality ordering and residual caps; MCMF on small |
| Greedy scheduler | urgent long mission blocks many short missions | beam/local search, multiple orders |
| Beam | beam width too small | width 8, branch 3; exact B&B tiny |
| Knapsack greedy | value-density trap | DP/B&B on small/medium |
| Prediction | stationary rates, correlated shocks | uncertainty haircut, scoped refresh |
| CAESR | missed dependency not in impact set | conservative edge/node/craft sets, full threshold |

---

## 9. Complexity analysis

Let `V`=planets, `E`=directed routes, `J`=mission chunks, `C`=ships, `B`=budget units, `n`=candidate facilities, `D`=deficits, `K`=donors per sink, `L`=Pareto labels, `A`=assignments, `R`=cost of one route query (A* O(E log V), tree O(log V) for LCA plus path reconstruction).

| Algorithm | Best | Average | Worst | Space |
|---|---|---|---|---|
| Graph build (CSR) | O(V+E) | O(V+E) | O(V+E) | O(V+E) |
| A* | O(E) direct path | O(E log V) | O(E log V) | O(V) |
| Bidirectional Dijkstra | O(E) | O(E log V) | O(E log V) | O(V) |
| Pareto label setting | O(E) | O(E L log(LV)) | O(E L²) with dominance scans | O(VL) |
| Path cache lookup | O(1) | O(k) validation | O(k) | O(C·k) |
| Cache invalidation | O(1) no dependents | O(k + path) | O(C·k) | O(E+C) |
| Spanning tree build | O(V+E) | O(V+E) | O(V+E) | O(V log V) |
| Tree route | O(log V) LCA | O(log V + path) | O(V) path | O(V log V) |
| MCMF | O(F E log V) | O(F E log V) | O(F E log V) | O(V+E) |
| CWAF | O(D K log E) | O(D K log E) | O(D K E log V) with A* fallback | O(V+E) |
| Prediction full | O(VR) | O(VR) | O(VR) | O(P) |
| Prediction scoped | O(kR) | O(kR) | O(kR) | O(kR) |
| Greedy scheduler | O(J C_cand R) | O(J C_cand R) | O(J C R) | O(A+C+J) |
| Beam scheduler | O(B_w J C_branch R) | same | O(B_w J C R) | O(B_w(A+C)) |
| Scheduling B&B | O(C^J) | exponential | O(C^J) | O(J+A) |
| Knapsack DP | O(nB) | O(nB) | O(nB) | O(B + nB bits) |
| Knapsack B&B | O(n log n) | often ≪ 2^n | O(2^n) | O(n) |
| Replan (scoped) | O(A_aff R + kR) | O(A_aff R + kR) | O(A R) when full fallback | O(P + A_aff) |

**Practical note:** `F` is the number of augmentations, not the total demand; each augmentation saturates at least one source, sink or route arc in the candidate network. The extreme tier uses tree routing and CWAF, so its measured `nodes_expanded` is 0 and `search_space_reduction_pct` is 100 by the route-node definition.

---

## 10. Search-space reduction

| Technique | Where | Effect |
|---|---|---|
| Admissible Euclidean A* heuristic | routing | A* 479 nodes vs Dijkstra 1,054 on 24 small queries |
| Bounded Pareto labels | multiobjective routing | 22,157 labels generated, 17,600 pruned (79%) |
| Capacity buckets | trees/cache | at most 10 tree variants instead of one per cargo size |
| Dependency-indexed LRU cache | dynamic routing | 89% cache hit small, 76% medium |
| Bounded donors | allocation | top spatial donors only; large donor scans avoided |
| Criticality ordering | CWAF | scarce capacity goes to food/water/medicine first |
| Ship spatial index | scheduling | ~64 nearby candidates instead of 10,000 ships |
| Beam width/branch caps | scheduling | 414 states instead of combinatorial expansion |
| Fractional upper bound | knapsack B&B | 5,144 states vs 74,970 DP states on small |
| Meta degradation | all | route expansions halved, candidate ships reduced, A*→tree |
| Event-scoped invalidation | CAESR | 97.6% of assignments preserved across seven collapses |

The measure `search_space_reduction_pct = 100·(1 − nodes_expanded/(|V|·queries))` is deliberately conservative for A*; tree routing expands zero nodes. It is a stated proxy, not a universal measure of search effort.

---

## 11. Dynamic events and incremental re-planning

### 11.1 Event semantics

| Event | Impact | Typical re-plan |
|---|---|---|
| `route_unavailable` | one edge dead | invalidate paths with edge; reschedule affected cargo |
| `wormhole_collapse` | wormhole edge dead | same; graph may be less connected |
| `pirate_blockade` | risk ↑, reliability ↓, capacity ↓ | invalidate paths; prefer safe profile |
| `route_risk_increase` | risk/reliability changed | invalidate paths; reroute high-value cargo |
| `spacecraft_destroyed` | ship dead | fail in-transit cargo, release planned cargo |
| `mechanical_failure` | availability delayed, fuel/reliability ↓ | release that ship's planned work |
| `medical_emergency` | new medicine mission | create high-priority mission; schedule incrementally |
| `production_drop` | production ×(1−0.6·severity) | scoped forecast; infrastructure dirty |
| `population_surge` | population ↑ | scoped forecast; infrastructure dirty |
| `resource_unavailable` | a resource's production ↓ | scoped forecast; infrastructure dirty |
| `new_colony` | new node + 2 bidirectional lanes | rebuild CSR, clear caches, full-plan boundary |
| `high_priority_mission` | new urgent mission | schedule around frozen work |

### 11.2 Which decisions are unchanged

The replanner retains:

- all in-transit assignments (cannot be rerouted);
- all planned assignments whose craft, path edges and endpoints are untouched;
- all completed assignments;
- infrastructure projects already committed;
- predictions for untouched planets;
- route cache entries not containing the changed edge/node/ship.

Only the affected cargo is released. In the dedicated test, a route collapse invalidated 1–2 assignments out of 53–53 and preserved 97.6% of assignments.

### 11.3 Re-planning complexity

For an event affecting `e` edges, `v` nodes, `c` ships and `k` predictions:

$$
T_{replan}=O(kR + A_{aff}R + A_{fixed}\log A_{fixed} + \text{schedule}(J_{aff}))
$$

The `A_fixed log A_fixed` term reconstructs per-ship free timelines; the `J_aff` term is only the lost cargo. A full replan is O(VR + A R + schedule(J)).

### 11.4 Observed incremental performance

Seven forced route collapses on the small galaxy:

- average incremental repair **3.6 ms**
- cold full plan **278.2 ms**
- **77.6× speedup**
- 362 preserved assignments, 9 invalidated, **97.6% preservation**
- all seven repairs chose `incremental`, not `full`.

During full simulations the benchmark logged 12 incremental replans and 4 periodic refreshes at every tested scale (small/medium/large); none crossed the 0.35 full threshold.

---

## 12. Uncertainty handling

1. **Reliability**: each edge has a success probability; path success is the product. The scheduler multiplies loaded, deadhead and ship reliability.
2. **Travel-time variance**: each edge time has 12% standard deviation; path variance is the sum of squares; on-time probability is
 $$
\Pr[\text{arrival} \le d] = \Phi\left(\frac{d - \mathbb{E}[\text{arrival}]}{\sigma}\right)
$$

   using `erf`.
3. **Production haircut**: prediction uses 85% of positive production, a deterministic lower-confidence proxy.
4. **Simulated execution**: travel duration is lognormal (σ=0.11, clipped 0.70–1.65); failure is sampled against path success. This means the plan is evaluated under uncertainty, not only in expectation.
5. **Risk-aware route profiles**: emergency/safe profiles weight reliability and incident risk more heavily.

---

## 13. Experimental methodology

### 13.1 Environment

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i5-13420H (12 logical processors visible) |
| Python | 3.13.7 (CPython, 64-bit) |
| OS | Windows 11 |
| Execution | single process, single-threaded |
| Runtime dependencies | none |
| Memory measurement | OS peak working set (`GetProcessMemoryInfo`), not tracemalloc |
| Default benchmark budget | 180,000 ms |

Timings are wall-clock and single-run; expect ±10–25% variance on a laptop. All numbers below come from `results/benchmark.json` and `results/run_extreme_2026.json`.

### 13.2 Dataset tiers

| Tier | Planets | Directed routes | Missions | Ships | Events |
|---|---:|---:|---:|---:|---:|
| Small | 100 | 500 | 50 | 24 | 12 |
| Medium | 1,000 | 10,000 | 500 | 140 | 12 |
| Large | 10,000 | 100,000 | 5,000 | 1,500 | 12 |
| Extreme | 100,000 | 1,000,000 | 50,000 | 10,000 | 12 |

The generator clusters worlds on a ring, connects intra-cluster rings/spokes, adds random local lanes and wormholes, and samples resource-specialised production. It is deterministic by `(tier, seed)`.

### 13.3 Metrics

- **Quality / competition**: scoring.py formulas.
- **Nodes expanded**: every settled A*/Dijkstra expansion; tree routes expand zero.
- **Schedule candidates**: ship-route candidates evaluated.
- **States explored**: A*/Pareto expansions plus beam/B&B states.
- **Search-space reduction**: definition in Section 10.
- **Preserved %**: fixed assignments / (fixed + invalidated) in replan logs.
- **Peak memory**: OS high-water working set.

### 13.4 Reproduction

```powershell
python -m unittest discover -s tests -v
python -m chronos benchmark --tiers small medium large --seed 2026 --budget-ms 180000
python -m chronos run --tier extreme --seed 2026 --budget-ms 180000 --proactive 20 --replan-interval 15 --no-paths
```

The extreme run takes ~110 s and writes a large JSON; the committed summary is `results/extreme_summary.json`.

---

## 14. Results

### 14.1 Main scale table (adaptive meta policy)

| Tier | Planets | Routes | Missions | Quality | Competition | Completed | Failed | Pending | Time (s) | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 101 | 504 | 111 | **92.12** | **91.56** | 101 | 9 | 1 | **0.74** | **25.4** |
| Medium | 1,001 | 10,004 | 563 | **91.08** | **89.01** | 497 | 66 | 0 | **18.03** | **49.2** |
| Large | 10,000 | 100,000 | 5,062 | **84.46** | **81.80** | 2,735 | 613 | 714 | **15.52** | **176.5** |
| Extreme | 100,001 | 1,000,004 | 50,029 | **82.38** | **71.40** | 24,899 | 5,915 | 19,215 | **109.54** | **1,172.6** |

Planet/route counts are slightly above the nominal tier because dynamic new-colony events add a node and two bidirectional lanes.

**Important observation:** large is faster than medium (15.5 s vs 18.0 s). This is not a measurement error. Medium uses A* plus four-order local search; large crosses the meta-controller threshold to capacity-bucketed tree routing and one-pass greedy scheduling. The crossover is exactly the intended algorithmic choice: spend search effort where it buys quality, and drop to O(log V) topology where it does not.

### 14.2 Quality components

| Tier | Population | Resource | Economy | Science | Expansion | Mission | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 30.00 | 23.82 | 12.98 | 4.50 | 7.00 | 14.09 | 92.12 |
| Medium | 30.00 | 23.69 | 12.88 | 4.50 | 7.00 | 13.47 | 91.08 |
| Large | 30.00 | 23.56 | 12.89 | 2.32 | 6.50 | 9.90 | 84.46 |
| Extreme | 30.00 | 23.51 | 12.91 | 0.23 | 7.00 | 9.51 | 82.38 |

The decline is driven by mission success: at 1,500 ships and 30 days, 5,062 missions cannot all be flown; at 10,000 ships and 50,029 missions, 19,215 remain pending at the horizon. The optimizer deliberately serves high-criticality cargo first.

### 14.3 Baseline vs adaptive meta

| Tier | Policy | Quality | Competition | Completed | Time (s) | Peak MB |
|---|---|---:|---:|---:|---:|---:|
| Small | meta | **92.12** | **91.56** | **101** | 0.74 | 25.4 |
| Small | baseline (tree/CWAF/greedy) | 89.83 | 89.28 | 84 | 0.06 | 25.4 |
| Medium | meta | **91.08** | **89.01** | **497** | 18.03 | 49.2 |
| Medium | baseline | 88.54 | 87.53 | 359 | 1.07 | 49.2 |
| Large | meta | **84.46** | **81.80** | **2,735** | 15.52 | 176.5 |

The adaptive portfolio buys **+2.3 quality** on small and **+2.5** on medium, and increases medium completed missions by 38%, at 12–17× runtime. The competition score still favours the meta policy because it weights quality much more than time at this budget.

### 14.4 Route engine comparison (24 queries, small galaxy)

| Engine | Avg ms | Avg distance | Avg risk | Nodes expanded |
|---|---:|---:|---:|---:|
| A* | **0.210** | 538.2 | 0.0387 | 479 |
| Dijkstra | 0.275 | 538.2 | 0.0387 | 1,054 |
| Bidirectional | 0.210 | 537.3 | 0.0425 | 782 |
| Tree | **0.035** | 798.3 | 0.0421 | 0 |
| Pareto front | 10.518 | — | — | 22,157 labels / 17,600 pruned |

A* matches Dijkstra distance but explores **55% fewer nodes**. Bidirectional search finds a slightly shorter path but takes more risk, illustrating why distance-only search is insufficient. Tree routing is 6× faster than A* but 48% longer; it is only selected at large scale. Pareto search returns an average front of **4.2** routes (max 8) and prunes **79%** of generated labels.

![Route engine runtime](results/figures/routing_runtime.png)

### 14.5 Resource allocation comparison

| Engine | Transferred | Cost proxy | Unmet entries | Seconds |
|---|---:|---:|---:|---:|
| MCMF | **123,806** | 5.35 | **1** | 0.064 |
| CWAF | 41,303 | 17,766 | 35 | **0.012** |

MCMF transfers 3× more cargo with 35× fewer unmet entries on the small candidate network, at 5× runtime. CWAF is the scalable fallback and enforces shared route residual capacity.

### 14.6 Infrastructure comparison

| Solver | Value | Cost | States | Gap |
|---|---:|---:|---:|---:|
| Greedy | 160.03 | 858 | 98 | 4.20% |
| DP | **163.02** | 892 | 74,970 | **0%** |
| B&B | **163.02** | 892 | **5,144** | **0%** |

DP and B&B agree exactly. B&B reaches the same optimum with 15× fewer states on this instance. The science floor is disabled in this component comparison, as documented.

### 14.7 Scheduler comparison

| Scheduler | Assignments | On time | Delayed | Objective | Seconds | States |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 53 | 47 | 6 | 16,458 | 0.055 | 1 |
| Greedy + local search | 53 | **48** | **5** | **16,583** | 0.078 | 5 |
| Beam (width 8) | 53 | 47 | 6 | 16,494 | 0.124 | 414 |

Local search improves objective by 0.8% and reduces late missions by one. Beam is not better on this instance because its scoring is myopic around deliberate delay; it is kept for small instances where alternative futures matter. B&B on a 7-mission subset explored 4,018 states in 0.25 s.

### 14.8 Incremental vs cold replanning

Seven planned-assignment route collapses were injected into a fresh small galaxy:

| Trial | Invalidated | Preserved | Recomputed | Cache invalidations | ms | Mode |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2 | 51 | 2 | 4 | 6.6 | incremental |
| 1 | 1 | 52 | 1 | 3 | 2.2 | incremental |
| 2 | 1 | 52 | 1 | 7 | 2.4 | incremental |
| 3 | 1 | 52 | 1 | 7 | 1.4 | incremental |
| 4 | 1 | 52 | 1 | 5 | 1.5 | incremental |
| 5 | 1 | 52 | 1 | 3 | 4.2 | incremental |
| 6 | 2 | 51 | 2 | 9 | 6.8 | incremental |

Average incremental repair **3.6 ms** vs cold full plan **278.2 ms** → **77.6× speedup**, **97.6% preservation**. All trials used the incremental branch.

![Incremental vs cold](results/figures/incremental_vs_cold.png)

### 14.9 Search and cache efficiency

| Tier | Route queries | Cache hit | Nodes expanded | Search reduction proxy | Schedule candidates |
|---|---:|---:|---:|---:|---:|
| Small | 29,844 | 89.4% | 30,877 | 99.0% | 10,739 |
| Medium | 63,361 | 75.7% | 657,433 | 99.0% | 26,408 |
| Large | 89,332 | 53.3% | 16,328 | 99.998% | 43,666 |
| Extreme | 324,082 | 39.7% | 0 | 100% | 162,418 |

Large uses tree routing for most queries, so node expansions collapse even as query count rises. Cache hit rate falls with graph size because more endpoints are unique; the cache capacity becomes the limiting factor, not correctness.

### 14.10 Figures

![Scalability runtime](results/figures/scalability_runtime.png)

![Scalability quality](results/figures/scalability_quality.png)

![Mission outcomes](results/figures/mission_outcomes.png)

![Scalability memory](results/figures/scalability_memory.png)

![Re-plan latency](results/figures/replan_latency.png)

![Allocation transfer](results/figures/allocation_transfer.png)

![Infrastructure value](results/figures/infrastructure_value.png)

![Scheduling objective](results/figures/scheduling_objective.png)

### 14.11 Analysis

- **Search vs quality trade-off is explicit.** A* finds shorter routes but costs 6× tree time. At 10k planets the tree strategy wins on total wall-clock and keeps quality high because shortages, not route optimality, dominate the score.
- **Fleet capacity is the bottleneck at scale.** Large completes 2,735 of 5,062 missions with 1,500 ships over 30 days; extreme completes 24,899 of 50,029 with 10,000 ships. Adding ships improves mission success but increases memory/runtime; the meta-controller deliberately does not prioritize low-value late cargo.
- **The science floor matters.** Without it, scientific progress was 0 on every tier; with one research institute, small/medium gain 4.5 points and large gains 2.3.
- **Incremental repair is not a micro-optimization.** It is 77.6× faster than a cold replan for the tested event class, and the preservation rate stays above 97%.
- **Worst-case behavior** is the full replan fallback (threshold 0.35) and A* expansion exhaustion on a disconnected graph. Both are explicit modes, not silent failure.

---

## 15. Output reference

A result JSON contains:

```
scenario          initial/final summary (tier, planets, routes, missions, events)
config            horizon, seed, budgets, policy
strategy          meta-selected algorithms
meta              every meta decision with pressure/urgency
plan
  assignments     ship, mission chunk, route nodes/edges, departure/arrival,
                  distance, time, time_std, fuel, risk, success_prob, status
  predictions     stock, net rate, days_to_shortage, deficit, criticality
  allocation      flows, unmet, cost, per-resource totals
  infrastructure  projects, cost, value, science quota
  schedule        objective, candidates, states, budget_stopped
  replans         per-event mode, invalidated/preserved counts, ms
simulation        population, stock, demand, shortage, deliveries, waste,
                  mission counts, distance/fuel/risk, builds, score
events            event/replan/failure/build-complete log
timeline          daily population/stock/delivered/shortage
statistics        route/cache/schedule/flow/knapsack counters, replan times,
                  phase timings, peak memory, search reduction
route_cache       cache size/dependency counts/hit rate
graph             node/edge/degree/rebuild stats
planet_snapshot   200 highest-strategic planets for the dashboard
```

The dashboard is self-contained and can be regenerated with:

```powershell
python -m chronos dashboard results/run_small_2026.json
```

---

## 16. Input schema

Canonical fields (aliases in parentheses are accepted):

```json
{
  "name": "custom-galaxy",
  "seed": 2026,
  "horizon_days": 30,
  "budget": 1200,
  "planets": [
    {
      "id": 0,
      "name": "A",
      "x": 120.0,
      "y": 400.0,
      "kind": "planet",
      "population": 120000,
      "population_capacity": 300000,
      "tech": 1.4,
      "defense": 12.0,
      "strategic": 0.8,
      "stock": {"food": 10000, "water": 15000},
      "production": {"food": 300, "water": 500},
      "consumption": {"food": 700, "water": 900},
      "storage": {"food": 50000, "water": 50000},
      "reserve_days": 7
    }
  ],
  "routes": [
    {
      "id": 0,
      "u": 0,
      "v": 1,
      "distance": 15,
      "travel_time": 0.4,
      "fuel": 1.2,
      "risk": 0.02,
      "capacity": 500,
      "reliability": 0.99,
      "available": true,
      "kind": "lane"
    }
  ],
  "spacecraft": [
    {
      "id": "SC-1",
      "location": 0,
      "cargo_capacity": 300,
      "fuel_capacity": 200,
      "fuel": 180,
      "speed": 1.0,
      "available_at": 0,
      "reliability": 0.98,
      "operating_cost": 1.0,
      "capabilities": ["medical"]
    }
  ],
  "missions": [
    {
      "id": "M-1",
      "origin": 0,
      "destination": 1,
      "resource": "medicine",
      "amount": 120,
      "deadline": 3.0,
      "priority": 9.0,
      "importance": 0.95,
      "required": ["medical"],
      "kind": "emergency"
    }
  ],
  "events": [
    {"id": "E-1", "time": 4.0, "type": "route_unavailable", "target": 3, "severity": 1.0}
  ]
}
```

Arbitrary planet ids are remapped to `0..n-1`; route endpoint ids and mission/ship locations are remapped accordingly. For very large inputs use `.json.gz` (the loader auto-detects gzip, and the generator writes gzip when the output ends in `.gz`).

---

## 17. CLI reference

```text
python -m chronos run
  --tier small|medium|large|extreme
  --input FILE.json[.gz]
  --seed INT
  --horizon FLOAT
  --events INT
  --budget-ms FLOAT
  --memory-mb FLOAT
  --proactive INT
  --replan-interval FLOAT
  --policy meta|baseline|exact
  --output FILE
  --html FILE
  --no-paths
  --quiet

python -m chronos generate
  --tier small|medium|large|extreme|all
  --seed INT
  --output FILE
  --dir DIR
  --compact

python -m chronos dashboard RESULT.json [--output FILE]

python -m chronos benchmark
  --tiers small medium large [extreme]
  --seed INT
  --budget-ms FLOAT
  --output results/benchmark.json
  --figures results/figures
  --include-extreme
```

`--policy baseline` forces tree/CWAF/greedy/no local search. `--policy exact` maximises search effort but is intentionally not recommended for large instances.

---

## 18. Testing

`tests/` contains 16 tests:

| Test file | Checks |
|---|---|
| `test_routing.py` | path connectivity, A* vs Dijkstra cost equality, Pareto non-dominance, cache hit/invalidation |
| `test_allocation.py` | known MCMF flow/cost, cheap-path choice, feasible allocation paths |
| `test_infrastructure.py` | DP = B&B on random instances, greedy ≤ exact (quota disabled), budget compliance |
| `test_scheduling.py` | cargo/capability/capacity/route constraints, no ship overlap, determinism, tiny B&B |
| `test_dynamic.py` | route event incremental replan, no duplicate assignment ids, new-colony graph/planner resize |
| `test_prediction_integration.py` | shortage-day formula, deterministic end-to-end run, event count |

Run:

```powershell
python -m unittest discover -s tests -v
```

---

## 19. Limitations and threats to validity

1. **Synthetic galaxy** — clustered ring graphs are not real astronomy; hidden-competition topology may have different diameter/degree distributions.
2. **Risk independence** — correlated pirate fleets or cascading failures are not modeled; path success is a product of independent edge reliabilities.
3. **MCMF model** — the exact flow solver uses a candidate transportation graph; shared route capacity across commodities is handled by CWAF, not the MCMF. This is a decomposition approximation, not a claim of full multi-commodity exactness.
4. **Tree routing** — it is a scalable approximation; routes are ~48% longer on the small galaxy and can be capacity-infeasible on sparse graphs (A* fallback).
5. **Scheduling heuristics** — no global optimality guarantee beyond tiny B&B; deadline lateness is a soft penalty.
6. **Simulation fidelity** — one-day ticks, no interplanetary communication delay, no crew, no market prices, no partial route traversal decisions.
7. **Scoring weights** — strategic choices are explicit and tunable; different weights produce different plans. The code exposes `WEIGHTS` in `scoring.py`.
8. **Time variance** — single-run laptop benchmarks vary by 10–25%; the competition score uses the configured budget, not a guarantee of hard real-time termination.
9. **Memory** — the extreme object graph plus Python overhead is ~1.17 GB; a 4 GB memory budget is assumed.
10. **Hidden evaluation** — candidate caps and tree crossover thresholds are heuristics tuned on the included generator; a hidden galaxy with a very different scale/degree may need re-tuning via `Config`/`MetaController`.

---

## 20. Design decisions and justifications

| Choice | Justification |
|---|---|---|
| CSR + overlay instead of object adjacency | 1M edges with 4-byte indices; O(1) updates; no full rebuild on lane closure |
| A* for small, tree for large | measured 6× query speedup; route quality dominates only when shortages are resolved |
| Pareto cap 8 | front size averages 4.2; larger caps explode label counts |
| MCMF on candidates, CWAF at scale | exact on generated network for small; shared-capacity greedy for large |
| Beam only ≤140 chunks | beam quality advantage is small, runtime grows with width×jobs |
| Science quota | pure knapsack gives science 0, contradicting the civilization objective |
| Event-scoped CAESR | 77.6× faster than cold plan on tested collapse class |
| OS working-set memory | tracemalloc would distort the runtime being measured |

---

## 21. Conclusion

Chronos Nexus demonstrates a complete decomposition of a deliberately over-scoped civilization problem:

- dynamic graph representation with 1M-route scale;
- admissible A*, bidirectional Dijkstra, bounded Pareto and O(log V) tree routing;
- exact min-cost flow on candidate networks plus a capacity-aware custom flow;
- greedy/beam/branch-and-bound/local-search scheduling with hard physical constraints;
- exact DP and B&B knapsack with a strategic science floor;
- a custom event-scoped replanner with 97.6% assignment preservation and 77.6× speedup over cold replanning;
- a meta-controller that changes algorithms with scale and budget;
- reproducible benchmarks, figures, a portable dashboard, and tests.

The strongest result is not a single score: it is the measured ability to **spend less search where it does not pay** — tree routing and ship indexing at extreme scale — while retaining a 92/91/84/82 quality profile from 100 to 100,000 planets.

---

## 22. License

MIT. See `LICENSE`.
