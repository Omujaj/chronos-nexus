# Benchmark results

Seed `2026`, budget `180000.0 ms`.

| Tier | Planets | Routes | Missions | Quality | Competition | Completed | Failed | Time (s) | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 101 | 504 | 111 | 92.12 | 91.53 | 101 | 9 | 1.12 | 25.3 |
| medium | 1,001 | 10,004 | 563 | 91.08 | 89.24 | 497 | 66 | 14.49 | 49.0 |
| large | 10,000 | 100,000 | 5,062 | 84.55 | 82.08 | 2767 | 615 | 12.62 | 176.8 |
| extreme | 100,001 | 1,000,004 | 50,054 | 82.33 | 71.10 | 24740 | 5967 | 112.75 | 1195.0 |

| Tier | Policy | Quality | Competition | Completed | Time (s) | Peak MB |
|---|---|---:|---:|---:|---:|---:|
| small | meta | 92.12 | 91.53 | 101 | 1.12 | 25.3 |
| small | baseline | 89.83 | 89.28 | 84 | 0.10 | 25.3 |
| medium | meta | 91.08 | 89.24 | 497 | 14.49 | 49.0 |
| medium | baseline | 88.54 | 87.55 | 359 | 0.86 | 49.0 |
| large | meta | 84.55 | 82.08 | 2767 | 12.62 | 176.8 |
| extreme | meta | 82.33 | 71.10 | 24740 | 112.75 | 1195.0 |

| Tier | Replans | Incremental | Full | Preserved assignments | Invalidated | Preserved % | Avg ms | Max ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 16 | 12 | 0 | 618 | 6 | 99.0% | 39.7 | 117.6 |
| medium | 16 | 12 | 0 | 3,426 | 6 | 99.8% | 179.2 | 602.3 |
| large | 16 | 12 | 0 | 29,890 | 1 | 100.0% | 331.8 | 907.9 |
| extreme | 16 | 12 | 0 | 349,347 | 3 | 100.0% | 3468.3 | 10066.7 |

## Algorithm comparison

| Routing | avg ms | avg distance | avg risk | nodes |
|---|---:|---:|---:|---:|
| astar | 0.267 | 538.2 | 0.0387 | 479 |
| dijkstra | 0.460 | 538.2 | 0.0387 | 1,054 |
| bidirectional | 0.329 | 537.3 | 0.0425 | 782 |
| tree | 0.053 | 798.3 | 0.0421 | 0 |
| pareto | 10.893 | n/a | n/a | 22,157 labels, 17,600 pruned |

| Allocation | transferred | cost | unmet | seconds |
|---|---:|---:|---:|---:|
| MCMF | 123,806 | 5.35 | 1 | 0.037 |
| CWAF | 41,303 | 17766.32 | 35 | 0.005 |

| Infrastructure | value | cost | states | gap |
|---|---:|---:|---:|---:|
| greedy | 160.03 | 858 | 98 | 0.0420 |
| dp | 163.02 | 892 | 74,970 | 0.0000 |
| bnb | 163.02 | 892 | 5,144 | 0.0000 |

| Scheduler | assignments | delayed | objective | seconds | states |
|---|---:|---:|---:|---:|---:|
| greedy | 53 | 6 | 16458.3 | 0.067 | 1 |
| greedy_ls | 53 | 5 | 16582.8 | 0.081 | 5 |
| beam | 53 | 6 | 16494.2 | 0.150 | 414 |

## Incremental vs cold replanning

Seven planned-assignment route collapses were injected. Average incremental repair **1.6 ms** vs cold full plan **236.2 ms** (144.3x). Preserved 362 assignments; invalidated 9; preservation rate 97.6%.

| Trial | Invalidated | Preserved | Recomputed | Cache invalidations | ms | Mode |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2 | 51 | 2 | 4 | 2.7 | incremental |
| 1 | 1 | 52 | 1 | 3 | 1.2 | incremental |
| 2 | 1 | 52 | 1 | 7 | 1.4 | incremental |
| 3 | 1 | 52 | 1 | 7 | 0.7 | incremental |
| 4 | 1 | 52 | 1 | 5 | 0.7 | incremental |
| 5 | 1 | 52 | 1 | 3 | 2.2 | incremental |
| 6 | 2 | 51 | 2 | 9 | 2.6 | incremental |
