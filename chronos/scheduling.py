"""Mission scheduling under capacity, fuel, capability, deadline and priority.

The problem is a flexible job-shop / parallel-machine scheduling problem with
sequence-dependent deadhead travel.  It contains interval scheduling and
parallel-machine makespan as special cases and is NP-hard.  The implementation
combines:

* urgency-ordered greedy construction (linear in jobs x candidate ships);
* beam search for small and medium instances;
* bounded depth-first branch and bound for tiny instances;
* a priority-order local search that evaluates several dispatch permutations and
  keeps the best schedule;
* deterministic chunking so an oversized mission is carried by several ships.

All schedules enforce: craft capability, cargo capacity, per-leg fuel capacity,
availability, route capacity, and (soft) deadlines.  Lateness is a penalty, not an
infeasibility, because a late medicine delivery is still valuable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math

from .graph import GalaxyGraph
from .metrics import Metrics, DeadlineBudget
from .model import (
    Assignment,
    Config,
    Mission,
    RESOURCE_IMPORTANCE,
    Scenario,
    Spacecraft,
)
from .routing import (
    PROFILES,
    RouteMetrics,
    RoutePlanner,
    deadline_probability,
    profile_for_mission,
)


CHUNK_SIZE = 300.0
HANDLING_DAYS = 0.20
UNLOAD_DAYS = 0.20


@dataclass(slots=True)
class Job:
    mission: Mission
    amount: float
    chunk_index: int

    @property
    def origin(self) -> int:
        return self.mission.origin

    @property
    def destination(self) -> int:
        return self.mission.destination

    @property
    def deadline(self) -> float:
        return self.mission.deadline

    @property
    def required(self) -> Set[str]:
        return self.mission.required


@dataclass
class CraftState:
    craft: Spacecraft
    loc: int
    available: float
    fuel: float
    timeline: List[Assignment] = field(default_factory=list)
    distance: float = 0.0
    fuel_used: float = 0.0

    def clone(self) -> "CraftState":
        return CraftState(
            craft=self.craft,
            loc=self.loc,
            available=self.available,
            fuel=self.fuel,
            timeline=list(self.timeline),
            distance=self.distance,
            fuel_used=self.fuel_used,
        )


class CraftSpatialIndex:
    """Coarse 2-D bucket index used to prune candidate ships on huge fleets.

    Only the greedy engine uses the index.  A move updates two buckets in O(1);
    a query expands rings until it has enough candidates.  This is the main
    search-space reduction that makes 6k ships x 50k missions tractable.
    """

    def __init__(self, scenario: Scenario, states: Dict[str, "CraftState"], grid: int = 40) -> None:
        self.scenario = scenario
        self.grid = grid
        self.cells: Dict[Tuple[int, int], Set[str]] = {}
        self.where: Dict[str, Tuple[int, int]] = {}
        for cid, st in states.items():
            cell = self._cell(st.loc)
            self.where[cid] = cell
            self.cells.setdefault(cell, set()).add(cid)

    def _cell(self, node: int) -> Tuple[int, int]:
        p = self.scenario.planets.get(node)
        if p is None:
            return (0, 0)
        gx = min(self.grid - 1, max(0, int(p.x / 1000.0 * self.grid)))
        gy = min(self.grid - 1, max(0, int(p.y / 1000.0 * self.grid)))
        return (gx, gy)

    def move(self, cid: str, old_node: int, new_node: int) -> None:
        old = self.where.get(cid, self._cell(old_node))
        new = self._cell(new_node)
        if old == new:
            return
        bucket = self.cells.get(old)
        if bucket is not None:
            bucket.discard(cid)
            if not bucket:
                self.cells.pop(old, None)
        self.cells.setdefault(new, set()).add(cid)
        self.where[cid] = new

    def nearby(self, node: int, k: int) -> List[str]:
        gx, gy = self._cell(node)
        out: List[str] = []
        max_r = self.grid
        for r in range(0, max_r + 1):
            for x in range(gx - r, gx + r + 1):
                if x < 0 or x >= self.grid:
                    continue
                for y in range(gy - r, gy + r + 1):
                    if y < 0 or y >= self.grid:
                        continue
                    if r > 0 and abs(x - gx) != r and abs(y - gy) != r:
                        continue
                    bucket = self.cells.get((x, y))
                    if bucket:
                        out.extend(bucket)
            if len(out) >= k:
                break
        return out[:k]


@dataclass
class ScheduleState:
    craft_states: Dict[str, CraftState]
    assignments: List[Assignment] = field(default_factory=list)
    unassigned: List[Dict[str, object]] = field(default_factory=list)
    score: float = 0.0
    on_time: int = 0
    delayed: int = 0
    distance: float = 0.0
    fuel: float = 0.0
    risk: float = 0.0
    index: Optional[CraftSpatialIndex] = None
    budget_stopped: bool = False

    def clone(self) -> "ScheduleState":
        return ScheduleState(
            craft_states={k: v.clone() for k, v in self.craft_states.items()},
            assignments=list(self.assignments),
            unassigned=list(self.unassigned),
            score=self.score,
            on_time=self.on_time,
            delayed=self.delayed,
            distance=self.distance,
            fuel=self.fuel,
            risk=self.risk,
            index=None,
            budget_stopped=self.budget_stopped,
        )


@dataclass
class ScheduleResult:
    assignments: List[Assignment] = field(default_factory=list)
    unassigned: List[Dict[str, object]] = field(default_factory=list)
    objective: float = 0.0
    algorithm: str = ""
    states: int = 0
    candidates: int = 0
    on_time: int = 0
    delayed: int = 0
    total_distance: float = 0.0
    total_fuel: float = 0.0
    total_risk: float = 0.0
    jobs: int = 0
    fixed: int = 0
    budget_stopped: bool = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "assignments": len(self.assignments),
            "unassigned": self.unassigned,
            "objective": round(self.objective, 4),
            "states": self.states,
            "candidates": self.candidates,
            "on_time": self.on_time,
            "delayed": self.delayed,
            "total_distance": round(self.total_distance, 3),
            "total_fuel": round(self.total_fuel, 3),
            "total_risk": round(self.total_risk, 5),
            "jobs": self.jobs,
            "fixed": self.fixed,
            "budget_stopped": self.budget_stopped,
        }


class Scheduler:
    def __init__(
        self,
        scenario: Scenario,
        graph: GalaxyGraph,
        planner: RoutePlanner,
        metrics: Metrics,
        config: Config,
    ) -> None:
        self.scenario = scenario
        self.graph = graph
        self.planner = planner
        self.metrics = metrics
        self.config = config
        self._assignment_seq = 0

    # ------------------------------------------------------------------ setup
    def _next_assignment_id(self, mission_id: str) -> str:
        self._assignment_seq += 1
        return f"A-{mission_id}-{self._assignment_seq:06d}"

    def _base_states(
        self,
        now: float,
        fixed: Sequence[Assignment],
    ) -> Dict[str, CraftState]:
        states: Dict[str, CraftState] = {}
        for sc in self.scenario.spacecraft.values():
            if not sc.alive:
                continue
            states[sc.id] = CraftState(
                craft=sc,
                loc=sc.location,
                available=max(now, sc.available_at),
                fuel=sc.fuel,
            )
        by_craft: Dict[str, List[Assignment]] = {}
        for a in fixed:
            by_craft.setdefault(a.craft_id, []).append(a)
        for cid, items in by_craft.items():
            st = states.get(cid)
            if st is None:
                continue
            items.sort(key=lambda a: (a.departure, a.arrival))
            for a in items:
                st.timeline.append(a)
                st.loc = a.destination
                st.available = max(st.available, a.arrival + UNLOAD_DAYS)
                st.fuel = max(0.0, min(st.craft.fuel_capacity, st.craft.fuel_capacity - a.fuel))
                st.distance += a.distance + a.deadhead_distance
                st.fuel_used += a.fuel
        return states

    def _make_jobs(
        self,
        missions: Sequence[Mission],
        fixed: Sequence[Assignment],
        now: float,
    ) -> List[Job]:
        covered: Dict[str, float] = {}
        count: Dict[str, int] = {}
        for a in fixed:
            if a.status in ("planned", "in_transit", "delivered"):
                covered[a.mission_id] = covered.get(a.mission_id, 0.0) + a.cargo
                count[a.mission_id] = count.get(a.mission_id, 0) + 1
        max_cap = max((s.cargo_capacity for s in self.scenario.spacecraft.values() if s.alive), default=CHUNK_SIZE)
        chunk_size = min(CHUNK_SIZE, max(40.0, max_cap))
        jobs: List[Job] = []
        for m in missions:
            if m.status in ("complete", "failed", "partial"):
                remaining = max(0.0, m.amount - m.delivered - m.failed_amount)
            else:
                remaining = max(0.0, m.amount - m.delivered - m.failed_amount)
            remaining -= covered.get(m.id, 0.0)
            if remaining <= 1.0e-6:
                continue
            n = max(1, int(math.ceil(remaining / chunk_size)))
            per = remaining / n
            start_idx = count.get(m.id, 0)
            for i in range(n):
                jobs.append(Job(m, per, start_idx + i))
        return jobs

    def _order(self, jobs: List[Job], mode: str, now: float) -> List[Job]:
        if mode == "deadline":
            return sorted(
                jobs,
                key=lambda j: (
                    j.deadline,
                    -j.mission.priority * j.mission.importance,
                    -j.amount,
                ),
            )
        if mode == "value":
            return sorted(
                jobs,
                key=lambda j: -(
                    (j.mission.priority + 0.5)
                    * j.mission.importance
                    * (0.5 + j.amount / CHUNK_SIZE)
                    / math.sqrt(max(0.5, j.deadline - now))
                ),
            )
        if mode == "amount":
            return sorted(jobs, key=lambda j: (-j.amount, j.deadline))
        return sorted(
            jobs,
            key=lambda j: -(
                (j.mission.priority + 0.5)
                * j.mission.importance
                / math.sqrt(max(0.5, j.deadline - now))
            ),
        )

    # -------------------------------------------------------------- evaluation
    def _candidate_actions(
        self,
        job: Job,
        state: ScheduleState,
        now: float,
        max_craft_candidates: int,
    ) -> List[Tuple[float, Assignment, str]]:
        origin = job.origin
        target = self.scenario.planets.get(job.destination)
        if target is None or not target.alive:
            return []
        candidates: List[Tuple[float, float, str, CraftState]] = []
        if state.index is not None and len(state.craft_states) > 240:
            pool = state.index.nearby(origin, max(64, max_craft_candidates * 12))
            iterable = ((cid, state.craft_states[cid]) for cid in pool if cid in state.craft_states)
        else:
            iterable = state.craft_states.items()
        for cid, st in iterable:
            craft = st.craft
            if not craft.alive:
                continue
            if craft.cargo_capacity + 1.0e-9 < job.amount:
                continue
            if job.required and not job.required.issubset(craft.capabilities):
                continue
            srcp = self.scenario.planets.get(st.loc)
            if srcp is None or not srcp.alive:
                continue
            if st.loc == origin:
                estimate = 0.0
            else:
                op = self.scenario.planets.get(origin)
                if op is None:
                    continue
                estimate = (srcp.x - op.x) ** 2 + (srcp.y - op.y) ** 2
            estimate += max(0.0, st.available - now) * 25.0
            candidates.append((estimate, st.available, cid, st))
        candidates.sort(key=lambda x: (x[0], x[1]))
        candidates = candidates[:max_craft_candidates]
        profile = profile_for_mission(job.mission)
        actions: List[Tuple[float, Assignment, str]] = []
        for _est, _av, cid, st in candidates:
            craft = st.craft
            if st.loc == origin:
                dead = RouteMetrics(origin, origin, nodes=(origin,), found=True, success_prob=1.0)
            else:
                dead = self.planner.route(
                    st.loc,
                    origin,
                    profile="bulk",
                    strategy=self._route_strategy,
                    max_expansions=self._route_limit,
                    use_cache=True,
                )
                if not dead.found:
                    continue
            loaded = self.planner.route(
                origin,
                job.destination,
                profile=profile,
                strategy=self._route_strategy,
                max_expansions=self._route_limit,
                use_cache=True,
                min_capacity=job.amount,
            )
            self.metrics.schedule_candidates += 1
            if not loaded.found:
                continue
            if dead.fuel > craft.fuel_capacity + 1.0e-6:
                continue
            if loaded.fuel > craft.fuel_capacity + 1.0e-6:
                continue
            start = max(now, st.available)
            depart = start + dead.time + HANDLING_DAYS
            arrival = depart + loaded.time
            total_fuel = dead.fuel + loaded.fuel
            total_dist = dead.distance + loaded.distance
            latency = max(0.0, arrival - job.deadline)
            std = math.sqrt(dead.time_std ** 2 + loaded.time_std ** 2 + 0.04)
            p_on_time = deadline_probability(job.deadline, arrival, std)
            success = loaded.success_prob * dead.success_prob * craft.reliability
            risk = 1.0 - (1.0 - dead.risk) * (1.0 - loaded.risk)
            raw_value = (
                (0.5 + job.mission.priority)
                * job.mission.importance
                * 100.0
                * success
                * (0.25 + 0.75 * p_on_time)
            )
            cost = (
                3.0 * (dead.score + loaded.score)
                + 0.018 * total_fuel
                + 0.0035 * total_dist
                + craft.operating_cost * (dead.time + loaded.time) / 24.0
            )
            # Lateness is a soft cost.  It must not dwarf the survival value of
            # the cargo, otherwise the scheduler would rather do nothing while a
            # world starves.  The coefficient is calibrated against the scoring
            # function in scoring.py.
            penalty = latency * (0.8 + 0.6 * job.mission.priority * job.mission.importance)
            score = raw_value - cost - penalty
            assignment = Assignment(
                id=self._next_assignment_id(job.mission.id),
                mission_id=job.mission.id,
                chunk=job.chunk_index,
                craft_id=cid,
                origin=origin,
                destination=job.destination,
                cargo=job.amount,
                resource=job.mission.resource,
                departure=depart,
                arrival=arrival,
                path_nodes=loaded.nodes,
                path_edges=loaded.edges,
                distance=loaded.distance,
                time=dead.time + loaded.time + HANDLING_DAYS,
                time_std=std,
                fuel=total_fuel,
                risk=risk,
                success_prob=success,
                min_capacity=loaded.min_capacity,
                deadhead_distance=dead.distance,
                status="planned",
                note=f"p_on_time={p_on_time:.3f}",
            )
            actions.append((score, assignment, cid))
        actions.sort(key=lambda x: -x[0])
        return actions

    def _apply(self, state: ScheduleState, assignment: Assignment, cid: str, score: float) -> None:
        st = state.craft_states[cid]
        old_loc = st.loc
        st.timeline.append(assignment)
        st.loc = assignment.destination
        if state.index is not None:
            state.index.move(cid, old_loc, st.loc)
        st.available = assignment.arrival + UNLOAD_DAYS
        st.fuel = max(0.0, min(st.craft.fuel_capacity, st.craft.fuel_capacity - assignment.fuel))
        st.distance += assignment.distance + assignment.deadhead_distance
        st.fuel_used += assignment.fuel
        state.assignments.append(assignment)
        state.score += score
        state.distance += assignment.distance + assignment.deadhead_distance
        state.fuel += assignment.fuel
        state.risk += assignment.risk
        if assignment.arrival <= self._mission_deadline(assignment.mission_id) + 1.0e-9:
            state.on_time += 1
        else:
            state.delayed += 1

    def _mission_deadline(self, mission_id: str) -> float:
        return self._mission_deadlines.get(mission_id, float("inf"))

    def _reason_for_no_action(self, job: Job, state: ScheduleState) -> str:
        if not any(
            sc.alive and sc.cargo_capacity + 1.0e-9 >= job.amount
            and (not job.required or job.required.issubset(sc.capabilities))
            for sc in self.scenario.spacecraft.values()
        ):
            return "no_capable_craft_or_capacity"
        return "no_route_or_deadline_penalty"

    # ---------------------------------------------------------------- algorithms
    def _schedule_greedy(
        self,
        jobs: List[Job],
        base: Dict[str, CraftState],
        now: float,
        order_mode: str,
        max_craft_candidates: int,
        budget: Optional[DeadlineBudget] = None,
    ) -> ScheduleState:
        state = ScheduleState(craft_states={k: v.clone() for k, v in base.items()})
        if len(state.craft_states) > 240:
            state.index = CraftSpatialIndex(self.scenario, state.craft_states)
        ordered = self._order(jobs, order_mode, now)
        for idx, job in enumerate(ordered):
            if budget is not None and budget.remaining_ms() < 750.0:
                state.budget_stopped = True
                for rest in ordered[idx:]:
                    state.unassigned.append(
                        {
                            "mission": rest.mission.id,
                            "amount": round(rest.amount, 3),
                            "reason": "computational_budget",
                        }
                    )
                break
            actions = self._candidate_actions(job, state, now, max_craft_candidates)
            if not actions:
                state.unassigned.append(
                    {
                        "mission": job.mission.id,
                        "amount": round(job.amount, 3),
                        "reason": self._reason_for_no_action(job, state),
                    }
                )
                continue
            best_score, assignment, cid = actions[0]
            # A negative action is worse than leaving the cargo unassigned, but a
            # tiny negative is accepted for high-priority medicine because the
            # civilization score weights survival above transport cost.
            if best_score < 0.0 and job.mission.priority < 8.5:
                state.unassigned.append(
                    {
                        "mission": job.mission.id,
                        "amount": round(job.amount, 3),
                        "reason": "action_not_worth_cost",
                    }
                )
                continue
            self._apply(state, assignment, cid, best_score)
        return state

    def _schedule_beam(
        self,
        jobs: List[Job],
        base: Dict[str, CraftState],
        now: float,
        width: int,
        branch: int,
        max_craft_candidates: int,
    ) -> ScheduleState:
        ordered = self._order(jobs, "urgency", now)
        initial = ScheduleState(craft_states={k: v.clone() for k, v in base.items()})
        beam = [initial]
        for job in ordered:
            nxt: List[ScheduleState] = []
            for state in beam:
                actions = self._candidate_actions(job, state, now, max_craft_candidates)
                self.metrics.schedule_states += 1
                if not actions:
                    skipped = state.clone()
                    skipped.unassigned.append(
                        {
                            "mission": job.mission.id,
                            "amount": round(job.amount, 3),
                            "reason": self._reason_for_no_action(job, state),
                        }
                    )
                    nxt.append(skipped)
                    continue
                for score, assignment, cid in actions[:branch]:
                    child = state.clone()
                    self._apply(child, assignment, cid, score)
                    nxt.append(child)
                # Also consider deliberately not flying this mission.
                skipped = state.clone()
                skipped.unassigned.append(
                    {
                        "mission": job.mission.id,
                        "amount": round(job.amount, 3),
                        "reason": "beam_deliberate_delay",
                    }
                )
                nxt.append(skipped)
            nxt.sort(key=lambda s: -s.score)
            beam = nxt[: max(1, width)]
        return max(beam, key=lambda s: s.score)

    def _schedule_bnb(
        self,
        jobs: List[Job],
        base: Dict[str, CraftState],
        now: float,
        max_nodes: int = 120_000,
        max_craft_candidates: int = 6,
    ) -> ScheduleState:
        ordered = self._order(jobs, "urgency", now)
        n = len(ordered)
        suffix_value = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            m = ordered[i].mission
            suffix_value[i] = suffix_value[i + 1] + (0.5 + m.priority) * m.importance * 100.0
        best = ScheduleState(craft_states={k: v.clone() for k, v in base.items()})
        best_score = -float("inf")
        nodes = 0

        def dfs(i: int, state: ScheduleState) -> None:
            nonlocal best, best_score, nodes
            if nodes >= max_nodes:
                return
            nodes += 1
            self.metrics.schedule_states += 1
            if state.score + suffix_value[i] <= best_score + 1.0e-9:
                self.metrics.schedule_backtracks += 1
                return
            if i >= n:
                if state.score > best_score:
                    best_score = state.score
                    best = state
                return
            job = ordered[i]
            actions = self._candidate_actions(job, state, now, max_craft_candidates)
            for score, assignment, cid in actions[:3]:
                if score < 0 and job.mission.priority < 8.5:
                    continue
                child = state.clone()
                self._apply(child, assignment, cid, score)
                dfs(i + 1, child)
            skipped = state.clone()
            skipped.unassigned.append(
                {
                    "mission": job.mission.id,
                    "amount": round(job.amount, 3),
                    "reason": "bnb_delay",
                }
            )
            dfs(i + 1, skipped)

        dfs(0, best)
        return best

    # -------------------------------------------------------------------- API
    def schedule(
        self,
        missions: Sequence[Mission],
        now: float,
        fixed: Optional[Sequence[Assignment]] = None,
        strategy: str = "auto",
        route_strategy: str = "astar",
        route_limit: Optional[int] = None,
        local_search: bool = True,
        max_craft_candidates: int = 8,
        budget: Optional[DeadlineBudget] = None,
    ) -> ScheduleResult:
        self._route_strategy = route_strategy
        self._route_limit = route_limit if route_limit is not None else self.config.max_route_expansions
        fixed = list(fixed or [])
        self._mission_deadlines = {m.id: m.deadline for m in self.scenario.missions}
        start_states = self.metrics.schedule_states
        start_candidates = self.metrics.schedule_candidates
        base = self._base_states(now, fixed)
        jobs = self._make_jobs(missions, fixed, now)
        self.metrics.schedule_states += 1
        if not jobs:
            return ScheduleResult(algorithm="none", fixed=len(fixed))
        if strategy == "auto":
            if len(jobs) <= 8 and len(base) <= 4:
                strategy = "bnb"
            elif len(jobs) <= 140 and len(base) <= 40:
                strategy = "beam"
            elif len(jobs) <= 900:
                strategy = "greedy_ls"
            else:
                strategy = "greedy"
        with self.metrics.timer("scheduling_" + strategy):
            if strategy == "bnb":
                state = self._schedule_bnb(jobs, base, now, max_craft_candidates=max_craft_candidates)
            elif strategy == "beam":
                state = self._schedule_beam(
                    jobs, base, now, width=8, branch=3,
                    max_craft_candidates=max_craft_candidates,
                )
            elif strategy == "greedy_ls":
                best: Optional[ScheduleState] = None
                for mode in ("urgency", "deadline", "value", "amount"):
                    if budget is not None and budget.remaining_ms() < 750.0:
                        break
                    candidate = self._schedule_greedy(
                        jobs, base, now, mode, max_craft_candidates, budget=budget
                    )
                    self.metrics.schedule_states += 1
                    if best is None or candidate.score > best.score:
                        best = candidate
                if best is None:
                    best = ScheduleState(
                        craft_states={k: v.clone() for k, v in base.items()},
                        budget_stopped=True,
                    )
                    for job in jobs:
                        best.unassigned.append(
                            {
                                "mission": job.mission.id,
                                "amount": round(job.amount, 3),
                                "reason": "computational_budget",
                            }
                        )
                state = best
            else:
                state = self._schedule_greedy(
                    jobs, base, now, "urgency", max_craft_candidates, budget=budget
                )
        # Deduplicate any accidental repeated assignment ids (defensive).
        seen: Set[str] = set()
        assignments = []
        for a in state.assignments:
            if a.id in seen:
                continue
            seen.add(a.id)
            assignments.append(a)
        result = ScheduleResult(
            assignments=assignments,
            unassigned=state.unassigned,
            objective=state.score,
            algorithm=strategy + ("+budget_stop" if state.budget_stopped else ""),
            states=self.metrics.schedule_states - start_states,
            candidates=self.metrics.schedule_candidates - start_candidates,
            on_time=state.on_time,
            delayed=state.delayed,
            total_distance=state.distance,
            total_fuel=state.fuel,
            total_risk=state.risk,
            jobs=len(jobs),
            fixed=len(fixed),
            budget_stopped=state.budget_stopped,
        )
        self.metrics.bump("scheduling_" + strategy)
        return result
