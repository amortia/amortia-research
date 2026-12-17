#!/usr/bin/env python3
"""TN-06 Benchmark: Priority SLA Lane Isolation & Tip-Spread Equilibrium.

Evaluates Amortia's ``PriorityLaneController`` and ``AsyncPriorityGate`` under saturated
multi-agent fleets across three complementary experiments:

  1. Utilization Sweep (rho in [0.50, 0.70, 0.85, 0.95, 1.15, 1.35], 10 seeds ± 95% CI):
     Compares 5 scheduling/pricing regimes on a shared S=8 worker pool serving Urgent (15%),
     Standard (35%), and Economy (50%) agents:
       - fifo_flat:             Shared FIFO queue, fixed base fee (head-of-line blocking)
       - static_partition:      Hard-partitioned slots (2 urg / 3 std / 3 econ; non-work-conserving)
       - strict_priority_flat:  Strict priority gate, fixed base fee (starves economy at rho > 1)
       - aged_priority_flat:    Priority gate + linear wait-time aging (prevents infinite starvation)
       - amortia_priority_eip1559: PriorityLaneController (EIP-1559 base fee + lane tips) +
                                   AsyncPriorityGate (work-conserving + economic overload shedding)

  2. Incentive-Compatible Tip-Spread Sweep (Mechanism Design Separating Equilibrium):
     Simulates rational delay-sensitive agents selecting lane l in {economy, standard, urgent}
     to maximize net utility U_i(l) = v_i - c_i * E[W_l] - p_base * (1 + tau_l) via iterated
     best-response dynamics across tau_urgent in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0].
     Demonstrates Urgent Lane Collapse (tau too low), Separating Equilibrium (optimal band),
     and Deadweight Exclusion (tau too high).

  3. Live asyncio Microbenchmark of Production ``amortia.core.pricing.AsyncPriorityGate``:
     Measures real wall-clock p50/p95/p99 lane separation and per-acquire heap overhead directly
     against the installed ``amortia`` v0.4.1 package.
"""

from __future__ import annotations

import asyncio
import heapq
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure local amortia package is importable
AMORTIA_PKG = Path(__file__).resolve().parents[3] / "amortia" / "packages"
if str(AMORTIA_PKG) not in sys.path:
    sys.path.insert(0, str(AMORTIA_PKG))

from amortia.core.pricing import (  # noqa: E402
    AsyncPriorityGate,
    EIP1559Controller,
    PriorityLaneController,
)

OUT_JSON = Path(__file__).resolve().parent / "tn06_results.json"

# 10 deterministic seeds + Student-t critical value (df=9, 95% two-sided)
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
T_CRIT_95 = 2.262157

# Shared server physics: S=8 workers, mean service time ~100 ms -> ~80 req/s capacity
NUM_WORKERS = 8
MEAN_SERVICE_S = 0.100
SERVICE_SIGMA = 0.40  # LogNormal heavy-ish tail (p95 service ~ 180 ms)
SERVICE_MU = math.log(MEAN_SERVICE_S) - 0.5 * SERVICE_SIGMA * SERVICE_SIGMA
BASE_CAPACITY_RPS = NUM_WORKERS / MEAN_SERVICE_S  # 80.0 req/s
SIM_DURATION_S = 180.0
TIMEOUT_S = 8.0

# Agent class profiles
CLASSES = {
    "urgent": {
        "share": 0.15,
        "sla_ms": 300.0,
        "delay_cost_per_s": 4.50,  # $/s of latency
        "wtp_range": (4.5, 9.0),  # multiples of p0
        "rank": 0,
    },
    "standard": {
        "share": 0.35,
        "sla_ms": 1000.0,
        "delay_cost_per_s": 1.20,
        "wtp_range": (1.8, 3.8),
        "rank": 1,
    },
    "economy": {
        "share": 0.50,
        "sla_ms": 5000.0,
        "delay_cost_per_s": 0.20,
        "wtp_range": (1.02, 1.95),
        "rank": 2,
    },
}


def mean_ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return m, T_CRIT_95 * se


@dataclass
class Arrival:
    t_arr: float
    service_s: float
    agent_class: str  # true class: urgent | standard | economy
    lane: str         # chosen lane: urgent | standard | economy
    rank: int
    tip_mult: float
    wtp: float
    delay_cost_per_s: float
    sla_ms: float
    seq: int


def generate_arrivals(
    rho: float,
    seed: int,
    *,
    duration_s: float = SIM_DURATION_S,
    lane_override: dict[str, tuple[str, int, float]] | None = None,
) -> list[Arrival]:
    """Generate bursty (sinusoidally modulated) Poisson arrivals at target utilization rho."""
    rng = np.random.default_rng(seed)
    lam_mean = rho * BASE_CAPACITY_RPS
    # Non-homogeneous arrival with +/-20% realistic micro-burst wave (period 30s)
    lam_max = lam_mean * 1.20
    arrivals: list[Arrival] = []
    t = 0.0
    seq = 0
    class_names = ["urgent", "standard", "economy"]
    class_probs = [CLASSES[c]["share"] for c in class_names]
    default_tips = {"urgent": 1.0, "standard": 0.25, "economy": 0.0}

    while True:
        t += float(rng.exponential(1.0 / lam_max))
        if t >= duration_s:
            break
        # Thinning for sinusoidal burstiness
        lam_t = lam_mean * (1.0 + 0.20 * math.sin(2.0 * math.pi * t / 30.0))
        if rng.random() > lam_t / lam_max:
            continue
        cls = str(rng.choice(class_names, p=class_probs))
        spec = CLASSES[cls]
        service_s = float(rng.lognormal(SERVICE_MU, SERVICE_SIGMA))
        lo, hi = spec["wtp_range"]
        wtp = float(rng.uniform(lo, hi))
        if lane_override is not None:
            lane, rank, tip_mult = lane_override[cls]
        else:
            lane = cls
            rank = int(spec["rank"])
            tip_mult = default_tips[cls]
        arrivals.append(
            Arrival(
                t_arr=t,
                service_s=service_s,
                agent_class=cls,
                lane=lane,
                rank=rank,
                tip_mult=tip_mult,
                wtp=wtp,
                delay_cost_per_s=float(spec["delay_cost_per_s"]),
                sla_ms=float(spec["sla_ms"]),
                seq=seq,
            )
        )
        seq += 1
    return arrivals


def simulate_policy(
    arrivals: list[Arrival],
    policy: str,
    *,
    p0: float = 1.0,
    tip_urgent: float = 1.0,
    tip_standard: float = 0.25,
    tip_economy: float = 0.0,
    aging_boost_s: float = 2.0,
) -> dict[str, Any]:
    """Discrete-event multi-server queue simulator supporting all 5 TN-06 policies."""
    tip_map = {"urgent": tip_urgent, "standard": tip_standard, "economy": tip_economy}
    rank_map = {"urgent": 0, "standard": 1, "economy": 2}

    # EIP-1559 controller for amortia_priority_eip1559 (1 Hz epochs, target = 72 req/s = 90% of 80/s)
    eip1559 = EIP1559Controller(
        base_fee=p0,
        target_utilization=BASE_CAPACITY_RPS * 0.90,
        max_capacity=BASE_CAPACITY_RPS * 1.80,
        step_delta=0.125,
        min_fee=p0,
    )
    lane_ctrl = PriorityLaneController(
        eip1559,
        lanes=f"economy={tip_economy},standard={tip_standard},urgent={tip_urgent}",
        default_lane="standard",
    )

    # Worker pools
    if policy == "static_partition":
        # 2 urgent, 3 standard, 3 economy = 8 workers total
        pools: dict[str, list[float]] = {
            "urgent": [0.0] * 2,
            "standard": [0.0] * 3,
            "economy": [0.0] * 3,
        }
        for q in pools.values():
            heapq.heapify(q)
    else:
        shared_workers = [0.0] * NUM_WORKERS
        heapq.heapify(shared_workers)

    # Metrics per true agent class
    lat_ms: dict[str, list[float]] = {c: [] for c in CLASSES}
    wait_ms: dict[str, list[float]] = {c: [] for c in CLASSES}
    sla_hits: dict[str, int] = {c: 0 for c in CLASSES}
    total_arr: dict[str, int] = {c: 0 for c in CLASSES}
    admitted: dict[str, int] = {c: 0 for c in CLASSES}
    timed_out: dict[str, int] = {c: 0 for c in CLASSES}
    priced_out: dict[str, int] = {c: 0 for c in CLASSES}
    revenue = 0.0
    total_welfare = 0.0
    max_possible_welfare = 0.0
    epoch_calls = 0
    next_epoch_t = 1.0

    # Pending queue structures (O(log Q) heapq matching AsyncPriorityGate, or O(1) per-class deques!)
    # Notice: for aged_priority_flat, within each rank r in {0,1,2} the earliest-arriving request
    # always has the highest age boost, so checking just the head of 3 deques is EXACT and O(1)!
    fifo_q: deque[Arrival] = deque()
    prio_heap: list[tuple[int, float, int, Arrival]] = []
    class_deques: dict[int, deque[Arrival]] = {0: deque(), 1: deque(), 2: deque()}
    in_flight_completions: list[float] = []
    heapq.heapify(in_flight_completions)

    def has_pending() -> bool:
        if policy == "fifo_flat":
            return bool(fifo_q)
        if policy in ("strict_priority_flat", "amortia_priority_eip1559"):
            return bool(prio_heap)
        return any(class_deques.values())

    def enqueue(req: Arrival) -> None:
        if policy == "fifo_flat":
            fifo_q.append(req)
        elif policy in ("strict_priority_flat", "amortia_priority_eip1559"):
            heapq.heappush(prio_heap, (req.rank, -req.tip_mult, req.seq, req))
        else:
            class_deques[req.rank].append(req)

    def pop_next_valid(now: float) -> Arrival | None:
        if policy == "fifo_flat":
            while fifo_q:
                cand = fifo_q.popleft()
                if now - cand.t_arr >= TIMEOUT_S:
                    timed_out[cand.agent_class] += 1
                    lat_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
                    wait_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
                    continue
                return cand
            return None

        if policy in ("strict_priority_flat", "amortia_priority_eip1559"):
            while prio_heap:
                _, _, _, cand = heapq.heappop(prio_heap)
                if now - cand.t_arr >= TIMEOUT_S:
                    timed_out[cand.agent_class] += 1
                    lat_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
                    wait_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
                    continue
                return cand
            return None

        # aged_priority_flat: prune timed-out heads from each rank deque, then pick best aged head (O(1)!)
        best_r = -1
        best_key: tuple[float, int] | None = None
        for r in (0, 1, 2):
            dq = class_deques[r]
            while dq and now - dq[0].t_arr >= TIMEOUT_S:
                cand = dq.popleft()
                timed_out[cand.agent_class] += 1
                lat_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
                wait_ms[cand.agent_class].append(TIMEOUT_S * 1000.0)
            if dq:
                head = dq[0]
                eff_rank = max(0.0, float(head.rank) - (now - head.t_arr) / aging_boost_s)
                key = (eff_rank, head.seq)
                if best_key is None or key < best_key:
                    best_key = key
                    best_r = r
        if best_r == -1:
            return None
        return class_deques[best_r].popleft()

    def dispatch_one(now: float) -> None:
        nonlocal revenue, total_welfare
        req = pop_next_valid(now)
        if req is None:
            return

        w_s = now - req.t_arr
        e2e_s = w_s + req.service_s
        if e2e_s > TIMEOUT_S:
            timed_out[req.agent_class] += 1
            lat_ms[req.agent_class].append(TIMEOUT_S * 1000.0)
            wait_ms[req.agent_class].append(w_s * 1000.0)
            heapq.heappush(in_flight_completions, now + max(0.0, TIMEOUT_S - w_s))
            return

        e2e_ms = e2e_s * 1000.0
        lat_ms[req.agent_class].append(e2e_ms)
        wait_ms[req.agent_class].append(w_s * 1000.0)
        if e2e_ms <= req.sla_ms:
            sla_hits[req.agent_class] += 1
        net_val = max(0.0, req.wtp - req.delay_cost_per_s * e2e_s)
        total_welfare += net_val
        heapq.heappush(in_flight_completions, now + req.service_s)

    if policy == "static_partition":
        # Independent G/G/k FIFO per class pool
        for req in arrivals:
            total_arr[req.agent_class] += 1
            max_possible_welfare += max(0.0, req.wtp - req.delay_cost_per_s * req.service_s)
            price = p0 * (1.0 + tip_map[req.lane])
            if req.wtp < price:
                priced_out[req.agent_class] += 1
                continue
            admitted[req.agent_class] += 1
            revenue += price
            pool = pools[req.lane]
            free_t = heapq.heappop(pool)
            start_t = max(req.t_arr, free_t)
            w_s = start_t - req.t_arr
            e2e_s = w_s + req.service_s
            if e2e_s > TIMEOUT_S:
                timed_out[req.agent_class] += 1
                lat_ms[req.agent_class].append(TIMEOUT_S * 1000.0)
                wait_ms[req.agent_class].append(min(TIMEOUT_S, w_s) * 1000.0)
                heapq.heappush(pool, min(start_t + req.service_s, req.t_arr + TIMEOUT_S))
            else:
                heapq.heappush(pool, start_t + req.service_s)
                e2e_ms = e2e_s * 1000.0
                lat_ms[req.agent_class].append(e2e_ms)
                wait_ms[req.agent_class].append(w_s * 1000.0)
                if e2e_ms <= req.sla_ms:
                    sla_hits[req.agent_class] += 1
                total_welfare += max(0.0, req.wtp - req.delay_cost_per_s * e2e_s)
    else:
        for req in arrivals:
            # Drain all worker completions and EIP-1559 epochs up to req.t_arr
            while in_flight_completions and in_flight_completions[0] <= req.t_arr:
                comp_t = heapq.heappop(in_flight_completions)
                if policy == "amortia_priority_eip1559":
                    while next_epoch_t <= comp_t:
                        eip1559.step_epoch(float(epoch_calls))
                        epoch_calls = 0
                        next_epoch_t += 1.0
                dispatch_one(comp_t)

            if policy == "amortia_priority_eip1559":
                while next_epoch_t <= req.t_arr:
                    eip1559.step_epoch(float(epoch_calls))
                    epoch_calls = 0
                    next_epoch_t += 1.0

            total_arr[req.agent_class] += 1
            max_possible_welfare += max(0.0, req.wtp - req.delay_cost_per_s * req.service_s)

            # Determine quoted price for chosen lane
            if policy == "amortia_priority_eip1559":
                quoted = lane_ctrl.quote_unit_price(priority_lane=req.lane)
            elif policy in ("strict_priority_flat", "aged_priority_flat"):
                quoted = p0 * (1.0 + tip_map[req.lane])
            else:
                quoted = p0

            # Economic admission decision: agent pays if WTP >= quoted price
            if req.wtp < quoted:
                priced_out[req.agent_class] += 1
                continue

            admitted[req.agent_class] += 1
            revenue += quoted
            epoch_calls += 1

            # Re-bind rank/tip from lane config
            req_eff = Arrival(
                t_arr=req.t_arr,
                service_s=req.service_s,
                agent_class=req.agent_class,
                lane=req.lane,
                rank=rank_map[req.lane],
                tip_mult=tip_map[req.lane],
                wtp=req.wtp,
                delay_cost_per_s=req.delay_cost_per_s,
                sla_ms=req.sla_ms,
                seq=req.seq,
            )

            if len(in_flight_completions) < NUM_WORKERS and not has_pending():
                # Immediately start service!
                e2e_ms = req_eff.service_s * 1000.0
                lat_ms[req_eff.agent_class].append(e2e_ms)
                wait_ms[req_eff.agent_class].append(0.0)
                if e2e_ms <= req_eff.sla_ms:
                    sla_hits[req_eff.agent_class] += 1
                total_welfare += max(0.0, req_eff.wtp - req_eff.delay_cost_per_s * req_eff.service_s)
                heapq.heappush(in_flight_completions, req_eff.t_arr + req_eff.service_s)
            else:
                enqueue(req_eff)

        # Drain remaining in-flight & queued requests after simulation horizon
        while in_flight_completions:
            comp_t = heapq.heappop(in_flight_completions)
            dispatch_one(comp_t)
        # Account for any leftovers that timed out in queue after horizon
        while has_pending():
            pop_next_valid(SIM_DURATION_S + TIMEOUT_S + 1.0)

    # Compute per-class stats
    per_class: dict[str, Any] = {}
    for c in CLASSES:
        arr = np.asarray(lat_ms[c], dtype=float)
        warr = np.asarray(wait_ms[c], dtype=float)
        n_tot = max(1, total_arr[c])
        n_adm = max(1, admitted[c])
        per_class[c] = {
            "total": total_arr[c],
            "admitted": admitted[c],
            "priced_out": priced_out[c],
            "timed_out": timed_out[c],
            "timeout_rate_pct": 100.0 * timed_out[c] / n_adm if admitted[c] > 0 else 0.0,
            "p50_ms": float(np.percentile(arr, 50)) if len(arr) else 0.0,
            "p95_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
            "p99_ms": float(np.percentile(arr, 99)) if len(arr) else 0.0,
            "mean_wait_ms": float(np.mean(warr)) if len(warr) else 0.0,
            "sla_of_admitted_pct": 100.0 * sla_hits[c] / n_adm if admitted[c] > 0 else 0.0,
            "sla_goodput_pct": 100.0 * sla_hits[c] / n_tot,
        }

    return {
        "per_class": per_class,
        "revenue": revenue,
        "welfare_eff_pct": 100.0 * total_welfare / max(1e-9, max_possible_welfare),
        "final_base_fee": eip1559.base_fee if policy == "amortia_priority_eip1559" else p0,
    }


def run_utilization_sweep() -> dict[str, Any]:
    rhos = [0.50, 0.70, 0.85, 0.95, 1.15, 1.35]
    policies = [
        "fifo_flat",
        "static_partition",
        "strict_priority_flat",
        "aged_priority_flat",
        "amortia_priority_eip1559",
    ]
    out: dict[str, Any] = {}
    for rho in rhos:
        rkey = f"{rho:.2f}"
        out[rkey] = {}
        for pol in policies:
            urg_p95, std_p95, eco_p95 = [], [], []
            urg_sla, std_sla, eco_sla = [], [], []
            eco_to, eco_adm_sla = [], []
            welf, rev = [], []
            for seed in SEEDS:
                arrivals = generate_arrivals(rho, seed)
                res = simulate_policy(arrivals, pol)
                pc = res["per_class"]
                urg_p95.append(pc["urgent"]["p95_ms"])
                std_p95.append(pc["standard"]["p95_ms"])
                eco_p95.append(pc["economy"]["p95_ms"])
                urg_sla.append(pc["urgent"]["sla_goodput_pct"])
                std_sla.append(pc["standard"]["sla_goodput_pct"])
                eco_sla.append(pc["economy"]["sla_goodput_pct"])
                eco_to.append(pc["economy"]["timeout_rate_pct"])
                eco_adm_sla.append(pc["economy"]["sla_of_admitted_pct"])
                welf.append(res["welfare_eff_pct"])
                rev.append(res["revenue"])

            out[rkey][pol] = {
                "urgent_p95_ms": mean_ci95(urg_p95),
                "standard_p95_ms": mean_ci95(std_p95),
                "economy_p95_ms": mean_ci95(eco_p95),
                "urgent_sla_goodput_pct": mean_ci95(urg_sla),
                "standard_sla_goodput_pct": mean_ci95(std_sla),
                "economy_sla_goodput_pct": mean_ci95(eco_sla),
                "economy_timeout_pct": mean_ci95(eco_to),
                "economy_admitted_sla_pct": mean_ci95(eco_adm_sla),
                "welfare_eff_pct": mean_ci95(welf),
                "revenue": mean_ci95(rev),
            }
    return out


def run_tip_spread_equilibrium() -> dict[str, Any]:
    """Experiment 2: Rational agent self-selection across tip_urgent spreads under contested load.

    Uses a contested fleet where Urgent (15%) + Standard (65%) = 80% of rho=1.20 (i.e. 96% of
    total capacity) so the Standard lane experiences genuine queueing delay (~220-350 ms) while
    Economy (20%) queues behind both. Fixing tau_economy=0.0 and tau_standard=0.25, we sweep
    tau_urgent in [0.00, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.75, 2.50] and let rational agents
    choose lane l in {urgent, standard, economy} maximizing:
        U_i(l) = v_i - c_i * (E[W_l] + E[D]) - p0 * (1 + tau_l).
    This reveals all three mechanism-design phases: Urgent Lane Collapse, Separating Equilibrium
    (containing Amortia's default tau_urgent=1.0), and Deadweight Under-Adoption.
    """
    rho = 1.20
    tau_urg_grid = [0.00, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.75, 2.50, 4.00, 6.00]
    p0 = 1.0
    eq_shares = {"urgent": 0.15, "standard": 0.65, "economy": 0.20}
    results: dict[str, Any] = {}

    def gen_contested(seed: int) -> list[Arrival]:
        rng = np.random.default_rng(seed + 1000)
        lam_mean = rho * BASE_CAPACITY_RPS
        lam_max = lam_mean * 1.15
        arrs: list[Arrival] = []
        t = 0.0
        seq = 0
        cnames = ["urgent", "standard", "economy"]
        cprobs = [eq_shares[c] for c in cnames]
        while True:
            t += float(rng.exponential(1.0 / lam_max))
            if t >= 120.0:
                break
            lam_t = lam_mean * (1.0 + 0.15 * math.sin(2.0 * math.pi * t / 30.0))
            if rng.random() > lam_t / lam_max:
                continue
            cls = str(rng.choice(cnames, p=cprobs))
            spec = CLASSES[cls]
            service_s = float(rng.lognormal(SERVICE_MU, SERVICE_SIGMA))
            lo, hi = spec["wtp_range"]
            wtp = float(rng.uniform(lo, hi))
            # Heterogeneous delay sensitivity around class mean (+/-25%) for smooth adoption curves
            c_i = float(spec["delay_cost_per_s"]) * float(rng.uniform(0.75, 1.25))
            arrs.append(
                Arrival(
                    t_arr=t,
                    service_s=service_s,
                    agent_class=cls,
                    lane=cls,
                    rank=int(spec["rank"]),
                    tip_mult=0.0,
                    wtp=wtp,
                    delay_cost_per_s=c_i,
                    sla_ms=float(spec["sla_ms"]),
                    seq=seq,
                )
            )
            seq += 1
        return arrs

    for tau_u in tau_urg_grid:
        tau_s = min(0.25, 0.50 * tau_u)  # standard tip strictly below urgent tip for tau_u > 0
        tau_e = 0.0
        tips = {"urgent": tau_u, "standard": tau_s, "economy": tau_e}
        ranks = {"urgent": 0, "standard": 1, "economy": 2}

        urg_p95_list, urg_sla_list, std_sla_list = [], [], []
        urg_in_urg_pct, std_defect_pct, eco_defect_pct = [], [], []
        welfare_list, rev_list = [], []

        for seed in SEEDS:
            base_arrivals = gen_contested(seed)
            exp_wait_s = {"urgent": 0.02, "standard": 0.28, "economy": 2.50}

            for _round in range(8):
                round_arrivals: list[Arrival] = []
                counts_u = {"urgent": 0, "standard": 0, "economy": 0}
                totals = {"urgent": 0, "standard": 0, "economy": 0}
                for a in base_arrivals:
                    totals[a.agent_class] += 1
                    best_lane = None
                    best_u = 0.0
                    # Evaluate from cheapest to most expensive so ties stay in cheaper lane
                    for lname in ("economy", "standard", "urgent"):
                        u_val = (
                            a.wtp
                            - a.delay_cost_per_s * (exp_wait_s[lname] + MEAN_SERVICE_S)
                            - p0 * (1.0 + tips[lname])
                        )
                        if u_val > best_u + 1e-9:
                            best_u = u_val
                            best_lane = lname
                    if best_lane is None:
                        round_arrivals.append(
                            Arrival(
                                t_arr=a.t_arr,
                                service_s=a.service_s,
                                agent_class=a.agent_class,
                                lane="economy",
                                rank=2,
                                tip_mult=0.0,
                                wtp=0.0,
                                delay_cost_per_s=a.delay_cost_per_s,
                                sla_ms=a.sla_ms,
                                seq=a.seq,
                            )
                        )
                    else:
                        if best_lane == "urgent":
                            counts_u[a.agent_class] += 1
                        round_arrivals.append(
                            Arrival(
                                t_arr=a.t_arr,
                                service_s=a.service_s,
                                agent_class=a.agent_class,
                                lane=best_lane,
                                rank=ranks[best_lane],
                                tip_mult=tips[best_lane],
                                wtp=a.wtp,
                                delay_cost_per_s=a.delay_cost_per_s,
                                sla_ms=a.sla_ms,
                                seq=a.seq,
                            )
                        )

                w_lane = _measure_lane_waits(round_arrivals, p0=p0, tips=tips, ranks=ranks)
                for lname in ("urgent", "standard", "economy"):
                    exp_wait_s[lname] = 0.50 * exp_wait_s[lname] + 0.50 * w_lane[lname]

            sim_res = simulate_policy(
                round_arrivals,
                "strict_priority_flat",
                p0=p0,
                tip_urgent=tau_u,
                tip_standard=tau_s,
                tip_economy=tau_e,
            )
            pc = sim_res["per_class"]
            urg_p95_list.append(pc["urgent"]["p95_ms"])
            urg_sla_list.append(pc["urgent"]["sla_goodput_pct"])
            std_sla_list.append(pc["standard"]["sla_goodput_pct"])
            urg_in_urg_pct.append(100.0 * counts_u["urgent"] / max(1, totals["urgent"]))
            std_defect_pct.append(100.0 * counts_u["standard"] / max(1, totals["standard"]))
            eco_defect_pct.append(100.0 * counts_u["economy"] / max(1, totals["economy"]))
            welfare_list.append(sim_res["welfare_eff_pct"])
            rev_list.append(sim_res["revenue"])

        results[f"{tau_u:.2f}"] = {
            "tau_urgent": tau_u,
            "tau_standard": tau_s,
            "urgent_p95_ms": mean_ci95(urg_p95_list),
            "urgent_sla_goodput_pct": mean_ci95(urg_sla_list),
            "standard_sla_goodput_pct": mean_ci95(std_sla_list),
            "urgent_adoption_pct": mean_ci95(urg_in_urg_pct),
            "standard_defection_pct": mean_ci95(std_defect_pct),
            "economy_defection_pct": mean_ci95(eco_defect_pct),
            "welfare_eff_pct": mean_ci95(welfare_list),
            "revenue": mean_ci95(rev_list),
        }
    return results


def _measure_lane_waits(
    arrivals: list[Arrival],
    *,
    p0: float,
    tips: dict[str, float],
    ranks: dict[str, int],
) -> dict[str, float]:
    """Compute realized mean queueing wait (seconds) per chosen lane using O(log Q) heapq."""
    waits: dict[str, list[float]] = {"urgent": [], "standard": [], "economy": []}
    in_flight: list[float] = []
    prio_heap: list[tuple[int, float, int, Arrival]] = []

    def dispatch(now: float) -> None:
        while prio_heap:
            _, _, _, req = heapq.heappop(prio_heap)
            w = now - req.t_arr
            if w >= TIMEOUT_S:
                waits[req.lane].append(TIMEOUT_S)
                continue
            waits[req.lane].append(w)
            if w + req.service_s <= TIMEOUT_S:
                heapq.heappush(in_flight, now + req.service_s)
            else:
                heapq.heappush(in_flight, now + max(0.0, TIMEOUT_S - w))
            return

    for req in arrivals:
        while in_flight and in_flight[0] <= req.t_arr:
            dispatch(heapq.heappop(in_flight))
        if req.wtp < p0 * (1.0 + tips[req.lane]):
            continue
        if len(in_flight) < NUM_WORKERS and not prio_heap:
            waits[req.lane].append(0.0)
            heapq.heappush(in_flight, req.t_arr + req.service_s)
        else:
            heapq.heappush(prio_heap, (req.rank, -req.tip_mult, req.seq, req))
    while in_flight:
        dispatch(heapq.heappop(in_flight))
    while prio_heap:
        _, _, _, req = heapq.heappop(prio_heap)
        waits[req.lane].append(TIMEOUT_S)

    out: dict[str, float] = {}
    last_w = 0.0
    for lname in ("urgent", "standard", "economy"):
        if waits[lname]:
            last_w = float(np.mean(waits[lname]))
        out[lname] = last_w
    return out


async def run_live_asyncio_gate_benchmark() -> dict[str, Any]:
    """Experiment 3: Live asyncio wall-clock benchmark of production AsyncPriorityGate."""
    # 1) Pure gate acquire/release micro-overhead (10,000 uncontended ops)
    gate_micro = AsyncPriorityGate(max_concurrent=4)
    t0 = time.perf_counter()
    for i in range(10_000):
        async with gate_micro.acquire(rank=i % 3, tip_wei=(2 - i % 3) * 250):
            pass
    elapsed_us = (time.perf_counter() - t0) * 1e6
    overhead_us_per_op = elapsed_us / 10_000.0

    # 2) Real saturated asyncio fleet: max_concurrent=4, 15ms mean task, 320 tasks (~1.25x overload)
    # Compare FIFO (all rank=0) vs AsyncPriorityGate (urgent=0, standard=1, economy=2)
    async def run_mode(use_priority: bool) -> dict[str, Any]:
        gate = AsyncPriorityGate(max_concurrent=4)
        rng = np.random.default_rng(2026)
        lat_by_cls: dict[str, list[float]] = {"urgent": [], "standard": [], "economy": []}
        tasks = []
        n_tasks = 240
        # Inter-arrival 3.0 ms -> ~333 req/s vs 4 / 0.015 = 266 req/s capacity (rho ~ 1.25)
        start_wall = time.perf_counter()

        async def worker_task(cls: str, delay_before_s: float, work_s: float) -> None:
            await asyncio.sleep(delay_before_s)
            t_req = time.perf_counter()
            rank = CLASSES[cls]["rank"] if use_priority else 0
            tip = {"urgent": 1000, "standard": 250, "economy": 0}[cls] if use_priority else 0
            async with gate.acquire(rank=rank, tip_wei=tip):
                await asyncio.sleep(work_s)
            lat_by_cls[cls].append((time.perf_counter() - t_req) * 1000.0)

        t_acc = 0.0
        for _ in range(n_tasks):
            t_acc += float(rng.exponential(0.0030))
            cls = str(rng.choice(["urgent", "standard", "economy"], p=[0.15, 0.35, 0.50]))
            work_s = float(rng.uniform(0.010, 0.020))
            tasks.append(asyncio.create_task(worker_task(cls, t_acc, work_s)))

        await asyncio.gather(*tasks)
        wall_ms = (time.perf_counter() - start_wall) * 1000.0
        return {
            "wall_ms": round(wall_ms, 2),
            "urgent_p50_ms": round(float(np.percentile(lat_by_cls["urgent"], 50)), 2),
            "urgent_p95_ms": round(float(np.percentile(lat_by_cls["urgent"], 95)), 2),
            "standard_p95_ms": round(float(np.percentile(lat_by_cls["standard"], 95)), 2),
            "economy_p95_ms": round(float(np.percentile(lat_by_cls["economy"], 95)), 2),
        }

    fifo_live = await run_mode(use_priority=False)
    prio_live = await run_mode(use_priority=True)
    return {
        "gate_overhead_us_per_op": round(overhead_us_per_op, 3),
        "fifo_live": fifo_live,
        "priority_gate_live": prio_live,
        "urgent_p95_speedup_x": round(fifo_live["urgent_p95_ms"] / max(0.1, prio_live["urgent_p95_ms"]), 2),
    }


def main() -> None:
    print("Running TN-06 Experiment 1: Utilization Sweep (6 rhos x 5 policies x 10 seeds)...")
    t0 = time.perf_counter()
    util_sweep = run_utilization_sweep()
    print(f"  Done in {time.perf_counter() - t0:.2f}s")

    print("Running TN-06 Experiment 2: Rational Tip-Spread Equilibrium Sweep (9 spreads x 10 seeds)...")
    t1 = time.perf_counter()
    tip_eq = run_tip_spread_equilibrium()
    print(f"  Done in {time.perf_counter() - t1:.2f}s")

    print("Running TN-06 Experiment 3: Live asyncio AsyncPriorityGate Microbenchmark...")
    t2 = time.perf_counter()
    live_gate = asyncio.run(run_live_asyncio_gate_benchmark())
    print(f"  Done in {time.perf_counter() - t2:.2f}s")

    payload = {
        "meta": {
            "seeds": SEEDS,
            "num_workers": NUM_WORKERS,
            "mean_service_ms": MEAN_SERVICE_S * 1000.0,
            "base_capacity_rps": BASE_CAPACITY_RPS,
            "sim_duration_s": SIM_DURATION_S,
            "timeout_s": TIMEOUT_S,
            "classes": CLASSES,
        },
        "utilization_sweep": util_sweep,
        "tip_equilibrium": tip_eq,
        "live_asyncio_gate": live_gate,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}\n")

    # Pretty console summary
    print("=== EXPERIMENT 1: UTILIZATION SWEEP (Urgent p95 | Econ Timeout % | Welfare %) ===")
    for rkey, pols in util_sweep.items():
        print(f"\nrho = {rkey}:")
        for pol, m in pols.items():
            print(
                f"  {pol:26s} | urg_p95={m['urgent_p95_ms'][0]:7.1f}ms"
                f" | std_p95={m['standard_p95_ms'][0]:7.1f}ms"
                f" | eco_p95={m['economy_p95_ms'][0]:7.1f}ms"
                f" | urg_SLA={m['urgent_sla_goodput_pct'][0]:5.1f}%"
                f" | eco_TO={m['economy_timeout_pct'][0]:5.1f}%"
                f" | welf={m['welfare_eff_pct'][0]:5.1f}%"
            )

    print("\n=== EXPERIMENT 2: TIP-SPREAD EQUILIBRIUM (Contested Fleet rho=1.20) ===")
    for tkey, m in tip_eq.items():
        print(
            f"  tau_u={tkey:>4s} (tau_s={m['tau_standard']:.2f})"
            f" | urg_p95={m['urgent_p95_ms'][0]:6.1f}ms"
            f" | urg_SLA={m['urgent_sla_goodput_pct'][0]:5.1f}%"
            f" | urg_adopt={m['urgent_adoption_pct'][0]:5.1f}%"
            f" | std_def={m['standard_defection_pct'][0]:5.1f}%"
            f" | eco_def={m['economy_defection_pct'][0]:5.1f}%"
            f" | welf={m['welfare_eff_pct'][0]:5.1f}%"
            f" | rev={m['revenue'][0]:7.0f}"
        )

    print("\n=== EXPERIMENT 3: LIVE ASYNCIO ASYNC PRIORITY GATE ===")
    print(json.dumps(live_gate, indent=2))


if __name__ == "__main__":
    main()
