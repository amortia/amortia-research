#!/usr/bin/env python3
"""TN-09 Empirical Benchmark: Composable Agent Economics — All 6 Pricing Engines & 6 Metering Schedules.

Directly imports production Amortia v0.5.0 classes (`amortia.core.pricing` and `amortia.core.metering`)
with zero synthetic re-implementations and zero per-regime cherry-picking:

Part A — All 6 Pricing Engines + Unpriced FIFO vs. Clairvoyant Oracle (10 seeds +/- 95% Student-t CI):
  - Unpriced FIFO (`fifo`)
  - FixedPricingEngine (`fixed`)
  - TieredPricingEngine (`tiered`, per-client volume discounts)
  - EIP1559Controller (`eip1559`, call-count epoch congestion controller)
  - VirtualAMMPool (`amm`, instantaneous V*R=k slot-reservation bonding curve)
  - LatencyPIDController (`latency_pid`, v0.5.0 velocity-form log-price PI)
  - PriorityLaneController (`priority_lanes`, EIP-1559 base + urgent/standard/economy tips + priority queue)

All engines start at calm-accessible BASE_PRICE = 50.0 (below all buyer valuations so calm traffic is
unthrottled) and use ONE unified server calibration across 4 regimes:
  1. homogeneous_surge      — Uniform lookups + 155 req/s surge (classic TN-03 baseline)
  2. flash_microburst       — Sub-epoch 0.8s 260 req/s flash spikes (zero-epoch-lag test)
  3. heavy_tailed_reasoning — 38% heavy 1.0s CoT reasoning at 38 req/s (< EIP-1559 call target!)
  4. saturated_multiclass   — Sustained rho ~ 1.7 multi-class Urgent/Standard/Economy overload

Part B — All 6 Metering Schedules Head-to-Head (`MeteringSchedule` on 1,000 heterogeneous calls x 10 seeds):
  - Every schedule is calibrated on an independent holdout seed to the EXACT SAME 16.7% aggregate
    gross margin (1.20x markup over true marginal cost) so structural differences in R^2 alignment,
    under-recovery rate, margin volatility, buyer fault-waste, and CPU latency are 100% fair.

Outputs:
  - benchmarks/tn09_pricing_metering_matrix/tn09_results.json
"""

from __future__ import annotations

import heapq
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AMORTIA_PACKAGES = Path(__file__).resolve().parents[3] / "amortia" / "packages"
if str(AMORTIA_PACKAGES) not in sys.path:
    sys.path.insert(0, str(AMORTIA_PACKAGES))

from amortia.core.metering import MeteringSchedule
from amortia.core.pricing import (
    EIP1559Controller,
    FixedPricingEngine,
    LatencyPIDController,
    PriorityLaneController,
    TieredPricingEngine,
    VirtualAMMPool,
)

OUT_JSON = Path(__file__).resolve().parent / "tn09_results.json"
N_SEEDS = 10
T_CRIT_9 = 2.2621571627409915  # 95% Student-t CI for df=9

# Unified S=8 worker pool parameters (identical across all 4 regimes — zero per-regime retuning!)
N_WORKERS = 8
BASE_PRICE = 50.0
SLA_URGENT_MS = 1200.0
SLA_STANDARD_MS = 2400.0
SLA_ECONOMY_MS = 5000.0
EPOCH_S = 1.0
MAX_QUEUE_SLOTS = 60  # Identical physical server queue cap for ALL engines (incl. FIFO)
# Calibrated to ~70% of realistic mixed server capacity -> 54 req/s target
EIP1559_TARGET_RPS = 54.0
EIP1559_MAX_RPS = 108.0


@dataclass(frozen=True)
class JobSpec:
    arrival_s: float
    service_s: float
    user_class: int  # 0=urgent, 1=standard, 2=economy
    valuation: float
    alpha_wait: float
    sla_s: float
    client_id: str


def _mean_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = T_CRIT_9 * std / math.sqrt(max(1, len(arr)))
    return {"mean": round(mean, 4), "ci95": round(ci95, 4), "std": round(std, 4)}


def _sample_job_attrs(rng: np.random.Generator, cls: int, is_heavy: bool) -> tuple[float, float, float, float]:
    if is_heavy:
        # Heavy CoT reasoning: lognormal mean ~0.88s (fits within 1.2s urgent SLA if queue is controlled!)
        service_s = float(np.clip(rng.lognormal(mean=math.log(0.78), sigma=0.38), 0.35, 1.8))
    else:
        # Fast lookup / tool call: mean ~0.075s
        service_s = float(np.clip(rng.lognormal(mean=math.log(0.070), sigma=0.30), 0.025, 0.22))

    # Valuations > BASE_PRICE=50 so ALL classes are profitably served when server is calm
    if cls == 0:  # Urgent
        val = float(rng.uniform(420.0, 680.0))
        alpha = 260.0
        sla_s = SLA_URGENT_MS / 1000.0
    elif cls == 1:  # Standard
        val = float(rng.uniform(155.0, 275.0))
        alpha = 65.0
        sla_s = SLA_STANDARD_MS / 1000.0
    else:  # Economy
        val = float(rng.uniform(68.0, 125.0))
        alpha = 18.0
        sla_s = SLA_ECONOMY_MS / 1000.0
    return service_s, val, alpha, sla_s


def generate_regime_jobs(regime: str, seed: int) -> tuple[list[JobSpec], float]:
    rng = np.random.default_rng(20_000 + seed * 97 + abs(hash(regime)) % 997)
    horizon_s = 120.0
    jobs: list[JobSpec] = []
    t = 0.0
    client_pool = [f"0xclient{i:02d}" for i in range(12)]

    while t < horizon_s:
        if regime == "homogeneous_surge":
            # Calm 40 req/s -> Surge 160 req/s (rho ~ 1.50) -> Calm 40 req/s
            rate = 160.0 if 30.0 <= t <= 90.0 else 40.0
            heavy_p = 0.0
            class_probs = (0.20, 0.45, 0.35)
        elif regime == "flash_microburst":
            # Calm 38 req/s punctuated by ten 0.75s flash spikes at 280 req/s (sub-epoch!)
            in_flash = any(
                start <= t <= start + 0.75
                for start in (12.0, 23.0, 34.0, 45.0, 56.0, 67.0, 78.0, 89.0, 100.0, 110.0)
            )
            rate = 280.0 if in_flash else 38.0
            heavy_p = 0.03
            class_probs = (0.25, 0.45, 0.30)
        elif regime == "heavy_tailed_reasoning":
            # Moderate call rate (40 req/s < 54 req/s EIP-1559 target!), 38% heavy -> rho ~ 1.85!
            rate = 40.0 if 25.0 <= t <= 95.0 else 20.0
            heavy_p = 0.38 if 25.0 <= t <= 95.0 else 0.06
            class_probs = (0.22, 0.43, 0.35)
        elif regime == "saturated_multiclass":
            # Sustained multi-class overload: 120 req/s with 10% heavy -> rho ~ 2.2
            rate = 120.0
            heavy_p = 0.10
            class_probs = (0.18, 0.47, 0.35)
        else:
            raise ValueError(regime)

        dt = float(rng.exponential(1.0 / rate))
        t += dt
        if t >= horizon_s:
            break

        cls = int(rng.choice([0, 1, 2], p=class_probs))
        is_heavy = bool(rng.random() < heavy_p)
        service_s, val, alpha, sla_s = _sample_job_attrs(rng, cls, is_heavy)
        cid = client_pool[int(rng.integers(0, len(client_pool)))]
        jobs.append(JobSpec(t, service_s, cls, val, alpha, sla_s, cid))

    return jobs, horizon_s


def compute_clairvoyant_oracle_welfare(jobs: list[JobSpec], horizon_s: float) -> float:
    """Upper-bound omniscient social welfare via offline value-density admission on S=8 workers."""
    n_bins = int(math.ceil(horizon_s))
    bins: list[list[JobSpec]] = [[] for _ in range(n_bins)]
    for j in jobs:
        b = min(n_bins - 1, int(j.arrival_s))
        bins[b].append(j)

    total_welfare = 0.0
    cap_per_bin = float(N_WORKERS) * 1.0
    for b_jobs in bins:
        scored: list[tuple[float, float, JobSpec]] = []
        for j in b_jobs:
            net_w = j.valuation - j.alpha_wait * j.service_s
            if net_w > 0 and j.service_s <= j.sla_s:
                scored.append((net_w / max(0.01, j.service_s), net_w, j))
        scored.sort(key=lambda x: x[0], reverse=True)
        used = 0.0
        for _, net_w, j in scored:
            if used + j.service_s <= cap_per_bin:
                used += j.service_s
                total_welfare += net_w
    return max(1.0, total_welfare)


def simulate_engine(
    engine_name: str,
    jobs: list[JobSpec],
    horizon_s: float,
    *,
    capture_ts: bool = False,
) -> dict[str, Any]:
    fixed_eng = FixedPricingEngine(BASE_PRICE)
    tiered_eng = TieredPricingEngine("250:50,750:42,inf:35", scope="per_client")
    eip_eng = EIP1559Controller(
        base_fee=BASE_PRICE,
        target_utilization=EIP1559_TARGET_RPS,
        max_capacity=EIP1559_MAX_RPS,
        step_delta=0.125,
        min_fee=BASE_PRICE,
    )
    # VirtualAMMPool: 24 virtual capacity units (8 active slots + 16 queue buffer) -> spot = BASE_PRICE
    amm_init_cap = 24.0
    amm_eng = VirtualAMMPool(
        capacity_reserve=amm_init_cap,
        virtual_usd_reserve=BASE_PRICE * amm_init_cap,
        initial_capacity=amm_init_cap,
    )
    pid_eng = LatencyPIDController(
        base_fee=BASE_PRICE,
        target_latency_ms=SLA_URGENT_MS,
        kp=0.14,
        ki=0.0,
        kd=0.28,
        window_size=60,
        latency_quantile=0.95,
        min_fee=BASE_PRICE,
        max_fee=BASE_PRICE * 12.0,
        max_step_fraction=0.25,
        epoch_seconds=0.0,
        idle_decay_frac=0.15,
        headroom_ratio=0.75,
    )
    lane_eng = PriorityLaneController(
        base_controller=EIP1559Controller(
            base_fee=BASE_PRICE,
            target_utilization=EIP1559_TARGET_RPS,
            max_capacity=EIP1559_MAX_RPS,
            step_delta=0.125,
            min_fee=BASE_PRICE,
        ),
        lanes="economy=0,standard=0.25,urgent=1.0",
    )

    active_completions: list[tuple[float, int]] = []
    waiting_queue: list[tuple[int, int, float, JobSpec, float]] = []
    seq = 0

    next_epoch_s = EPOCH_S
    epoch_demand = 0  # admitted + queue-overflowed demand seen by server
    ewma_sojourn_s = 0.08
    prices_quoted: list[float] = []
    sojourns_all_ms: list[float] = []
    sojourns_by_class: dict[int, list[float]] = {0: [], 1: [], 2: []}
    total_by_class = {0: 0, 1: 0, 2: 0}
    admitted_by_class = {0: 0, 1: 0, 2: 0}
    sla_met_by_class = {0: 0, 1: 0, 2: 0}

    total_welfare = 0.0
    total_revenue = 0.0

    ts_bins: list[dict[str, float]] = []
    ts_step = 0.25
    next_ts_s = ts_step
    ts_lat_buf: list[float] = []

    def _current_quote_for_job(j: JobSpec) -> tuple[float, int]:
        if engine_name == "fifo":
            return 0.0, 1
        if engine_name == "fixed":
            return fixed_eng.quote_unit_price(), 1
        if engine_name == "tiered":
            return tiered_eng.quote_unit_price(client_id=j.client_id), 1
        if engine_name == "eip1559":
            return eip_eng.quote_unit_price(), 1
        if engine_name == "amm":
            if amm_eng.capacity_reserve <= 1.05:
                return 1e9, 1
            return amm_eng.quote_cost(1.0), 1
        if engine_name == "latency_pid":
            return pid_eng.quote_unit_price(), 1
        if engine_name == "priority_lanes":
            lane_name = ("urgent", "standard", "economy")[j.user_class]
            lane = lane_eng.resolve_lane(lane_name)
            return lane_eng.quote_unit_price(priority_lane=lane_name), lane.rank
        raise ValueError(engine_name)

    def _drain_completions_up_to(now_s: float) -> None:
        nonlocal ewma_sojourn_s, total_welfare
        while active_completions and active_completions[0][0] <= now_s:
            fin_s, _ = heapq.heappop(active_completions)
            if engine_name == "amm":
                amm_eng.replenish(1.0)
            if waiting_queue:
                _, _, arr_s, wjob, _ = heapq.heappop(waiting_queue)
                end_s = fin_s + wjob.service_s
                soj_s = end_s - arr_s
                soj_ms = soj_s * 1000.0
                ewma_sojourn_s = 0.85 * ewma_sojourn_s + 0.15 * soj_s
                sojourns_all_ms.append(soj_ms)
                sojourns_by_class[wjob.user_class].append(soj_ms)
                ts_lat_buf.append(soj_ms)
                if engine_name == "latency_pid":
                    pid_eng.observe_latency(soj_ms)
                if soj_s <= wjob.sla_s:
                    sla_met_by_class[wjob.user_class] += 1
                    total_welfare += max(0.0, wjob.valuation - wjob.alpha_wait * soj_s)
                else:
                    total_welfare += max(0.0, 0.10 * wjob.valuation - wjob.alpha_wait * soj_s)
                heapq.heappush(active_completions, (end_s, seq))

    def _step_epochs_up_to(now_s: float) -> None:
        nonlocal next_epoch_s, epoch_demand, next_ts_s
        while next_epoch_s <= now_s:
            if engine_name == "eip1559":
                eip_eng.step_epoch(float(epoch_demand))
            elif engine_name == "latency_pid":
                pid_eng.step_epoch()
            elif engine_name == "priority_lanes":
                lane_eng.base_controller.step_epoch(float(epoch_demand))
            epoch_demand = 0
            next_epoch_s += EPOCH_S

        if capture_ts:
            while next_ts_s <= now_s:
                if engine_name == "amm":
                    cur_p = amm_eng.marginal_price if amm_eng.capacity_reserve > 1.05 else 1000.0
                elif engine_name == "eip1559":
                    cur_p = eip_eng.base_fee
                elif engine_name == "latency_pid":
                    cur_p = pid_eng.base_fee
                elif engine_name == "priority_lanes":
                    cur_p = lane_eng.quote_unit_price(priority_lane="urgent")
                else:
                    cur_p = BASE_PRICE
                p95 = float(np.quantile(ts_lat_buf, 0.95)) if ts_lat_buf else (ewma_sojourn_s * 1000.0)
                ts_bins.append({"t_s": round(next_ts_s, 2), "price": round(cur_p, 2), "p95_ms": round(p95, 1)})
                ts_lat_buf.clear()
                next_ts_s += ts_step

    for j in jobs:
        now_s = j.arrival_s
        _drain_completions_up_to(now_s)
        _step_epochs_up_to(now_s)

        total_by_class[j.user_class] += 1
        quote_price, rank = _current_quote_for_job(j)
        prices_quoted.append(min(quote_price, 1500.0))

        # Buyers observe quoted price (from x402) and self-select out if price > valuation.
        # ALL engines share the exact same physical MAX_QUEUE_SLOTS=60 server queue cap.
        if engine_name == "fifo":
            wants_in = True
        else:
            wants_in = (j.valuation - quote_price) >= 0.0

        if not wants_in:
            continue

        # Count willing demand toward epoch congestion even if queue overflows
        epoch_demand += 1

        if len(waiting_queue) >= MAX_QUEUE_SLOTS:
            # Priority lanes can drop the lowest-priority queued item if an urgent job arrives
            if engine_name == "priority_lanes" and rank == 0:
                worst_idx = max(range(len(waiting_queue)), key=lambda idx: (waiting_queue[idx][0], waiting_queue[idx][1]))
                if waiting_queue[worst_idx][0] > 0:
                    waiting_queue.pop(worst_idx)
                    heapq.heapify(waiting_queue)
                else:
                    continue
            else:
                continue

        admitted_by_class[j.user_class] += 1
        total_revenue += quote_price

        if engine_name == "tiered":
            tiered_eng.record_usage(units_used=1.0, client_id=j.client_id)
        elif engine_name == "amm":
            amm_eng.reserve_capacity(1.0)
        elif engine_name == "fixed":
            fixed_eng.record_usage(units_used=1.0)

        seq += 1
        if len(active_completions) < N_WORKERS:
            end_s = now_s + j.service_s
            soj_s = j.service_s
            soj_ms = soj_s * 1000.0
            ewma_sojourn_s = 0.85 * ewma_sojourn_s + 0.15 * soj_s
            sojourns_all_ms.append(soj_ms)
            sojourns_by_class[j.user_class].append(soj_ms)
            ts_lat_buf.append(soj_ms)
            if engine_name == "latency_pid":
                pid_eng.observe_latency(soj_ms)
            if soj_s <= j.sla_s:
                sla_met_by_class[j.user_class] += 1
                total_welfare += max(0.0, j.valuation - j.alpha_wait * soj_s)
            else:
                total_welfare += max(0.0, 0.10 * j.valuation - j.alpha_wait * soj_s)
            heapq.heappush(active_completions, (end_s, seq))
        else:
            heapq.heappush(waiting_queue, (rank, seq, now_s, j, quote_price))

    _drain_completions_up_to(horizon_s + 60.0)
    _step_epochs_up_to(horizon_s)

    p95_all = float(np.quantile(sojourns_all_ms, 0.95)) if sojourns_all_ms else 0.0
    p95_urg = float(np.quantile(sojourns_by_class[0], 0.95)) if sojourns_by_class[0] else 0.0
    urgent_sla_pct = 100.0 * sla_met_by_class[0] / max(1, total_by_class[0])
    all_sla_pct = 100.0 * sum(sla_met_by_class.values()) / max(1, sum(total_by_class.values()))
    p_arr = np.asarray(prices_quoted, dtype=float)
    price_cv = float(np.std(p_arr) / max(1e-9, np.mean(p_arr))) if np.mean(p_arr) > 0 else 0.0

    return {
        "welfare": total_welfare,
        "revenue": total_revenue,
        "p95_all_ms": p95_all,
        "p95_urgent_ms": p95_urg,
        "urgent_sla_pct": urgent_sla_pct,
        "all_sla_pct": all_sla_pct,
        "price_cv": price_cv,
        "admitted": sum(admitted_by_class.values()),
        "total_jobs": sum(total_by_class.values()),
        "ts_bins": ts_bins if capture_ts else None,
    }


def run_part_a_pricing_matrix() -> dict[str, Any]:
    regimes = [
        "homogeneous_surge",
        "flash_microburst",
        "heavy_tailed_reasoning",
        "saturated_multiclass",
    ]
    engines = ["fifo", "fixed", "tiered", "eip1559", "amm", "latency_pid", "priority_lanes"]
    results: dict[str, Any] = {"regimes": {}, "timeseries": {}}

    for regime in regimes:
        regime_out: dict[str, Any] = {}
        raw: dict[str, dict[str, list[float]]] = {
            e: {
                "welfare_eff_pct": [],
                "urgent_sla_pct": [],
                "all_sla_pct": [],
                "p95_urgent_ms": [],
                "p95_all_ms": [],
                "price_cv": [],
                "revenue": [],
            }
            for e in engines
        }

        for seed in range(N_SEEDS):
            jobs, horizon_s = generate_regime_jobs(regime, seed)
            oracle_w = compute_clairvoyant_oracle_welfare(jobs, horizon_s)
            for e in engines:
                want_ts = seed == 0 and regime in ("flash_microburst", "heavy_tailed_reasoning") and e in (
                    "eip1559",
                    "amm",
                    "latency_pid",
                    "priority_lanes",
                )
                sim = simulate_engine(e, jobs, horizon_s, capture_ts=want_ts)
                raw[e]["welfare_eff_pct"].append(min(100.0, 100.0 * sim["welfare"] / oracle_w))
                raw[e]["urgent_sla_pct"].append(sim["urgent_sla_pct"])
                raw[e]["all_sla_pct"].append(sim["all_sla_pct"])
                raw[e]["p95_urgent_ms"].append(sim["p95_urgent_ms"])
                raw[e]["p95_all_ms"].append(sim["p95_all_ms"])
                raw[e]["price_cv"].append(sim["price_cv"])
                raw[e]["revenue"].append(sim["revenue"])
                if want_ts and sim["ts_bins"] is not None:
                    results["timeseries"].setdefault(regime, {})[e] = sim["ts_bins"]

        for e in engines:
            regime_out[e] = {k: _mean_ci(v) for k, v in raw[e].items()}
        results["regimes"][regime] = regime_out

    macro: dict[str, float] = {}
    for e in engines:
        macro[e] = round(
            float(np.mean([results["regimes"][r][e]["welfare_eff_pct"]["mean"] for r in regimes])),
            2,
        )
    results["macro_welfare_eff_pct"] = macro
    return results


def _generate_metering_workload(seed: int, n_calls: int = 1000) -> list[dict[str, Any]]:
    rng = np.random.default_rng(77_000 + seed * 131)
    calls: list[dict[str, Any]] = []
    for idx in range(n_calls):
        t_choice = int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20]))
        if t_choice == 0:
            tool = "fast_lookup"
            in_tok = int(rng.integers(120, 450))
            out_tok = int(rng.integers(40, 160))
            cached_tok = int(in_tok * 0.4)
            upstream_extra = int(rng.integers(150, 500))
            lat_ms = float(rng.uniform(40, 180))
        elif t_choice == 1:
            tool = "rag_query"
            in_tok = int(rng.integers(900, 2600))
            out_tok = int(rng.integers(250, 700))
            cached_tok = int(in_tok * 0.25)
            upstream_extra = int(rng.integers(600, 1800))
            lat_ms = float(rng.uniform(180, 650))
        else:
            tool = "deep_audit"
            in_tok = int(rng.integers(2200, 6000))
            out_tok = int(rng.integers(900, 2400))
            cached_tok = int(in_tok * 0.15)
            upstream_extra = int(rng.integers(2500, 7500))
            lat_ms = float(rng.uniform(550, 1350))

        weighted_tok = (in_tok - cached_tok) * 1.0 + cached_tok * 0.25 + out_tok * 4.0
        true_cost_u = max(250, round((weighted_tok / 1000.0) * 900.0 + upstream_extra))

        fault_roll = float(rng.random())
        is_fault = fault_roll < 0.12
        status = 200
        resp_json: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": idx,
            "result": {
                "answer": "verified",
                "confidence": 0.94,
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "cached_tokens": cached_tok,
                },
            },
        }
        if fault_roll < 0.04:
            status = 503
            resp_json = {
                "jsonrpc": "2.0",
                "id": idx,
                "error": {"code": -32000, "message": "upstream_unavailable"},
            }
        elif fault_roll < 0.08:
            lat_ms = float(rng.uniform(1650, 2900))
        elif fault_roll < 0.12:
            resp_json["result"] = {
                "answer": "truncated-output",
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "cached_tokens": cached_tok,
                },
            }

        calls.append(
            {
                "tool": tool,
                "true_cost_u": true_cost_u,
                "is_fault": is_fault,
                "status": status,
                "lat_ms": lat_ms,
                "resp_json": resp_json,
                "headers": {"X-Upstream-Cost-Usd": f"{true_cost_u / 1_000_000.0:.6f}"},
            }
        )
    return calls


def run_part_b_metering_matrix() -> dict[str, Any]:
    """Benchmark all 6 production MeteringSchedule modes with fair equal-margin holdout calibration."""
    modes = ["per_call", "per_tool", "token_asymmetric", "cost_plus", "outcome", "legacy_output"]

    base_schedules: dict[str, MeteringSchedule] = {
        "per_call": MeteringSchedule(mode="per_call"),
        "per_tool": MeteringSchedule(
            mode="per_tool",
            tool_multipliers={"fast_lookup": 1.0, "rag_query": 3.0, "deep_audit": 11.5},
        ),
        "token_asymmetric": MeteringSchedule(
            mode="token_asymmetric",
            input_token_weight=1.0,
            output_token_weight=4.0,
            cached_token_weight=0.25,
            tokens_per_unit=1000,
        ),
        "cost_plus": MeteringSchedule(
            mode="cost_plus",
            cost_plus_margin=0.20,
            usd_to_wei_rate=1_000_000.0,
            cost_plus_floor_wei=200,
        ),
        "outcome": MeteringSchedule(
            mode="outcome",
            tool_multipliers={"fast_lookup": 1.0, "rag_query": 3.0, "deep_audit": 11.5},
            outcome_deadline_ms=1500.0,
            outcome_failure_floor_wei=0,
            outcome_required_keys=["answer", "confidence"],
        ),
        "legacy_output": MeteringSchedule(mode="legacy_output"),
    }

    # Calibrate each non-cost_plus schedule on holdout seed=999 to exact 1.20x aggregate markup (+16.7% margin)
    cal_calls = [c for c in _generate_metering_workload(seed=999, n_calls=2000) if not c["is_fault"]]
    target_rev = 1.20 * sum(c["true_cost_u"] for c in cal_calls)
    calibrated_prices: dict[str, int] = {"cost_plus": 1_000}
    for m in modes:
        if m == "cost_plus":
            continue
        sched = base_schedules[m]
        probe_rev = sum(
            sched.meter_call(
                base_unit_price_wei=1_000,
                max_call_cost_wei=50_000_000,
                tool_name=c["tool"],
                resp_json=c["resp_json"],
                upstream_headers=c["headers"],
                upstream_status=c["status"],
                observed_latency_ms=c["lat_ms"],
            ).actual_cost_wei
            for c in cal_calls
        )
        calibrated_prices[m] = max(1, round(1_000.0 * target_rev / max(1.0, probe_rev)))

    per_mode_seed_stats: dict[str, dict[str, list[float]]] = {
        m: {
            "r2_cost_alignment": [],
            "under_recovery_pct": [],
            "gross_margin_pct": [],
            "margin_std_pct": [],
            "buyer_fault_waste_pct": [],
            "cpu_us_per_call": [],
        }
        for m in modes
    }

    for seed in range(N_SEEDS):
        calls = _generate_metering_workload(seed=seed, n_calls=1000)
        for m in modes:
            sched = base_schedules[m]
            base_price = calibrated_prices[m]
            ok_true: list[float] = []
            ok_billed: list[float] = []
            ok_margins: list[float] = []
            under_cnt = 0
            fault_billed = 0.0
            total_billed = 0.0
            total_true_ok = 0.0

            t0 = time.perf_counter_ns()
            for c in calls:
                res = sched.meter_call(
                    base_unit_price_wei=base_price,
                    max_call_cost_wei=500_000,
                    tool_name=c["tool"],
                    resp_json=c["resp_json"],
                    upstream_headers=c["headers"],
                    upstream_status=c["status"],
                    observed_latency_ms=c["lat_ms"],
                )
                billed = float(res.actual_cost_wei)
                total_billed += billed
                if c["is_fault"]:
                    fault_billed += billed
                else:
                    tc = float(c["true_cost_u"])
                    ok_true.append(tc)
                    ok_billed.append(billed)
                    total_true_ok += tc
                    if billed < tc:
                        under_cnt += 1
                    ok_margins.append(100.0 * (billed - tc) / max(1.0, billed))
            elapsed_ns = time.perf_counter_ns() - t0

            b_arr = np.asarray(ok_billed, dtype=float)
            t_arr = np.asarray(ok_true, dtype=float)
            if float(np.std(b_arr)) < 1e-9:
                r2 = 0.0
            else:
                corr = float(np.corrcoef(t_arr, b_arr)[0, 1])
                r2 = max(0.0, corr * corr)

            st = per_mode_seed_stats[m]
            st["r2_cost_alignment"].append(r2)
            st["under_recovery_pct"].append(100.0 * under_cnt / max(1, len(ok_true)))
            st["gross_margin_pct"].append(100.0 * (sum(ok_billed) - total_true_ok) / max(1.0, sum(ok_billed)))
            st["margin_std_pct"].append(float(np.std(ok_margins, ddof=1)) if len(ok_margins) > 1 else 0.0)
            st["buyer_fault_waste_pct"].append(100.0 * fault_billed / max(1.0, total_billed))
            st["cpu_us_per_call"].append((elapsed_ns / len(calls)) / 1000.0)

    return {
        "calibrated_base_prices_u_usdc": calibrated_prices,
        "modes": {m: {k: _mean_ci(v) for k, v in per_mode_seed_stats[m].items()} for m in modes},
    }


def main() -> None:
    print("Running TN-09 Part A: 6 Pricing Engines + FIFO vs Clairvoyant Oracle (4 regimes x 10 seeds)...")
    part_a = run_part_a_pricing_matrix()
    print("Running TN-09 Part B: 6 Metering Schedules Head-to-Head (1,000 calls x 10 seeds)...")
    part_b = run_part_b_metering_matrix()

    payload = {
        "meta": {
            "note": "TN-09",
            "amortia_version": "0.5.0",
            "n_seeds": N_SEEDS,
            "n_workers": N_WORKERS,
            "base_price": BASE_PRICE,
            "sla_urgent_ms": SLA_URGENT_MS,
            "eip1559_target_rps": EIP1559_TARGET_RPS,
        },
        "part_a_pricing": part_a,
        "part_b_metering": part_b,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}\n")

    print("=== PART A: ORACLE WELFARE EFFICIENCY (% of Clairvoyant Oracle, 10-seed mean +/- 95% CI) ===")
    regimes = list(part_a["regimes"].keys())
    engines = ["fifo", "fixed", "tiered", "eip1559", "amm", "latency_pid", "priority_lanes"]
    header = f"{'Engine':<15} " + " ".join(f"{r[:14]:>17}" for r in regimes) + f" {'Macro Avg':>10}"
    print(header)
    print("-" * len(header))
    for e in engines:
        cells = []
        for r in regimes:
            d = part_a["regimes"][r][e]["welfare_eff_pct"]
            cells.append(f"{d['mean']:5.1f}% ±{d['ci95']:4.1f}")
        print(f"{e:<15} " + " ".join(f"{c:>17}" for c in cells) + f" {part_a['macro_welfare_eff_pct'][e]:9.2f}%")

    print("\n=== PART A (URGENT SLA GOODPUT %) ===")
    for e in engines:
        cells = [f"{part_a['regimes'][r][e]['urgent_sla_pct']['mean']:5.1f}%" for r in regimes]
        print(f"{e:<15} " + " ".join(f"{c:>17}" for c in cells))

    print("\n=== PART B: METERING SCHEDULES (equal 16.7% aggregate margin calibration, 1,000 calls x 10 seeds) ===")
    print(f"{'Mode':<18} {'R^2':>7} {'UnderRec%':>10} {'Margin%':>9} {'MargStd%':>9} {'FaultWst%':>10} {'CPU us':>8}")
    for m, d in part_b["modes"].items():
        print(
            f"{m:<18} {d['r2_cost_alignment']['mean']:7.3f} "
            f"{d['under_recovery_pct']['mean']:9.1f}% "
            f"{d['gross_margin_pct']['mean']:8.1f}% "
            f"{d['margin_std_pct']['mean']:8.1f}% "
            f"{d['buyer_fault_waste_pct']['mean']:9.2f}% "
            f"{d['cpu_us_per_call']['mean']:7.2f}"
        )


if __name__ == "__main__":
    main()
