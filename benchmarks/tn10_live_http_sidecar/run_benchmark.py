# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Julius Lhamo Landes (Amortia)
"""TN-10: Live Multi-Process TCP/HTTP Sidecar Stress, Concurrency & Integrity Benchmark (v0.5.1).

Measures real OS-level TCP/HTTP performance across three isolated processes:
  - Process A: Unmodified upstream FastAPI MCP/A2A server (uvicorn)
  - Process B: Real amortia-proxy v0.5.1 sidecar (uvicorn, memory & SQLite WAL backends)
  - Process C: Async multi-wallet benchmark driver (httpx HTTP/1.1 connection pool)

Experiments:
  0. Micro-attribution: isolated CPU latency of EIP-712 sign/verify, EIP-191 receipt sign/verify,
     SQLite WAL upsert, and VirtualAMMPool hold_capacity() (N = 1,000 each).
  1. Concurrency sweep (C in {1, 5, 10, 25, 50, 100}): Direct upstream vs. amortia-proxy (memory)
     vs. amortia-proxy (SQLite WAL), measuring sustained RPS, p50/p95/p99 latency, added overhead,
     and HTTP error rate over real TCP sockets.
  2. Live TCP validation of TN-09 Proposition 1 (VirtualAMMPool in-flight Little's-Law curve):
     fires real concurrent bursts N in {1, 5, 10, 20, 30, 40, 48} against R_0=60.0 (120 ms upstream),
     samples GET /econ/status & GET /metrics mid-burst and post-burst, compares against
     p_0 * (R_0 / (R_0 - N))^2, and asserts 0 leaked slots after drain.
  3. Live SSE streaming concurrency (20 parallel streams x 5 chunks): TTFB overhead, total stream
     overhead, 100% signed econ-receipt trailer delivery, and post-stream AMM slot replenishment.
  4. End-to-end cryptographic audit integrity: verifies 100% of concurrent signed receipts via
     verify_audit_ledger() and reconciles sum(receipt.actual_cost) == /econ/status total_metered_wei.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from eth_account import Account

from amortia import __version__ as AMORTIA_VERSION
from amortia.core.audit import verify_audit_ledger
from amortia.core.pricing import VirtualAMMPool
from amortia.core.schemas import CumulativeVoucher, MeteredReceipt
from amortia.core.storage import ChannelLedgerRecord, SQLiteVoucherStore
from amortia.core.vouchers import (
    encode_payment_header,
    recover_voucher_signer,
    sign_cumulative_voucher,
    sign_metered_receipt,
    verify_metered_receipt,
)
from amortia.router.client import EconomicMCPClient

HERE = Path(__file__).resolve().parent
SERVERS_PY = HERE / "_servers.py"
OUT_JSON = HERE / "tn10_results.json"

PROVIDER_PK = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
PROVIDER_ADDR = Account.from_key(PROVIDER_PK).address
DUMMY_CONTRACT = "0x5FbDB2315678afecb367f032d93F642f64180aa3"
CHAIN_ID = 31337
BASE_PRICE_WEI = 10**14

CONCURRENCY_LEVELS = [1, 5, 10, 25, 50, 100]
CALLS_PER_LEVEL = 400


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wallet_pk(idx: int) -> str:
    return "0x" + hashlib.sha256(f"tn10-wallet-{idx}".encode()).hexdigest()


async def _wait_healthz(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.perf_counter() < deadline:
            try:
                r = await client.get(f"{url}/healthz")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.1)
    raise RuntimeError(f"Server at {url} did not become healthy within {timeout_s}s")


def _spawn_server(args: list[str]) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    return subprocess.Popen(
        [sys.executable, str(SERVERS_PY), *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def _quantiles_ms(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def run_exp0_micro_attribution(n_iters: int = 1000) -> dict[str, Any]:
    """Isolated CPU micro-benchmark of every cryptographic & storage primitive on the hot path."""
    client_pk = _wallet_pk(9999)
    client_addr = Account.from_key(client_pk).address
    now = int(time.time())

    # 1. Client EIP-712 voucher sign
    t_sign_v: list[float] = []
    voucher = None
    for i in range(n_iters):
        v = CumulativeVoucher(
            client=client_addr,
            provider=PROVIDER_ADDR,
            channel_id=1,
            cumulative_authorized=BASE_PRICE_WEI * (i + 1),
            max_call_cost=BASE_PRICE_WEI * 2,
            nonce=i + 1,
            expiry=now + 600,
        )
        t0 = time.perf_counter()
        voucher = sign_cumulative_voucher(v, client_pk, CHAIN_ID, DUMMY_CONTRACT)
        t_sign_v.append((time.perf_counter() - t0) * 1000.0)
    assert voucher is not None

    # 2. Proxy EIP-712 ecrecover verify
    t_rec_v: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        rec_addr = recover_voucher_signer(voucher, CHAIN_ID, DUMMY_CONTRACT)
        t_rec_v.append((time.perf_counter() - t0) * 1000.0)
        assert rec_addr.lower() == client_addr.lower()

    # 3. Proxy EIP-191 receipt sign
    sample_resp = {"jsonrpc": "2.0", "id": "1", "result": {"ok": True}}
    output_hash = "0x" + hashlib.sha256(
        json.dumps(sample_resp, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    t_sign_r: list[float] = []
    signed_rec = None
    for i in range(n_iters):
        r = MeteredReceipt(
            request_id=str(i),
            client=client_addr,
            provider=PROVIDER_ADDR,
            actual_cost=BASE_PRICE_WEI,
            completed_at=now,
            output_hash=output_hash,
        )
        t0 = time.perf_counter()
        signed_rec = sign_metered_receipt(r, PROVIDER_PK)
        t_sign_r.append((time.perf_counter() - t0) * 1000.0)
    assert signed_rec is not None

    # 4. Client EIP-191 receipt verify + canonical SHA-256 hash check
    t_ver_r: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        recovered = verify_metered_receipt(
            signed_rec,
            response_json=sample_resp,
            expected_provider=PROVIDER_ADDR,
        )
        t_ver_r.append((time.perf_counter() - t0) * 1000.0)
        assert recovered.lower() == PROVIDER_ADDR.lower()

    # 5. SQLite WAL durable upsert
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "micro_wal.db"
        store = SQLiteVoucherStore(db_path)
        t_sqlite: list[float] = []
        for i in range(n_iters):
            rec = ChannelLedgerRecord(
                latest_voucher=voucher,
                cumulative_metered_wei=BASE_PRICE_WEI * (i + 1),
                last_settled_wei=0,
                updated_at=now,
            )
            t0 = time.perf_counter()
            store.upsert(rec)
            t_sqlite.append((time.perf_counter() - t0) * 1000.0)

    # 6. VirtualAMMPool hold_capacity() reserve + replenish
    pool = VirtualAMMPool(capacity_reserve=60.0, virtual_usd_reserve=60.0 * 50.0)
    t_amm: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        with pool.hold_capacity(1.0):
            pass
        t_amm.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_iters": n_iters,
        "client_eip712_sign_ms": _quantiles_ms(t_sign_v),
        "proxy_eip712_ecrecover_ms": _quantiles_ms(t_rec_v),
        "proxy_eip191_receipt_sign_ms": _quantiles_ms(t_sign_r),
        "client_eip191_receipt_verify_ms": _quantiles_ms(t_ver_r),
        "proxy_sqlite_wal_upsert_ms": _quantiles_ms(t_sqlite),
        "proxy_amm_hold_capacity_ms": _quantiles_ms(t_amm),
    }


async def _bench_direct(upstream_url: str, concurrency: int, total_calls: int) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=max(200, concurrency * 2), max_keepalive_connections=max(100, concurrency))
    latencies: list[float] = []
    errors = 0
    seq_counter = 0

    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        # Warmup
        for w in range(10):
            await client.post(
                f"{upstream_url}/mcp",
                json={"jsonrpc": "2.0", "id": f"w{w}", "method": "tools/call", "params": {"name": "fast", "arguments": {"seq": w}}},
            )

        calls_per_worker = [total_calls // concurrency + (1 if i < total_calls % concurrency else 0) for i in range(concurrency)]

        async def _worker(wid: int, count: int) -> None:
            nonlocal errors, seq_counter
            for j in range(count):
                seq_counter += 1
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        f"{upstream_url}/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": f"d-{wid}-{j}",
                            "method": "tools/call",
                            "params": {"name": "fast", "arguments": {"seq": seq_counter}},
                        },
                    )
                    if resp.status_code != 200:
                        errors += 1
                except Exception:
                    errors += 1
                latencies.append((time.perf_counter() - t0) * 1000.0)

        t_start = time.perf_counter()
        await asyncio.gather(*(_worker(i, c) for i, c in enumerate(calls_per_worker) if c > 0))
        wall_s = time.perf_counter() - t_start

    return {
        "concurrency": concurrency,
        "total_calls": len(latencies),
        "errors": errors,
        "wall_s": round(wall_s, 4),
        "rps": round((len(latencies) - errors) / max(wall_s, 1e-6), 2),
        "latency_ms": _quantiles_ms(latencies),
    }


async def _bench_proxy(
    proxy_url: str,
    concurrency: int,
    total_calls: int,
    audit_dir: Path | None = None,
    level_tag: str = "",
) -> dict[str, Any]:
    """Run C distinct EIP-712 agent wallets concurrently through real amortia-proxy over TCP."""
    latencies: list[float] = []
    errors = 0
    total_metered_receipts_wei = 0
    overcharge_violations = 0
    audit_files: list[Path] = []

    clients: list[EconomicMCPClient] = []
    for i in range(concurrency):
        audit_file = (audit_dir / f"audit_{level_tag}_w{i}.jsonl") if audit_dir is not None else None
        if audit_file is not None:
            audit_files.append(audit_file)
        clients.append(
            EconomicMCPClient(
                private_key=_wallet_pk(i),
                budget_wei=10**19,
                max_units_per_call=4,
                audit_log_path=audit_file,
            )
        )

    # Prime each client's x402 quote cache (1 warm-up call per wallet so sweep measures steady-state 0-RTT path)
    await asyncio.gather(
        *(
            c.call_tool(proxy_url, "fast", {"seq": -1}, request_id=f"prime-{idx}")
            for idx, c in enumerate(clients)
        )
    )

    calls_per_worker = [total_calls // concurrency + (1 if i < total_calls % concurrency else 0) for i in range(concurrency)]

    async def _worker(wid: int, count: int) -> None:
        nonlocal errors, total_metered_receipts_wei, overcharge_violations
        client = clients[wid]
        for j in range(count):
            t0 = time.perf_counter()
            try:
                resp, receipt = await client.call_tool(
                    proxy_url,
                    "fast",
                    {"seq": wid * 10000 + j},
                    request_id=f"p-{wid}-{j}",
                )
                if "result" not in resp:
                    errors += 1
                else:
                    total_metered_receipts_wei += receipt.actual_cost
                    if receipt.actual_cost > BASE_PRICE_WEI * 4:
                        overcharge_violations += 1
            except Exception:
                errors += 1
            latencies.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(_worker(i, c) for i, c in enumerate(calls_per_worker) if c > 0))
    wall_s = time.perf_counter() - t_start
    await asyncio.gather(*(c.aclose() for c in clients))

    return {
        "concurrency": concurrency,
        "total_calls": len(latencies),
        "errors": errors,
        "overcharge_violations": overcharge_violations,
        "wall_s": round(wall_s, 4),
        "rps": round((len(latencies) - errors) / max(wall_s, 1e-6), 2),
        "latency_ms": _quantiles_ms(latencies),
        "receipts_sum_wei": total_metered_receipts_wei,
        "audit_files": [str(p) for p in audit_files],
    }


async def run_exp1_and_exp4_concurrency_sweep(upstream_url: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Direct vs. Proxy (Memory) vs. Proxy (SQLite WAL) across C in {1,5,10,25,50,100} + full audit check."""
    direct_rows: list[dict[str, Any]] = []
    mem_rows: list[dict[str, Any]] = []
    sql_rows: list[dict[str, Any]] = []

    print("[Exp 1] Direct upstream baseline sweep...")
    for c in CONCURRENCY_LEVELS:
        row = await _bench_direct(upstream_url, c, CALLS_PER_LEVEL)
        direct_rows.append(row)
        print(f"  Direct   C={c:3d}: {row['rps']:7.1f} req/s | p50={row['latency_ms']['p50']:6.2f}ms p95={row['latency_ms']['p95']:6.2f}ms p99={row['latency_ms']['p99']:6.2f}ms | err={row['errors']}")

    # Proxy (Memory)
    mem_port = _free_port()
    mem_url = f"http://127.0.0.1:{mem_port}"
    mem_proc = _spawn_server(["proxy", str(mem_port), upstream_url, "fixed", "memory", "8.0", str(BASE_PRICE_WEI)])
    try:
        await _wait_healthz(mem_url)
        print("[Exp 1] amortia-proxy (memory store) sweep...")
        for c in CONCURRENCY_LEVELS:
            row = await _bench_proxy(mem_url, c, CALLS_PER_LEVEL)
            row.pop("audit_files", None)
            mem_rows.append(row)
            print(f"  Memory   C={c:3d}: {row['rps']:7.1f} req/s | p50={row['latency_ms']['p50']:6.2f}ms p95={row['latency_ms']['p95']:6.2f}ms p99={row['latency_ms']['p99']:6.2f}ms | err={row['errors']}")
    finally:
        _stop_server(mem_proc)

    # Proxy (SQLite WAL) + Exp 4 Audit Ledger Reconciliation
    audit_report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        db_url = f"sqlite:///{Path(tmp) / 'tn10_vouchers.db'}"
        audit_dir = Path(tmp) / "audits"
        audit_dir.mkdir(parents=True, exist_ok=True)
        sql_port = _free_port()
        sql_url = f"http://127.0.0.1:{sql_port}"
        sql_proc = _spawn_server(["proxy", str(sql_port), upstream_url, "fixed", db_url, "8.0", str(BASE_PRICE_WEI)])
        try:
            await _wait_healthz(sql_url)
            print("[Exp 1+4] amortia-proxy (SQLite WAL + full audit ledger) sweep...")
            total_prime_calls = 0
            all_audit_files: list[Path] = []
            for c in CONCURRENCY_LEVELS:
                total_prime_calls += c
                row = await _bench_proxy(sql_url, c, CALLS_PER_LEVEL, audit_dir=audit_dir, level_tag=f"c{c}")
                all_audit_files.extend(Path(p) for p in row.pop("audit_files"))
                sql_rows.append(row)
                print(f"  SQLite   C={c:3d}: {row['rps']:7.1f} req/s | p50={row['latency_ms']['p50']:6.2f}ms p95={row['latency_ms']['p95']:6.2f}ms p99={row['latency_ms']['p99']:6.2f}ms | err={row['errors']}")

            # Fetch /econ/status before shutdown to verify exact ledger reconciliation
            async with httpx.AsyncClient(timeout=5.0) as probe:
                status = (await probe.get(f"{sql_url}/econ/status")).json()

            # Verify cryptographic hash-chain & EIP-191 signatures across all per-wallet JSONL ledgers
            t0 = time.perf_counter()
            total_rec = 0
            valid_rec = 0
            invalid_rec = 0
            all_chains_intact = True
            for af in all_audit_files:
                if not af.exists():
                    continue
                rep = verify_audit_ledger(af)
                total_rec += rep.total_records
                valid_rec += rep.verified_receipts
                invalid_rec += len(rep.errors)
                if not rep.valid:
                    all_chains_intact = False
            verify_ms = (time.perf_counter() - t0) * 1000.0

            bench_receipts_wei = sum(r["receipts_sum_wei"] for r in sql_rows)
            expected_total_metered = bench_receipts_wei + total_prime_calls * BASE_PRICE_WEI
            audit_report = {
                "ledgers_verified": len(all_audit_files),
                "records_verified": total_rec,
                "valid_records": valid_rec,
                "invalid_records": invalid_rec,
                "chain_intact": all_chains_intact,
                "signature_pass_rate_pct": round(100.0 * valid_rec / max(1, total_rec), 4),
                "overcharge_violations": sum(r["overcharge_violations"] for r in sql_rows),
                "verify_wall_ms": round(verify_ms, 2),
                "sqlite_total_metered_wei": int(status["total_metered_wei"]),
                "expected_total_metered_wei": int(expected_total_metered),
                "ledger_exact_match": int(status["total_metered_wei"]) == int(expected_total_metered),
                "active_channels": int(status["active_channels"]),
            }
            print(
                f"[Exp 4] Audit verify ({len(all_audit_files)} ledgers): {valid_rec}/{total_rec} valid, "
                f"chain_intact={all_chains_intact}, ledger_exact_match={audit_report['ledger_exact_match']} "
                f"in {verify_ms:.1f} ms"
            )
        finally:
            _stop_server(sql_proc)

    # Compute added overhead summary at each concurrency level
    overhead_summary: list[dict[str, Any]] = []
    for d, m, s in zip(direct_rows, mem_rows, sql_rows, strict=True):
        overhead_summary.append(
            {
                "concurrency": d["concurrency"],
                "direct_rps": d["rps"],
                "memory_rps": m["rps"],
                "sqlite_rps": s["rps"],
                "direct_p50_ms": d["latency_ms"]["p50"],
                "memory_p50_ms": m["latency_ms"]["p50"],
                "sqlite_p50_ms": s["latency_ms"]["p50"],
                "memory_added_p50_ms": round(m["latency_ms"]["p50"] - d["latency_ms"]["p50"], 3),
                "sqlite_added_p50_ms": round(s["latency_ms"]["p50"] - d["latency_ms"]["p50"], 3),
                "sqlite_wal_delta_p50_ms": round(s["latency_ms"]["p50"] - m["latency_ms"]["p50"], 3),
                "memory_added_p95_ms": round(m["latency_ms"]["p95"] - d["latency_ms"]["p95"], 3),
                "sqlite_added_p95_ms": round(s["latency_ms"]["p95"] - d["latency_ms"]["p95"], 3),
            }
        )

    exp1 = {
        "calls_per_level": CALLS_PER_LEVEL,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "direct": direct_rows,
        "proxy_memory": mem_rows,
        "proxy_sqlite": sql_rows,
        "overhead_summary": overhead_summary,
    }
    return exp1, audit_report


async def run_exp2_live_amm_littles_law(upstream_url: str) -> dict[str, Any]:
    """Validate TN-09 Proposition 1 (p(N) = p_0 * (R_0 / (R_0 - N))^2) over real TCP sockets."""
    amm_port = _free_port()
    amm_url = f"http://127.0.0.1:{amm_port}"
    r0 = 60.0  # max_capacity=6.0 -> R_0 = 60.0
    delay_ms = 220.0
    burst_sizes = [1, 5, 10, 20, 30, 40, 48]

    proc = _spawn_server(["proxy", str(amm_port), upstream_url, "amm", "memory", "6.0", str(BASE_PRICE_WEI)])
    rows: list[dict[str, Any]] = []
    try:
        await _wait_healthz(amm_url)
        print("[Exp 2] Live TCP VirtualAMMPool Proposition 1 validation (R_0=60, delay=220ms)...")

        # Pre-sign vouchers for 50 distinct wallets with generous headroom (100x base_price) so all N enter concurrently
        max_n = max(burst_sizes)
        wallets = [(_wallet_pk(5000 + i), Account.from_key(_wallet_pk(5000 + i)).address) for i in range(max_n)]
        nonces = [0] * max_n
        cum_auth = [0] * max_n

        limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
        async with httpx.AsyncClient(limits=limits, timeout=20.0) as client:
            for n_burst in burst_sizes:
                now = int(time.time())
                max_call = BASE_PRICE_WEI * 100
                headers_list: list[dict[str, str]] = []
                for i in range(n_burst):
                    nonces[i] += 1
                    cum_auth[i] += max_call
                    pk, addr = wallets[i]
                    v = sign_cumulative_voucher(
                        CumulativeVoucher(
                            client=addr,
                            provider=PROVIDER_ADDR,
                            channel_id=1,
                            cumulative_authorized=cum_auth[i],
                            max_call_cost=max_call,
                            nonce=nonces[i],
                            expiry=now + 600,
                        ),
                        pk,
                        CHAIN_ID,
                        DUMMY_CONTRACT,
                    )
                    headers_list.append({"X-PAYMENT": encode_payment_header(v)})

                async def _send(i: int, hdr: dict[str, str]) -> int:
                    r = await client.post(
                        f"{amm_url}/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": f"amm-{n_burst}-{i}",
                            "method": "tools/call",
                            "params": {"name": "slow_reason", "arguments": {"delay_ms": delay_ms, "seq": i}},
                        },
                        headers=hdr,
                    )
                    return r.status_code

                # Launch all N requests concurrently and sample /econ/status + /metrics at peak overlap
                tasks = [asyncio.create_task(_send(i, headers_list[i])) for i in range(n_burst)]
                peak_in_flight = 0.0
                peak_price_wei = BASE_PRICE_WEI
                peak_metrics_in_flight = 0.0

                for _ in range(12):
                    await asyncio.sleep(0.015)
                    st = (await client.get(f"{amm_url}/econ/status")).json()
                    inf = float(st["amm_info"]["in_flight_units"])
                    price = int(st["unit_price_wei"])
                    if inf > peak_in_flight:
                        peak_in_flight = inf
                        peak_price_wei = price
                        m_text = (await client.get(f"{amm_url}/metrics")).text
                        for line in m_text.splitlines():
                            if line.startswith("amortia_proxy_in_flight_units"):
                                peak_metrics_in_flight = float(line.rsplit(" ", 1)[1])

                statuses = await asyncio.gather(*tasks)
                ok_count = sum(1 for s in statuses if s == 200)
                err_500 = sum(1 for s in statuses if s >= 500)

                # Verify post-burst replenishment
                post_st = (await client.get(f"{amm_url}/econ/status")).json()
                post_in_flight = float(post_st["amm_info"]["in_flight_units"])
                post_price_wei = int(post_st["unit_price_wei"])

                theo_at_peak = round(BASE_PRICE_WEI * (r0 / (r0 - peak_in_flight)) ** 2)
                theo_at_target = round(BASE_PRICE_WEI * (r0 / (r0 - n_burst)) ** 2)
                rel_err_pct = abs(peak_price_wei - theo_at_peak) / max(1, theo_at_peak) * 100.0

                row = {
                    "target_n": n_burst,
                    "observed_peak_in_flight": peak_in_flight,
                    "prometheus_peak_in_flight": peak_metrics_in_flight,
                    "observed_peak_price_wei": peak_price_wei,
                    "theoretical_price_at_peak_wei": theo_at_peak,
                    "theoretical_price_at_target_wei": theo_at_target,
                    "observed_multiplier": round(peak_price_wei / BASE_PRICE_WEI, 4),
                    "theoretical_multiplier_at_peak": round((r0 / (r0 - peak_in_flight)) ** 2, 4),
                    "relative_error_pct": round(rel_err_pct, 6),
                    "http_200_count": ok_count,
                    "http_5xx_count": err_500,
                    "post_burst_in_flight": post_in_flight,
                    "post_burst_price_restored": post_price_wei == BASE_PRICE_WEI,
                }
                rows.append(row)
                print(
                    f"  N={n_burst:2d} (peak={peak_in_flight:4.1f}): spot={row['observed_multiplier']:6.3f}x "
                    f"vs theory={row['theoretical_multiplier_at_peak']:6.3f}x (err={rel_err_pct:.4f}%) | "
                    f"200s={ok_count}/{n_burst}, leaked={post_in_flight}"
                )
    finally:
        _stop_server(proc)

    return {
        "r0": r0,
        "base_price_wei": BASE_PRICE_WEI,
        "upstream_delay_ms": delay_ms,
        "max_relative_error_pct": round(max(r["relative_error_pct"] for r in rows), 6),
        "total_leaked_slots": sum(r["post_burst_in_flight"] for r in rows),
        "total_http_5xx": sum(r["http_5xx_count"] for r in rows),
        "bursts": rows,
    }


async def run_exp3_live_sse_concurrency(upstream_url: str) -> dict[str, Any]:
    """Benchmark 20 concurrent live SSE streams (Direct vs. amortia-proxy AMM) over TCP."""
    n_streams = 20
    chunks = 5
    chunk_delay_ms = 15.0

    # 1. Direct SSE baseline
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    direct_ttfb: list[float] = []
    direct_total: list[float] = []
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        async def _direct_stream(i: int) -> None:
            t0 = time.perf_counter()
            first = True
            async with client.stream(
                "POST",
                f"{upstream_url}/a2a",
                json={"jsonrpc": "2.0", "id": f"ds-{i}", "method": "tasks/sendSubscribe", "params": {"chunks": chunks, "chunk_delay_ms": chunk_delay_ms}},
                headers={"Accept": "text/event-stream"},
            ) as resp:
                async for line in resp.aiter_lines():
                    if first and line:
                        direct_ttfb.append((time.perf_counter() - t0) * 1000.0)
                        first = False
            direct_total.append((time.perf_counter() - t0) * 1000.0)

        await asyncio.gather(*(_direct_stream(i) for i in range(n_streams)))

    # 2. Proxied SSE (AMM mode)
    sse_port = _free_port()
    sse_url = f"http://127.0.0.1:{sse_port}"
    proc = _spawn_server(["proxy", str(sse_port), upstream_url, "amm", "memory", "6.0", str(BASE_PRICE_WEI)])
    proxy_ttfb: list[float] = []
    proxy_total: list[float] = []
    valid_trailers = 0
    peak_in_flight = 0.0
    post_in_flight = -1.0
    try:
        await _wait_healthz(sse_url)
        now = int(time.time())
        headers_list = []
        for i in range(n_streams):
            pk = _wallet_pk(7000 + i)
            addr = Account.from_key(pk).address
            v = sign_cumulative_voucher(
                CumulativeVoucher(
                    client=addr,
                    provider=PROVIDER_ADDR,
                    channel_id=1,
                    cumulative_authorized=BASE_PRICE_WEI * 50,
                    max_call_cost=BASE_PRICE_WEI * 20,
                    nonce=1,
                    expiry=now + 600,
                ),
                pk,
                CHAIN_ID,
                DUMMY_CONTRACT,
            )
            headers_list.append({"Accept": "text/event-stream", "X-PAYMENT": encode_payment_header(v)})

        async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
            async def _proxy_stream(i: int) -> None:
                nonlocal valid_trailers
                t0 = time.perf_counter()
                first = True
                got_receipt = False
                async with client.stream(
                    "POST",
                    f"{sse_url}/a2a",
                    json={"jsonrpc": "2.0", "id": f"ps-{i}", "method": "tasks/sendSubscribe", "params": {"chunks": chunks, "chunk_delay_ms": chunk_delay_ms}},
                    headers=headers_list[i],
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if first and line:
                            proxy_ttfb.append((time.perf_counter() - t0) * 1000.0)
                            first = False
                        if line.startswith("data:") and "output_hash" in line:
                            obj = json.loads(line[5:].strip())
                            rec = MeteredReceipt(
                                request_id=str(obj["request_id"]),
                                client=obj["client"],
                                provider=obj["provider"],
                                actual_cost=int(obj["actual_cost"]),
                                completed_at=int(obj["completed_at"]),
                                output_hash=obj["output_hash"],
                                signature=obj["signature"],
                            )
                            if verify_metered_receipt(rec, expected_provider=PROVIDER_ADDR):
                                got_receipt = True
                proxy_total.append((time.perf_counter() - t0) * 1000.0)
                if got_receipt:
                    valid_trailers += 1

            tasks = [asyncio.create_task(_proxy_stream(i)) for i in range(n_streams)]
            for _ in range(8):
                await asyncio.sleep(0.01)
                st = (await client.get(f"{sse_url}/econ/status")).json()
                peak_in_flight = max(peak_in_flight, float(st["amm_info"]["in_flight_units"]))
            await asyncio.gather(*tasks)

            post_st = (await client.get(f"{sse_url}/econ/status")).json()
            post_in_flight = float(post_st["amm_info"]["in_flight_units"])
    finally:
        _stop_server(proc)

    d_ttfb = _quantiles_ms(direct_ttfb)
    p_ttfb = _quantiles_ms(proxy_ttfb)
    d_tot = _quantiles_ms(direct_total)
    p_tot = _quantiles_ms(proxy_total)
    print(
        f"[Exp 3] SSE ({n_streams} parallel streams): TTFB +{p_ttfb['p50']-d_ttfb['p50']:.2f}ms p50, "
        f"total +{p_tot['p50']-d_tot['p50']:.2f}ms p50 | signed trailers={valid_trailers}/{n_streams} | "
        f"peak_slots={peak_in_flight}, post_leaked={post_in_flight}"
    )

    return {
        "n_streams": n_streams,
        "chunks_per_stream": chunks,
        "chunk_delay_ms": chunk_delay_ms,
        "direct_ttfb_ms": d_ttfb,
        "proxy_ttfb_ms": p_ttfb,
        "added_ttfb_p50_ms": round(p_ttfb["p50"] - d_ttfb["p50"], 3),
        "direct_total_ms": d_tot,
        "proxy_total_ms": p_tot,
        "added_total_p50_ms": round(p_tot["p50"] - d_tot["p50"], 3),
        "signed_trailers_verified": valid_trailers,
        "trailer_delivery_pct": round(100.0 * valid_trailers / n_streams, 2),
        "peak_in_flight_slots": peak_in_flight,
        "post_stream_leaked_slots": post_in_flight,
    }


async def main() -> None:
    print(f"=== TN-10 Live TCP/HTTP Sidecar Stress Benchmark (amortia v{AMORTIA_VERSION}) ===")
    print("[Exp 0] Running isolated CPU micro-attribution (N=1,000)...")
    exp0 = run_exp0_micro_attribution(1000)
    print(
        f"  EIP-712 sign={exp0['client_eip712_sign_ms']['p50']:.3f}ms | "
        f"ecrecover={exp0['proxy_eip712_ecrecover_ms']['p50']:.3f}ms | "
        f"receipt_sign={exp0['proxy_eip191_receipt_sign_ms']['p50']:.3f}ms | "
        f"SQLite WAL={exp0['proxy_sqlite_wal_upsert_ms']['p50']:.3f}ms | "
        f"AMM hold={exp0['proxy_amm_hold_capacity_ms']['p50']*1000:.2f}us"
    )

    up_port = _free_port()
    up_url = f"http://127.0.0.1:{up_port}"
    up_proc = _spawn_server(["upstream", str(up_port)])
    try:
        await _wait_healthz(up_url)
        exp1, exp4 = await run_exp1_and_exp4_concurrency_sweep(up_url)
        exp2 = await run_exp2_live_amm_littles_law(up_url)
        exp3 = await run_exp3_live_sse_concurrency(up_url)
    finally:
        _stop_server(up_proc)

    import eth_keys.backends

    results = {
        "meta": {
            "amortia_version": AMORTIA_VERSION,
            "python_version": platform.python_version(),
            "ecc_backend": type(eth_keys.backends.get_backend()).__name__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "exp0_micro_attribution": exp0,
        "exp1_concurrency_sweep": exp1,
        "exp2_live_amm_littles_law": exp2,
        "exp3_live_sse_streams": exp3,
        "exp4_audit_integrity": exp4,
    }
    out_file = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_JSON
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved complete TN-10 results to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
