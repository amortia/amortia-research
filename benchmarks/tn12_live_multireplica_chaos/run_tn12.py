"""TN-12 Live 3-Replica Stateless Cluster & SIGKILL Chaos Benchmark.

Runs 3 real independent OS ``amortia-proxy`` processes against live Docker containers:
- Valkey 8 (``valkey://127.0.0.1:16379/0``)
- PostgreSQL 16 (``postgresql://amortia:amortia@127.0.0.1:15432/amortia``)
- MinIO S3 Object Lock WORM (``http://127.0.0.1:19000``)

Experiments:
  A. Multi-Replica Throughput & Tail Latency (C=1, 10, 30, 60, 100 across 3 stateless pods)
  B. Adversarial Same-Channel Concurrent Race (24 simultaneous racers across 3 pods -> 1 ok, 23 rejected)
  C. SIGKILL (kill -9) Pod-Crash Chaos & Cluster-Wide VirtualAMMPool ZSET Lease Reaping
  D. Live MinIO S3 Object Lock (WORM) Multi-Segment Parquet Flush, Compression & Offline Verification
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import boto3
import httpx
from eth_account import Account

REPO_AMORTIA = Path(
    os.environ.get("AMORTIA_REPO_ROOT", str(Path(__file__).resolve().parents[3] / "amortia"))
)
OUT_JSON = Path(__file__).resolve().parent / "tn12_results.json"

if (REPO_AMORTIA / "packages").exists():
    sys.path.insert(0, str(REPO_AMORTIA / "packages"))

from amortia.core.audit import verify_audit_ledger  # noqa: E402
from amortia.core.audit_sinks import encode_records_jsonl, encode_records_parquet, load_audit_records  # noqa: E402
from amortia.core.schemas import CumulativeVoucher  # noqa: E402
from amortia.core.vouchers import encode_payment_header, sign_cumulative_voucher  # noqa: E402

PROVIDER_PK = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
PROVIDER_ADDR = Account.from_key(PROVIDER_PK).address
CONTRACT_ADDR = "0x82120fFb9F3e073Cc34e7829E2a59295313D9417"
CHAIN_ID = 84532

VALKEY_URL = os.environ.get("TN12_VALKEY_URL", "valkey://127.0.0.1:16379/0")
POSTGRES_URL = os.environ.get("TN12_POSTGRES_URL", "postgresql://amortia:amortia@127.0.0.1:15432/amortia")
MINIO_ENDPOINT = os.environ.get("TN12_MINIO_ENDPOINT", "http://127.0.0.1:19000")
MINIO_KEY = os.environ.get("AWS_ACCESS_KEY_ID", "amortiaadmin")
MINIO_SECRET = os.environ.get("AWS_SECRET_ACCESS_KEY", "amortiapassword")

UPSTREAM_PORT = 18100
POD_PORTS = [18101, 18102, 18103]


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _gen_wallets(n: int) -> list[tuple[str, str]]:
    wallets: list[tuple[str, str]] = []
    for i in range(n):
        pk = "0x" + f"{i + 1000:064x}"
        wallets.append((pk, Account.from_key(pk).address))
    return wallets


def _sign(pk: str, addr: str, channel_id: int, nonce: int, auth: int = 10**18, max_cost: int = 10**15) -> str:
    v = sign_cumulative_voucher(
        CumulativeVoucher(
            client=addr,
            provider=PROVIDER_ADDR,
            channel_id=channel_id,
            cumulative_authorized=auth,
            max_call_cost=max_cost,
            nonce=nonce,
            expiry=int(time.time()) + 3600,
        ),
        private_key=pk,
        chain_id=CHAIN_ID,
        verifying_contract=CONTRACT_ADDR,
    )
    return encode_payment_header(v)


def _start_upstream() -> subprocess.Popen[bytes]:
    code = (
        "import asyncio, uvicorn\n"
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        "@app.get('/healthz')\n"
        "async def hz(): return {'ok': True}\n"
        "@app.post('/mcp')\n"
        "async def mcp(body: dict):\n"
        "    delay_ms = float((body.get('params') or {}).get('arguments', {}).get('delay_ms', 0))\n"
        "    if delay_ms > 0: await asyncio.sleep(delay_ms / 1000.0)\n"
        "    return {'jsonrpc': '2.0', 'id': body.get('id', '1'), 'result': {'content': [{'type': 'text', 'text': 'ok'}], 'meta': {'output_tokens': 16}}}\n"
        f"uvicorn.run(app, host='127.0.0.1', port={UPSTREAM_PORT}, log_level='error')\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_ready(f"http://127.0.0.1:{UPSTREAM_PORT}/healthz")
    return proc


def _start_proxy_pod(
    port: int,
    *,
    storage_url: str,
    pricing_mode: str = "fixed",
    max_capacity: float = 2.0,
    amm_lease_ttl_s: float = 2.0,
    audit_sink_url: str | None = None,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_AMORTIA / "packages")
    env["AWS_ACCESS_KEY_ID"] = MINIO_KEY
    env["AWS_SECRET_ACCESS_KEY"] = MINIO_SECRET
    env["AWS_DEFAULT_REGION"] = "us-east-1"

    code = (
        "import uvicorn\n"
        "from amortia.proxy.app import EconProxyState, create_proxy_app\n"
        "state = EconProxyState(\n"
        f"    upstream_url='http://127.0.0.1:{UPSTREAM_PORT}',\n"
        f"    provider_private_key={PROVIDER_PK!r},\n"
        f"    settlement_contract={CONTRACT_ADDR!r},\n"
        f"    chain_id={CHAIN_ID},\n"
        f"    pricing_mode={pricing_mode!r},\n"
        "    initial_unit_price_wei=1000,\n"
        f"    max_capacity={max_capacity},\n"
        f"    amm_lease_ttl_s={amm_lease_ttl_s},\n"
        f"    storage_url={storage_url!r},\n"
        f"    audit_sink_url={audit_sink_url!r},\n"
        ")\n"
        "app = create_proxy_app(state)\n"
        f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='error')\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_ready(f"http://127.0.0.1:{port}/healthz")
    return proc


def _wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.08)
    raise RuntimeError(f"Service did not become ready at {url}")


def _stop_procs(procs: list[subprocess.Popen[bytes]]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            p.kill()


async def run_experiment_a_scaling(
    backend_label: str,
    storage_url: str,
    concurrencies: list[int],
    calls_per_worker: int = 12,
) -> list[dict[str, Any]]:
    """Measure live 3-pod stateless round-robin throughput and tail latency."""
    pods = [_start_proxy_pod(p, storage_url=storage_url, pricing_mode="fixed") for p in POD_PORTS]
    pod_urls = [f"http://127.0.0.1:{p}/mcp" for p in POD_PORTS]
    results: list[dict[str, Any]] = []
    try:
        # Warm up pools on all 3 pods
        w_warm = _gen_wallets(1)[0]
        async with httpx.AsyncClient(
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
            timeout=30.0,
        ) as client:
            for idx, u in enumerate(pod_urls, start=1):
                hdr = _sign(w_warm[0], w_warm[1], channel_id=999_000, nonce=idx)
                r = await client.post(
                    u,
                    json={"jsonrpc": "2.0", "id": "w", "method": "tools/call", "params": {"name": "ping"}},
                    headers={"X-PAYMENT": hdr},
                )
                assert r.status_code == 200, f"Warmup failed on {u}: {r.status_code} {r.text}"

            for conc in concurrencies:
                wallets = _gen_wallets(conc)
                base_ch = int(time.time() * 1000) % 10**8 + conc * 10_000
                lat_ms: list[float] = []
                errors = 0

                async def _worker(w_idx: int) -> None:
                    nonlocal errors
                    pk, addr = wallets[w_idx]
                    ch = base_ch + w_idx
                    for step in range(1, calls_per_worker + 1):
                        # Rotate pods on EVERY single call -> zero sticky routing!
                        target = pod_urls[(w_idx + step) % len(pod_urls)]
                        hdr = _sign(pk, addr, channel_id=ch, nonce=step)
                        t0 = time.perf_counter()
                        try:
                            resp = await client.post(
                                target,
                                json={
                                    "jsonrpc": "2.0",
                                    "id": f"{w_idx}-{step}",
                                    "method": "tools/call",
                                    "params": {"name": "digest"},
                                },
                                headers={"X-PAYMENT": hdr},
                            )
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            if resp.status_code == 200:
                                lat_ms.append(dt_ms)
                            else:
                                errors += 1
                        except Exception:
                            errors += 1

                t_start = time.perf_counter()
                await asyncio.gather(*[_worker(i) for i in range(conc)])
                wall_s = time.perf_counter() - t_start
                total = conc * calls_per_worker
                row = {
                    "backend": backend_label,
                    "replicas": len(POD_PORTS),
                    "concurrency": conc,
                    "total_calls": total,
                    "ok_calls": len(lat_ms),
                    "errors": errors,
                    "wall_s": round(wall_s, 3),
                    "rps": round(len(lat_ms) / max(1e-6, wall_s), 2),
                    "p50_ms": round(_pct(lat_ms, 50), 3),
                    "p95_ms": round(_pct(lat_ms, 95), 3),
                    "p99_ms": round(_pct(lat_ms, 99), 3),
                    "mean_ms": round(statistics.mean(lat_ms), 3) if lat_ms else 0.0,
                }
                print(
                    f"[Exp A · {backend_label:8s} · 3 pods · C={conc:3d}] "
                    f"RPS={row['rps']:7.1f} | p50={row['p50_ms']:5.2f}ms | "
                    f"p95={row['p95_ms']:5.2f}ms | p99={row['p99_ms']:5.2f}ms | err={errors}"
                )
                results.append(row)
    finally:
        _stop_procs(pods)
    return results


async def run_experiment_b_adversarial_race(backend_label: str, storage_url: str) -> dict[str, Any]:
    """24 concurrent racers firing the exact same (client, channel_id, nonce=1) across 3 stateless pods."""
    pods = [_start_proxy_pod(p, storage_url=storage_url, pricing_mode="fixed") for p in POD_PORTS]
    pod_urls = [f"http://127.0.0.1:{p}/mcp" for p in POD_PORTS]
    try:
        pk, addr = _gen_wallets(1)[0]
        trials = 10
        racers = 24
        exact_single_winners = 0
        total_200 = 0
        total_402 = 0
        total_other = 0

        async with httpx.AsyncClient(
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
            timeout=20.0,
        ) as client:
            for trial in range(trials):
                ch = int(time.time() * 1000) % 10**8 + 500_000 + trial
                # Identical signed voucher nonce=1 blasted across all 3 pods simultaneously
                hdr = _sign(pk, addr, channel_id=ch, nonce=1)

                async def _race(idx: int) -> int:
                    r = await client.post(
                        pod_urls[idx % len(pod_urls)],
                        json={"jsonrpc": "2.0", "id": f"race-{idx}", "method": "tools/call", "params": {"name": "ping"}},
                        headers={"X-PAYMENT": hdr},
                    )
                    return r.status_code

                codes = await asyncio.gather(*[_race(i) for i in range(racers)])
                c200 = codes.count(200)
                c402 = codes.count(402)
                coth = len(codes) - c200 - c402
                total_200 += c200
                total_402 += c402
                total_other += coth
                if c200 == 1 and c402 == racers - 1:
                    exact_single_winners += 1

        out = {
            "backend": backend_label,
            "replicas": len(POD_PORTS),
            "trials": trials,
            "racers_per_trial": racers,
            "exact_single_winner_trials": exact_single_winners,
            "total_200": total_200,
            "total_402": total_402,
            "total_other": total_other,
            "double_spend_violations": max(0, total_200 - trials),
        }
        print(
            f"[Exp B · {backend_label:8s} Race] {exact_single_winners}/{trials} exact single-winner trials "
            f"(200={total_200}, 402={total_402}, other={total_other}, double_spends={out['double_spend_violations']})"
        )
        return out
    finally:
        _stop_procs(pods)


async def run_experiment_c_sigkill_amm_chaos() -> dict[str, Any]:
    """3 stateless AMM pods sharing Valkey ZSET leases -> SIGKILL Pod 1 mid-flight -> verify 0 leaked slots."""
    lease_ttl_s = 2.0
    pods = [
        _start_proxy_pod(
            p,
            storage_url=VALKEY_URL,
            pricing_mode="amm",
            max_capacity=2.0,  # R_0 = 20.0
            amm_lease_ttl_s=lease_ttl_s,
        )
        for p in POD_PORTS
    ]
    try:
        wallets = _gen_wallets(8)
        base_ch = int(time.time() * 1000) % 10**8 + 800_000
        async with httpx.AsyncClient(timeout=15.0) as client:
            # Verify initial idle price across all 3 pods == 1000 wei
            idle_prices = [
                (await client.get(f"http://127.0.0.1:{p}/econ/status")).json()["unit_price_wei"]
                for p in POD_PORTS
            ]
            assert all(x == 1000 for x in idle_prices), f"Unexpected idle prices: {idle_prices}"

            # Launch 8 slow (5.0s) calls ONLY against Pod 1 -> N_cluster = 8, R_0 = 20
            # Expected exact Little's-Law price on Pod 2 & Pod 3: 1000 * (20 / 12)^2 = 2778 wei!
            async def _slow_call(i: int) -> None:
                pk, addr = wallets[i]
                hdr = _sign(pk, addr, channel_id=base_ch + i, nonce=1, max_cost=100_000)
                try:
                    await client.post(
                        f"http://127.0.0.1:{POD_PORTS[0]}/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": f"slow-{i}",
                            "method": "tools/call",
                            "params": {"name": "slow", "arguments": {"delay_ms": 5000}},
                        },
                        headers={"X-PAYMENT": hdr},
                    )
                except Exception:
                    pass  # Expected when Pod 1 is SIGKILLed!

            inflight_tasks = [asyncio.create_task(_slow_call(i)) for i in range(8)]
            await asyncio.sleep(0.45)

            # Sample Pod 2 and Pod 3 live quotes while Pod 1 holds 8 slots
            st2_peak = (await client.get(f"http://127.0.0.1:{POD_PORTS[1]}/econ/status")).json()
            st3_peak = (await client.get(f"http://127.0.0.1:{POD_PORTS[2]}/econ/status")).json()
            expected_peak_price = round(1000 * (20.0 / (20.0 - 8.0)) ** 2)

            # SIGKILL Pod 1 (kill -9 -> no finally block, no graceful release!)
            t_kill = time.perf_counter()
            os.kill(pods[0].pid, signal.SIGKILL)
            pods[0].wait(timeout=3.0)

            # Poll Pod 2 every 150ms for 3.0s to trace exact ZSET lease reaping trajectory
            trajectory: list[dict[str, Any]] = []
            recovered_at_s: float | None = None
            while (time.perf_counter() - t_kill) < 3.0:
                elapsed = time.perf_counter() - t_kill
                st2 = (await client.get(f"http://127.0.0.1:{POD_PORTS[1]}/econ/status")).json()
                in_fl = float(st2["amm_info"]["in_flight_units"])
                price = int(st2["unit_price_wei"])
                trajectory.append(
                    {"t_since_sigkill_s": round(elapsed, 3), "in_flight_units": in_fl, "unit_price_wei": price}
                )
                if in_fl == 0.0 and recovered_at_s is None:
                    recovered_at_s = round(elapsed, 3)
                await asyncio.sleep(0.15)

            for t in inflight_tasks:
                t.cancel()
            await asyncio.gather(*inflight_tasks, return_exceptions=True)

            st2_final = (await client.get(f"http://127.0.0.1:{POD_PORTS[1]}/econ/status")).json()
            st3_final = (await client.get(f"http://127.0.0.1:{POD_PORTS[2]}/econ/status")).json()

            out = {
                "lease_ttl_s": lease_ttl_s,
                "initial_capacity_r0": 20.0,
                "killed_pod_inflight_slots": 8,
                "expected_peak_price_wei": expected_peak_price,
                "pod2_peak_price_wei": int(st2_peak["unit_price_wei"]),
                "pod3_peak_price_wei": int(st3_peak["unit_price_wei"]),
                "pod2_peak_inflight": float(st2_peak["amm_info"]["in_flight_units"]),
                "pod3_peak_inflight": float(st3_peak["amm_info"]["in_flight_units"]),
                "cross_pod_price_error_pct": round(
                    abs(int(st2_peak["unit_price_wei"]) - expected_peak_price) / expected_peak_price * 100.0, 4
                ),
                "recovered_at_s": recovered_at_s,
                "post_reap_pod2_inflight": float(st2_final["amm_info"]["in_flight_units"]),
                "post_reap_pod3_inflight": float(st3_final["amm_info"]["in_flight_units"]),
                "post_reap_price_wei": int(st2_final["unit_price_wei"]),
                "trajectory": trajectory,
            }
            print(
                f"[Exp C · SIGKILL Chaos] Peak Pod2={out['pod2_peak_price_wei']} / Pod3={out['pod3_peak_price_wei']} "
                f"(theory={expected_peak_price}, err={out['cross_pod_price_error_pct']}%) -> "
                f"SIGKILL Pod1 -> reaped to {out['post_reap_pod2_inflight']} slots in {recovered_at_s}s!"
            )
            return out
    finally:
        _stop_procs(pods)


async def run_experiment_d_minio_worm_parquet() -> dict[str, Any]:
    """Live proxy -> MinIO S3 Object Lock (WORM) Parquet segments -> offline verify_audit_ledger()."""
    bucket = "amortia-tn12-worm"
    s3 = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_KEY,
        aws_secret_access_key=MINIO_SECRET,
        region_name="us-east-1",
    )
    existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
    if bucket not in existing:
        s3.create_bucket(Bucket=bucket, ObjectLockEnabledForBucket=True)

    run_prefix = f"tn12-{uuid.uuid4().hex[:8]}"
    sink_uri = (
        f"s3://{bucket}/{run_prefix}/"
        f"?format=parquet&worm=governance&retention_days=1&batch_size=100"
        f"&endpoint_url={MINIO_ENDPOINT}&region=us-east-1"
    )
    pod = _start_proxy_pod(POD_PORTS[0], storage_url=VALKEY_URL, pricing_mode="fixed", audit_sink_url=sink_uri)
    try:
        total_calls = 600
        pk, addr = _gen_wallets(1)[0]
        ch = int(time.time() * 1000) % 10**8 + 900_000
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=30.0) as client:
            for n in range(1, total_calls + 1):
                hdr = _sign(pk, addr, channel_id=ch, nonce=n)
                r = await client.post(
                    f"http://127.0.0.1:{POD_PORTS[0]}/mcp",
                    json={"jsonrpc": "2.0", "id": str(n), "method": "tools/call", "params": {"name": "audit_call"}},
                    headers={"X-PAYMENT": hdr},
                )
                assert r.status_code == 200, f"Call {n} failed: {r.status_code} {r.text}"
        write_wall_s = time.perf_counter() - t0
    finally:
        _stop_procs([pod])

    # Inspect uploaded WORM Parquet segments directly in MinIO
    objs = s3.list_objects_v2(Bucket=bucket, Prefix=f"{run_prefix}/").get("Contents", [])
    parquet_bytes = sum(int(o["Size"]) for o in objs)
    worm_modes: list[str] = []
    for o in objs:
        ret = s3.get_object_retention(Bucket=bucket, Key=o["Key"])["Retention"]
        worm_modes.append(str(ret["Mode"]))

    # Measure full cross-segment cryptographic verification directly from MinIO S3!
    verify_uri = f"s3://{bucket}/{run_prefix}/?endpoint_url={MINIO_ENDPOINT}&region=us-east-1"
    tv0 = time.perf_counter()
    report = verify_audit_ledger(verify_uri, s3_client=s3)
    verify_s = time.perf_counter() - tv0

    # Compare Parquet vs canonical JSONL byte size for the exact same 600 signed records
    recs = load_audit_records(verify_uri, s3_client=s3)
    jsonl_bytes = len(encode_records_jsonl(recs))
    single_pq_bytes = len(encode_records_parquet(recs))

    out = {
        "total_records": total_calls,
        "segments_flushed": len(objs),
        "worm_modes_verified": sorted(set(worm_modes)),
        "all_worm_governance": all(m == "GOVERNANCE" for m in worm_modes) and len(worm_modes) == len(objs),
        "write_wall_s": round(write_wall_s, 3),
        "verify_valid": report.valid,
        "verified_vouchers": report.verified_vouchers,
        "verified_receipts": report.verified_receipts,
        "verify_s": round(verify_s, 3),
        "verify_rec_per_s": round(report.total_records / max(1e-6, verify_s), 1),
        "minio_parquet_total_bytes": parquet_bytes,
        "single_parquet_bytes": single_pq_bytes,
        "equivalent_jsonl_bytes": jsonl_bytes,
        "compression_ratio_vs_jsonl": round(jsonl_bytes / max(1, parquet_bytes), 2),
        "errors": report.errors,
    }
    print(
        f"[Exp D · MinIO WORM Parquet] {report.verified_receipts}/{total_calls} verified "
        f"({out['verify_rec_per_s']} rec/s) | segments={len(objs)} | WORM={out['worm_modes_verified']} | "
        f"Parquet={parquet_bytes // 1024}KB vs JSONL={jsonl_bytes // 1024}KB ({out['compression_ratio_vs_jsonl']}x smaller)"
    )
    return out


async def main() -> None:
    upstream = _start_upstream()
    try:
        concurrencies = [1, 10, 30, 60, 100]
        exp_a_valkey = await run_experiment_a_scaling("valkey8", VALKEY_URL, concurrencies)
        exp_a_postgres = await run_experiment_a_scaling("postgres16", POSTGRES_URL, concurrencies)
        exp_b_valkey = await run_experiment_b_adversarial_race("valkey8", VALKEY_URL)
        exp_b_postgres = await run_experiment_b_adversarial_race("postgres16", POSTGRES_URL)
        exp_c_chaos = await run_experiment_c_sigkill_amm_chaos()
        exp_d_minio = await run_experiment_d_minio_worm_parquet()

        payload = {
            "meta": {
                "timestamp": int(time.time()),
                "python": platform.python_version(),
                "machine": platform.machine(),
                "os": platform.platform(),
                "replicas": len(POD_PORTS),
            },
            "experiment_a_valkey": exp_a_valkey,
            "experiment_a_postgres": exp_a_postgres,
            "experiment_b_valkey_race": exp_b_valkey,
            "experiment_b_postgres_race": exp_b_postgres,
            "experiment_c_sigkill_amm_chaos": exp_c_chaos,
            "experiment_d_minio_worm_parquet": exp_d_minio,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved complete TN-12 dataset -> {OUT_JSON}")
    finally:
        _stop_procs([upstream])


if __name__ == "__main__":
    asyncio.run(main())
