#!/usr/bin/env python3
"""TN-08 Benchmark Runner: Base Mainnet USDC Multi-Tenant Settlement & Smart-Wallet Signers.

Executes real Solc 0.8.26 Foundry tests (`SmartWalletBenchmarkTest`) measuring exact EVM gas
across 4 signer architectures (EOA EIP-712, ERC-1271 1-of-1, ERC-1271 2-of-3 Safe Multi-Sig,
and ERC-1271 Session-Key Wallet) x 6 multi-tenant batch sizes (K=1..100) x Cold/Warm settlement,
plus live GasBombSmartWallet DoS isolation and Base Mainnet L2 / ERC-4337 Paymaster cost modeling.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
OUT_JSON = BENCH_DIR / "tn08_results.json"
FORGE_BIN = os.environ.get("FORGE_BIN") or shutil.which("forge") or str(Path.home() / ".foundry/bin/forge")

# Base Mainnet fee constants (post-EIP-4844 / Pectra):
# L2 execution base fee = 0.01 gwei, ETH = $3,000 -> $3e-8 per L2 gas
ETH_USD = 3000.0
BASE_L2_GWEI = 0.01
USD_PER_GAS_BASE = BASE_L2_GWEI * 1e-9 * ETH_USD  # $3e-8
# Intrinsic tx base cost (21,000 gas + ~2,400 calldata per EOA voucher / ~3,400 per 2-of-3 voucher)
TX_INTRINSIC_GAS = 21_000
CALLDATA_GAS_PER_VOUCHER = {
    "eoa_eip712": 2_900,
    "erc1271_1of1": 2_900,
    "erc1271_session_key": 2_900,
    "erc1271_2of3_safe": 3_950,  # 130-byte dual signature
}
# Typical ERC-4337 EntryPoint v0.7 + VerifyingPaymaster UserOp fixed overhead (one-time onboarding!)
ERC4337_PAYMASTER_OVERHEAD_GAS = 115_000


def run_forge_benchmark() -> list[dict[str, Any]]:
    proc = subprocess.run(
        [FORGE_BIN, "test", "-vvvv"],
        cwd=str(BENCH_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    events: list[dict[str, Any]] = []
    # Match: emit GasMetric(name: "eoa_eip712_cold", kTenants: 1, gasUsed: 1515083 [1.515e6], settled: 1, skipped: 0)
    pat = re.compile(
        r'emit GasMetric\(name:\s*"([^"]+)",\s*kTenants:\s*(\d+)(?:\s*\[[^\]]+\])?,\s*gasUsed:\s*(\d+)(?:\s*\[[^\]]+\])?,\s*settled:\s*(\d+)(?:\s*\[[^\]]+\])?,\s*skipped:\s*(\d+)(?:\s*\[[^\]]+\])?\)'
    )
    for line in proc.stdout.splitlines():
        m = pat.search(line)
        if m:
            events.append(
                {
                    "name": m.group(1),
                    "k": int(m.group(2)),
                    "gas_internal": int(m.group(3)),
                    "settled": int(m.group(4)),
                    "skipped": int(m.group(5)),
                }
            )
    if not events:
        raise RuntimeError(f"Failed to parse GasMetric events from forge output:\n{proc.stdout[-2000:]}")
    return events


def main() -> None:
    print("Running TN-08 Foundry EVM Benchmark (Solc 0.8.26, optimizer=200)...")
    events = run_forge_benchmark()
    print(f"  Parsed {len(events)} exact EVM GasMetric events.")

    signers = ["eoa_eip712", "erc1271_1of1", "erc1271_session_key", "erc1271_2of3_safe"]
    ks = [1, 5, 10, 25, 50, 100]

    batch_scaling: dict[str, dict[str, dict[str, Any]]] = {s: {"cold": {}, "warm": {}} for s in signers}
    misc: dict[str, dict[str, Any]] = {}

    for ev in events:
        name = ev["name"]
        k = ev["k"]
        matched = False
        for s in signers:
            for state in ("cold", "warm"):
                if name == f"{s}_{state}":
                    total_tx_gas = ev["gas_internal"] + TX_INTRINSIC_GAS + k * CALLDATA_GAS_PER_VOUCHER[s]
                    gas_per_tenant = total_tx_gas / k
                    # Assume realistic 500 MCP calls batched per tenant channel before settlement
                    gas_per_call_500 = gas_per_tenant / 500.0
                    batch_scaling[s][state][str(k)] = {
                        "k_tenants": k,
                        "gas_internal": ev["gas_internal"],
                        "total_tx_gas": total_tx_gas,
                        "gas_per_tenant": round(gas_per_tenant, 1),
                        "usd_tx_base": round(total_tx_gas * USD_PER_GAS_BASE, 5),
                        "usd_per_tenant_base": round(gas_per_tenant * USD_PER_GAS_BASE, 6),
                        "gas_per_call_at_500_calls": round(gas_per_call_500, 2),
                        "usd_per_1m_calls_at_500_calls": round(gas_per_call_500 * 1e6 * USD_PER_GAS_BASE, 3),
                    }
                    matched = True
        if not matched:
            misc[name] = ev

    # Compute exact ERC-1271 signature verification overhead delta vs EOA at K=50 warm & cold
    overhead_k50_warm = {}
    eoa_50_w = batch_scaling["eoa_eip712"]["warm"]["50"]["gas_per_tenant"]
    for s in signers:
        g_w = batch_scaling[s]["warm"]["50"]["gas_per_tenant"]
        delta = g_w - eoa_50_w
        overhead_k50_warm[s] = {
            "gas_per_tenant_k50_warm": g_w,
            "delta_vs_eoa_gas_per_tenant": round(delta, 1),
            "delta_pct": round(100.0 * delta / eoa_50_w, 1),
            "delta_gas_per_call_at_500_calls": round(delta / 500.0, 2),
            "delta_usd_per_1m_calls_base": round((delta / 500.0) * 1e6 * USD_PER_GAS_BASE, 3),
        }

    # Onboarding comparison: EOA (2 txs) vs ERC-4337 Smart Wallet + Paymaster (1 gasless atomic UserOp)
    eoa_onboard_gas = (
        misc["eoa_approve"]["gas_internal"]
        + TX_INTRINSIC_GAS
        + misc["eoa_deposit_token"]["gas_internal"]
        + TX_INTRINSIC_GAS
    )
    sw_onboard_gas = (
        misc["smart_wallet_atomic_onboard"]["gas_internal"]
        + TX_INTRINSIC_GAS
        + ERC4337_PAYMASTER_OVERHEAD_GAS
    )
    onboarding = {
        "eoa_two_tx_gas": eoa_onboard_gas,
        "eoa_two_tx_usd_base": round(eoa_onboard_gas * USD_PER_GAS_BASE, 5),
        "eoa_requires_eth": True,
        "eoa_user_signatures": 2,
        "erc4337_atomic_paymaster_gas": sw_onboard_gas,
        "erc4337_atomic_paymaster_usd_base": round(sw_onboard_gas * USD_PER_GAS_BASE, 5),
        "erc4337_requires_eth": False,
        "erc4337_user_signatures": 1,
        "paymaster_extra_usd_base": round((sw_onboard_gas - eoa_onboard_gas) * USD_PER_GAS_BASE, 5),
        "provider_o1_claim_usdc_gas": misc["provider_claim_all_usdc"]["gas_internal"] + TX_INTRINSIC_GAS,
    }

    # Calls-per-channel amortization sweep (N = 1, 10, 50, 100, 500, 1000, 5000 calls/channel at K=50 warm)
    n_grid = [1, 10, 50, 100, 500, 1000, 5000]
    amort_n: dict[str, list[dict[str, float]]] = {}
    for s in signers:
        g_t = batch_scaling[s]["warm"]["50"]["gas_per_tenant"]
        amort_n[s] = [
            {
                "calls_per_channel": n,
                "gas_per_call": round(g_t / n, 2),
                "usd_per_1m_calls_base": round((g_t / n) * 1e6 * USD_PER_GAS_BASE, 3),
            }
            for n in n_grid
        ]

    payload = {
        "meta": {
            "solc_version": "0.8.26",
            "optimizer_runs": 200,
            "base_l2_gwei": BASE_L2_GWEI,
            "eth_usd": ETH_USD,
            "erc1271_gas_stipend": 50_000,
        },
        "batch_scaling": batch_scaling,
        "k50_warm_overhead": overhead_k50_warm,
        "calls_amortization_k50_warm": amort_n,
        "onboarding": onboarding,
        "dos_isolation": {
            "safe_49_honest_1_bomb": misc["dos_safe_49_honest_1_bomb"],
            "naive_reverted_all_50": misc["dos_naive_reverted_all_50"],
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}\n")

    print("=== K=50 MULTI-TENANT USDC SETTLEMENT (WARM INCREMENTAL) ===")
    for s, d in overhead_k50_warm.items():
        print(
            f"  {s:22s} | {d['gas_per_tenant_k50_warm']:8.1f} gas/tenant"
            f" | +{d['delta_vs_eoa_gas_per_tenant']:7.1f} gas (+{d['delta_pct']:5.1f}%)"
            f" | @500 calls/ch: +{d['delta_gas_per_call_at_500_calls']:5.2f} gas/call"
            f" (+${d['delta_usd_per_1m_calls_base']:.3f}/1M)"
        )

    print("\n=== ONBOARDING & O(1) CLAIM ===")
    print(json.dumps(onboarding, indent=2))

    print("\n=== GAS-BOMB DoS ISOLATION (50-TENANT BATCH) ===")
    print(json.dumps(payload["dos_isolation"], indent=2))


if __name__ == "__main__":
    main()
