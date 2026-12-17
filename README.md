# Amortia Research (`amortia/amortia-research`)

Reproducible empirical benchmark harnesses, pinned datasets, Matplotlib figure generators, LaTeX paper sources, and HTML technical note publishing tools for **[Amortia](https://amortia.cloud/research.html)**.

> Keeps the core [`amortia/amortia`](https://github.com/amortia/amortia) runtime SDK (`v1.0.0`) lean and dependency-light while housing all multi-seed empirical replays, Foundry EVM gas harnesses, and publication pipelines (`numpy`, `matplotlib`, `tectonic`) here.

---

## Published Technical Notes (TN-01 – TN-12)

All 12 empirical technical notes are published live as interactive HTML articles + downloadable LaTeX PDFs at **[amortia.cloud/research.html](https://amortia.cloud/research.html)**:

| Note | Study | Scope & Empirical Harness | Headline Result | Upstream SDK / Contract Impact |
| :--- | :--- | :--- | :--- | :--- |
| **TN-01** | [1,130× Layer-2 Gas Amortization & O(1) Pull-Over-Push Solvency](https://amortia.cloud/research/l2-gas-amortization.html) | Live Base Sepolia (`EscrowBatchSettlement.sol`, ETH & USDC) | **1,130.4× gas cut** (78.85 L2 gas/call @ 7,500 calls/tx; \$2.93/1M calls); O(1) claims (37,478 gas) | Core `EscrowBatchSettlement.sol` Pull-Over-Push design |
| **TN-02** | [Strictly Causal Guarded-DP Optimal Stopping Under L2 Fee Surges](https://amortia.cloud/research/guarded-dp-stopping.html) | 57,600 real Base Mainnet blocks (`eth_feeHistory`, incl. 29.50 gwei surge) | **+6.14%** Burst · **+8.14%** Surge (+24.1 pp) · **+13.39%** Shift vs. −15.94% naive online DP | Production `GuardedL2StoppingPolicy` in `amortia-settler` |
| **TN-03** | [Runaway LLM Retry-Storm Containment & Sub-1% Proxy Overhead](https://amortia.cloud/research/llm-retry-containment.html) | 7 live Apple Silicon `vllm-metal` models (`1.5B`–`14.8B`, 4 families) | **23.9×–31.2×** spend cutoff · **0.47%** proxy overhead @ 14.8B · **100%** urgency routing | Hard EIP-712 session budget firewall & `MultiProviderA2ARouter` |
| **TN-04** | [Stablecoin Denomination & Solvency Under Currency Depeg Shocks](https://amortia.cloud/research/usdc-depeg-solvency.html) | 276,937 live Uniswap V2 `Sync` events across 4 market crises | **USDC 20.9× safer** (−4.73% SVB worst haircut vs. −98.93% `WLUNA/WETH`; 94.69% eff.) | ERC-20 Circle Base USDC settlement rail (`settleBatchToken`) |
| **TN-05** | [Tail-Latency PID vs. Call-Count EIP-1559 on Heavy-Tailed Reasoning Workloads](https://amortia.cloud/research/latency-pid-vs-eip1559.html) | 10-seed $G/G/8$ GPU heavy-tailed reasoning benchmark (unified 42 req/s baseline) | **88.9%–90.4%** urgent SLA goodput · **0.70 s** wave p95 (21.6× lower) · #1 SLA welfare in all 3 regimes | **Shipped in `amortia v0.4.1`**: fixed-cadence epoch sampling, idle decay, velocity-form log-price PI (`ki=0`) in `LatencyPIDController` |
| **TN-06** | [Priority SLA Lane Isolation & Tip-Spread Equilibrium Under Saturated Fleets](https://amortia.cloud/research/priority-lanes-isolation.html) | 10-seed $G/G/8$ utilization sweep ($\rho \le 1.35$), Wardrop IC equilibrium, live `AsyncPriorityGate` | **190.5 ms** urgent p95 (**99.8%** SLA) @ 135% load · **65.1% → 0.7%** starvation cut · **9.50×** live speedup (0.71 µs/op) | Validated `PriorityLaneController` + `AsyncPriorityGate` tip-spread recommendations |
| **TN-07** | [Outcome-Conditional Billing & Optimistic Schema Slashing Overhead](https://amortia.cloud/research/outcome-slashing.html) | 800 live signed ASGI fault-injection calls + Foundry Solc 0.8.26 (`StakeSlashingAdapter.sol`) | **100%** 0-wei fault protection (0.34 µs) · **356×–3,563×** L2 gas cut · **3.71×** refute defense | **Shipped in `amortia v0.5.0`**: HTTP 5xx receipt channel-sync fix in `EconomicMCPClient`/`MultiProviderA2ARouter` + refundable `challengerBond` in `StakeSlashingAdapter v2` |
| **TN-08** | [Base Mainnet USDC Multi-Tenant Settlement & Smart-Wallet Signers](https://amortia.cloud/research/usdc-smart-wallets.html) | Foundry Solc 0.8.26 (56 EVM gas runs: EOA, 1-of-1, Session-Key, 2-of-3 Safe, ERC-4337 Paymaster, `GasBombSmartWallet`) | **+\$0.10–\$0.45/1M** ERC-1271 premium · **+\$0.0011** gasless 4337 onboarding · **49/49** DoS liveness | **Shipped in `amortia v0.5.0`**: `EscrowBatchSettlement v2` gas-bounded ERC-1271 (`staticcall{gas: 50_000}`), `settleBatchSafe`/`settleBatchTokenSafe` (`VoucherSkipped`), `depositTokenFor`, & `DeployBaseMainnetUSDC.s.sol` |
| **TN-09** | [Composable Agent Economics: Benchmarking All 6 Pricing Engines & 6 Metering Schedules Against the Oracle](https://amortia.cloud/research/pricing-metering-matrix.html) | 10-seed 4-regime $G/G/8$ Oracle welfare matrix (all 6 pricing engines + FIFO) + equal-margin (`+16.7%`) 6-metering benchmark (`v0.5.0`) | **84.5%** avg / **95.3%** surge Oracle welfare (`VirtualAMMPool`, Little's-Law slots) vs. **55.2%** FIFO · **94.4%–100%** Urgent SLA (`priority_lanes`) · **$R^2 = 1.000$** / **0.0%** risk (`cost_plus`) · **0.00%** fault-waste (`outcome`, 1.48–1.88 µs) | **Shipped in `amortia v0.5.1`**: exact closed-form `hold_capacity()` / `acquire_capacity()` context managers for `VirtualAMMPool`, `state.amm_capacity_slot()` across JSON-RPC + SSE in `amortia.proxy`, and `amortia_proxy_in_flight_units` Prometheus gauge |
| **TN-10** | [Live Multi-Process TCP/HTTP Sidecar Stress, Keep-Alive Pooling & Native C `libsecp256k1`](https://amortia.cloud/research/live-http-sidecar.html) | 3-process live OS TCP stress suite ($C=1$–$100$ wallets, Memory & SQLite WAL, 20 SSE streams, 2,591 signed receipts; `v0.5.1` $\to$ `v0.5.2`) | **0.98 ms** added p50 @ $C=1$ · **1,275 req/s** peak (**1,263** SQLite WAL, **14.4×**) · **4,305 rec/s** audit verify (**25.9×**) · **0.0000%** live AMM Prop. 1 error · **0** HTTP errors | **Shipped in `amortia v0.5.2`**: persistent loop-bound HTTP/1.1 keep-alive pools in `amortia.proxy` & `EconomicMCPClient` + `coincurve>=20.0.0` C `libsecp256k1` (`python_version < "3.14"` + Docker) |
| **TN-11** | [Live Datacenter GPU Validation: CUDA `vLLM` Continuous Batching, Priority Isolation & AMM Capacity Sizing](https://amortia.cloud/research/live-vllm-gpu.html) | Live NVIDIA L4 CUDA `vLLM` (`Qwen2.5-14B-Instruct-AWQ`, $C=32$, 7 live runs + 12 SSE streams, Colab Pro) | **1.61–1.89 ms** (**0.014%–0.034%** of `vLLM`) · **75.8%** Priority SLA (**81.4%** welfare) · **Prop. 2** verified live (**+60.6 pp** SLA, **4.3×** welfare, **−39.9%** GPU lat) · **506/506** audit · **12/12** SSE | **Shipped in `amortia v0.5.3`**: `timeout_s: float = 60.0` default in `EconomicMCPClient` & `MultiProviderA2ARouter` + persistent A2A HTTP/1.1 keep-alive pooling |
| **TN-12** | [Live Stateless Multi-Replica Scaling, `SIGKILL` Chaos Recovery & S3 WORM Parquet Auditing](https://amortia.cloud/research/multireplica-chaos.html) | 3 live `amortia-proxy` OS pods on real Dockerized Valkey 8, PostgreSQL 16 & RustFS S3 Object Lock (WORM) | **2.51 ms** p50 / **1,060.4 req/s** · **10/10** single-winner 24-way races (**0** dbl-spends) · **0.0** leaked AMM slots after `kill -9` (`1.566 s`) · **600/600** WORM Parquet (**2,369.8 rec/s**, **1.91–2.22×** smaller) | **Hardened for `v0.7.0`**: `ChecksumAlgorithm="SHA256"` for strict S3 Object Lock, `?endpoint_url=` parsing in `load_audit_records`, & permanent `live-multi-replica-services` GitHub Actions CI |

---

## Repository Layout

```text
amortia-research/
├── benchmarks/
│   ├── tn05_latency_pid/          # 10-seed G/G/8 heavy-tailed reasoning benchmark (v0.4.1 engine)
│   ├── tn06_priority_lanes/       # 10-seed G/G/8 utilization sweep + Wardrop equilibrium + live AsyncPriorityGate
│   ├── tn07_outcome_slashing/     # 800 live signed ASGI fault-injection calls + Foundry StakeSlashingAdapter gas
│   ├── tn08_usdc_smart_wallets/   # Foundry Solc 0.8.26 USDC multi-tenant & ERC-1271 / GasBomb DoS gas suite
│   ├── tn09_pricing_metering_matrix/ # 6x4 Oracle pricing matrix + equal-margin 6-metering benchmark (v0.5.0)
│   ├── tn10_live_http_sidecar/    # 3-process live OS TCP stress, SQLite WAL, SSE & C libsecp256k1 ablation
│   ├── tn11_live_vllm_a100/       # Live NVIDIA L4/A100 CUDA vLLM Colab Pro notebook & results
│   └── tn12_live_multireplica_chaos/ # Live 3-pod Valkey 8, Postgres 16 & RustFS S3 WORM chaos suite
├── papers/
│   ├── tn01_l2_amortization/      # Base Sepolia 1,130x gas amortization (.tex + chart script)
│   ├── tn02_guarded_dp/           # 57,600-block Base Mainnet Guarded-DP (.tex + chart script)
│   ├── tn03_llm_retry_storm/      # 7-LLM retry-storm containment (.tex + chart script)
│   ├── tn04_usdc_depeg/           # 276,937-event Uniswap V2 USDC solvency (.tex + chart script)
│   ├── tn05_latency_pid/          # Heavy-tailed reasoning SLA benchmark (.tex + chart script)
│   ├── tn06_priority_lanes/       # Priority SLA lane isolation & tip-spread equilibrium (.tex + chart script)
│   ├── tn07_outcome_slashing/     # Outcome-conditional billing & optimistic slashing (.tex + chart script)
│   ├── tn08_usdc_smart_wallets/   # Base Mainnet USDC & ERC-1271 smart-wallet settlement (.tex + chart script)
│   ├── tn09_pricing_metering_matrix/ # Full 6x6 pricing & metering Oracle benchmark (.tex + chart script)
│   ├── tn10_live_http_sidecar/    # Live multi-process TCP stress & v0.5.2 ablation (.tex + chart script)
│   ├── tn11_live_vllm_a100/       # Live NVIDIA L4 CUDA vLLM & Prop. 2 AMM sizing (.tex + chart script)
│   └── tn12_live_multireplica_chaos/ # Live 3-replica scaling, SIGKILL chaos & S3 WORM Parquet (.tex + charts)
├── scripts/
│   └── publish_note.py            # Compile LaTeX PDF via tectonic & sync outputs -> ../amortia/site/research/
└── pyproject.toml
```

---

## Reproducing Benchmarks & Publishing Papers

Assumes the sibling [`amortia`](https://github.com/amortia/amortia) repo is checked out at `../amortia` and Foundry (`forge`) + `tectonic` are installed.

```bash
# TN-05: Tail-Latency PID vs. Call-Count EIP-1559 (uses production amortia.core.pricing)
PYTHONPATH=../amortia/packages python benchmarks/tn05_latency_pid/run_benchmark.py
python papers/tn05_latency_pid/generate_charts.py

# TN-06: Priority SLA Lane Isolation & Tip-Spread Equilibrium + live AsyncPriorityGate
PYTHONPATH=../amortia/packages python benchmarks/tn06_priority_lanes/run_benchmark.py
python papers/tn06_priority_lanes/generate_charts.py

# TN-07: Outcome-Conditional Billing (800 live signed ASGI calls) + StakeSlashingAdapter Foundry gas
PYTHONPATH=../amortia/packages python benchmarks/tn07_outcome_slashing/run_benchmark.py
python papers/tn07_outcome_slashing/generate_charts.py

# TN-08: Base Mainnet USDC Multi-Tenant Settlement & ERC-1271 / GasBomb Foundry gas suite
python benchmarks/tn08_usdc_smart_wallets/run_benchmark.py
python papers/tn08_usdc_smart_wallets/generate_charts.py

# TN-09: Full 6 Pricing Engines x 6 Metering Schedules Oracle Matrix (uses production amortia v0.5.0)
PYTHONPATH=../amortia/packages python benchmarks/tn09_pricing_metering_matrix/run_benchmark.py
python papers/tn09_pricing_metering_matrix/generate_charts.py

# TN-10: Live Multi-Process TCP/HTTP Sidecar Stress Suite (1-100 wallets, SQLite WAL, SSE, AMM Prop. 1)
PYTHONPATH=../amortia/packages python benchmarks/tn10_live_http_sidecar/run_benchmark.py
python papers/tn10_live_http_sidecar/generate_charts.py

# TN-11: Live NVIDIA L4 / A100 CUDA vLLM Benchmark (Colab notebook + chart generator)
# Open benchmarks/tn11_live_vllm_a100/tn11_live_vllm_colab.ipynb on Google Colab GPU
python papers/tn11_live_vllm_a100/generate_charts.py

# TN-12: Live 3-Replica Valkey 8, PostgreSQL 16 & S3 Object Lock (WORM) SIGKILL Chaos Suite
docker compose -f benchmarks/tn12_live_multireplica_chaos/docker-compose.tn12.yml up -d
PYTHONPATH=../amortia/packages python benchmarks/tn12_live_multireplica_chaos/run_tn12.py
python papers/tn12_live_multireplica_chaos/generate_charts.py

# Compile any Technical Note PDF via tectonic and sync figures + PDF into ../amortia/site/research/
python scripts/publish_note.py tn12_live_multireplica_chaos
```

*(Note: Chart generators support `AMORTIA_SITE_ASSETS`, `AMORTIA_REPO_ROOT`, `AMORTIA_DATA_DIR`, and `FORGE_BIN` environment-variable overrides. Historical TN-01–TN-04 chart scripts regenerate figures when supplied their archived raw trace files via `AMORTIA_DATA_DIR`.)*

---

## Licensing

- **Code, Benchmark Harnesses, Contracts & Scripts:** Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- **Technical Note Papers (`.tex` / `.pdf`), Figures & Pinned Result Datasets:** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (see [`LICENSE-PAPERS`](LICENSE-PAPERS)).
