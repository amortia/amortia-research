# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Julius Lhamo Landes (Amortia)
"""Generator script that writes and syntax-validates the self-contained Colab Pro TN-11 notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_NB = HERE / "tn11_live_vllm_colab.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    src = code.strip()
    # Validate pure Python cells (skip shell ! / % magic lines)
    py_lines = [
        line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
    ]
    ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


CELLS = [
    md_cell(
        """
# Amortia TN-11 (Live Datacenter GPU Preview): Real CUDA `vLLM` Continuous Batching + `amortia-proxy v0.5.2`

This self-contained Google Colab notebook benchmarks **`amortia v0.5.2`** (persistent HTTP/1.1 keep-alive pools + native C `libsecp256k1` + in-flight Little's-Law `VirtualAMMPool`) directly in front of a **real CUDA `vLLM` continuous-batching server** on an **NVIDIA L4 (24 GB), A100 (40/80 GB), or G4 (96 GB)** GPU.

### What This Validates Live (Zero Simulation)
1. **Live Heavy-Tailed `vLLM` Congestion (5 Policies Head-to-Head):** `fifo` (unpriced) vs. `eip1559` vs. `latency_pid` vs. `priority_lanes` (`AsyncPriorityGate`) vs. `amm` (in-flight `VirtualAMMPool`) under 32 concurrent mixed-urgency agent wallets (short structured tool calls + heavy 384-token reasoning prompts).
2. **Real Middleware Overhead on Frontier `32B`–`72B` Inference:** Measured directly from `amortia-proxy` Prometheus `/metrics` (`amortia_proxy_overhead_ms` vs. `amortia_proxy_upstream_latency_ms`).
3. **Live SSE Streaming Metering (`token_asymmetric` 4x output-weighted):** Real `vLLM` `stream=True` chunks with `stream_options={"include_usage": True}` and cryptographically verified `event: econ-receipt` trailers.

> **Recommended Colab Runtime:** Start with **A100 GPU** (40 GB or 80 GB, 100% battle-tested `sm_80` CUDA wheels) or **L4 GPU** for a cheap 3-minute dry run. Runtime takes ~6–10 minutes end-to-end.
"""
    ),
    code_cell(
        """
# Cell 1: Detect GPU & Auto-Select Frontier Model Preset
import os, subprocess, torch

assert torch.cuda.is_available(), "No GPU detected! Go to Runtime -> Change runtime type -> A100 / L4 / G4 GPU."
gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"Detected GPU: {gpu_name} | Compute Capability: sm_{cc_major}{cc_minor} | VRAM: {vram_gb:.1f} GB")

# Override MODEL_ID manually if you want e.g. "Qwen/Qwen2.5-72B-Instruct-AWQ" on A100-80GB / G4-96GB
# or "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B" (BF16 on 80GB+ or AWQ on 40GB)
MODEL_OVERRIDE = ""  # leave empty for automatic VRAM-safe selection

if MODEL_OVERRIDE:
    MODEL_ID = MODEL_OVERRIDE
    QUANT = "awq_marlin" if "AWQ" in MODEL_ID.upper() and cc_major >= 8 else ("awq" if "AWQ" in MODEL_ID.upper() else None)
elif vram_gb >= 72:
    # A100-80GB or G4-96GB: Qwen2.5-32B-AWQ leaves ~55-75 GB for huge vLLM continuous-batching KV cache!
    # (You can also set MODEL_OVERRIDE = "Qwen/Qwen2.5-72B-Instruct-AWQ" to test 72B!)
    MODEL_ID = "Qwen/Qwen2.5-32B-Instruct-AWQ"
    QUANT = "awq_marlin"
elif vram_gb >= 36:
    # A100-40GB: 32B AWQ (~19 GB weights + ~16 GB KV cache)
    MODEL_ID = "Qwen/Qwen2.5-32B-Instruct-AWQ"
    QUANT = "awq_marlin"
elif vram_gb >= 20:
    # L4-24GB: fast dry-run with 14B AWQ
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct-AWQ"
    QUANT = "awq_marlin"
else:
    # T4-16GB fallback
    MODEL_ID = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    QUANT = "awq"

DTYPE = "half" if cc_major < 8 else "auto"
MAX_MODEL_LEN = 2048
print(f"Selected Model: {MODEL_ID} | Quantization: {QUANT} | DType: {DTYPE} | Max Len: {MAX_MODEL_LEN}")
"""
    ),
    code_cell(
        """
# Cell 2: Install amortia==0.5.3 (with C libsecp256k1 coincurve + 60s LLM timeout) & vLLM
!pip install -q "amortia>=0.5.2" vllm matplotlib

import amortia, eth_keys.backends, vllm
ecc_backend = type(eth_keys.backends.get_backend()).__name__
print(f"amortia version: {amortia.__version__} | ECC backend: {ecc_backend} | vLLM: {vllm.__version__}")
assert ecc_backend == "CoinCurveECCBackend", f"Expected C libsecp256k1 CoinCurveECCBackend, got {ecc_backend}"
"""
    ),
    code_cell(
        """
# Cell 3: Start Real CUDA vLLM Server (:8000) & Unmodified MCP/A2A Adapter (:8001)
import asyncio, json, subprocess, sys, time
from pathlib import Path
import httpx

VLLM_PORT = 8000
UPSTREAM_PORT = 8001
PROXY_PORT = 8095  # Note: Colab itself occupies port 8080!

# 1. Launch real CUDA vLLM OpenAI server in background
vllm_cmd = [
    sys.executable, "-m", "vllm.entrypoints.openai.api_server",
    "--model", MODEL_ID,
    "--host", "127.0.0.1",
    "--port", str(VLLM_PORT),
    "--dtype", DTYPE,
    "--max-model-len", str(MAX_MODEL_LEN),
    "--gpu-memory-utilization", "0.86",
    "--enable-chunked-prefill",
    "--disable-log-requests",
]
if QUANT:
    vllm_cmd += ["--quantization", QUANT]

print("Launching vLLM:", " ".join(vllm_cmd))
vllm_log = open("/tmp/vllm_server.log", "w")
vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

# Wait for vLLM to download weights + compile CUDA graphs (2-5 min on first run)
t0 = time.perf_counter()
ready = False
while time.perf_counter() - t0 < 600:
    if vllm_proc.poll() is not None:
        print(Path("/tmp/vllm_server.log").read_text()[-2500:])
        raise RuntimeError(f"vLLM exited early with code {vllm_proc.returncode}")
    try:
        r = httpx.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=2.0)
        if r.status_code == 200:
            ready = True
            break
    except Exception:
        pass
    time.sleep(3.0)
    elapsed = int(time.perf_counter() - t0)
    if elapsed % 15 == 0:
        print(f"  Waiting for vLLM ({elapsed}s)...")

assert ready, "vLLM did not become healthy within 600s; inspect /tmp/vllm_server.log"
print(f"vLLM READY in {time.perf_counter() - t0:.1f}s on http://127.0.0.1:{VLLM_PORT}")

# 2. Write & launch thin UNMODIFIED MCP/A2A adapter server on :8001 (zero Amortia imports!)
ADAPTER_CODE = f'''
import json, httpx, uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

MODEL_ID = {MODEL_ID!r}
VLLM_URL = "http://127.0.0.1:{VLLM_PORT}/v1/chat/completions"
app = FastAPI(title="Unmodified vLLM MCP/A2A Tool Server")
client = httpx.AsyncClient(
    timeout=120.0,
    limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
)

@app.get("/healthz")
async def healthz():
    return {{"status": "ok", "model": MODEL_ID}}

@app.post("/mcp")
async def mcp(payload: dict):
    params = payload.get("params") or {{}}
    tool = params.get("name", "fast_classify")
    args = params.get("arguments") or {{}}
    prompt = args.get("prompt", "Reply with OK.")
    max_tokens = int(args.get("max_tokens", 24 if tool == "fast_classify" else 384))
    r = await client.post(
        VLLM_URL,
        json={{
            "model": MODEL_ID,
            "messages": [{{"role": "user", "content": prompt}}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }},
    )
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {{}}
    return {{
        "jsonrpc": "2.0",
        "id": payload.get("id", "0"),
        "result": {{
            "content": [{{"type": "text", "text": text}}],
            "meta": {{
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 1)),
                "model": MODEL_ID,
            }},
        }},
    }}

@app.post("/a2a")
async def a2a_stream(payload: dict):
    params = payload.get("params") or {{}}
    prompt = params.get("prompt", "List 5 bullet points about dynamic congestion pricing.")
    max_tokens = int(params.get("max_tokens", 96))

    async def _gen():
        async with client.stream(
            "POST",
            VLLM_URL,
            json={{
                "model": MODEL_ID,
                "messages": [{{"role": "user", "content": prompt}}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {{"include_usage": True}},
            }},
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                obj = json.loads(raw)
                usage = obj.get("usage")
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {{}}).get("content", "") if choices else ""
                out = {{"delta": delta}}
                if usage:
                    out["usage"] = {{
                        "input_tokens": int(usage.get("prompt_tokens", 0)),
                        "output_tokens": int(usage.get("completion_tokens", 1)),
                    }}
                yield ("data: " + json.dumps(out) + chr(10) + chr(10)).encode()

    return StreamingResponse(_gen(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port={UPSTREAM_PORT}, log_level="error", access_log=False)
'''
Path("/tmp/vllm_mcp_adapter.py").write_text(ADAPTER_CODE)
adapter_proc = subprocess.Popen(
    [sys.executable, "/tmp/vllm_mcp_adapter.py"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
for _ in range(40):
    try:
        if httpx.get(f"http://127.0.0.1:{UPSTREAM_PORT}/healthz", timeout=1.0).status_code == 200:
            break
    except Exception:
        pass
    time.sleep(0.25)

# Warmup & measure calm single-call latencies on real vLLM
t_c = time.perf_counter()
r_fast = httpx.post(
    f"http://127.0.0.1:{UPSTREAM_PORT}/mcp",
    json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "fast_classify", "arguments": {"prompt": "Classify sentiment (POSITIVE/NEGATIVE): Base L2 settlement succeeded cleanly.", "max_tokens": 16}}},
    timeout=60.0,
).json()
calm_fast_ms = (time.perf_counter() - t_c) * 1000.0

t_r = time.perf_counter()
r_heavy = httpx.post(
    f"http://127.0.0.1:{UPSTREAM_PORT}/mcp",
    json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "deep_reason", "arguments": {"prompt": "Derive step by step how Little's Law connects arrival rate, service time, and in-flight concurrency in a constant-product virtual AMM.", "max_tokens": 384}}},
    timeout=120.0,
).json()
calm_heavy_ms = (time.perf_counter() - t_r) * 1000.0

URGENT_SLA_MS = round(max(1200.0, 2.8 * calm_fast_ms), 1)
print(
    f"Calm real vLLM latencies -> fast_classify (16 tok): {calm_fast_ms:.0f} ms | "
    f"deep_reason (384 tok): {calm_heavy_ms:.0f} ms | Heavy/Fast ratio: {calm_heavy_ms/calm_fast_ms:.1f}x"
)
print(f"Calibrated Urgent SLA deadline: {URGENT_SLA_MS:.0f} ms")
"""
    ),
    code_cell(
        """
# Cell 4: Live 5-Policy Benchmark on Real CUDA vLLM (32 Concurrent Mixed-Urgency Wallets)
import asyncio, hashlib, random, tempfile, time
from pathlib import Path
import httpx
import numpy as np
from amortia.core.audit import verify_audit_ledger
from amortia.router.client import EconomicMCPClient

PROVIDER_PK = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
DUMMY_CONTRACT = "0x5FbDB2315678afecb367f032d93F642f64180aa3"
BASE_PRICE_WEI = 50_000  # 50 units (scaled x1000 for integer wei precision)

PROXY_RUNNER = '''
import sys, uvicorn
from amortia.proxy.app import EconProxyState, create_proxy_app

port = int(sys.argv[1])
upstream = sys.argv[2]
pricing = sys.argv[3]
metering = sys.argv[4]
db_url = sys.argv[5]
target_lat_ms = float(sys.argv[6])
max_conc = int(sys.argv[7]) if int(sys.argv[7]) > 0 else None
max_cap = float(sys.argv[8]) if len(sys.argv) > 8 else 2.4

kwargs = dict(
    upstream_url=upstream,
    provider_private_key="''' + PROVIDER_PK + '''",
    settlement_contract="''' + DUMMY_CONTRACT + '''",
    chain_id=31337,
    pricing_mode=pricing,
    initial_unit_price_wei=''' + str(BASE_PRICE_WEI) + ''',
    max_capacity=max_cap,  # VirtualAMMPool R_0 = max_cap * 10 slots
    epoch_calls_window=12,
    metering_mode=metering,
    storage_url=None if db_url == "memory" else db_url,
    target_latency_ms=target_lat_ms,
    pid_epoch_seconds=2.0,
    pid_headroom=0.75,
    pid_ki=0.0,
    max_concurrent=max_conc,
    upstream_timeout_s=90.0,
)
state = EconProxyState(**kwargs)
app = create_proxy_app(state)
uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
'''
Path("/tmp/run_amortia_proxy_tn11.py").write_text(PROXY_RUNNER)


def start_proxy(port: int, pricing: str, metering: str, db_url: str, max_conc: int = 0, max_cap: float = 2.4):
    err_log = open(f"/tmp/amortia_proxy_{port}.log", "w")
    proc = subprocess.Popen(
        [
            sys.executable, "/tmp/run_amortia_proxy_tn11.py",
            str(port), f"http://127.0.0.1:{UPSTREAM_PORT}",
            pricing, metering, db_url, str(URGENT_SLA_MS), str(max_conc), str(max_cap),
        ],
        stdout=subprocess.DEVNULL,
        stderr=err_log,
    )
    for _ in range(40):
        if proc.poll() is not None:
            err_log.close()
            raise RuntimeError(f"amortia-proxy ({pricing}) exited ({proc.returncode}):\\n" + Path(f"/tmp/amortia_proxy_{port}.log").read_text()[-1500:])
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1.0).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.2)
    proc.terminate()
    err_log.close()
    raise RuntimeError(f"amortia-proxy ({pricing}) failed to start:\\n" + Path(f"/tmp/amortia_proxy_{port}.log").read_text()[-1500:])


def parse_prometheus_hist_mean_ms(metrics_text: str, metric_name: str) -> float:
    s_val, c_val = 0.0, 0.0
    for line in metrics_text.splitlines():
        if line.startswith(f"{metric_name}_sum "):
            s_val = float(line.split()[-1])
        elif line.startswith(f"{metric_name}_count "):
            c_val = float(line.split()[-1])
    return (s_val / c_val) if c_val > 0 else 0.0


# Deterministic 96-request heavy-tailed fleet workload (identical across all 5 policies!)
FAST_PROMPTS = [
    "Classify risk (LOW/MED/HIGH) in 5 words: USDC batch settlement confirmed on Base.",
    "Return JSON {action: BUY|HOLD} for spread +0.02%.",
    "Extract ticker symbol only: ETH/USDC liquidity pool rebalanced.",
    "Reply YES or NO: Did the EIP-712 nonce advance monotonically?",
]
HEAVY_PROMPTS = [
    "Write a thorough technical analysis comparing EIP-1559 utilization controllers, tail-latency PID loops, and constant-product virtual AMMs for GPU inference clusters, including stability conditions, burst dynamics, and failure modes.",
    "Explain step-by-step how off-chain cumulative payment channels with EIP-712 vouchers achieve O(1) pull-over-push solvency on Base Layer-2, covering nonce replay protection, ERC-1271 smart wallets, and dispute slashing.",
    "Design a multi-agent Kubernetes architecture for autonomous financial risk agents using MCP tools, covering horizontal autoscaling, PostgreSQL channel locking, OpenTelemetry tracing, and runaway retry-loop containment.",
]

rng = random.Random(42)
WORKLOAD = []
for idx in range(96):
    r = rng.random()
    if r < 0.30:
        WORKLOAD.append({
            "id": idx, "cls": "urgent", "wtp_wei": 600_000, "lane": "urgent",
            "tool": "fast_classify", "max_tokens": 20, "prompt": rng.choice(FAST_PROMPTS),
        })
    elif r < 0.65:
        WORKLOAD.append({
            "id": idx, "cls": "standard", "wtp_wei": 180_000, "lane": "standard",
            "tool": "fast_classify", "max_tokens": 64, "prompt": rng.choice(FAST_PROMPTS) + " Give a 2-sentence explanation.",
        })
    else:
        WORKLOAD.append({
            "id": idx, "cls": "economy_heavy", "wtp_wei": 75_000, "lane": "economy",
            "tool": "deep_reason", "max_tokens": 384, "prompt": rng.choice(HEAVY_PROMPTS),
        })

MAX_POSSIBLE_WELFARE = sum(w["wtp_wei"] for w in WORKLOAD) / 1000.0
CONCURRENCY = 32
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}"

POLICIES = [
    ("fifo", "fixed", 0, 2.4),
    ("eip1559", "eip1559", 0, 2.4),
    ("latency_pid", "latency_pid", 0, 2.4),
    ("priority_lanes", "priority_lanes", 10, 2.4),
    ("amm_r24", "amm", 0, 2.4),   # Undersized R_0=24 < C=32 (breaches Prop. 2 bound)
    ("amm_r48", "amm", 0, 4.8),   # Prop. 2 sized R_0=48 (N*=34.1 > 32)
    ("amm_r60", "amm", 0, 6.0),   # TN-09 safe R_0=60 (N*=42.7)
]


async def run_policy(port: int, label: str, pricing_mode: str, max_conc: int, max_cap: float = 2.4) -> dict:
    proxy_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as tmp:
        db_url = f"sqlite:///{Path(tmp) / f'{label}.db'}"
        audit_dir = Path(tmp) / "audits"
        audit_dir.mkdir()
        proc = start_proxy(port, pricing_mode, "per_call", db_url, max_conc=max_conc, max_cap=max_cap)
        try:
            sem = asyncio.Semaphore(CONCURRENCY)
            probe = httpx.AsyncClient(
                timeout=30.0,
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=0),
            )
            clients = [
                EconomicMCPClient(
                    private_key="0x" + hashlib.sha256(f"tn11-{label}-{i}".encode()).hexdigest(),
                    budget_wei=10**15,
                    max_units_per_call=20,
                    audit_log_path=audit_dir / f"w{i}.jsonl",
                )
                for i in range(CONCURRENCY)
            ]
            # Raise httpx timeout to 120s so long 384-token reasoning calls never hit httpx's 5s default!
            for c in clients:
                c._get_http_client().timeout = httpx.Timeout(120.0)

            records = []
            errors = 0

            async def _exec(item: dict):
                nonlocal errors
                wid = item["id"] % CONCURRENCY
                async with sem:
                    # Rational buyer checks live x402 /econ/status spot price before spending
                    st = (await probe.get(f"{proxy_url}/econ/status")).json()
                    if pricing_mode == "priority_lanes":
                        lane_tbl = st.get("priority_lanes", {}).get("lanes", {})
                        quoted = int(lane_tbl.get(item["lane"], {}).get("total_unit_price_wei", st["unit_price_wei"]))
                    else:
                        quoted = int(st["unit_price_wei"])

                    if quoted > item["wtp_wei"]:
                        records.append({
                            "cls": item["cls"], "admitted": False, "sla_met": False,
                            "latency_ms": 0.0, "wtp": item["wtp_wei"] / 1000.0, "price": quoted / 1000.0,
                        })
                        return

                    t0 = time.perf_counter()
                    try:
                        resp, receipt = await clients[wid].call_tool(
                            proxy_url,
                            item["tool"],
                            {"prompt": item["prompt"], "max_tokens": item["max_tokens"]},
                            request_id=item["id"] + 1,
                            priority=item["lane"] if pricing_mode == "priority_lanes" else None,
                        )
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        sla_ok = (lat_ms <= URGENT_SLA_MS) if item["cls"] == "urgent" else True
                        records.append({
                            "cls": item["cls"], "admitted": True, "sla_met": sla_ok,
                            "latency_ms": lat_ms, "wtp": item["wtp_wei"] / 1000.0,
                            "price": receipt.actual_cost / 1000.0,
                            "out_tokens": int((resp.get("result") or {}).get("meta", {}).get("output_tokens", 0)),
                        })
                    except Exception:
                        errors += 1
                        records.append({
                            "cls": item["cls"], "admitted": False, "sla_met": False,
                            "latency_ms": 0.0, "wtp": item["wtp_wei"] / 1000.0, "price": quoted / 1000.0,
                        })

            t_wall = time.perf_counter()
            await asyncio.gather(*(_exec(w) for w in WORKLOAD))
            wall_s = time.perf_counter() - t_wall

            metrics_text = (await probe.get(f"{proxy_url}/metrics")).text
            post_status = (await probe.get(f"{proxy_url}/econ/status")).json()
            await probe.aclose()
            await asyncio.gather(*(c.aclose() for c in clients))

            # Verify every generated audit ledger cryptographically
            audit_total, audit_valid = 0, 0
            for af in audit_dir.glob("*.jsonl"):
                rep = verify_audit_ledger(af)
                audit_total += rep.total_records
                audit_valid += rep.verified_receipts

            urg = [r for r in records if r["cls"] == "urgent"]
            urg_lats = [r["latency_ms"] for r in urg if r["admitted"]]
            urg_sla_pct = 100.0 * sum(1 for r in urg if r["sla_met"]) / max(1, len(urg))
            welfare = sum(r["wtp"] for r in records if r["admitted"] and r["sla_met"])
            welfare_pct = 100.0 * welfare / max(1.0, MAX_POSSIBLE_WELFARE)
            mean_oh_ms = parse_prometheus_hist_mean_ms(metrics_text, "amortia_proxy_overhead_ms")
            mean_up_ms = parse_prometheus_hist_mean_ms(metrics_text, "amortia_proxy_upstream_latency_ms")
            oh_pct = 100.0 * mean_oh_ms / max(1.0, mean_up_ms)
            leaked_amm = float(post_status.get("amm_info", {}).get("in_flight_units", 0.0))

            res = {
                "policy": label,
                "pricing_mode": pricing_mode,
                "wall_s": round(wall_s, 2),
                "admitted_total": sum(1 for r in records if r["admitted"]),
                "shed_total": sum(1 for r in records if not r["admitted"]) - errors,
                "errors": errors,
                "urgent_sla_pct": round(urg_sla_pct, 2),
                "urgent_p50_ms": round(float(np.percentile(urg_lats, 50)), 1) if urg_lats else 0.0,
                "urgent_p95_ms": round(float(np.percentile(urg_lats, 95)), 1) if urg_lats else 0.0,
                "realized_welfare": round(welfare, 1),
                "welfare_pct_of_ideal": round(welfare_pct, 2),
                "proxy_mean_overhead_ms": round(mean_oh_ms, 3),
                "vllm_mean_latency_ms": round(mean_up_ms, 1),
                "proxy_overhead_pct": round(oh_pct, 4),
                "audit_verified": f"{audit_valid}/{audit_total}",
                "post_leaked_amm_slots": leaked_amm,
            }
            print(
                f"[{label:14s}] Urgent SLA: {res['urgent_sla_pct']:5.1f}% | "
                f"Urg p95: {res['urgent_p95_ms']:7.1f}ms | Welfare: {res['welfare_pct_of_ideal']:5.1f}% | "
                f"Proxy OH: {res['proxy_mean_overhead_ms']:.2f}ms ({res['proxy_overhead_pct']:.3f}%) | "
                f"Audit: {res['audit_verified']} | Shed: {res['shed_total']} | Err: {res['errors']}"
            )
            return res
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


policy_results = []
for idx, (lbl, mode, mconc, mcap) in enumerate(POLICIES):
    policy_results.append(await run_policy(PROXY_PORT + idx, lbl, mode, mconc, max_cap=mcap))
"""
    ),
    code_cell(
        """
# Cell 5: Live Streaming SSE (token_asymmetric 4x Output-Weighted) on Real CUDA vLLM
import json, time
from eth_account import Account
from amortia.core.schemas import CumulativeVoucher, MeteredReceipt
from amortia.core.vouchers import encode_payment_header, sign_cumulative_voucher, verify_metered_receipt

PROVIDER_ADDR = Account.from_key(PROVIDER_PK).address
SSE_PORT = PROXY_PORT + 10
SSE_URL = f"http://127.0.0.1:{SSE_PORT}"
sse_proc = start_proxy(SSE_PORT, "amm", "token_asymmetric", "memory", max_conc=0)
sse_summary = {}
try:
    n_streams = 12
    async with httpx.AsyncClient(timeout=120.0) as client:
        st = (await client.get(f"{SSE_URL}/econ/status")).json()
        now = int(time.time())

        async def _run_sse(i: int):
            pk = "0x" + hashlib.sha256(f"tn11-sse-{i}".encode()).hexdigest()
            addr = Account.from_key(pk).address
            v = sign_cumulative_voucher(
                CumulativeVoucher(
                    client=addr, provider=PROVIDER_ADDR, channel_id=1,
                    cumulative_authorized=BASE_PRICE_WEI * 100,
                    max_call_cost=BASE_PRICE_WEI * 50,
                    nonce=1, expiry=now + 600,
                ),
                pk, 31337, DUMMY_CONTRACT,
            )
            t0 = time.perf_counter()
            ttfb_ms, receipt_ok, actual_cost, out_tok = 0.0, False, 0, 0
            async with client.stream(
                "POST", f"{SSE_URL}/a2a",
                json={"jsonrpc": "2.0", "id": f"sse-{i}", "method": "tasks/sendSubscribe",
                      "params": {"prompt": "Give 4 concise bullets on why off-chain batching beats per-call L2 gas.", "max_tokens": 96}},
                headers={"Accept": "text/event-stream", "X-PAYMENT": encode_payment_header(v)},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if not ttfb_ms and line.startswith("data:"):
                        ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    if line.startswith("data:") and "output_hash" in line:
                        obj = json.loads(line[5:].strip())
                        rec = MeteredReceipt(
                            request_id=str(obj["request_id"]), client=obj["client"],
                            provider=obj["provider"], actual_cost=int(obj["actual_cost"]),
                            completed_at=int(obj["completed_at"]), output_hash=obj["output_hash"],
                            signature=obj["signature"],
                        )
                        verify_metered_receipt(rec, expected_provider=PROVIDER_ADDR)
                        receipt_ok = True
                        actual_cost = rec.actual_cost
                        out_tok = int(obj.get("output_tokens", 0))
            return {"ttfb_ms": ttfb_ms, "total_ms": (time.perf_counter() - t0) * 1000.0, "receipt_ok": receipt_ok, "actual_cost": actual_cost, "out_tokens": out_tok}

        sse_rows = await asyncio.gather(*(_run_sse(i) for i in range(n_streams)))
        post_sse = (await client.get(f"{SSE_URL}/econ/status")).json()
        sse_summary = {
            "n_streams": n_streams,
            "verified_trailers": sum(1 for r in sse_rows if r["receipt_ok"]),
            "p50_ttfb_ms": round(float(np.percentile([r["ttfb_ms"] for r in sse_rows], 50)), 1),
            "p50_total_ms": round(float(np.percentile([r["total_ms"] for r in sse_rows], 50)), 1),
            "avg_output_tokens": round(float(np.mean([r["out_tokens"] for r in sse_rows])), 1),
            "post_leaked_amm_slots": float(post_sse["amm_info"]["in_flight_units"]),
        }
        print("Live vLLM SSE (token_asymmetric + AMM):", json.dumps(sse_summary, indent=2))
finally:
    sse_proc.terminate()
    sse_proc.wait(timeout=5)
"""
    ),
    code_cell(
        """
# Cell 6: Plot Results, Save tn11_results.json & Clean Up GPU Processes
import json
import matplotlib.pyplot as plt

results = {
    "meta": {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "compute_capability": f"sm_{cc_major}{cc_minor}",
        "model_id": MODEL_ID,
        "quantization": QUANT,
        "amortia_version": amortia.__version__,
        "ecc_backend": ecc_backend,
        "calm_fast_ms": round(calm_fast_ms, 1),
        "calm_heavy_ms": round(calm_heavy_ms, 1),
        "urgent_sla_ms": URGENT_SLA_MS,
        "concurrency": CONCURRENCY,
        "workload_requests": len(WORKLOAD),
    },
    "live_vllm_policies": policy_results,
    "live_vllm_sse_token_asymmetric": sse_summary,
}
Path("tn11_results.json").write_text(json.dumps(results, indent=2) + chr(10))
print("Saved tn11_results.json!")

# Plot dark publication preview right inside Colab
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
fig.patch.set_facecolor("#070B16")
names = [r["policy"] for r in policy_results]
colors = ["#64748B", "#F59E0B", "#A78BFA", "#38BDF8", "#FB7185", "#10B981", "#34D399"][:len(names)]

ax1.set_facecolor("#0F172A")
bars1 = ax1.bar(names, [r["urgent_sla_pct"] for r in policy_results], color=colors)
for b, r in zip(bars1, policy_results):
    ax1.text(b.get_x() + b.get_width()/2, r["urgent_sla_pct"] + 2, f"{r['urgent_sla_pct']:.1f}%", ha="center", fontweight="bold", fontsize=9)
ax1.set_ylim(0, 115)
ax1.set_ylabel("Urgent Requests Meeting SLA (%)")
ax1.set_title(f"A. Live vLLM Urgent SLA Goodput ({MODEL_ID.split('/')[-1]})")
ax1.grid(axis="y", alpha=0.25)

ax2.set_facecolor("#0F172A")
bars2 = ax2.bar(names, [r["urgent_p95_ms"] for r in policy_results], color=colors)
for b, r in zip(bars2, policy_results):
    ax2.text(b.get_x() + b.get_width()/2, r["urgent_p95_ms"] * 1.03, f"{r['urgent_p95_ms']:.0f}ms", ha="center", fontweight="bold", fontsize=9)
ax2.axhline(URGENT_SLA_MS, color="#F43F5E", linestyle="--", lw=1.5, label=f"Urgent SLA ({URGENT_SLA_MS:.0f} ms)")
ax2.set_ylabel("Urgent p95 End-to-End Latency (ms)")
ax2.set_title(f"B. Live vLLM Urgent Tail Latency (GPU: {gpu_name})")
ax2.legend()
ax2.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig("tn11_live_vllm_preview.png", facecolor="#070B16", dpi=180)
plt.show()

# Clean up background servers to free VRAM
adapter_proc.terminate()
vllm_proc.terminate()

try:
    from google.colab import files
    files.download("tn11_results.json")
except Exception:
    print("Download tn11_results.json from the Colab file browser on the left.")
"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
    },
    "cells": CELLS,
}

OUT_NB.write_text(json.dumps(notebook, indent=2) + "\n")
print(f"Wrote & syntax-validated {OUT_NB} ({OUT_NB.stat().st_size} bytes, {len(CELLS)} cells)")
