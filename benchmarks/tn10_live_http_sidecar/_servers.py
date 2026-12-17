# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Julius Lhamo Landes (Amortia)
"""Standalone uvicorn server entrypoints for TN-10 multi-process TCP/HTTP sidecar benchmarks."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

PROVIDER_PK = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
DUMMY_CONTRACT = "0x5FbDB2315678afecb367f032d93F642f64180aa3"


def build_upstream_app() -> FastAPI:
    app = FastAPI(title="TN-10 Unmodified Upstream MCP/A2A Server")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/mcp")
    async def mcp(payload: dict[str, Any]) -> dict[str, Any]:
        params = payload.get("params") or {}
        args = params.get("arguments") or {}
        delay_ms = float(args.get("delay_ms", 0.0))
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        return {
            "jsonrpc": "2.0",
            "id": payload.get("id", "0"),
            "result": {
                "content": [{"type": "text", "text": f"ok:{args.get('seq', 0)}"}],
                "meta": {"input_tokens": 250, "output_tokens": 120},
            },
        }

    @app.post("/a2a")
    async def a2a_stream(payload: dict[str, Any]) -> StreamingResponse:
        params = payload.get("params") or {}
        chunks = int(params.get("chunks", 5))
        chunk_delay_ms = float(params.get("chunk_delay_ms", 10.0))

        async def _gen():
            for idx in range(chunks):
                if chunk_delay_ms > 0:
                    await asyncio.sleep(chunk_delay_ms / 1000.0)
                if idx == chunks - 1:
                    yield (
                        f'data: {{"delta":"chunk-{idx}","usage":{{"output_tokens":{chunks * 12}}}}}\n\n'
                    ).encode()
                else:
                    yield f'data: {{"delta":"chunk-{idx}"}}\n\n'.encode()

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app


def run_upstream(port: int) -> None:
    uvicorn.run(
        build_upstream_app(),
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )


def run_proxy(
    port: int,
    upstream_url: str,
    pricing_mode: str,
    storage_url: str,
    max_capacity: float,
    base_price_wei: int,
) -> None:
    from amortia.proxy.app import EconProxyState, create_proxy_app

    state = EconProxyState(
        upstream_url=upstream_url,
        provider_private_key=PROVIDER_PK,
        settlement_contract=DUMMY_CONTRACT,
        chain_id=31337,
        pricing_mode=pricing_mode,  # type: ignore[arg-type]
        initial_unit_price_wei=base_price_wei,
        max_capacity=max_capacity,
        metering_mode="per_call",
        storage_url=None if storage_url == "memory" else storage_url,
    )
    app = create_proxy_app(state)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "upstream":
        run_upstream(int(sys.argv[2]))
    elif role == "proxy":
        run_proxy(
            port=int(sys.argv[2]),
            upstream_url=sys.argv[3],
            pricing_mode=sys.argv[4],
            storage_url=sys.argv[5],
            max_capacity=float(sys.argv[6]),
            base_price_wei=int(sys.argv[7]),
        )
    else:
        raise SystemExit(f"Unknown role: {role}")
