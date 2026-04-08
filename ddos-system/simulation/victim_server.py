"""
Victim Server — lightweight FastAPI server that acts as the DDoS target.

Endpoints simulate realistic workloads (CPU-bound hash, DB-like delay,
file-like I/O) so that attack traffic visibly increases server load.

Usage:
    python victim_server.py [--host 127.0.0.1] [--port 8888] [--log-file victim.log]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import os
import random
import string
import time
from datetime import datetime

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
import uvicorn

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("victim")
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Metrics (simple in-memory counters)
# ---------------------------------------------------------------------------
_metrics: dict = {
    "total_requests": 0,
    "requests_per_second": 0.0,
    "start_time": None,
    "last_reset": None,
    "window_count": 0,
}

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="DDoS Victim Server", version="1.0.0")


@app.on_event("startup")
async def _startup() -> None:
    _metrics["start_time"] = time.time()
    _metrics["last_reset"] = time.time()
    logger.info("Victim server started at %s", datetime.utcnow().isoformat())


# ---------- Middleware: count every request ----------
@app.middleware("http")
async def _count_requests(request: Request, call_next):
    _metrics["total_requests"] += 1
    _metrics["window_count"] += 1

    now = time.time()
    elapsed = now - _metrics["last_reset"]
    if elapsed >= 1.0:
        _metrics["requests_per_second"] = _metrics["window_count"] / elapsed
        _metrics["window_count"] = 0
        _metrics["last_reset"] = now

    response = await call_next(request)
    return response


# ---------- Endpoints ----------

@app.get("/")
async def index():
    """Simple landing page."""
    return {"status": "running", "service": "victim-server"}


@app.get("/health")
async def health():
    """Health check with live metrics."""
    uptime = time.time() - _metrics["start_time"] if _metrics["start_time"] else 0
    return {
        "status": "healthy",
        "uptime_seconds": round(uptime, 1),
        "total_requests": _metrics["total_requests"],
        "requests_per_second": round(_metrics["requests_per_second"], 1),
    }


@app.get("/api/data")
async def data_endpoint():
    """Simulate a lightweight data response."""
    payload = {
        "id": random.randint(1, 100_000),
        "timestamp": datetime.utcnow().isoformat(),
        "value": random.random(),
    }
    return payload


@app.get("/api/compute")
async def compute_endpoint():
    """CPU-bound: hash a random payload multiple times."""
    blob = "".join(random.choices(string.ascii_letters, k=256)).encode()
    digest = blob
    for _ in range(200):
        digest = hashlib.sha256(digest).digest()
    return {"hash": digest.hex()}


@app.get("/api/slow")
async def slow_endpoint():
    """Simulate a slow DB / IO-bound call."""
    delay = random.uniform(0.05, 0.3)
    await asyncio.sleep(delay)
    return {"waited_ms": round(delay * 1000, 1)}


@app.post("/api/submit")
async def submit_endpoint(request: Request):
    """Simulate data ingestion (reads body, does some work)."""
    body = await request.body()
    digest = hashlib.md5(body).hexdigest()
    return {"received_bytes": len(body), "md5": digest}


@app.get("/api/search")
async def search_endpoint(q: str = "test"):
    """Simulate a search query with mixed CPU + IO."""
    await asyncio.sleep(random.uniform(0.01, 0.1))
    results = [
        {"id": i, "score": random.random(), "snippet": q * random.randint(1, 5)}
        for i in range(random.randint(1, 20))
    ]
    return {"query": q, "count": len(results), "results": results}


@app.get("/metrics")
async def metrics_endpoint():
    """Expose raw metrics for monitoring."""
    return _metrics


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DDoS Victim Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=8888, help="Listen port")
    parser.add_argument("--log-file", default=None, help="Log file path")
    args = parser.parse_args()

    if args.log_file:
        fh = logging.FileHandler(args.log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(ch)

    logger.info("Starting victim server on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
