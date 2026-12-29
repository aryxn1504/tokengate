"""FastAPI OpenAI-compatible LLM Gateway with semantic caching, guardrails, rate limits, and failover."""

from __future__ import annotations

import time
import uuid
from collections import deque
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .benchmark import run_replay_benchmark
from .cache import SemanticCache
from .config import CACHE_SIM_THRESHOLD, CACHE_TTL_SECONDS, DEFAULT_RPM_LIMIT, DEFAULT_TOKEN_BUDGET, FRONTEND_PATH
from .guardrails import inspect_prompt
from .limiter import TenantLimiter
from .providers import ProviderRouter

app = FastAPI(
    title="TokenGate — LLM Gateway & Semantic Cache",
    description="OpenAI-compatible LLM proxy with semantic cosine caching, prompt-injection/PII guardrails, per-tenant token budgets, and automatic 429 failover.",
    version="1.0.0",
)

cache = SemanticCache(threshold=CACHE_SIM_THRESHOLD, ttl_seconds=CACHE_TTL_SECONDS)
router = ProviderRouter()
limiter = TenantLimiter(rpm_limit=DEFAULT_RPM_LIMIT, token_budget=DEFAULT_TOKEN_BUDGET)
recent_traces: deque[dict[str, Any]] = deque(maxlen=25)
guardrail_blocks = 0


class ChatMessage(BaseModel):
    role: str = "user"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    bypass_cache: bool = False
    simulate_groq_429: bool = False


class ChaosToggleRequest(BaseModel):
    provider: str = "groq"
    force_429: bool


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>TokenGate API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "cache": cache.stats(),
        "forced_429": sorted(router.forced_429),
    }


@app.get("/api/metrics")
def metrics(x_tenant_id: str = Header(default="demo-tenant")) -> dict[str, Any]:
    return {
        "cache": cache.stats(),
        "provider_calls": router.provider_calls,
        "failover_events": router.failover_events,
        "guardrail_blocks": guardrail_blocks,
        "forced_429": sorted(router.forced_429),
        "tenant": limiter.tenant_usage(x_tenant_id),
        "recent_traces": list(recent_traces),
    }


@app.post("/api/simulate-429")
def toggle_429(req: ChaosToggleRequest) -> dict[str, Any]:
    router.set_forced_429(req.provider, req.force_429)
    return {"forced_429": sorted(router.forced_429)}


@app.post("/api/cache/clear")
def clear_cache() -> dict[str, str]:
    cache.clear()
    recent_traces.clear()
    return {"status": "cleared"}


@app.post("/api/replay-benchmark")
def replay_benchmark() -> dict[str, Any]:
    return run_replay_benchmark(100)


@app.post("/v1/chat/completions")
def chat_completions(
    req: ChatCompletionRequest,
    x_tenant_id: str = Header(default="demo-tenant"),
) -> dict[str, Any]:
    global guardrail_blocks
    t0 = time.perf_counter()

    ok, remaining_rpm = limiter.check_and_consume_rpm(x_tenant_id)
    if not ok:
        raise HTTPException(status_code=429, detail="Tenant RPM or token budget exceeded.")

    user_prompt = "\n".join(m.content for m in req.messages if m.role == "user") or req.messages[-1].content
    guard = inspect_prompt(user_prompt)
    if not guard.allowed:
        guardrail_blocks += 1
        recent_traces.appendleft(
            {
                "prompt": user_prompt[:64],
                "status": "BLOCKED",
                "provider": "guardrail",
                "similarity": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cost_usd": 0.0,
                "rules": guard.matched_rules,
            }
        )
        raise HTTPException(
            status_code=400,
            detail={"error": "Prompt blocked by guardrail", "matched_rules": guard.matched_rules, "risk_score": guard.risk_score},
        )

    clean_prompt = guard.redacted_text
    if not req.bypass_cache:
        hit, sim = cache.lookup(clean_prompt)
        if hit is not None:
            gw_ms = round((time.perf_counter() - t0) * 1000.0 + 1.1, 2)
            recent_traces.appendleft(
                {
                    "prompt": clean_prompt[:64],
                    "status": "CACHE_HIT",
                    "provider": f"cache({hit.provider})",
                    "similarity": sim,
                    "latency_ms": gw_ms,
                    "cost_usd": 0.0,
                    "saved_usd": hit.cost_usd,
                }
            )
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": hit.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": hit.response_text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "tokengate": {
                    "cache_hit": True,
                    "similarity": sim,
                    "provider": hit.provider,
                    "failover_used": False,
                    "cost_usd": 0.0,
                    "saved_usd": hit.cost_usd,
                    "latency_ms": gw_ms,
                    "pii_redactions": guard.pii_redactions,
                    "remaining_rpm": remaining_rpm,
                },
            }
    else:
        sim = 0.0

    prev_forced = "groq" in router.forced_429
    if req.simulate_groq_429:
        router.set_forced_429("groq", True)
    try:
        res = router.complete(clean_prompt)
    finally:
        if req.simulate_groq_429 and not prev_forced:
            router.set_forced_429("groq", False)

    limiter.record_tokens(x_tenant_id, res["prompt_tokens"] + res["completion_tokens"])
    cache.store(
        clean_prompt,
        res["text"],
        res["provider"],
        res["model"],
        res["prompt_tokens"],
        res["completion_tokens"],
        res["cost_usd"],
    )

    recent_traces.appendleft(
        {
            "prompt": clean_prompt[:64],
            "status": "FAILOVER" if res["failover_used"] else "MISS",
            "provider": res["provider"],
            "similarity": sim,
            "latency_ms": res["latency_ms"],
            "cost_usd": res["cost_usd"],
            "saved_usd": 0.0,
        }
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "model": res["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
        },
        "tokengate": {
            "cache_hit": False,
            "similarity": sim,
            "provider": res["provider"],
            "mode": res["mode"],
            "failover_used": res["failover_used"],
            "upstream_errors": res["upstream_errors"],
            "cost_usd": res["cost_usd"],
            "saved_usd": 0.0,
            "latency_ms": res["latency_ms"],
            "pii_redactions": guard.pii_redactions,
            "remaining_rpm": remaining_rpm,
        },
    }
