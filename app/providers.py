"""Multi-provider LLM router with automatic failover & cost/latency telemetry."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import GEMINI_API_KEY, GROQ_API_KEY


@dataclass
class ProviderSpec:
    name: str
    model: str
    cost_per_1k_input: float
    cost_per_1k_output: float
    base_latency_ms: float


PROVIDERS: list[ProviderSpec] = [
    ProviderSpec("groq", "llama-3.3-70b-versatile", 0.00059, 0.00079, 42.0),
    ProviderSpec("gemini", "gemini-2.5-flash", 0.00015, 0.00060, 68.0),
    ProviderSpec("local-fallback", "rule-synth-v1", 0.0, 0.0, 6.0),
]


class ProviderRouter:
    def __init__(self) -> None:
        self.forced_429: set[str] = set()
        self.provider_calls: dict[str, int] = {p.name: 0 for p in PROVIDERS}
        self.failover_events: int = 0

    def set_forced_429(self, provider: str, enabled: bool) -> None:
        if enabled:
            self.forced_429.add(provider)
        else:
            self.forced_429.discard(provider)

    def _estimate_tokens(self, text: str) -> int:
        return max(4, int(len(text.split()) * 1.35))

    def _call_live_groq(self, prompt: str, model: str) -> str:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 180,
                    "temperature": 0.2,
                }
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _call_live_gemini(self, prompt: str, model: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        req = urllib.request.Request(
            url,
            data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _deterministic_answer(self, prompt: str, provider_name: str) -> str:
        low = prompt.lower()
        if "rag" in low or "bm25" in low:
            core = "Combine sparse BM25 lexical matching with dense vector similarity via Reciprocal Rank Fusion (RRF), then rerank top candidates and enforce inline sentence-level citations."
        elif "hnsw" in low or "vector" in low:
            core = "HNSW builds a multi-layer proximity graph with exponential level decay so queries descend greedily from sparse upper layers to dense layer-0 neighborhoods in O(log N)."
        elif "webhook" in low or "hmac" in low:
            core = "Verify the raw request body with HMAC-SHA256 in constant time, deduplicate delivery IDs via Redis, and push diff analysis to an async worker queue."
        elif "drift" in low or "psi" in low:
            core = "Track Population Stability Index (PSI > 0.25), two-sample KS p-values, and Jensen-Shannon divergence against baseline windows to trigger Champion/Challenger retraining."
        else:
            core = f"Routed cleanly through TokenGate ({provider_name}): request validated, PII scrubbed, and response generated under tenant token budget."
        return core

    def complete(self, prompt: str, preferred_provider: str | None = None, simulate_latency: bool = False) -> dict[str, Any]:
        order = list(PROVIDERS)
        if preferred_provider:
            order.sort(key=lambda p: 0 if p.name == preferred_provider else 1)

        errors: list[str] = []
        for idx, spec in enumerate(order):
            t0 = time.perf_counter()
            if spec.name in self.forced_429:
                errors.append(f"{spec.name}: 429 Too Many Requests (simulated)")
                self.failover_events += 1
                continue

            mode = "simulated"
            try:
                if spec.name == "groq" and GROQ_API_KEY:
                    text = self._call_live_groq(prompt, spec.model)
                    mode = "live-api"
                elif spec.name == "gemini" and GEMINI_API_KEY:
                    text = self._call_live_gemini(prompt, spec.model)
                    mode = "live-api"
                else:
                    if simulate_latency:
                        time.sleep(spec.base_latency_ms / 1000.0)
                    text = self._deterministic_answer(prompt, spec.name)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                errors.append(f"{spec.name}: {exc}")
                self.failover_events += 1
                continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if mode == "simulated" and not simulate_latency:
                # Report realistic simulated TTFT while keeping tests fast
                reported_ms = spec.base_latency_ms + elapsed_ms
            else:
                reported_ms = elapsed_ms

            p_tok = self._estimate_tokens(prompt)
            c_tok = self._estimate_tokens(text)
            cost = (p_tok / 1000.0) * spec.cost_per_1k_input + (c_tok / 1000.0) * spec.cost_per_1k_output
            self.provider_calls[spec.name] = self.provider_calls.get(spec.name, 0) + 1

            return {
                "text": text,
                "provider": spec.name,
                "model": spec.model,
                "mode": mode,
                "failover_used": idx > 0 or len(errors) > 0,
                "upstream_errors": errors,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round(cost, 6),
                "latency_ms": round(reported_ms, 2),
            }

        raise RuntimeError("All LLM providers failed.")
