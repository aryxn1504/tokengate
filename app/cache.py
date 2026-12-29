"""Deterministic semantic cosine cache using hashed word + character n-gram embeddings."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

EMBED_DIM = 256
_STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or", "with", "how", "what", "why", "do", "does", "can", "you", "me", "my", "please", "explain"}


def embed_text(text: str) -> np.ndarray:
    """Fast, dependency-free normalized semantic bag-of-ngrams embedding."""
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [t for t in cleaned.split() if t and t not in _STOPWORDS]
    if not tokens:
        tokens = cleaned.split() or ["empty"]

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.6))
    for i in range(len(tokens) - 1):
        features.append((f"bg:{tokens[i]}_{tokens[i+1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % EMBED_DIM
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


@dataclass
class CacheEntry:
    prompt: str
    embedding: np.ndarray
    response_text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    created_at: float


class SemanticCache:
    def __init__(self, threshold: float = 0.84, ttl_seconds: int = 3600, max_entries: int = 512) -> None:
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.entries: list[CacheEntry] = []
        self.hits = 0
        self.misses = 0
        self.total_saved_usd = 0.0

    def clear(self) -> None:
        self.entries.clear()
        self.hits = 0
        self.misses = 0
        self.total_saved_usd = 0.0

    def _evict_expired(self, now: float) -> None:
        self.entries = [e for e in self.entries if (now - e.created_at) <= self.ttl_seconds]

    def lookup(self, prompt: str) -> tuple[CacheEntry | None, float]:
        now = time.time()
        self._evict_expired(now)
        if not self.entries:
            self.misses += 1
            return None, 0.0

        q_vec = embed_text(prompt)
        best_entry: CacheEntry | None = None
        best_sim = -1.0
        for e in self.entries:
            sim = float(np.dot(q_vec, e.embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = e

        if best_entry is not None and best_sim >= self.threshold:
            self.hits += 1
            self.total_saved_usd += best_entry.cost_usd
            return best_entry, round(best_sim, 4)

        self.misses += 1
        return None, round(max(0.0, best_sim), 4)

    def store(
        self,
        prompt: str,
        response_text: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        if len(self.entries) >= self.max_entries:
            self.entries.pop(0)
        self.entries.append(
            CacheEntry(
                prompt=prompt,
                embedding=embed_text(prompt),
                response_text=response_text,
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                created_at=time.time(),
            )
        )

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round((self.hits / total) * 100.0, 1) if total else 0.0,
            "saved_usd": round(self.total_saved_usd, 6),
            "threshold": self.threshold,
        }
