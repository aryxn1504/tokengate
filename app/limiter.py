"""Per-tenant sliding-window RPM rate limiter and token budget tracker."""

from __future__ import annotations

import time
from collections import defaultdict, deque


class TenantLimiter:
    def __init__(self, rpm_limit: int = 60, token_budget: int = 50000) -> None:
        self.rpm_limit = rpm_limit
        self.token_budget = token_budget
        self._windows: dict[str, deque[float]] = defaultdict(deque)
        self._tokens_used: dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        self._windows.clear()
        self._tokens_used.clear()

    def check_and_consume_rpm(self, tenant: str) -> tuple[bool, int]:
        now = time.time()
        q = self._windows[tenant]
        while q and (now - q[0]) > 60.0:
            q.popleft()
        if len(q) >= self.rpm_limit:
            return False, 0
        if self._tokens_used[tenant] >= self.token_budget:
            return False, 0
        q.append(now)
        return True, self.rpm_limit - len(q)

    def record_tokens(self, tenant: str, tokens: int) -> int:
        self._tokens_used[tenant] += max(0, tokens)
        return max(0, self.token_budget - self._tokens_used[tenant])

    def tenant_usage(self, tenant: str) -> dict[str, int]:
        return {
            "rpm_used": len(self._windows[tenant]),
            "rpm_limit": self.rpm_limit,
            "tokens_used": self._tokens_used[tenant],
            "token_budget": self.token_budget,
        }
