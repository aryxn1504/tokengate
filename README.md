# TokenGate — LLM Gateway with Semantic Caching & Failover

![TokenGate Demo](assets/demo.gif)

An **OpenAI-compatible (`/v1/chat/completions`) Python + FastAPI LLM gateway** featuring **semantic cosine caching**, **prompt-injection & PII redaction guardrails**, **per-tenant sliding-window RPM & token budgets**, and **automatic provider failover (`groq` → `gemini` → `local-fallback`)**.

## Architecture

- **`app/cache.py`:** Deterministic normalized hashed n-gram embeddings (`256-dim`) with cosine similarity thresholding (`0.84`), TTL eviction, and `$` cost savings tracking.
- **`app/guardrails.py`:** Regex-based prompt-injection / jailbreak / exfiltration detection + automatic API key, email, and phone PII redaction.
- **`app/providers.py`:** Multi-provider router calling live Groq/Gemini APIs when keys are configured, with deterministic simulation + `429` chaos injection for offline testing.
- **`app/limiter.py`:** Per-tenant 60-second sliding-window RPM limiter and token budget enforcement.
- **`app/benchmark.py`:** 100-prompt replay benchmark comparing direct upstream calls vs. TokenGate.

## Measured 100-Prompt Replay Benchmark

- **Semantic Cache Hit Rate:** `87.8%` (`79` hits / `11` misses, `10` blocked before upstream)
- **Estimated Cost Saved:** `87.6%` (`$0.00245` baseline → `$0.00030` gateway)
- **p95 Latency Drop:** `68.02 ms` → `42.01 ms`
- **429 Failover Success Rate:** `100.0%` (simulated Groq `429` automatically routed to Gemini)
- **Prompt Injections Blocked:** `10 / 10` (`400 Bad Request` before reaching any LLM)

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8005
```

```bash
pytest -v
python -m app.benchmark
```
