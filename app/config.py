import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

CACHE_SIM_THRESHOLD = float(os.getenv("TOKENGATE_CACHE_THRESHOLD", "0.84"))
CACHE_TTL_SECONDS = int(os.getenv("TOKENGATE_CACHE_TTL", "3600"))
DEFAULT_RPM_LIMIT = int(os.getenv("TOKENGATE_RPM_LIMIT", "60"))
DEFAULT_TOKEN_BUDGET = int(os.getenv("TOKENGATE_TOKEN_BUDGET", "50000"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
