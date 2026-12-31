"""Every threshold and limit lives here, so a reviewer can see and change the rules in one place."""
import os

# ---- LLM ---------------------------------------------------------------
MODEL = os.getenv("BASIRA_MODEL", "openai/gpt-oss-120b")
LLM_MAX_CALLS_PER_RUN = 12
LLM_MAX_ATTEMPTS = 2
# USD per 1M tokens, used only for the cost estimate. Update from https://groq.com/pricing
PRICE_IN, PRICE_OUT = 0.15, 0.60

# ---- workflow loops ----------------------------------------------------
MAX_RECHECKS = 2     # critic -> planner
MAX_REPAIRS = 3      # verifier -> builder
TOOL_ATTEMPTS = 3    # SQL retries with exponential backoff

# ---- audit rules -------------------------------------------------------
VALUE_TOLERANCE = 0.01        # shown number may differ from the data by 1%
TREND_THRESHOLD = 0.05        # below 5% fitted change we say "no clear trend"
MIN_SAMPLE = 30               # smallest group we allow a claim about
SKEW_RATIO = 1.5              # mean / median above this means the mean misleads
MAX_PIE_SLICES = 6
PENALTY = {"critical": 60, "major": 35, "minor": 10}

# ---- input limits ------------------------------------------------------
MAX_ROWS = 1_000_000
MAX_CHARTS = 30
MAX_TEXT = 300

# ---- access control ----------------------------------------------------
ROLES = {
    "viewer": {"read"},
    "analyst": {"read", "audit"},
    "publisher": {"read", "audit", "approve"},
}
