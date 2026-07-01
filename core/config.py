"""
core/config.py
─────────────────────────────────────────────────────────────────
Loads API keys from a .env file (via python-dotenv) so no secrets
live in source code. Every example imports GROQ_API_KEY from here
instead of hardcoding it.

Setup:
    cp .env.example .env
    # then edit .env and fill in your real keys
"""

import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Copy .env.example to .env and fill in your key "
        "(get one at console.groq.com/keys)."
    )
