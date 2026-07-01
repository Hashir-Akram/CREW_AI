"""
groq_patch.py
─────────────────────────────────────────────────────────────────
Shared fix module — import this BEFORE importing crewai in every
example file. It solves two known issues when using Groq through
CrewAI's LiteLLM integration:

1. cache_breakpoint bug:
   CrewAI injects a 'cache_breakpoint' field into system messages
   for prompt-caching support. Groq's API rejects this field with
   a BadRequestError. We strip it from every outgoing request.

2. Rate limiting on Groq's free tier:
   Free tier TPM (tokens-per-minute) limits are tight. We add
   automatic retry with exponential backoff on RateLimitError.

Usage:
    from groq_patch import apply_patch
    apply_patch()

    from crewai import Agent, Task, Crew, Process   # import AFTER patch
"""

import time
import litellm
import litellm.main as litellm_main
from litellm import RateLimitError

_PATCHED_FLAG = "_groq_patch_applied"


def apply_patch(max_retries: int = 5):
    """Apply the cache_breakpoint fix + retry logic exactly once."""

    if getattr(litellm_main, _PATCHED_FLAG, False):
        # Already patched in this process — do nothing (prevents recursion)
        return

    true_original_completion = litellm_main.completion

    def _strip_cache_breakpoint(kwargs):
        if "messages" in kwargs:
            for msg in kwargs["messages"]:
                if isinstance(msg, dict):
                    msg.pop("cache_breakpoint", None)
                if isinstance(msg.get("content"), list):
                    for block in msg["content"]:
                        if isinstance(block, dict):
                            block.pop("cache_breakpoint", None)
        kwargs.pop("cache_breakpoint", None)

    def patched_completion(*args, **kwargs):
        _strip_cache_breakpoint(kwargs)
        for attempt in range(max_retries):
            try:
                return true_original_completion(*args, **kwargs)
            except RateLimitError:
                wait_time = 2 ** attempt
                print(f"⏳ Rate limited. Retrying in {wait_time}s... "
                      f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        raise RateLimitError("Max retries exceeded")

    litellm.completion = patched_completion
    litellm_main.completion = patched_completion
    litellm.drop_params = True

    setattr(litellm_main, _PATCHED_FLAG, True)
    print("✅ Groq/LiteLLM patch applied (cache_breakpoint fix + retry logic)")
