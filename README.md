# CrewAI + Groq — Local Examples

A set of standalone, runnable `.py` files demonstrating CrewAI concepts
using Groq as the LLM provider (free tier compatible). Built for **local
execution** — no Jupyter event-loop workarounds needed.

## Project structure

```
CREAI/
├── core/                    # Shared code imported by every example
│   ├── config.py            # Loads API keys from .env
│   └── groq_patch.py        # Groq/LiteLLM compatibility patch
├── examples/                # Numbered, runnable demo scripts
│   ├── 01_basic_sequential.py
│   ├── 02_with_tools.py
│   ├── 03_hierarchical.py
│   ├── 04_structured_output.py
│   ├── 05_custom_tool.py
│   ├── 06_human_in_the_loop.py
│   ├── 07_sql_database_tool.py
│   └── 08_nl2sql_framework_tool.py
├── db/                       # SQLite demo database + its setup script
│   ├── setup_database.py
│   └── sales.db
├── legacy/                   # Superseded scripts, kept for reference only
│   └── crew.py
├── .env.example               # Template for your API keys (copy to .env)
├── .env                        # Your real keys — gitignored, never committed
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Set up your API keys
cp .env.example .env
# then edit .env and fill in your real GROQ_API_KEY / SERPER_API_KEY
```

## API Keys

All examples load keys from a `.env` file at the project root via
`core/config.py` (using `python-dotenv`) — nothing is hardcoded in the
example scripts. `.env` is gitignored, so your real keys never get
committed.

```
# .env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx      # console.groq.com/keys
SERPER_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx        # serper.dev (2,500 free/mo)
```

> **Note:** this repo previously had real API keys committed directly in
> the example files. If you're reusing those keys, rotate them at
> console.groq.com/keys and serper.dev — treat them as compromised.

## Files

| File | Concept | Needs Serper key? |
|---|---|---|
| `core/groq_patch.py` | Shared fix module — imported by every example | No |
| `core/config.py` | Loads keys from `.env` — imported by every example | No |
| `examples/01_basic_sequential.py` | 2 agents, sequential process, `context=[task]` | No |
| `examples/02_with_tools.py` | Agent with a web search tool (`SerperDevTool`) | Yes |
| `examples/03_hierarchical.py` | Manager agent delegates to workers | Yes |
| `examples/04_structured_output.py` | Pydantic-validated task output | No |
| `examples/05_custom_tool.py` | Build your own tool from scratch | No |
| `examples/06_human_in_the_loop.py` | Pause for human review mid-crew | No |
| `examples/07_sql_database_tool.py` | Custom tool backed by a real SQLite DB | No |
| `examples/08_nl2sql_framework_tool.py` | CrewAI's built-in `NL2SQLTool` | No |

## Run any example

Run from the project root so the `core` and `db` packages resolve:

```bash
python db/setup_database.py           # once, before running 07 or 08

python examples/01_basic_sequential.py
python examples/02_with_tools.py
python examples/03_hierarchical.py
python examples/04_structured_output.py
python examples/05_custom_tool.py
python examples/06_human_in_the_loop.py
python examples/07_sql_database_tool.py
python examples/08_nl2sql_framework_tool.py
```

## Why `core/groq_patch.py` exists

Groq (via LiteLLM) has two known friction points with recent CrewAI
versions:

1. **`cache_breakpoint` unsupported** — CrewAI injects this field for
   prompt-caching support, which OpenAI/Anthropic support but Groq
   rejects with a `BadRequestError`. The patch strips it from every
   outgoing request.

2. **Free-tier rate limits** — Groq's free tier TPM limits are tight
   (6,000–20,000 tokens/minute depending on model). The patch adds
   automatic retry with exponential backoff on `RateLimitError`.

Import `core.groq_patch.apply_patch()` **before** importing `crewai` in
any new file you write, exactly as shown in the examples.

## Why no thread/asyncio workarounds here

Jupyter/Colab notebooks have a pre-existing event loop running at all
times, which conflicts with CrewAI's newer async-aware `kickoff()`
internals (`RuntimeError: no running event loop` / agent execution
errors). A plain local `.py` script run via `python script.py` has
**no pre-existing event loop**, so `crew.kickoff()` works directly —
no threading wrapper required.

## Model & token notes

All examples default to `groq/llama-3.1-8b-instant`:
- Higher free-tier TPM limit than `llama-3.3-70b-versatile`
- Fast inference, good enough quality for these demos

Swap the model string in any file to use a different Groq model if
you have a paid tier:

```python
LLM_MODEL = LLM(
    model="groq/llama-3.3-70b-versatile",  # higher quality, lower free TPM limit
    ...
)
```

## Troubleshooting

| Error | Fix |
|---|---|
| `RuntimeError: GROQ_API_KEY is not set` | Copy `.env.example` to `.env` and fill in your key |
| `Invalid API Key` | Get a fresh key at console.groq.com/keys |
| `RateLimitError` / `tokens per minute` | Already handled by retry logic; if persistent, lower `max_iter` or `max_tokens`, or upgrade Groq tier |
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` inside your active venv |
| `RecursionError` on patch | Don't manually re-patch litellm elsewhere in your code — `core/groq_patch.py` already guards against double-patching |
| `ModuleNotFoundError: No module named 'core'` | Run examples from the project root (`python examples/01_basic_sequential.py`), not from inside `examples/` |
