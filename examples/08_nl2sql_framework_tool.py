"""
08_nl2sql_framework_tool.py
─────────────────────────────────────────────────────────────────
DEMO: Using CrewAI's BUILT-IN NL2SQLTool (no custom tool needed)

Concepts covered:
- crewai_tools.NL2SQLTool — converts natural language to SQL and
  executes it, using SQLAlchemy under the hood
- Works with ANY SQLAlchemy-compatible DB URI: sqlite, postgresql,
  mysql, etc. — just change the URI string.
- Auto-introspects your schema (tables + columns) on init, so you
  don't need to describe the schema yourself like in a custom tool.
- Read-only by default (SELECT/SHOW/DESCRIBE/EXPLAIN only). Pass
  allow_dml=True only if you deliberately want write access.

Setup:
    python db/setup_database.py   # creates db/sales.db (run once)
    pip install sqlalchemy 'crewai[tools]'

Run:
    python examples/08_nl2sql_framework_tool.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai_tools import NL2SQLTool

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "db", "sales.db"
)
DB_URI = f"sqlite:///{DB_PATH}"  # swap for "postgresql://user:pass@host/db" etc.

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=400,
    temperature=0.2,
)

# ── Built-in tool — no custom class needed ─────────────────────
# It reads the schema itself (customers, products, orders tables)
nl2sql_tool = NL2SQLTool(db_uri=DB_URI)

# ── Agent 1: Data Analyst ────────────────────────────────────────
analyst = Agent(
    role="Sales Data Analyst",
    goal=(
        "Use the database tool to find the top 3 products by revenue "
        "and the top 3 customers by total spend, using real SQL "
        "queries — never estimate."
    ),
    backstory=(
        "You are a precise data analyst who always verifies facts "
        "against the actual database before reporting a number."
    ),
    llm=LLM_MODEL,
    tools=[nl2sql_tool],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=4,
)

# ── Agent 2: Report Writer ───────────────────────────────────────
writer = Agent(
    role="Business Report Writer",
    goal="Turn raw analysis into a short, clear executive summary.",
    backstory="You write crisp summaries that busy executives can skim.",
    llm=LLM_MODEL,
    tools=[],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=1,
)

# ── Task 1: Query the database ───────────────────────────────────
analysis_task = Task(
    description=(
        "Query the sales database to find:\n"
        "1. The top 3 products by total revenue (quantity * price).\n"
        "2. The top 3 customers by total amount spent.\n"
        "Use the database tool to run real SQL — do not guess."
    ),
    expected_output=(
        "Top 3 products by revenue with exact figures, and top 3 "
        "customers by total spend with exact figures, from real "
        "query results."
    ),
    agent=analyst,
)

# ── Task 2: Write executive summary ──────────────────────────────
report_task = Task(
    description=(
        "Using the analyst's findings, write a short executive summary "
        "(under 120 words) with 'Top Products' and 'Top Customers' "
        "sections, using the exact figures provided."
    ),
    expected_output=(
        "A formatted executive summary under 120 words with two "
        "sections: Top Products and Top Customers, using real figures."
    ),
    agent=writer,
    context=[analysis_task],
)

# ── Crew ──────────────────────────────────────────────────────────
crew = Crew(
    agents=[analyst, writer],
    tasks=[analysis_task, report_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        raise SystemExit(
            f"❌ {DB_PATH} not found. Run `python db/setup_database.py` first."
        )

    print("\n🚀 Starting crew (NL2SQLTool framework demo)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
