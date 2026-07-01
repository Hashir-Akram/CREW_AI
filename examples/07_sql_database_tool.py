"""
07_sql_database_tool.py
─────────────────────────────────────────────────────────────────
DEMO: Custom Tool backed by a REAL SQLite database

Concepts covered:
- A custom BaseTool that runs read-only SQL against sales.db
- An agent that queries real, structured data instead of
  hallucinated or web-searched facts
- A second agent that turns raw query results into a report
- This is the pattern you'd use to let an agent talk to any
  internal database (Postgres, MySQL, warehouse, etc.) — swap
  sqlite3 for your real driver and the rest stays the same.

Setup:
    python db/setup_database.py   # creates db/sales.db (run once)

Run:
    pip install -r requirements.txt
    python examples/07_sql_database_tool.py
"""

import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai.tools import BaseTool

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "db", "sales.db"
)

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=400,
    temperature=0.2,
)


# ── Custom Tool: Read-only SQL query runner ────────────────────
class SQLDatabaseTool(BaseTool):
    name: str = "Sales Database Query Tool"
    description: str = (
        "Runs a READ-ONLY SQL SELECT query against the sales SQLite "
        "database and returns the results. The database has 3 tables:\n"
        "- customers(customer_id, name, city, signup_date)\n"
        "- products(product_id, name, category, price)\n"
        "- orders(order_id, customer_id, product_id, quantity, order_date)\n"
        "Input must be a single valid SQL SELECT statement. "
        "Only SELECT statements are allowed — no INSERT/UPDATE/DELETE/DROP."
    )

    def _run(self, query: str) -> str:
        # Safety: only allow SELECT statements
        cleaned = query.strip().rstrip(";")
        if not re.match(r"^\s*SELECT\b", cleaned, re.IGNORECASE):
            return (
                "ERROR: Only SELECT queries are allowed with this tool. "
                "Rewrite your query as a SELECT statement."
            )
        # Extra safety: block dangerous keywords even inside subqueries
        forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "ATTACH", "PRAGMA"]
        if any(word in cleaned.upper() for word in forbidden):
            return "ERROR: Query contains a forbidden keyword. SELECT-only tool."

        try:
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(cleaned)
            rows = cur.fetchall()
            conn.close()

            if not rows:
                return "Query ran successfully but returned no rows."

            columns = rows[0].keys()
            header = " | ".join(columns)
            lines = [header, "-" * len(header)]
            for row in rows:
                lines.append(" | ".join(str(row[col]) for col in columns))
            return "\n".join(lines)

        except sqlite3.Error as e:
            return f"SQL ERROR: {e}"


sql_tool = SQLDatabaseTool()

# ── Agent 1: Data Analyst (queries the real database) ──────────
analyst = Agent(
    role="Sales Data Analyst",
    goal=(
        "Use SQL queries to find real answers from the sales database: "
        "which products generate the most revenue, and who the top "
        "customers are by total spend."
    ),
    backstory=(
        "You are a meticulous data analyst who never guesses — you "
        "always write a SQL query and check the actual database before "
        "stating any number or fact."
    ),
    llm=LLM_MODEL,
    tools=[sql_tool],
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
    max_iter=1,
)

# ── Task 1: Query the database ───────────────────────────────────
analysis_task = Task(
    description=(
        "Using the Sales Database Query Tool, find:\n"
        "1. The top 3 products by total revenue (quantity * price), "
        "joining orders with products.\n"
        "2. The top 3 customers by total amount spent, joining orders, "
        "products, and customers.\n"
        "Write real SQL SELECT queries to answer both — do not estimate "
        "or make up numbers."
    ),
    expected_output=(
        "A list of the top 3 products by revenue with exact figures, "
        "and the top 3 customers by total spend with exact figures, "
        "both pulled directly from SQL query results."
    ),
    agent=analyst,
)

# ── Task 2: Write executive summary ──────────────────────────────
report_task = Task(
    description=(
        "Using the analyst's findings, write a short executive summary "
        "(under 120 words) with a 'Top Products' section and a "
        "'Top Customers' section, using the exact figures provided."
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

    print("\n🚀 Starting crew (SQL database tool demo)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
