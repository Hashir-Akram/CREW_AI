"""
03_hierarchical.py
─────────────────────────────────────────────────────────────────
DEMO: Hierarchical Crew — Manager Agent Delegates to Workers

Concepts covered:
- Process.hierarchical instead of Process.sequential
- manager_llm — the LLM that powers the auto-created manager
- Tasks with NO agent= assigned (manager decides at runtime)

Note: hierarchical mode uses MORE tokens than sequential because
the manager agent adds its own reasoning/delegation LLM calls on
top of the worker agents. Expect more rate-limit retries on Groq's
free tier.

Run:
    pip install -r requirements.txt
    python examples/03_hierarchical.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai_tools import SerperDevTool

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=250,
    temperature=0.3,
)

search_tool = SerperDevTool()

# ── Worker Agent 1 ──────────────────────────────────────────────
researcher = Agent(
    role="Web Researcher",
    goal="Find facts and data using web search.",
    backstory="Expert researcher.",
    llm=LLM_MODEL,
    tools=[search_tool],
    verbose=True,
    memory=False,
    allow_delegation=False,  # workers don't delegate further
    max_iter=2,
)

# ── Worker Agent 2 ──────────────────────────────────────────────
writer = Agent(
    role="Writer",
    goal="Write clean, professional summaries.",
    backstory="Business writer.",
    llm=LLM_MODEL,
    tools=[],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=1,
)

# ── Task with NO agent assigned — manager decides ──────────────
main_task = Task(
    description=(
        "Find the top 3 AI trends in 2025 with 1-line explanations, "
        "then write an 80-word executive summary with 3 bullets."
    ),
    expected_output=(
        "An 80-word executive summary with 3 bullet points on AI trends 2025."
    ),
)

# ── Hierarchical Crew ─────────────────────────────────────────
crew = Crew(
    agents=[researcher, writer],   # workers only — manager is auto-created
    tasks=[main_task],
    process=Process.hierarchical,  # key difference from sequential
    manager_llm=LLM_MODEL,         # manager's own LLM for planning/delegation
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (hierarchical)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
