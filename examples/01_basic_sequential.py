"""
01_basic_sequential.py
─────────────────────────────────────────────────────────────────
DEMO: Your First CrewAI Crew — 2 Agents, Sequential Process

Concepts covered:
- Agent: role, goal, backstory
- Task: description, expected_output
- Crew: sequential process
- context=[task] to pass output between tasks

Run:
    pip install -r requirements.txt
    python examples/01_basic_sequential.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()  # MUST run before importing crewai

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=250,
    temperature=0.3,
)

# ── Agent 1: Researcher ────────────────────────────────────────
researcher = Agent(
    role="Senior Operations Researcher",
    goal=(
        "Research and identify the top 3 most important trends "
        "in warehouse operations and supply chain management in 2025."
    ),
    backstory=(
        "You are a senior operations researcher with 22 years of "
        "experience analyzing supply chain and warehouse trends."
    ),
    llm=LLM_MODEL,
    verbose=True,
    memory=False,
    max_iter=3,
)

# ── Agent 2: Writer ─────────────────────────────────────────────
writer = Agent(
    role="Business Report Writer",
    goal=(
        "Turn research findings into a clear, professional "
        "executive summary that a CEO can read in 2 minutes."
    ),
    backstory=(
        "You are a business writer who specializes in translating "
        "complex research into crisp, actionable executive summaries."
    ),
    llm=LLM_MODEL,
    verbose=True,
    memory=False,
    max_iter=2,
)

# ── Task 1: Research ────────────────────────────────────────────
research_task = Task(
    description=(
        "Research and identify the 3 most important trends in "
        "warehouse operations and supply chain management for 2025. "
        "For each trend: name it, explain what it means, give a "
        "real company example, and state the business impact."
    ),
    expected_output=(
        "A structured list of 3 trends, each with: "
        "trend name, explanation, real example, and business impact. "
        "Total length: 300-400 words."
    ),
    agent=researcher,
)

# ── Task 2: Write ────────────────────────────────────────────────
write_task = Task(
    description=(
        "Using the research provided, write a 2-minute executive summary "
        "about warehouse operations trends for 2025. "
        "Format: Title, 3 key bullet points, 3 recommended actions."
    ),
    expected_output=(
        "A formatted executive summary with: title, 3 key insights as "
        "bullets, 3 action items. Total length: 150-200 words."
    ),
    agent=writer,
    context=[research_task],  # writer receives researcher's output
)

# ── Crew ──────────────────────────────────────────────────────────
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (sequential)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
