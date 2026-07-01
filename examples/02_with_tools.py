"""
02_with_tools.py
─────────────────────────────────────────────────────────────────
DEMO: 2 Agents with Web Search Tool (SerperDevTool)

Concepts covered:
- Attaching tools to an agent
- Token-efficient setup (search only, no scraping)
- Live, real web data flowing into the crew

Requires a free Serper API key: https://serper.dev (2,500 free searches/mo)

Run:
    pip install -r requirements.txt
    python examples/02_with_tools.py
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

search_tool = SerperDevTool()  # Google search only — no scraping (saves tokens)

# ── Agent 1: Researcher (has tools) ───────────────────────────
researcher = Agent(
    role="Web Researcher",
    goal="Find 3 AI trends in 2025 using search snippets only.",
    backstory="Expert AI researcher.",
    llm=LLM_MODEL,
    tools=[search_tool],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=2,
)

# ── Agent 2: Writer (no tools) ─────────────────────────────────
writer = Agent(
    role="Writer",
    goal="Summarize research in under 100 words.",
    backstory="Business writer.",
    llm=LLM_MODEL,
    tools=[],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=1,
)

research_task = Task(
    description="Find top 3 AI trends 2025. Name + 1-line explanation each.",
    expected_output="3 trends, 1 line each.",
    agent=researcher,
)

write_task = Task(
    description="Summarize the research in 80 words, 3 bullets.",
    expected_output="80-word summary, 3 bullets.",
    agent=writer,
    context=[research_task],
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (with web search tool)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
