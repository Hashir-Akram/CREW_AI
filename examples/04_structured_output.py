"""
04_structured_output.py
─────────────────────────────────────────────────────────────────
DEMO: Structured Output using Pydantic models

Concepts covered:
- output_pydantic — force task output into a validated schema
- Useful for downstream code that needs predictable fields,
  not free-form text (e.g. feeding a database or dashboard)

Run:
    pip install -r requirements.txt
    python examples/04_structured_output.py
"""

import os
import sys
from typing import List

from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=400,
    temperature=0.2,
)


# ── Define the exact schema you want back ──────────────────────
class MarketTrend(BaseModel):
    trend_name: str
    explanation: str
    business_impact: str


class MarketReport(BaseModel):
    industry: str
    trends: List[MarketTrend]
    overall_recommendation: str


analyst = Agent(
    role="Market Analyst",
    goal="Identify market trends and structure them precisely.",
    backstory="You are a precise analyst who always returns clean structured data.",
    llm=LLM_MODEL,
    verbose=True,
    memory=False,
    max_iter=2,
)

analysis_task = Task(
    description=(
        "Identify 3 trends in the warehouse automation industry for 2025. "
        "For each trend, provide a name, a short explanation, and the "
        "business impact. Finish with one overall recommendation."
    ),
    expected_output=(
        "A structured report with industry name, 3 trends "
        "(each with name, explanation, business_impact), and a "
        "final overall_recommendation."
    ),
    agent=analyst,
    output_pydantic=MarketReport,  # ← forces validated structured output
)

crew = Crew(
    agents=[analyst],
    tasks=[analysis_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (structured output)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 RAW OUTPUT:")
    print("=" * 60)
    print(result)

    # Access the parsed Pydantic object directly
    print("\n" + "=" * 60)
    print("📦 PARSED STRUCTURED OUTPUT:")
    print("=" * 60)
    parsed: MarketReport = result.pydantic
    print(f"Industry: {parsed.industry}")
    for i, trend in enumerate(parsed.trends, 1):
        print(f"\nTrend {i}: {trend.trend_name}")
        print(f"  Explanation: {trend.explanation}")
        print(f"  Impact: {trend.business_impact}")
    print(f"\nRecommendation: {parsed.overall_recommendation}")
