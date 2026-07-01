"""
06_human_in_the_loop.py
─────────────────────────────────────────────────────────────────
DEMO: Human-in-the-Loop — pause for human review before finishing

Concepts covered:
- human_input=True on a Task
- The crew will print the agent's draft output and wait for you
  to type feedback in the terminal before finalizing.

Run:
    pip install -r requirements.txt
    python examples/06_human_in_the_loop.py

When prompted in the terminal, type feedback (or just press Enter
to accept the draft as-is) when CrewAI pauses for your input.
"""

import os
import sys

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
    max_tokens=300,
    temperature=0.4,
)

writer = Agent(
    role="Marketing Copywriter",
    goal="Write compelling marketing copy that a human reviews before approval.",
    backstory="An experienced copywriter who values human feedback before finalizing.",
    llm=LLM_MODEL,
    verbose=True,
    memory=False,
    max_iter=3,
)

copy_task = Task(
    description=(
        "Write a 40-word marketing tagline and short description for "
        "a new productivity app called 'FocusFlow'."
    ),
    expected_output="A tagline (under 10 words) and a 40-word description.",
    agent=writer,
    human_input=True,  # ← pauses execution for human review/feedback
)

crew = Crew(
    agents=[writer],
    tasks=[copy_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (human-in-the-loop)...")
    print("👉 CrewAI will pause and ask for your feedback in the terminal.\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT (after human review):")
    print("=" * 60)
    print(result)
