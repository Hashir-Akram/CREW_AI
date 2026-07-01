"""
05_custom_tool.py
─────────────────────────────────────────────────────────────────
DEMO: Building a Custom Tool from scratch

Concepts covered:
- Subclassing BaseTool to create your own tool
- Giving an agent a tool that does NOT exist in crewai_tools
  (here: a simple word-counter / text-analysis tool)
- This pattern is exactly how you'd wrap any internal API,
  database call, or business logic as an agent tool.

Run:
    pip install -r requirements.txt
    python examples/05_custom_tool.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.groq_patch import apply_patch

apply_patch()

from core.config import GROQ_API_KEY

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai.tools import BaseTool

LLM_MODEL = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    drop_params=True,
    max_tokens=300,
    temperature=0.3,
)


# ── Custom Tool: Text Statistics ───────────────────────────────
class TextStatsTool(BaseTool):
    name: str = "Text Statistics Analyzer"
    description: str = (
        "Analyzes a block of text and returns word count, "
        "character count, and estimated reading time in seconds. "
        "Input should be the text to analyze."
    )

    def _run(self, text: str) -> str:
        word_count = len(text.split())
        char_count = len(text)
        # Average reading speed: ~200 words per minute
        reading_time_sec = round((word_count / 200) * 60)
        return (
            f"Word count: {word_count}\n"
            f"Character count: {char_count}\n"
            f"Estimated reading time: {reading_time_sec} seconds"
        )


stats_tool = TextStatsTool()

writer = Agent(
    role="Content Writer",
    goal="Write a short paragraph and report its statistics.",
    backstory="A writer who always checks the readability of their own work.",
    llm=LLM_MODEL,
    tools=[stats_tool],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=3,
)

write_and_check_task = Task(
    description=(
        "Write a 60-word paragraph about the benefits of remote work. "
        "Then use the Text Statistics Analyzer tool on your paragraph "
        "and report the results alongside the paragraph."
    ),
    expected_output=(
        "A 60-word paragraph about remote work, followed by its "
        "word count, character count, and estimated reading time."
    ),
    agent=writer,
)

crew = Crew(
    agents=[writer],
    tasks=[write_and_check_task],
    process=Process.sequential,
    verbose=True,
    memory=False,
)

if __name__ == "__main__":
    print("\n🚀 Starting crew (custom tool)...\n")
    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("📄 FINAL OUTPUT:")
    print("=" * 60)
    print(result)
