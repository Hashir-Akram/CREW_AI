# LEGACY — superseded by examples/03_hierarchical.py + core/groq_patch.py.
# Kept only for reference; not part of the maintained example set.
# Requires GROQ_API_KEY to be set in your environment (e.g. via .env + core/config.py).

import os
import time
import litellm
import litellm.main as litellm_main
from litellm import RateLimitError



# ── Patch litellm (cache_breakpoint fix + retry logic) ────────
_TRUE_ORIGINAL_COMPLETION = litellm_main.completion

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

def final_completion(*args, **kwargs):
    _strip_cache_breakpoint(kwargs)
    max_retries = 5
    for attempt in range(max_retries):
        try:
            return _TRUE_ORIGINAL_COMPLETION(*args, **kwargs)
        except RateLimitError:
            wait_time = 2 ** attempt
            print(f"⏳ Rate limited. Retrying in {wait_time}s...")
            time.sleep(wait_time)
    raise RateLimitError("Max retries exceeded")

litellm.completion      = final_completion
litellm_main.completion = final_completion
litellm.drop_params     = True

# ── Import crewai AFTER patch ─────────────────────────────────
from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from crewai_tools import SerperDevTool

groq_llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=os.environ["GROQ_API_KEY"],
    drop_params=True,
    max_tokens=250,
    temperature=0.3,
)

search_tool = SerperDevTool()

researcher = Agent(
    role="Web Researcher",
    goal="Find facts and data using web search.",
    backstory="Expert researcher.",
    llm=groq_llm,
    tools=[search_tool],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=2,
)

writer = Agent(
    role="Writer",
    goal="Write clean, professional summaries.",
    backstory="Business writer.",
    llm=groq_llm,
    tools=[],
    verbose=True,
    memory=False,
    allow_delegation=False,
    max_iter=1,
)

main_task = Task(
    description=(
        "Find the top 3 AI trends in 2025 with 1-line explanations, "
        "then write an 80-word executive summary with 3 bullets."
    ),
    expected_output="An 80-word executive summary with 3 bullet points on AI trends 2025.",
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[main_task],
    process=Process.hierarchical,
    manager_llm=groq_llm,
    verbose=True,
    memory=False,
)

# ── Run — plain kickoff(), no thread needed locally ───────────
if __name__ == '__main__':
    print('\n🚀 Starting crew...\n')
    result = crew.kickoff()

    print('\n' + '='*50)
    print('✅ FINAL OUTPUT:')
    print('='*50)
    print(result)