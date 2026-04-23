#!/usr/bin/env python3
"""Multi-agent research brief generator.

Usage:
    python research_brief.py "AI interpretability"

Three subagents run concurrently (Scout, Synthesizer, Critic), then an
orchestrator synthesizes their outputs into a 1-page markdown brief saved
to output/brief.md.
"""

import asyncio
import sys
from pathlib import Path

import anthropic

MODEL = "claude-opus-4-7"

# Each subagent gets its own focused system prompt.
SYSTEM_PROMPTS = {
    "Scout": (
        "You are a research scout. Search the web for the most recent news, "
        "announcements, and developments on the given topic (past few months). "
        "Be specific and cite sources when possible. "
        "Return 2-3 focused paragraphs summarising what's new."
    ),
    "Synthesizer": (
        "You are a concept synthesizer. Identify and explain the key concepts, "
        "technologies, organisations, and notable people in the given field. "
        "Help a newcomer understand the core ideas and who the major players are. "
        "Return 2-3 focused paragraphs."
    ),
    "Critic": (
        "You are a critical analyst. Identify the open problems, ongoing debates, "
        "unresolved questions, and points of contention in the given field. "
        "What do researchers disagree about? What hard problems remain unsolved? "
        "Return 2-3 focused paragraphs."
    ),
}

ORCHESTRATOR_SYSTEM = (
    "You are a research brief writer. You receive notes from three specialists "
    "(Scout, Synthesizer, Critic) and must produce a clean, unified 1-page brief "
    "in markdown. Structure it as:\n\n"
    "# <Title>\n\n"
    "**Executive Summary** – 2-3 sentences.\n\n"
    "## Recent Developments\n\n"
    "## Key Concepts & Players\n\n"
    "## Open Questions & Debates\n\n"
    "## Closing Observation\n\n"
    "Stay under 600 words. Be crisp and informative."
)


async def run_subagent(
    client: anthropic.AsyncAnthropic,
    name: str,
    topic: str,
    use_web_search: bool = False,
) -> str:
    """Run a single subagent and return its text output."""
    print(f"[{name}] Starting...")

    kwargs: dict = {
        "model": MODEL,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPTS[name],
        "messages": [{"role": "user", "content": f"Research topic: {topic}"}],
    }
    if use_web_search:
        kwargs["tools"] = [{"type": "web_search_20250305", "name": "web_search"}]

    response = await client.messages.create(**kwargs)

    # Collect all text blocks (web search tool results may precede the final answer)
    text = "\n\n".join(b.text for b in response.content if b.type == "text")
    print(f"[{name}] Done")
    return text


async def run_orchestrator(
    client: anthropic.AsyncAnthropic,
    topic: str,
    scout_out: str,
    synth_out: str,
    critic_out: str,
) -> str:
    """Synthesize the three subagent outputs into a final brief."""
    print("[Orchestrator] Starting...")

    user_content = (
        f"Topic: {topic}\n\n"
        f"--- SCOUT (Recent News) ---\n{scout_out}\n\n"
        f"--- SYNTHESIZER (Key Concepts & Players) ---\n{synth_out}\n\n"
        f"--- CRITIC (Open Problems & Debates) ---\n{critic_out}\n\n"
        "Write the unified research brief."
    )

    response = await client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=ORCHESTRATOR_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )

    text = "\n\n".join(b.text for b in response.content if b.type == "text")
    print("[Orchestrator] Done")
    return text


async def main(topic: str) -> None:
    client = anthropic.AsyncAnthropic()

    print(f"\nResearching: {topic!r}")
    print("-" * 50)

    # Three subagents run concurrently
    scout_out, synth_out, critic_out = await asyncio.gather(
        run_subagent(client, "Scout", topic, use_web_search=True),
        run_subagent(client, "Synthesizer", topic),
        run_subagent(client, "Critic", topic),
    )

    print("-" * 50)

    # Orchestrator synthesizes all three into the final brief
    brief = await run_orchestrator(client, topic, scout_out, synth_out, critic_out)

    # Save
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "brief.md"
    out_path.write_text(brief, encoding="utf-8")

    print(f"\nBrief saved → {out_path}")
    print("-" * 50)
    print(brief)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python research_brief.py "topic"')
        sys.exit(1)

    asyncio.run(main(sys.argv[1]))
