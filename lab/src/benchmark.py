from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
SUITES = (("Standard", "conversations.json"), ("Stress", "advanced_long_context.json"))


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 when every expected string appears (NFC + casefold), 0.5 when some do, 0 when none or nothing is expected."""

    found = sum(_norm(item) in _norm(answer) for item in expected)
    return 1.0 if expected and found == len(expected) else 0.5 if found else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline score in [0, 5]: `4 * recall_points + 1` if the answer is 1..80 estimated tokens, else `+ 0`.

    Rewards complete recall and a concise answer. It is string matching, not a semantic judgment:
    an answer that also lists a stale value still scores full marks.
    """

    return 4 * recall_points(answer, expected) + (1 if 0 < estimate_tokens(answer) <= 80 else 0)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Feed each conversation into one training thread, then ask each recall question in its own fresh thread.

    Token, prompt and compaction totals cover every thread used; memory growth covers every user in the suite.
    Only the question string reaches the agent; `expected_contains` is used for scoring alone.
    """

    users = {conversation["user_id"] for conversation in conversations}
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    for conversation in conversations:
        user, train = conversation["user_id"], f"{conversation['id']}:train"
        threads.append(train)
        for turn in conversation["turns"]:
            agent.reply(user, train, turn)
        for index, question in enumerate(conversation["recall_questions"]):
            thread = f"{conversation['id']}:recall:{index}"
            threads.append(thread)
            answer = agent.reply(user, thread, question["question"])["response"]
            recalls.append(recall_points(answer, question["expected_contains"]))
            qualities.append(heuristic_quality(answer, question["expected_contains"]))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=sum(recalls) / len(recalls) if recalls else 0.0,
        response_quality=sum(qualities) / len(qualities) if qualities else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        (r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, r.recall_score, r.response_quality, r.memory_growth_bytes, r.compactions)
        for r in rows
    ]
    return tabulate(table, headers=COLUMNS, tablefmt="github", floatfmt=".3f")


def main() -> None:
    """Run Baseline and Advanced on the Standard and Stress suites, each suite in a fresh temporary state dir."""

    config = load_config(Path(__file__).resolve().parents[2])
    for title, filename in SUITES:
        conversations = load_conversations(config.data_dir / filename)
        with tempfile.TemporaryDirectory() as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            rows = [
                run_agent_benchmark(name, agent_class(suite_config, force_offline=True), conversations, suite_config)
                for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
            ]
        turns = sum(len(c["turns"]) for c in conversations)
        questions = sum(len(c["recall_questions"]) for c in conversations)
        print(f"## {title} benchmark: {len(conversations)} conversations, {turns} turns, {questions} recall questions\n")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
