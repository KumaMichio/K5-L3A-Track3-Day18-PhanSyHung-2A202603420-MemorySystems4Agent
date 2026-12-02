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


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Câu trả lời thừa nhận thiếu thông tin → không được điểm "đầy đủ".
_MISSING_MARKERS = ("chưa có thông tin", "chưa biết", "không biết")


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu một phần, 0 nếu không có (expected rỗng = 0)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality offline 0–5 (heuristic, KHÔNG phải đánh giá ngữ nghĩa của LLM):

    - 3.0 × tỉ lệ chuỗi kỳ vọng xuất hiện (coverage)
    - +1.0 nếu ngắn gọn (≤ 60 token ước lượng), +0.5 nếu ≤ 120
    - +1.0 nếu có ít nhất một fact đúng và không thừa nhận thiếu thông tin
    """

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    score = 3.0 * coverage
    tokens = estimate_tokens(answer)
    score += 1.0 if tokens <= 60 else 0.5 if tokens <= 120 else 0.0
    if coverage > 0 and not any(marker in _norm(answer) for marker in _MISSING_MARKERS):
        score += 1.0
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên các conversation theo giao thức trong docs/contracts.md.

    - Training turns của mỗi conversation vào một thread riêng.
    - Ngay sau đó, mỗi câu recall dùng một thread mới chưa có message.
    - Token/prompt/compaction cộng trên mọi thread (training + recall).
    - `expected_contains` chỉ đi vào hàm chấm, không bao giờ vào agent.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    slug = agent_name.lower().replace(" ", "-")

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{index:02d}")
        train_thread = f"{slug}:{user_id}:{index:02d}-{conv_id}:train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{slug}:{user_id}:{index:02d}-{conv_id}:recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    size_after = {user: agent.memory_file_size(user) for user in users}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 2) if qualities else 0.0,
        memory_growth_bytes=sum(size_after[u] - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=COLUMNS, tablefmt="github")


def _dataset_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation(s), {turns} turns, {questions} recall questions"


def run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> list[BenchmarkRow]:
    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm mới cho mỗi agent trong mỗi suite; tự dọn khi xong.
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            config = replace(base_config, state_dir=Path(tmp), live_mode=False)
            agent = cls(config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, config))
    print(f"## {title}")
    print(_dataset_stats(conversations))
    print()
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab/raw-data"
    print(
        f"Offline benchmark · compact_threshold_tokens={config.compact_threshold_tokens} · "
        f"compact_keep_messages={config.compact_keep_messages}"
    )
    print()
    run_suite("Standard benchmark", load_conversations(data_dir / "conversations.json"), config)
    run_suite("Long-context stress benchmark", load_conversations(data_dir / "advanced_long_context.json"), config)


if __name__ == "__main__":
    main()
