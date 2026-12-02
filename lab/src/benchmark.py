from __future__ import annotations

import json
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import DecayPolicy, estimate_tokens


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


# ---------------------------------------------------------------------------
# Bonus B1 / B2: phép đối chứng offline (`python lab/src/benchmark.py --bonus`)
# ---------------------------------------------------------------------------

# Hội thoại ngoài dataset: fact thật, câu dè dặt, hoạt động tạm thời và đính chính có tin cậy cao.
B1_PROBE = {
    "user_id": "probe_b1",
    "turns": [
        "Mình tên là Khánh Linh. Mình đang sống ở Hải Phòng và làm data engineer.",
        "Có lẽ năm sau mình sẽ chuyển sang sống ở Đà Lạt.",
        "Mình đính chính nhé, thực ra mình đã chuyển sang sống ở Cần Thơ từ tháng trước.",
        "Hôm nay mình làm việc ở Hà Nội cả ngày.",
        "Mình đang cân nhắc chuyển sang làm product manager.",
    ],
    "questions": [
        ("Mình tên gì?", ["Khánh Linh"], []),
        ("Hiện tại mình đang ở đâu?", ["Cần Thơ"], ["Đà Lạt", "Hà Nội", "Hải Phòng"]),
        ("Mình làm nghề gì?", ["data engineer"], ["product manager"]),
    ],
}

DAY = 86400.0
B2_TIMELINE = [
    # (ngày, message) — mèo được nhắc 3 lần, các fact khác 1 lần.
    (0, "Mình tên là Gia Huy. Mình sống ở Đà Lạt. Món ăn yêu thích là bánh căn."),
    (0, "Mình nuôi một con mèo tên Mun."),
    (5, "Mình nuôi một con mèo tên Mun."),
    (10, "Mình nuôi một con mèo tên Mun."),
]
B2_QUERY = "Nhắc lại giúp mình: tên, nơi ở, món ăn yêu thích và mình nuôi con gì."
B2_FIELDS = {"tên": "gia huy", "nơi ở": "đà lạt", "món ăn": "bánh căn", "thú cưng": "mèo tên mun"}
B2_CHECK_DAYS = (10, 45, 75, 130)


def _guarded_score(answer: str, expected: list[str], forbidden: list[str]) -> float:
    """Recall nhưng = 0 nếu câu trả lời khẳng định một giá trị bị cấm (fact sai/cũ)."""

    if any(_norm(item) in _norm(answer) for item in forbidden):
        return 0.0
    return recall_points(answer, expected)


def bonus_confidence(base_config, standard, stress) -> None:
    print("## Bonus B1 — confidence threshold")
    print("Probe ngoài dataset: câu dè dặt ('Có lẽ…', 'đang cân nhắc…') = 0.35, hoạt động tạm thời")
    print("('Hôm nay…') = 0.5, khuôn tường minh = 0.9, đính chính = 0.95. Điểm probe = recall, nhưng 0")
    print("nếu trả lời kèm giá trị sai/cũ.")
    print()
    table = []
    for threshold in (0.0, 0.7, 0.95):
        with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
            config = replace(base_config, state_dir=Path(tmp), live_mode=False, confidence_threshold=threshold)
            agent = AdvancedAgent(config, force_offline=True)
            for turn in B1_PROBE["turns"]:
                agent.reply(B1_PROBE["user_id"], "b1-train", turn)
            scores, answers = [], []
            for index, (question, expected, forbidden) in enumerate(B1_PROBE["questions"]):
                answer = agent.reply(B1_PROBE["user_id"], f"b1-recall-{index}", question)["response"]
                scores.append(_guarded_score(answer, expected, forbidden))
                answers.append(answer.replace("\n", " ").replace("- ", ""))
        suite_recall = []
        for conversations in (standard, stress):
            with tempfile.TemporaryDirectory(prefix="day18-b1s-") as tmp:
                config = replace(base_config, state_dir=Path(tmp), live_mode=False, confidence_threshold=threshold)
                row = run_agent_benchmark("Advanced", AdvancedAgent(config, force_offline=True), conversations, config)
                suite_recall.append(f"{row.recall_score:.3f}")
        table.append([threshold, f"{sum(scores) / len(scores):.3f}", " / ".join(answers), *suite_recall])
    print(tabulate(table, headers=("Threshold", "Probe score", "Probe answers", "Standard recall", "Stress recall"), tablefmt="github"))
    print()


def bonus_decay(base_config) -> None:
    print("## Bonus B2 — memory decay (đồng hồ giả lập, xác định)")
    policy = DecayPolicy(half_life_days=30.0, min_strength=0.25)
    print(
        f"strength = n_xác_nhận × 0.5^(tuổi_ngày / {policy.half_life_days:g}); quên khi < {policy.min_strength}; "
        "'tên' không phân rã. Mèo được nhắc 3 lần (ngày 0, 5, 10), các fact khác 1 lần (ngày 0)."
    )
    print()
    table = []
    for label, decay in (("Decay off", None), ("Decay on", policy)):
        with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
            config = replace(base_config, state_dir=Path(tmp), live_mode=False)
            agent = AdvancedAgent(config, force_offline=True)
            agent.decay_policy = decay
            clock = {"now": 1_800_000_000.0}
            agent.clock = lambda: clock["now"]
            pending = list(B2_TIMELINE)
            for day in B2_CHECK_DAYS:
                while pending and pending[0][0] <= day:
                    when, message = pending.pop(0)
                    clock["now"] = 1_800_000_000.0 + when * DAY
                    agent.reply("probe_b2", f"b2-train-{when}", message)
                clock["now"] = 1_800_000_000.0 + day * DAY
                answer = _norm(agent.reply("probe_b2", f"b2-ask-{day}", B2_QUERY)["response"])
                remembered = [name for name, value in B2_FIELDS.items() if value in answer]
                table.append([label, day, ", ".join(remembered) or "—", agent.memory_file_size("probe_b2")])
    print(tabulate(table, headers=("Mode", "Ngày", "Còn nhớ", "User.md (bytes)"), tablefmt="github"))
    print()


# ---------------------------------------------------------------------------
# Bonus B3: live mode (`python lab/src/benchmark.py --live`)
# ---------------------------------------------------------------------------


def run_live(config, standard, stress) -> None:
    if not config.live_mode:
        raise SystemExit(
            "Live mode chưa bật: đặt LLM_PROVIDER/LLM_MODEL (+ API key nếu provider cần) và LAB_FORCE_OFFLINE=0."
        )
    # Chỉ in provider/model; không bao giờ in API key hay base URL.
    print(f"Live benchmark · provider={config.model.provider} · model={config.model.model_name} · "
          f"temperature={config.model.temperature:g}")
    print()
    for title, conversations in (("Long-context stress benchmark (live)", stress), ("Standard benchmark (live)", standard)):
        rows, extras = [], []
        for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            with tempfile.TemporaryDirectory(prefix="day18-live-") as tmp:
                suite_config = replace(config, state_dir=Path(tmp))
                agent = cls(suite_config, force_offline=False)
                answers: list[str] = []
                original_reply = agent.reply

                def recording_reply(user_id, thread_id, message, _reply=original_reply, _answers=answers):
                    result = _reply(user_id, thread_id, message)
                    if ":recall-" in thread_id:
                        _answers.append(result["response"])
                    return result

                agent.reply = recording_reply
                started = time.perf_counter()
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
                elapsed = time.perf_counter() - started
                if isinstance(agent, BaselineAgent):
                    reported = sum(s.live_input_tokens for s in agent.sessions.values())
                else:
                    reported = sum(agent.live_input_tokens.values())
                extras.append((name, elapsed, reported, answers))
        print(f"## {title}")
        print(_dataset_stats(conversations))
        print()
        print(format_rows(rows))
        print()
        for name, elapsed, reported, answers in extras:
            print(f"- {name}: {elapsed:.1f}s, provider-reported input tokens = {reported}")
            for answer in answers:
                print("    > " + answer.replace("\n", " ")[:220])
        print()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab/raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")
    args = set(sys.argv[1:])

    if "--live" in args:
        run_live(config, standard, stress)
        return

    print(
        f"Offline benchmark · compact_threshold_tokens={config.compact_threshold_tokens} · "
        f"compact_keep_messages={config.compact_keep_messages}"
    )
    print()
    if "--bonus" in args:
        bonus_confidence(config, standard, stress)
        bonus_decay(config)
        return
    run_suite("Standard benchmark", standard, config)
    run_suite("Long-context stress benchmark", stress, config)


if __name__ == "__main__":
    main()
