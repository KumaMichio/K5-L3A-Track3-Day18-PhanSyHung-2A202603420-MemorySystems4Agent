"""Bonus B1 (confidence threshold), B2 (memory decay), B3 (live wiring without network)."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import DecayPolicy, extract_profile_candidates, extract_profile_updates

DAY = 86400.0
T0 = 1_800_000_000.0


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "state", live_mode=False, **overrides)


# --- B1 -----------------------------------------------------------------------

def test_b1_confidence_levels():
    def conf(message, field):
        return [c.confidence for c in extract_profile_candidates(message) if c.field == field]

    assert conf("Mình đang sống ở Huế.", "location") == [0.9]
    assert conf("Mình đính chính, giờ mình chuyển sang sống ở Huế.", "location") == [0.95]
    assert conf("Có lẽ năm sau mình sẽ chuyển sang sống ở Huế.", "location") == [0.35]
    assert conf("Hôm nay mình làm việc ở Huế.", "location") == [0.5]
    # Hợp đồng cũ giữ nguyên: mặc định chỉ trả fact đủ tin cậy.
    assert extract_profile_updates("Có lẽ mình sẽ chuyển sang sống ở Huế.") == {}
    assert extract_profile_updates("Có lẽ mình sẽ chuyển sang sống ở Huế.", min_confidence=0.0) == {"location": "Huế"}


@pytest.mark.parametrize("threshold,expected,forbidden", [
    (0.0, "đà lạt", "cần thơ"),      # không lọc: câu dè dặt cuối cùng ghi đè nơi ở thật
    (0.7, "cần thơ", "hà nội"),      # có lọc: giữ fact tin cậy
])
def test_b1_threshold_changes_what_is_stored(tmp_path, threshold, expected, forbidden):
    agent = AdvancedAgent(make_config(tmp_path, confidence_threshold=threshold), force_offline=True)
    agent.reply("linh", "t", "Mình đang sống ở Cần Thơ.")
    result = agent.reply("linh", "t", "Hôm nay mình làm việc ở Hà Nội cả ngày.")
    agent.reply("linh", "t", "Có lẽ năm sau mình sẽ chuyển sang sống ở Đà Lạt.")
    answer = norm(agent.reply("linh", "fresh", "Hiện tại mình đang ở đâu?")["response"])
    assert expected in answer and forbidden not in answer
    if threshold == 0.7:
        assert result["skipped_low_confidence"] == [{"field": "location", "value": "Hà Nội", "confidence": 0.5}]
        assert "hà nội" not in norm(agent.profile_store.read_text("linh"))


# --- B2 -----------------------------------------------------------------------

def make_decay_agent(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.decay_policy = DecayPolicy(half_life_days=30, min_strength=0.25)
    clock = {"now": T0}
    agent.clock = lambda: clock["now"]
    return agent, clock


def test_b2_decay_forgets_unconfirmed_facts_on_schedule(tmp_path):
    agent, clock = make_decay_agent(tmp_path)
    agent.reply("huy", "learn", "Mình tên là Gia Huy. Mình sống ở Đà Lạt.")
    for day in (0, 5, 10):
        clock["now"] = T0 + day * DAY
        agent.reply("huy", f"pet-{day}", "Mình nuôi một con mèo tên Mun.")
    assert agent.profile_store.fact_meta("huy")["pet"][1] == 3

    query = "Nhắc lại giúp mình: tên, nơi ở và mình nuôi con gì."
    clock["now"] = T0 + 45 * DAY  # Đà Lạt: 1 × 0.5^1.5 ≈ 0.35 → còn
    answer = norm(agent.reply("huy", "q45", query)["response"])
    assert "gia huy" in answer and "đà lạt" in answer and "mèo tên mun" in answer

    clock["now"] = T0 + 75 * DAY  # Đà Lạt ≈ 0.18 → quên; mèo 3 × 0.5^(65/30) ≈ 0.67 → còn
    size_before = agent.memory_file_size("huy")
    result = agent.reply("huy", "q75", query)
    answer = norm(result["response"])
    assert result["decayed_fields"] == ["location"]
    assert "đà lạt" not in answer and "gia huy" in answer and "mèo tên mun" in answer
    assert agent.memory_file_size("huy") < size_before

    clock["now"] = T0 + 130 * DAY  # mèo ≈ 0.19 → quên; tên miễn phân rã
    answer = norm(agent.reply("huy", "q130", query)["response"])
    assert "mèo" not in answer and "gia huy" in answer

    # Nhắc lại fact → hồi phục (đối phó rủi ro quên fact vẫn đúng).
    agent.reply("huy", "refresh", "Mình vẫn sống ở Đà Lạt.")
    assert "đà lạt" in norm(agent.reply("huy", "q131", query)["response"])


def test_b2_decay_disabled_by_default_and_profile_has_no_metadata(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    assert agent.decay_policy is None
    agent.reply("an", "t", "Mình sống ở Huế.")
    assert "<!--" not in agent.profile_store.read_text("an")


# --- B3 -----------------------------------------------------------------------

class FakeChatModel:
    """Model giả: ghi lại prompt nhận được, không gọi mạng."""

    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls.append(messages)
        return AIMessage(content="ok", usage_metadata={"input_tokens": 42, "output_tokens": 1, "total_tokens": 43})


def test_b3_live_path_injects_profile_and_counts_tokens(tmp_path):
    pytest.importorskip("langchain_core")
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.langchain_agent = FakeChatModel()
    agent.reply("lan", "t", "Mình tên là Lan Anh.")
    result = agent.reply("lan", "fresh", "Mình tên gì?")
    system = agent.langchain_agent.calls[-1][0].content
    assert result["mode"] == "live" and "Lan Anh" in system and "User.md" in system
    assert agent.live_input_tokens["fresh"] == 42
    assert agent.prompt_token_usage("fresh") > 0

    baseline = BaselineAgent(config, force_offline=True)
    baseline.langchain_agent = FakeChatModel()
    baseline.reply("lan", "t", "Mình tên là Lan Anh.")
    baseline.reply("lan", "fresh", "Mình tên gì?")
    fresh_prompt = baseline.langchain_agent.calls[-1]
    assert all("Lan Anh" not in m.content for m in fresh_prompt)  # thread mới không mang lịch sử cũ


def test_b3_force_offline_never_builds_live_model(tmp_path):
    config = replace(make_config(tmp_path), live_mode=True)
    assert AdvancedAgent(config, force_offline=True).langchain_agent is None
    assert BaselineAgent(config, force_offline=True).langchain_agent is None
