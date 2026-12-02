from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để nén xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại từ instance mới, edit đúng một lần, cô lập user, chặn path traversal,
    và correction qua agent thay fact cũ trong file."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh") == ""
    assert store.file_size("minh") == 0

    path = store.write_text("minh", "Cần Thơ, Cần Thơ")
    store.write_text("Minh", "Vũng Tàu")  # khác hoa/thường vẫn là user khác
    assert Path(path).name == "User.md" and Path(path).exists()
    assert store.path_for("minh") != store.path_for("Minh")

    assert store.edit_text("minh", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("minh") == "Đà Lạt, Cần Thơ"  # chỉ lần xuất hiện đầu
    assert store.edit_text("minh", "Singapore", "x") is False
    assert UserProfileStore(tmp_path / "profiles").read_text("minh") == "Đà Lạt, Cần Thơ"
    assert store.read_text("Minh") == "Vũng Tàu"
    assert store.file_size("minh") == len("Đà Lạt, Cần Thơ".encode("utf-8"))

    for bad in ("../escape", "a/b", "..", "C:\\x", ""):
        with pytest.raises(ValueError):
            store.path_for(bad)

    # Correction ngoài dataset: nơi ở và nghề đổi, file chỉ giữ giá trị mới.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("thu", "t1", "Mình tên là Thu Hà. Mình sống ở Hải Phòng và làm data analyst.")
    agent.reply("thu", "t1", "Mình không còn ở Hải Phòng nữa, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("thu", "t1", "Mình không còn làm data analyst, giờ chuyển sang ML engineer.")
    agent.reply("thu", "t1", "Singapore chỉ là nơi đi công tác thôi.")
    agent.reply("thu", "t1", "Mình có sống ở Hải Phòng không?")
    profile = norm(agent.profile_store.read_text("thu"))
    assert "cần thơ" in profile and "ml engineer" in profile and "thu hà" in profile
    assert "hải phòng" not in profile and "data analyst" not in profile and "singapore" not in profile


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải nén: recent giữ nguyên thứ tự, summary kế thừa fact cũ, counter theo thread."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("long", "user", "Mình tên là Bảo Châu và mình nuôi một con mèo tên Mướp.")
    texts = [f"Đoạn nhật ký kỹ thuật số {i}: " + "pipeline dữ liệu và kiểm thử. " * 15 for i in range(8)]
    for text in texts:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in texts[-2:]]
    summary = norm(ctx["summary"])
    assert "bảo châu" in summary and "mèo tên mướp" in summary
    # Summary phải ngắn hơn phần lịch sử đã thay thế.
    replaced = sum(estimate_tokens(t) for t in texts[:-2]) + estimate_tokens(
        "Mình tên là Bảo Châu và mình nuôi một con mèo tên Mướp."
    )
    assert estimate_tokens(ctx["summary"]) < replaced

    # Thread ngắn không bị nén, không dùng chung state.
    manager.append("short", "user", "Xin chào")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""
    assert manager.context("unknown") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới + thread mới; Baseline quên; hai user không lẫn nhau."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    teach = "Mình tên là Quốc Bảo. Mình đang sống ở Quy Nhơn và làm frontend developer."
    baseline.reply("bao", "learn", teach)
    advanced.reply("bao", "learn", teach)
    advanced.reply("vy", "learn-vy", "Mình tên là Tường Vy. Mình ở Vinh.")

    # Baseline nhớ trong cùng thread nhưng quên ở thread mới.
    assert "quốc bảo" in norm(baseline.reply("bao", "learn", "Mình tên gì?")["response"])
    assert "quốc bảo" not in norm(baseline.reply("bao", "fresh", "Mình tên gì?")["response"])
    assert advanced.memory_file_size("bao") > 0 and baseline.memory_file_size("bao") == 0

    restarted = AdvancedAgent(config, force_offline=True)  # RAM trống, chỉ còn User.md trên đĩa
    answer = norm(restarted.reply("bao", "fresh", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "quốc bảo" in answer and "quy nhơn" in answer and "frontend developer" in answer
    assert "tường vy" not in answer and "vinh" not in answer

    other = norm(restarted.reply("vy", "fresh-vy", "Mình tên gì?")["response"])
    assert "tường vy" in other and "quốc bảo" not in other
    assert baseline.memory_file_size("bao") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced nén và xử lý ít prompt hơn Baseline, nhưng vẫn nhớ fact đầu thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Hoài Nam và đồ uống yêu thích là trà đào."
    baseline.reply("nam", "long", first)
    advanced.reply("nam", "long", first)
    for idx in range(30):
        text = f"Ghi chú vận hành {idx}: " + "theo dõi độ trễ, log và chi phí suy luận. " * 12
        baseline.reply("nam", "long", text)
        advanced.reply("nam", "long", text)

    assert baseline.compaction_count("long") == 0
    assert advanced.compaction_count("long") > 0
    base_prompt = baseline.prompt_token_usage("long")
    adv_prompt = advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt / 3  # tăng tuyến tính thay vì bậc hai

    # Token hội thoại gần như như nhau: compact không làm giảm phần user/assistant thật.
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < 0.2 * baseline.token_usage("long")

    # Sau nhiều lần nén, fact đầu thread vẫn trả lời được (từ User.md + summary).
    answer = norm(advanced.reply("nam", "long", "Mình tên gì và đồ uống yêu thích là gì?")["response"])
    assert "hoài nam" in answer and "trà đào" in answer
    assert "hoài nam" in norm(advanced.compact_memory.context("long")["summary"])
