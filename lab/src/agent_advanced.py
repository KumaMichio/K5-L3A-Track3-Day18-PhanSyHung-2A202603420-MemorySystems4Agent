from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    DecayPolicy,
    UserProfileStore,
    answer_from_facts,
    candidates_to_updates,
    estimate_tokens,
    extract_profile_candidates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_MAX_OUTPUT_TOKENS = 200
LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân. Luôn trả lời bằng tiếng Việt, ngắn gọn (tối đa 4 bullet). "
    "Khi người dùng hỏi về bản thân họ, chỉ dùng thông tin trong hồ sơ User.md bên dưới "
    "và chỉ nêu giá trị hiện tại, không nhắc giá trị cũ đã bị đính chính. "
    "Nếu hồ sơ không có thông tin thì nói là chưa biết, không bịa."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _decay_policy_from_env() -> DecayPolicy | None:
    """Bonus B2: bật decay qua `MEMORY_DECAY_HALF_LIFE_DAYS` (mặc định tắt)."""

    value = os.getenv("MEMORY_DECAY_HALF_LIFE_DAYS")
    if not value:
        return None
    return DecayPolicy(
        half_life_days=float(value),
        min_strength=float(os.getenv("MEMORY_DECAY_MIN_STRENGTH", "0.25")),
    )


def limit_output_tokens(model, max_tokens: int):
    """Giới hạn độ dài output cho model LangChain mà không sửa `model_provider.py` (bị khoá)."""

    for attribute in ("num_predict", "max_tokens", "max_output_tokens"):
        if hasattr(model, attribute):
            try:
                setattr(model, attribute, max_tokens)
                break
            except (AttributeError, TypeError, ValueError):
                continue
    return model


class AdvancedAgent:
    """Agent B với ba lớp nhớ:

    1. within-session: recent messages trong `CompactMemoryManager`
    2. persistent: `User.md` riêng từng user trong `state_dir/profiles`
    3. compact: summary của phần lịch sử cũ khi thread vượt ngưỡng

    Bonus:
    - B1: chỉ ghi fact có confidence >= `config.confidence_threshold`.
    - B2: `decay_policy` (tắt mặc định) làm fact lâu không được xác nhận bị quên; dùng `clock` để test.
    - B3: live mode qua `build_chat_model(config.model)` khi `config.live_mode` và không ép offline.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.live_input_tokens: dict[str, int] = {}
        self.decay_policy: DecayPolicy | None = _decay_policy_from_env()
        self.clock: Callable[[], float] = time.time

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, ...}`; live khi có model, ngược lại offline xác định."""

        return self._reply(user_id, thread_id, message, live=self.langchain_agent is not None)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    # -- memory pipeline -----------------------------------------------------

    def _now(self) -> float | None:
        return self.clock() if self.decay_policy is not None else None

    def _update_memory(self, user_id: str, message: str) -> tuple[dict[str, str], list[dict[str, Any]], list[str]]:
        """Trích → lọc confidence (B1) → ghi User.md → prune fact đã phân rã (B2)."""

        candidates = extract_profile_candidates(message)
        threshold = self.config.confidence_threshold
        updates = candidates_to_updates(candidates, threshold)
        skipped = [
            {"field": c.field, "value": c.value, "confidence": c.confidence}
            for c in candidates
            if c.confidence < threshold
        ]
        now = self._now()
        self.profile_store.upsert_facts(user_id, updates, now=now)
        decayed = self.profile_store.prune_stale(user_id, now, self.decay_policy) if now is not None else []
        return updates, skipped, decayed

    def _reply(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        # 1–2. Trích fact ổn định và ghi vào User.md (correction ghi đè giá trị cũ).
        updates, skipped, decayed = self._update_memory(user_id, message)

        # 3. Append message user vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(thread_id, "user", message)

        # 4. Prompt của lượt = User.md + summary + recent (đã gồm message hiện tại một lần).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Sinh response từ hồ sơ bền vững (offline) hoặc model thật với hồ sơ trong prompt (live).
        if live:
            response = self._live_response(user_id, thread_id)
        else:
            response = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant và cộng token hội thoại.
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
            "skipped_low_confidence": skipped,
            "decayed_fields": decayed,
            "mode": "live" if live else "offline",
        }

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply(user_id, thread_id, message, live=False)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _active_facts(self, user_id: str) -> dict[str, str]:
        return self.profile_store.active_facts(user_id, self._now(), self.decay_policy)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Đọc lại từ đĩa mỗi lượt: instance mới vẫn trả lời được từ User.md đã lưu.
        return answer_from_facts(self._active_facts(user_id), message)

    # -- bonus B3: live mode ---------------------------------------------------

    def _live_response(self, user_id: str, thread_id: str) -> str:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        context = self.compact_memory.context(thread_id)
        profile = self.profile_store.read_text(user_id).strip() or "(trống)"
        system = f"{LIVE_SYSTEM_PROMPT}\n\n## User.md\n{profile}"
        if context["summary"]:
            system += f"\n\n## Tóm tắt phần hội thoại cũ\n{context['summary']}"
        messages = [SystemMessage(content=system)] + [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in context["messages"]
        ]
        result = self.langchain_agent.invoke(messages)
        reported = input_tokens_from_usage([result])
        if reported is not None:
            self.live_input_tokens[thread_id] = self.live_input_tokens.get(thread_id, 0) + reported
        return message_text(result).strip()

    def _maybe_build_langchain_agent(self):
        """Live mode: chat model của provider đã cấu hình; memory vẫn do code này quản lý.

        - persistent: `User.md` được tiêm vào system prompt mỗi lượt
        - compact: summary + recent messages thay cho toàn bộ lịch sử
        - ghi memory: cùng extractor + confidence + decay như offline (xác định, kiểm toán được)
        """

        return limit_output_tokens(build_chat_model(self.config.model), LIVE_MAX_OUTPUT_TOKENS)
