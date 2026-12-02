from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_MAX_OUTPUT_TOKENS = 200
LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân. Luôn trả lời bằng tiếng Việt, ngắn gọn (tối đa 4 bullet). "
    "Chỉ dùng thông tin có trong cuộc trò chuyện này; nếu không biết thì nói là chưa biết, không bịa."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    live_input_tokens: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread, không có `User.md`, không compact.

    Mỗi lượt, prompt = toàn bộ lịch sử thread (gồm message user hiện tại đúng một lần).
    Thread mới bắt đầu trống, nên fact của thread cũ bị quên dù cùng user.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, ...}`; live khi có model, ngược lại offline xác định."""

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _start_turn(self, thread_id: str, message: str) -> tuple[SessionState, int]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        # Prompt của lượt này = toàn bộ lịch sử thread (đã gồm message hiện tại một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens
        return session, prompt_tokens

    def _finish_turn(self, session: SessionState, message: str, response: str) -> None:
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session, prompt_tokens = self._start_turn(thread_id, message)

        # "Đọc" lịch sử của chính thread này để trả lời; không có nguồn nhớ nào khác.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        response = answer_from_facts(facts, message)

        self._finish_turn(session, message, response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        session, prompt_tokens = self._start_turn(thread_id, message)
        messages = [SystemMessage(content=LIVE_SYSTEM_PROMPT)] + [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in session.messages
        ]
        result = self.langchain_agent.invoke(messages)
        reported = input_tokens_from_usage([result])
        if reported is not None:
            session.live_input_tokens += reported
        response = message_text(result).strip()
        self._finish_turn(session, message, response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        """Live mode (bonus B3): chat model của provider đã cấu hình, lịch sử thread giữ trong RAM."""

        from agent_advanced import limit_output_tokens

        return limit_output_tokens(build_chat_model(self.config.model), LIVE_MAX_OUTPUT_TOKENS)
