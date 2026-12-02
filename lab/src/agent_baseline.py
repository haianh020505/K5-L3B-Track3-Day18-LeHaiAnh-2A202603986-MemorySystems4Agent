from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_profile, thread_key, thread_of
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: remembers only the messages of the current thread; no `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Keyed by thread_key(user_id, thread_id); counters below sum every user's session of a thread.
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, "prompt_tokens": int}` for one user turn."""

        # shortcut: live mode (bonus) is not wired, so every turn runs offline; branch on self.langchain_agent once it is built.
        return self._reply_offline(thread_key(user_id, thread_id), message)

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for key, s in self.sessions.items() if thread_of(key) == thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for key, s in self.sessions.items() if thread_of(key) == thread_id)

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Answer from facts stated in this thread only; the whole history is the prompt."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        facts: dict[str, str] = {}
        for past in session.messages:
            if past["role"] == "user":
                facts = merge_profile(facts, extract_profile_updates(past["content"]))
        response = answer_from_facts(facts, message)
        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
