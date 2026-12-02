from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, estimate_tokens

# Out-of-dataset user. The stale city comes last in its sentence and each noise value follows a real
# cue ("ở", "sang"), so only the negation and noise rules keep them out of the profile.
LEARN = [
    "Chào bạn, tôi tên là Bảo Trâm.",
    "Tôi đang sống ở Cần Thơ và làm data scientist cho một công ty logistics.",
    "Giờ tôi ở Đà Lạt chứ không còn ở Cần Thơ nữa.",
    "Tuần sau tôi ở Vũng Tàu hai ngày để họp với đối tác.",
    "Có lúc tôi đùa là sẽ chuyển sang frontend developer, nhưng đó chỉ là câu đùa.",
]
RECALL = "Tôi tên gì, đang ở đâu và làm nghề gì?"
STALE = ("Cần Thơ", "Vũng Tàu", "frontend developer")


def make_config(tmp_path: Path):
    """Isolated state under tmp_path and a tiny compact threshold so long threads compact quickly."""

    return replace(load_config(tmp_path), state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    for message in LEARN:
        agent.reply("tram", "learn", message)

    profile = agent.profile_store.read_text("tram")
    assert "Bảo Trâm" in profile and "Đà Lạt" in profile and "data scientist" in profile
    assert not any(stale in profile for stale in STALE)
    assert agent.memory_file_size("tram") == len(profile.encode("utf-8"))

    assert agent.profile_store.edit_text("tram", "Đà Lạt", "Quy Nhơn") is True
    assert agent.profile_store.edit_text("tram", "Đà Lạt", "Huế") is False
    # A new instance answers from the edited file on disk.
    answer = AdvancedAgent(make_config(tmp_path), force_offline=True).reply("tram", "fresh", RECALL)["response"]
    assert "Quy Nhơn" in answer and "Đà Lạt" not in answer


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    first = "Tôi tên là Bảo Trâm."
    filler = [f"Ghi chú dài số {i} về pipeline dữ liệu và lịch triển khai. " * 8 for i in range(8)]
    memory.append("long", "user", first)
    for text in filler:
        memory.append("long", "user", text)

    context = memory.context("long")
    assert memory.compaction_count("long") >= 2 and context["compactions"] == memory.compaction_count("long")
    assert context["messages"] == [{"role": "user", "content": text} for text in filler[-2:]]
    assert "Bảo Trâm" in context["summary"]
    replaced = estimate_tokens(first) + sum(estimate_tokens(text) for text in filler[:-2])
    assert 0 < estimate_tokens(context["summary"]) < replaced

    memory.append("short", "user", "Xin chào")
    assert memory.compaction_count("short") == 0 and memory.context("short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for message in LEARN:
        advanced.reply("tram", "learn", message)
        baseline.reply("tram", "learn", message)

    same_thread = baseline.reply("tram", "learn", RECALL)["response"]
    assert "Bảo Trâm" in same_thread and "Đà Lạt" in same_thread
    forgot = baseline.reply("tram", "fresh", RECALL)["response"]
    assert "Bảo Trâm" not in forgot and "Đà Lạt" not in forgot

    answer = AdvancedAgent(config, force_offline=True).reply("tram", "fresh", RECALL)["response"]
    assert "Bảo Trâm" in answer and "Đà Lạt" in answer and "data scientist" in answer
    assert not any(stale in answer for stale in STALE)
    stranger = AdvancedAgent(config, force_offline=True).reply("khoa", "fresh-khoa", RECALL)["response"]
    assert "Bảo Trâm" not in stranger and "Đà Lạt" not in stranger


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    messages = ["Tôi tên là Bảo Trâm và tôi làm data scientist."]
    messages += [f"Nhật ký sprint {i}: dọn dữ liệu, huấn luyện lại mô hình và viết báo cáo. " * 6 for i in range(20)]
    for message in messages:
        baseline.reply("tram", "long", message)
        advanced.reply("tram", "long", message)

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    # Compaction must not cost the fact stated in the first turn.
    assert "Bảo Trâm" in advanced.reply("tram", "long", "Tôi tên gì?")["response"]


def test_same_thread_id_does_not_leak_between_users(tmp_path: Path) -> None:
    """Two users reusing one thread id must not see each other's in-thread facts or summary."""

    config = make_config(tmp_path)
    for agent in (BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)):
        agent.reply("tram", "chat", "Chào bạn, tôi tên là Bảo Trâm.")
        answer = agent.reply("khoa", "chat", "Tôi tên gì?")["response"]
        assert "Bảo Trâm" not in answer, type(agent).__name__
    advanced = AdvancedAgent(config, force_offline=True)
    for _ in range(6):
        advanced.reply("tram", "chat", "Tôi tên là Bảo Trâm. " + "Ghi chú dài về dự án logistics. " * 10)
    shared = advanced.reply("khoa", "chat", "Xin chào")["prompt_tokens"]
    alone = advanced.reply("khoa", "empty", "Xin chào")["prompt_tokens"]
    assert shared == alone, "khoa's prompt carried tram's messages or summary"
