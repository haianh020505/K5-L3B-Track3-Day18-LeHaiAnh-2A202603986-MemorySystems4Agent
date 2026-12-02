from __future__ import annotations

import hashlib
import json
import math
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Users state these piecemeal across turns, so a new clause joins the old ones instead of replacing them.
MULTI_VALUE_FIELDS = {"response_style", "interests"}
MULTI_VALUE_LIMIT = 3
VALUE_SEPARATOR = " | "
PROFILE_HEADING = "# User profile"
_PROFILE_LINE = re.compile(r"^- (\w+): (.+)$", re.MULTILINE)


def thread_key(user_id: str, thread_id: str) -> str:
    """In-thread state key: two users reusing one thread id must not share messages or summary."""

    return json.dumps([user_id, thread_id], ensure_ascii=False)


def thread_of(key: str) -> str:
    return json.loads(key)[1]


def estimate_tokens(text: str) -> int:
    """Approximate tokens as ceil(characters / 4) of the stripped text; 0 for blank text."""

    text = (text or "").strip()
    return max(1, math.ceil(len(text) / 4)) if text else 0


def parse_profile(text: str) -> dict[str, str]:
    """Read `- field: value` lines back into a profile; any other line is ignored."""

    return {key: value.strip() for key, value in _PROFILE_LINE.findall(text or "") if key in PROFILE_FIELDS}


def _fact_lines(profile: dict[str, str]) -> list[str]:
    return [f"- {key}: {profile[key]}" for key in PROFILE_FIELDS if profile.get(key)]


def render_profile(profile: dict[str, str]) -> str:
    return "\n".join([PROFILE_HEADING, *_fact_lines(profile)]) + "\n"


def merge_profile(profile: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Newer values replace older ones; multi-value fields keep the latest distinct clauses."""

    merged = dict(profile)
    for key, value in updates.items():
        if key not in MULTI_VALUE_FIELDS:
            merged[key] = value
            continue
        items = [item for item in merged.get(key, "").split(VALUE_SEPARATOR) if item]
        for item in value.split(VALUE_SEPARATOR):
            if item in items:
                items.remove(item)
            items.append(item)
        merged[key] = VALUE_SEPARATOR.join(items[-MULTI_VALUE_LIMIT:])
    return merged


@dataclass
class UserProfileStore:
    """One `User.md` per user under `root_dir/<slug>/`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        slug = re.sub(r"[^a-z0-9_-]", "_", user_id.lower())
        if slug != user_id:
            # Sanitizing (or lowercasing, for case-insensitive filesystems) can merge ids; the hash keeps them apart.
            slug = f"{slug}-{hashlib.sha256(user_id.encode('utf-8')).hexdigest()[:8]}"
        path = self.root_dir / slug / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))  # bytes keep "\n" as-is, so sizes match on every OS
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


# --- Fact extraction -------------------------------------------------------------------------

# Subordinate clauses (reason, purpose, contrast...) end the clause a value is read from.
_CLAUSE_END = re.compile(r"\s(?:vì|để|nhưng|nên|khi|như|hơn là|chứ)\s|;", re.IGNORECASE)
# A value that is a question word, a back-reference ("kiểu thế này") or a relative clause ("mình thích").
_VAGUE = re.compile(r"^(?:gì|ai|đâu|nào|mình|tôi|bạn|em)(?!\w)|(?<!\w)(?:gì|này|đó|kia|ấy)$", re.IGNORECASE)

_ROLE = re.compile(
    r"(?<!\w)[\w+#-]+ (?:engineer|developer|manager|scientist|designer|analyst|architect|researcher|consultant|tester|specialist|lead)(?!\w)",
    re.IGNORECASE,
)
# A cue must sit directly before the candidate; the profession cue tolerates one filler word ("là một").
_LOCATION_CUE = re.compile(r"(?<!\w)(?:ở|sang|tại|(?:chuyển|dọn) (?:vào|ra|về|đến|tới)|nơi ở(?: [^,.;]*?)? là)\s+$", re.IGNORECASE)
_PROFESSION_CUE = re.compile(r"(?<!\w)(?:làm|là|sang|nghề(?: nghiệp)?)\s+(?:\S+\s+)?$", re.IGNORECASE)
# Negation or a past statement right before the cue: "không còn ở", "lúc đầu mình nói hiện ở".
_NEGATION = re.compile(r"(?<!\w)(?:không|chẳng|chưa|đừng|nói|từng|lúc đầu|trước đây|trước đó)(?:\s+\S+)?\s*$", re.IGNORECASE)
# Noise after the candidate in the same sentence: a joke, a meeting place.
_NOISE_AFTER = re.compile(r"đùa|chỉ là nơi|họp|không phải nơi ở", re.IGNORECASE)

_NAME_CUE = re.compile(r"(?:^|[,;:]\s*)(?:(?:mình|tôi|em) tên(?: là)?|tên(?: (?:của )?(?:mình|tôi|em))?(?: là)?)\s+", re.IGNORECASE)
_STYLE_TRIGGER = re.compile(r"(?<!\w)(?:muốn|hãy|(?<!giải )(?<!yêu )thích)(?!\w)", re.IGNORECASE)
_STYLE_TOPIC = re.compile(r"trả lời|giải thích|style", re.IGNORECASE)
_STYLE_CUE = re.compile(r"(?:trả lời|giải thích)\s+", re.IGNORECASE)
_INTEREST_CUE = re.compile(
    r"(?:quan tâm(?: nhiều)? (?:đến|tới)|(?<!\w)(?:mình|tôi|em)(?: (?:vẫn|rất|cũng|còn|đang|hay))* thích)\s+", re.IGNORECASE
)
_OWNER = r"(?: (?:của|nhất))?(?: (?:mình|tôi|em))?"
_DRINK_CUE = re.compile(rf"(?:đồ|thức) uống yêu thích{_OWNER} là\s+", re.IGNORECASE)
_FOOD_CUE = re.compile(rf"món ăn yêu thích{_OWNER} là\s+", re.IGNORECASE)
_PET_CUE = re.compile(r"(?<!không )nuôi\s+", re.IGNORECASE)


def _clean(value: str) -> str | None:
    value = value.strip(" .,!")
    return value if value and not _VAGUE.search(value) else None


def _clause_value(cue: re.Pattern[str], sentence: str) -> str | None:
    """Text after the last cue in the sentence's main clause."""

    head = _CLAUSE_END.split(sentence, 1)[0]
    matches = list(cue.finditer(head))
    return _clean(head[matches[-1].end():]) if matches else None


def _pick_candidate(sentence: str, candidates: list[tuple[str, int]], cue: re.Pattern[str]) -> str | None:
    """Last candidate with a cue right before it, no negation before the cue and no noise after it."""

    picked = None
    for value, start in candidates:
        before = sentence[:start]
        match = cue.search(before)
        if match and not _NEGATION.search(before[: match.start()]) and not _NOISE_AFTER.search(sentence[start + len(value):]):
            picked = value
    return picked


def _name(sentence: str) -> str | None:
    match = _NAME_CUE.search(sentence)
    if not match:
        return None
    words: list[str] = []
    for token in sentence[match.end():].split():
        word = token.rstrip(".,;:!?)")
        if not word or not word[0].isupper():
            break
        words.append(word)
        if word != token or len(words) == 4:
            break
    return " ".join(words) or None


def _style(sentence: str) -> str | None:
    return _clause_value(_STYLE_CUE, sentence) if _STYLE_TRIGGER.search(sentence) else None


def _interests(sentence: str) -> str | None:
    # "thích" in a sentence about answer style is a style preference, not an interest.
    return None if _STYLE_TOPIC.search(sentence) else _clause_value(_INTEREST_CUE, sentence)


_EXTRACTORS = {
    "name": _name,
    "location": lambda s: _pick_candidate(s, find_known_locations(s), _LOCATION_CUE),
    "profession": lambda s: _pick_candidate(s, [(m.group(0), m.start()) for m in _ROLE.finditer(s)], _PROFESSION_CUE),
    "response_style": _style,
    "interests": _interests,
    "favorite_drink": lambda s: _clause_value(_DRINK_CUE, s),
    "favorite_food": lambda s: _clause_value(_FOOD_CUE, s),
    "pet": lambda s: _clause_value(_PET_CUE, s),
}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Stable profile facts stated in `message`, keyed by `PROFILE_FIELDS`.

    Questions are skipped; for each field the last accepted mention in the message wins.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?"):
            continue
        for key, extract in _EXTRACTORS.items():
            value = extract(sentence)
            if value:
                updates[key] = value
    return updates


# --- Answers ---------------------------------------------------------------------------------

_QUESTION_CUES = {
    "name": re.compile(r"tên|là ai"),
    "location": re.compile(r"nơi ở|ở đâu|sống|đang ở|còn ở"),
    "profession": re.compile(r"nghề|công việc|làm gì|là ai"),
    "response_style": re.compile(r"style|trả lời|phong cách"),
    "interests": re.compile(r"quan tâm|sở thích|là ai"),
    "favorite_drink": re.compile(r"uống"),
    "favorite_food": re.compile(r"món ăn|ăn gì"),
    "pet": re.compile(r"nuôi|thú cưng|con gì"),
}


def answer_from_facts(facts: dict[str, str], question: str) -> str:
    """Answer only the fields the message asks about, with their current values."""

    text = normalize_text(question).casefold()
    asked = [key for key in PROFILE_FIELDS if _QUESTION_CUES[key].search(text)]
    if not asked:
        return "Đã ghi nhận."
    return " ".join(f"{PROFILE_FIELDS[key]}: {facts.get(key, 'chưa rõ')}." for key in asked)


# --- Compact memory --------------------------------------------------------------------------

_NOTE_PREFIX = "> "
_NOTE_CHARS = 80


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Fact lines plus the last `max_items` clipped user notes.

    A message with role "summary" carries an earlier summary forward: its facts and notes are
    merged first, so facts survive any number of compactions while the size stays bounded.
    Assistant turns are dropped because offline replies are derived from those same facts.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "summary":
            facts = merge_profile(facts, parse_profile(content))
            notes += [line[len(_NOTE_PREFIX):] for line in content.splitlines() if line.startswith(_NOTE_PREFIX)]
        elif message["role"] == "user":
            facts = merge_profile(facts, extract_profile_updates(content))
            notes.append(textwrap.shorten(content, _NOTE_CHARS, placeholder="…"))
    return "\n".join(_fact_lines(facts) + [_NOTE_PREFIX + note for note in notes[-max_items:]])


@dataclass
class CompactMemoryManager:
    """Per-thread recent messages plus a summary of everything older."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        load = estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)
        if load <= self.threshold_tokens or len(messages) <= self.keep_messages:
            return
        cut = len(messages) - self.keep_messages
        carried = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
        thread["summary"] = summarize_messages(carried + messages[:cut])
        thread["messages"] = messages[cut:]
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get("compactions", 0)
