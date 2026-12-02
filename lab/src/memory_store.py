from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import DEFAULT_CONFIDENCE_THRESHOLD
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

# Field dạng danh sách: giá trị mới được gộp (union) thay vì ghi đè.
LIST_FIELDS = {"interests", "response_style"}
MAX_LIST_ITEMS = 12


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho cả hai agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự / token, 0 cho chuỗi rỗng.

    Không phải tokenizer thật; chỉ cần ổn định và dùng chung để so sánh hai agent.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[\w][\w.-]{0,127}")
_FACT_LINE = re.compile(r"^- ([a-z_]+)(?: \([^)]*\))?: (.*?)(?:\s*<!-- seen=(\d+) n=(\d+) -->)?$")
_PROFILE_HEADER = "# User.md\n\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` (`<root_dir>/<user>/User.md`)."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map một user id an toàn tới file riêng; từ chối id có thể thoát khỏi `root_dir`."""

        if not isinstance(user_id, str) or not _SAFE_USER_ID.fullmatch(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        # Windows/macOS không phân biệt hoa thường: "An" và "an" không được dùng chung file.
        folder = user_id if user_id == user_id.lower() else (
            f"{user_id.lower()}-{hashlib.sha1(user_id.encode('utf-8')).hexdigest()[:8]}"
        )
        root = Path(self.root_dir).resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" giữ nguyên byte, để file_size không đổi theo hệ điều hành.
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # -- structured helpers ------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng `- field (Nhãn): giá trị` trong User.md thành dict."""

        return parse_profile_facts(self.read_text(user_id))

    def fact_meta(self, user_id: str) -> dict[str, tuple[int, int]]:
        """Bonus B2: `{field: (seen_epoch_seconds, mention_count)}` cho các fact có metadata."""

        return parse_profile_meta(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str], now: float | None = None) -> bool:
        """Cập nhật fact vào User.md; giữ nguyên các dòng không phải fact. Trả True nếu file đổi.

        Khi `now` được truyền (bật decay), mỗi fact được cập nhật/nhắc lại ghi kèm
        `<!-- seen=<epoch> n=<số lần xác nhận> -->`; giá trị mới (correction) đặt lại n = 1.
        """

        if not updates:
            return False
        content = self.read_text(user_id)
        current = parse_profile_facts(content)
        meta = parse_profile_meta(content)
        merged = merge_facts(current, updates)
        touched = {key for key in updates if key in merged}
        if now is not None:
            stamp = int(now)
            for key in touched:
                _, count = meta.get(key, (stamp, 0))
                same_value = merged[key] == current.get(key) or key in LIST_FIELDS
                meta[key] = (stamp, count + 1 if same_value else 1)
        changed_keys = [key for key in merged if merged[key] != current.get(key)]
        if not changed_keys and now is None:
            return False

        lines = content.splitlines() if content else _PROFILE_HEADER.rstrip("\n").splitlines() + [""]
        seen: set[str] = set()
        for index, line in enumerate(lines):
            match = _FACT_LINE.match(line)
            if match and match.group(1) in merged:
                key = match.group(1)
                lines[index] = _fact_line(key, merged[key], meta.get(key))
                seen.add(key)
        for key in merged:
            if key not in seen:
                lines.append(_fact_line(key, merged[key], meta.get(key)))
        new_content = "\n".join(lines).rstrip("\n") + "\n"
        if new_content == content:
            return False
        self.write_text(user_id, new_content)
        return True

    def active_facts(self, user_id: str, now: float | None = None, policy: "DecayPolicy | None" = None) -> dict[str, str]:
        """Fact còn hiệu lực: bỏ fact đã phân rã dưới ngưỡng (nếu có policy + metadata)."""

        facts = self.facts(user_id)
        if policy is None or now is None:
            return facts
        meta = self.fact_meta(user_id)
        return {k: v for k, v in facts.items() if not policy.is_stale(k, meta.get(k), now)}

    def prune_stale(self, user_id: str, now: float, policy: "DecayPolicy") -> list[str]:
        """Bonus B2: xoá dòng fact đã phân rã khỏi User.md; trả danh sách field bị xoá."""

        content = self.read_text(user_id)
        meta = parse_profile_meta(content)
        removed: list[str] = []
        kept: list[str] = []
        for line in content.splitlines():
            match = _FACT_LINE.match(line)
            if match and policy.is_stale(match.group(1), meta.get(match.group(1)), now):
                removed.append(match.group(1))
                continue
            kept.append(line)
        if removed:
            self.write_text(user_id, "\n".join(kept).rstrip("\n") + "\n")
        return removed


@dataclass(frozen=True)
class DecayPolicy:
    """Bonus B2: strength = số lần xác nhận × 0.5^(tuổi / half_life). Dưới `min_strength` → stale.

    Fact trong `exempt` (mặc định: tên) không phân rã. Fact không có metadata không bị phân rã.
    Ví dụ half_life 30 ngày, min 0.25: nhắc 1 lần → quên sau 60 ngày; nhắc 4 lần → sau 120 ngày.
    """

    half_life_days: float = 30.0
    min_strength: float = 0.25
    exempt: frozenset[str] = frozenset({"name"})

    def strength(self, meta: tuple[int, int], now: float) -> float:
        seen, count = meta
        age_days = max(0.0, now - seen) / 86400.0
        return count * 0.5 ** (age_days / self.half_life_days)

    def is_stale(self, key: str, meta: tuple[int, int] | None, now: float) -> bool:
        if key in self.exempt or meta is None:
            return False
        return self.strength(meta, now) < self.min_strength


def _fact_line(key: str, value: str, meta: tuple[int, int] | None = None) -> str:
    label = PROFILE_FIELDS.get(key)
    line = f"- {key} ({label}): {value}" if label else f"- {key}: {value}"
    return f"{line} <!-- seen={meta[0]} n={meta[1]} -->" if meta else line


def parse_profile_facts(content: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (content or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match and match.group(2).strip():
            facts[match.group(1)] = match.group(2).strip()
    return facts


def parse_profile_meta(content: str) -> dict[str, tuple[int, int]]:
    meta: dict[str, tuple[int, int]] = {}
    for line in (content or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match and match.group(3):
            meta[match.group(1)] = (int(match.group(3)), int(match.group(4)))
    return meta


def _split_items(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào fact cũ: field đơn bị thay (correction), field danh sách được union."""

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = _split_items(merged[key])
            known = {item.casefold() for item in items}
            for item in _split_items(value):
                if item.casefold() not in known:
                    items.append(item)
                    known.add(item.casefold())
            if key == "response_style" and any(re.fullmatch(r"\d+ bullet", i) for i in items):
                items = [i for i in items if i != "dạng bullet"]
            merged[key] = ", ".join(items[:MAX_LIST_ITEMS])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# ---------------------------------------------------------------------------

_QUESTION_MARKERS = (" gì", "phải không", "có biết", "nhắc lại giúp", "hay không", "bao nhiêu")
_REQUEST_PREFIXES = ("nhắc lại giúp", "tóm tắt", "hãy nhắc", "cho mình biết", "bạn có thể nhắc")
_SOFT_REQUEST_PREFIXES = ("nhắc lại", "nhớ lại", "kể lại", "liệt kê")
_CLAUSE_SPLIT =re.compile(r"\s*(?:[,;:]|\bchứ\b|\bnhưng\b|\bdù\b|\bmặc dù\b)\s*", re.IGNORECASE)

_LOCATION_NEGATIVE = (
    "không còn", "không sống", "không ở", "không phải nơi", "chỉ là nơi", "đi họp", "ra họp",
    "công tác", "du lịch", "lúc đầu", "trước đó", "trước kia", "ví dụ cũ", "đùa",
)
_PROFESSION_NEGATIVE = (
    "không còn", "không phải", "không làm", "đùa", "đừng", "thông tin cũ", "nghề cũ", "trước đây",
    "lúc trước", "ví dụ",
)
_ROLE_PATTERN = re.compile(
    r"\b([A-Za-z][A-Za-z0-9+#-]*\s+(?:engineer|developer|manager|scientist|designer|analyst|"
    r"researcher|architect|lead|intern|consultant))\b",
    re.IGNORECASE,
)
_NAME_PATTERN = re.compile(
    r"(?:(?:mình|tôi|em|tớ)\s+tên\s+là|tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là)\s+"
    r"([^\s,.;!?:][^,.;!?:]*?)\s*(?=[,.;!?:]|\s+và\s|\s+nhé|$)",
    re.IGNORECASE,
)
_DRINK_PATTERNS = (
    re.compile(r"đồ uống yêu thích(?: của (?:mình|tôi))?(?: vẫn)? (?:là|:)\s*([^,.;!?]+)", re.IGNORECASE),
    re.compile(r"(?:mình|tôi) (?:vẫn |hay |thích )*uống ([^,.;!?]+?)(?= như cũ| nhưng| mỗi|[,.;!?]|$)", re.IGNORECASE),
)
_FOOD_PATTERN = re.compile(
    r"món (?:ăn )?(?:yêu thích|ruột)(?: của (?:mình|tôi))? (?:là|:)\s*([^,.;!?]+)", re.IGNORECASE
)
_PET_PATTERN = re.compile(
    r"(?:mình|tôi|em) (?:có )?nuôi (?:một |1 |hai |2 )?(?:bé |con |chú |em )?([^,.;!?]+)", re.IGNORECASE
)
_INTEREST_PATTERN = re.compile(
    r"(?<!không )(?<!yêu )(?<!giải )thích\s+(.+)$|quan tâm(?: nhiều)?(?: đến| tới)?\s+(.+)$|"
    r"đang học(?: thêm)?(?: về)?\s+(.+)$",
    re.IGNORECASE,
)
_INTEREST_CUT = re.compile(r"\s+(?:vì|hơn|để|khi|nhưng|nếu|mà)\s+|[.;!?]")
# Từ tiếng Việt viết được bằng ASCII, không phải thuật ngữ kỹ thuật.
_ASCII_VI_WORDS = {"tin", "ra", "cho", "con", "nay", "la", "an", "ban", "minh", "toi", "em", "va", "cai", "kia", "theo", "hay", "nhanh", "khi", "sang", "chi", "lam", "nhu"}
_STYLE_TRIGGERS =("trả lời", "giải thích", "style", "trình bày")
_PLACEHOLDER_VALUES = {"gì", "ai", "đâu", "nào", "gì vậy", "là gì"}


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence).casefold()
    if not text:
        return False
    if text.endswith("?"):
        return True
    return any(marker in f" {text}" for marker in _QUESTION_MARKERS)


def is_recall_request(message: str) -> bool:
    """Câu hỏi hoặc yêu cầu nhắc lại thông tin (không ghi thành fact)."""

    for sentence in split_sentences(message):
        lowered = sentence.casefold()
        if is_question(sentence) or lowered.startswith(_REQUEST_PREFIXES):
            return True
        # "Nhắc lại style..." là yêu cầu; "Nhắc lại cho chắc: tên X..." là lời khẳng định có fact.
        if lowered.startswith(_SOFT_REQUEST_PREFIXES) and not extract_profile_updates(sentence):
            return True
    return False


def _clauses(sentence: str) -> list[str]:
    return [part for part in _CLAUSE_SPLIT.split(sentence) if part.strip()]


def _clean_value(value: str) -> str:
    value = normalize_text(value).strip(" .,:;!?\"'")
    return "" if value.casefold() in _PLACEHOLDER_VALUES else value


def _extract_location(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        lowered = clause.casefold()
        if any(marker in lowered for marker in _LOCATION_NEGATIVE):
            continue
        for name, position in find_known_locations(clause):
            before = normalize_text(clause)[:position].casefold().rstrip()
            if re.search(r"(?:^|\s)(?:ở|tại|sang)$", before) or (
                "nơi ở" in before and before.endswith("là")
            ):
                found = name
    return found


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        lowered = clause.casefold()
        if any(marker in lowered for marker in _PROFESSION_NEGATIVE):
            continue
        for match in _ROLE_PATTERN.finditer(clause):
            before = clause[: match.start()].casefold().rstrip()
            if re.search(r"(?:^|\s)(?:làm|sang|nghề)$", before) or (
                before.endswith("là") and ("nghề" in before or "mình" in before or "tôi" in before)
            ):
                found = normalize_text(match.group(1))
    return found


def _extract_style(sentence: str) -> list[str]:
    lowered = sentence.casefold()
    if not any(trigger in lowered for trigger in _STYLE_TRIGGERS):
        return []
    traits: list[str] = []
    if re.search(r"ngắn|\bgọn\b", lowered):
        traits.append("ngắn gọn")
    if "rõ ý" in lowered:
        traits.append("rõ ý")
    numbered = re.search(r"(\d+)\s*bullet", lowered)
    if numbered:
        traits.append(f"{numbered.group(1)} bullet")
    elif "bullet" in lowered:
        traits.append("dạng bullet")
    if "thực chiến" in lowered:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in lowered or "ví dụ" in lowered:
        traits.append("có ví dụ thực tế")
    if "cấu trúc" in lowered:
        traits.append("có cấu trúc")
    if "trade-off" in lowered or "đánh đổi" in lowered:
        traits.append("nhấn trade-off")
    return traits


def _extract_interests(sentence: str) -> list[str]:
    items: list[str] = []
    for match in _INTEREST_PATTERN.finditer(sentence):
        tail = next(group for group in match.groups() if group)
        tail = _INTEREST_CUT.split(tail, maxsplit=1)[0]
        for raw in re.split(r",\s*|\s+và\s+|^và\s+", tail):
            item = _clean_value(re.sub(r"^(?:và|cả|cũng)\s+", "", raw.strip(), flags=re.IGNORECASE))
            words = item.split()
            # Giữ mục ngắn có ít nhất một thuật ngữ kỹ thuật dạng ASCII (Python, AI, RAG...).
            if item and len(words) <= 4 and any(
                re.fullmatch(r"[A-Za-z][A-Za-z0-9+#.-]+", w) and w.casefold() not in _ASCII_VI_WORDS
                for w in words
            ):
                items.append(item)
    return items


# ---------------------------------------------------------------------------
# Bonus B1: confidence cho từng fact ứng viên
# ---------------------------------------------------------------------------

SINGLE_FIELDS = ("name", "location", "profession", "favorite_drink", "favorite_food", "pet")
# Ngôn ngữ dè dặt / dự định: chưa phải fact hiện tại.
_HEDGE_MARKERS = (
    "có lẽ", "hình như", "chắc là", "có thể sẽ", "dự định", "mình định", "tôi định", "đang cân nhắc",
    "sắp ", "biết đâu", "không chắc", "đang tính", "chưa chắc", "nghĩ là",
)
# Mốc thời gian ngắn: thường là hoạt động tạm thời, không phải nơi ở/nghề ổn định.
_TEMPORARY_MARKERS = ("hôm nay", "tối nay", "sáng nay", "chiều nay", "hôm qua", "tối qua")
_CORRECTION_MARKERS = ("đính chính", "giờ ", "không còn", "chuyển sang", "cập nhật", "thực ra")

CONFIDENCE_EXPLICIT = 0.9
CONFIDENCE_IMPLICIT = 0.75
CONFIDENCE_STYLE = 0.8
CONFIDENCE_TEMPORARY = 0.5
CONFIDENCE_HEDGED = 0.35


@dataclass(frozen=True)
class FactCandidate:
    field: str
    value: str
    confidence: float
    sentence: str


def _sentence_confidence(sentence: str, base: float, field_name: str) -> float:
    lowered = f" {sentence.casefold()} "
    if field_name in SINGLE_FIELDS:
        if any(marker in lowered for marker in _HEDGE_MARKERS):
            return CONFIDENCE_HEDGED
        if field_name in ("location", "profession") and any(m in lowered for m in _TEMPORARY_MARKERS):
            return CONFIDENCE_TEMPORARY
        if any(marker in lowered for marker in _CORRECTION_MARKERS):
            return min(1.0, base + 0.05)
    return base


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Trích mọi fact ứng viên kèm confidence (0–1), theo thứ tự xuất hiện.

    - Bỏ câu hỏi / yêu cầu nhắc lại (không lưu câu hỏi thành fact).
    - Đính chính: tách mệnh đề theo dấu phẩy, "chứ", "nhưng"...; mệnh đề phủ định ("không còn",
      "lúc đầu") bị bỏ, mệnh đề khẳng định mới thắng → giá trị mới ghi đè giá trị cũ.
    - Nhiễu: mệnh đề chứa "chỉ là nơi", "đi họp", "câu đùa"... không thay nơi ở/nghề thật.
    - Confidence: khuôn tường minh 0.9 (+0.05 nếu là đính chính), suy luận lỏng 0.75,
      hoạt động tạm thời ("hôm nay") 0.5, câu dè dặt/dự định ("có lẽ", "sắp") 0.35.
    """

    candidates: list[FactCandidate] = []

    def add(field_name: str, value: str, base: float, sentence: str) -> None:
        confidence = _sentence_confidence(sentence, base, field_name)
        candidates.append(FactCandidate(field_name, value, round(confidence, 2), sentence))

    for sentence in split_sentences(message):
        if is_question(sentence) or sentence.casefold().startswith(_REQUEST_PREFIXES):
            continue

        name_match = _NAME_PATTERN.search(sentence)
        if name_match:
            name = _clean_value(name_match.group(1))
            if name and len(name.split()) <= 5:
                add("name", name, CONFIDENCE_EXPLICIT, sentence)

        location = _extract_location(sentence)
        if location:
            add("location", location, CONFIDENCE_EXPLICIT, sentence)

        profession = _extract_profession(sentence)
        if profession:
            add("profession", profession, CONFIDENCE_EXPLICIT, sentence)

        for base, pattern in zip((CONFIDENCE_EXPLICIT, CONFIDENCE_IMPLICIT), _DRINK_PATTERNS):
            match = pattern.search(sentence)
            if match and _clean_value(match.group(1)):
                add("favorite_drink", _clean_value(match.group(1)), base, sentence)
                break

        food = _FOOD_PATTERN.search(sentence)
        if food and _clean_value(food.group(1)):
            add("favorite_food", _clean_value(food.group(1)), CONFIDENCE_EXPLICIT, sentence)

        pet = _PET_PATTERN.search(sentence)
        if pet and _clean_value(pet.group(1)):
            add("pet", _clean_value(pet.group(1)), CONFIDENCE_EXPLICIT, sentence)

        styles = _extract_style(sentence)
        if styles:
            add("response_style", ", ".join(styles), CONFIDENCE_STYLE, sentence)
        interests = _extract_interests(sentence)
        if interests:
            add("interests", ", ".join(interests), CONFIDENCE_IMPLICIT, sentence)
    return candidates


def candidates_to_updates(candidates: list[FactCandidate], min_confidence: float) -> dict[str, str]:
    """Giữ ứng viên có confidence >= ngưỡng; field đơn lấy giá trị cuối, field danh sách gộp."""

    updates: dict[str, str] = {}
    for candidate in candidates:
        if candidate.confidence < min_confidence:
            continue
        if candidate.field in LIST_FIELDS and candidate.field in updates:
            updates = merge_facts(updates, {candidate.field: candidate.value})
        else:
            updates[candidate.field] = candidate.value
    return updates


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD) -> dict[str, str]:
    """Chuyển lời khẳng định của user thành fact ổn định (dict field → giá trị).

    Chỉ trả fact có confidence >= `min_confidence` (mặc định = `LabConfig.confidence_threshold`).
    Xem `extract_profile_candidates` cho quy tắc câu hỏi / đính chính / nhiễu / confidence.
    """

    return candidates_to_updates(extract_profile_candidates(message), min_confidence)


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung cho Baseline trong-thread và Advanced bền vững)
# ---------------------------------------------------------------------------

_FIELD_KEYWORDS = {
    "name": ("tên", "là ai"),
    "location": ("ở đâu", "nơi ở", "đang ở", "còn ở", "sống"),
    "profession": ("nghề", "làm gì", "công việc"),
    "response_style": ("style", "kiểu trả lời", "trả lời"),
    "interests": ("quan tâm", "sở thích"),
    "favorite_drink": ("uống",),
    "favorite_food": ("món", "ăn gì"),
    "pet": ("nuôi", "thú cưng"),
}


def requested_fields(message: str) -> list[str]:
    lowered = normalize_text(message).casefold()
    fields = [key for key, words in _FIELD_KEYWORDS.items() if any(w in lowered for w in words)]
    if "là ai" in lowered and "profession" not in fields:
        fields += [f for f in ("profession", "interests") if f not in fields]
    return fields


def answer_from_facts(facts: dict[str, str], message: str) -> str:
    """Sinh câu trả lời xác định. Chỉ nêu giá trị hiện tại, không nhắc lại giá trị cũ."""

    if is_recall_request(message):
        fields = requested_fields(message) or ["name", "profession", "interests"]
        lines = [
            f"- {PROFILE_FIELDS[key]}: {facts[key]}" if facts.get(key)
            else f"- {PROFILE_FIELDS[key]}: chưa có thông tin"
            for key in fields
        ]
        return "\n".join(lines)
    updates = extract_profile_updates(message)
    if updates:
        noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in updates.items())
        return f"Đã ghi nhận ({noted})."
    return "Đã ghi nhận."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_NOTE_CHARS = 80


def _note(text: str) -> str:
    sentences = split_sentences(text)
    first = sentences[0] if sentences else normalize_text(text)
    return first if len(first) <= _NOTE_CHARS else first[: _NOTE_CHARS - 1].rstrip() + "…"


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()))
    if notes:
        parts.append("Notes: " + " | ".join(notes))
    return "\n".join(parts)


def _summary_parts(messages: list[dict[str, str]], max_items: int) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
        if not is_recall_request(message.get("content", "")):
            notes.append(_note(message.get("content", "")))
    return facts, notes[-max_items:]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định + ghi chú ngắn (câu đầu) của tối đa `max_items` message user."""

    facts, notes = _summary_parts(messages, max_items)
    if not facts and not notes and messages:
        notes = [_note(messages[-1].get("content", ""))]
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Giữ nguyên `keep_messages` message gần nhất; nén phần cũ vào summary khi vượt ngưỡng."""

    threshold_tokens: int
    keep_messages: int
    max_notes: int = 6
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "summary_facts": {},
                "summary_notes": [],
            }
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(m["content"]) for m in thread["messages"]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) > self.threshold_tokens and len(thread["messages"]) > keep:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages = thread["messages"]
        older, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        if not older:
            return
        facts, notes = _summary_parts(older, self.max_notes)
        # Kế thừa summary cũ: fact cũ được merge (fact mới hơn thắng), ghi chú cũ giữ theo cửa sổ.
        thread["summary_facts"] = merge_facts(thread["summary_facts"], facts)
        thread["summary_notes"] = (thread["summary_notes"] + notes)[-self.max_notes :]
        if not thread["summary_facts"] and not thread["summary_notes"]:
            thread["summary_notes"] = [_note(older[-1]["content"])]
        thread["summary"] = _render_summary(thread["summary_facts"], thread["summary_notes"])
        thread["messages"] = list(recent)
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
