"""Regex-first question parser and decoupled router for AI4Industry 2026."""

from __future__ import annotations

import re
from typing import Literal

from agent.schemas import ParsedQuestion, QuestionType

# Match line-start options first (a), a., a:, (a), A -), then inline options
_LINE_OPTION_TOKEN_RE = re.compile(
    r"(?:^|\n)\s*(?:\((?P<lbl1>[a-fA-F])\)\s*|(?P<lbl2>[a-fA-F])(?:[\)\.:]\s*|\s+-\s+))"
)
_OPTION_TOKEN_RE = re.compile(
    r"(?:^|[\s\n])(?:\((?P<lbl1>[a-fA-F])\)\s+|(?P<lbl2>[a-fA-F])(?:[\)\.:]|\s+-)\s+)"
)

_NEGATION_RE = re.compile(
    r"\bkhông\s+(?:đúng|chính\s+xác|thuộc)\b"
    r"|\bngoại\s+trừ\b"
    r"|\btrừ\s+(?:phương án|đáp án|trường hợp|câu)\b"
    r"|\b(?:phát biểu|nhận định|câu|đáp án|ý|kết luận|khẳng định|điều)\s+nào[^.?!\n]{0,45}\b(?:sai|không\s+đúng|không\s+phải)\b",
    re.IGNORECASE,
)

_MULTI_RE = re.compile(
    r"\bchọn\s+(?:tất cả|các|những|nhiều)\b"
    r"|\bnhững\s+(?:phát biểu|đáp án|ý|câu|nhận định|cấu hình)\s+nào\b"
    r"|\b(?:các|những)\s+(?:phương án|đáp án|khẳng định|phát biểu)\s+(?:đúng|sai)\b"
    r"|\bnhiều\s+(?:đáp\s+án|lựa\s+chọn|phương\s+án)\b"
    r"|\bmultiple[\s\-]*(?:choice|answer)\b",
    re.IGNORECASE,
)

_TF_RE = re.compile(
    r"\bđúng\s*[/\-]\s*sai\b|\bđúng\s+hay\s+sai\b|\btrue\s*[/\-]\s*false\b|\bnhận\s+định\s+(?:trên|sau)\s+(?:là\s+)?đúng\s+hay\s+sai\b",
    re.IGNORECASE,
)

_EXPLICIT_LINE_TAG_RE = re.compile(
    r"^(?:loại(?:\s+câu\s+hỏi)?|dạng(?:\s+câu\s+hỏi)?|hình\s+thức|type)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_LEADING_BRACKET_TAG_RE = re.compile(r"^\s*[\[\(]([^\]\)\n]{3,70})[\]\)]\s*(?:[:\-]\s*)?")
_TRAILING_BRACKET_TAG_RE = re.compile(r"\s*[\[\(]([^\]\)\n]{3,70})[\]\)]\s*$")
_TAG_MULTI_CUE_RE = re.compile(
    r"\b(?:nhiều\s+(?:đáp\s+án|lựa\s+chọn|phương\s+án)|multiple[\s\-]*(?:choice|answer)|multi|chọn\s*(?:>=|từ)?\s*2)\b",
    re.IGNORECASE,
)
_TAG_TF_CUE_RE = re.compile(r"\b(?:đúng\s*[/\-]?\s*sai|đúng\s+hay\s+sai|true\s*[/\-]?\s*false|tf)\b", re.IGNORECASE)
_TAG_NEG_CUE_RE = re.compile(r"\b(?:phủ\s+định|single_negated|chọn\s+(?:câu|ý|phương án)\s+sai)\b", re.IGNORECASE)
_TAG_SINGLE_CUE_RE = re.compile(
    r"\b(?:trắc\s+nghiệm(?:\s+1\s+đáp\s+án)?|1\s+đáp\s+án|một\s+đáp\s+án|single[\s\-]*(?:choice)?|one[\s\-]*choice)\b",
    re.IGNORECASE,
)

_COMPOUND_OPT_RE = re.compile(
    r"\bcả\s+[a-d]\s*(?:và|,)\s*[a-d]\b|\btất\s+cả\s+(?:các|những)?\s*(?:phương án|đáp án|ý trên)?\b",
    re.IGNORECASE,
)

_CALC_INTENT_RE = re.compile(
    r"(?:^|\.\s*|,\s*)(?:hãy\s+)?tính\b"
    r"|\btính\s+(?:thời gian|tốc độ|hiệu suất|chiều dài|dung lượng|chu kỳ|phần dư|giá trị|tổng|tỉ lệ|bit|khoảng cách)\b"
    r"|\b(?:bằng|xấp xỉ|đạt|chiếm|nhỏ hơn|lớn hơn|dài hơn|ngắn hơn|tối thiểu|tối đa|cần|mất)\s+bao\s+nhiêu\b"
    r"|\bmất\s+bao\s+nhiêu\s+thời\s+gian\b"
    r"|\b(?:tối đa|tối thiểu|thời gian|chiều dài|tốc độ|hiệu suất|dung lượng|chu kỳ|xác suất|phần dư|điện áp)\b[^?\n]{0,40}\b(?:là bao nhiêu|bằng mấy|bằng bao nhiêu)\b"
    r"|\b(?:xấp xỉ bằng)\s*$"
    r"|\bmất\s+bao\s+lâu\b|\bbị\s+giới\s+hạn\s+dưới\s+mức\s+nào\b|\bnằm\s+dưới\s+mức\s+nào\b"
    r"|\b(?:chèn\s+bit|nhồi\s+bit|parity|tính\s+crc|phần dư\s+crc|chia\s+crc|theo phương pháp crc|mtbf|nyquist|shannon|khoảng\s+cách\s+hamming)\b",
    re.IGNORECASE,
)

_CALC_TABLE_LOOKUP_RE = re.compile(r"\b(?:theo\s+)?bảng\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
_REF_NUM_STRIP_RE = re.compile(r"\b(?:hình|bảng|mục|chương|tr\.?|trang)\s*\d+(?:\.\d+)*[a-z]?", re.IGNORECASE)

_CALC_OPERAND_RE = re.compile(
    r"(?:\b[01]{4,}\b)"  # binary sequence like 110101, 0111111
    r"|(?:\d+(?:[.,]\d+)?\s*(?:mbit/s|kbit/s|bit/s|kbps|mbps|hz|khz|mhz|µs|us|ms|ns|km|m\b|byte|bit\b|mức|slave|trạm|bức điện|dB|v\b|volt|màu))",
    re.IGNORECASE,
)

_REF_RE = re.compile(r"(?:Hình|Bảng|Mục)\s+\d+(?:\.\d+)+[a-z]?", re.IGNORECASE)


_EXPLICIT_CALC_VERB_RE = re.compile(
    r"\btính\b|\bchèn\s+bit\b|\bnhồi\s+bit\b|\bparity\b|\bcrc\b|\bmtbf\b|\bnyquist\b|\bshannon\b|\bhamming\b|\bmất\s+bao\s+lâu\b",
    re.IGNORECASE,
)


def _match_opt_label(m: re.Match[str]) -> str:
    return (m.group("lbl1") or m.group("lbl2")).lower()


def _extract_sequential_options(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Find the best sequential a, b, c... run (preferring the last valid start if inline 'a)' appeared in stem)."""
    best: list[re.Match[str]] = []
    for idx, m in enumerate(matches):
        if _match_opt_label(m) != "a":
            continue
        run = [m]
        expected_ord = ord("b")
        for nxt in matches[idx + 1 :]:
            if ord(_match_opt_label(nxt)) == expected_ord:
                run.append(nxt)
                expected_ord += 1
        if len(run) >= len(best):
            best = run
    return best


def _split_stem_and_options(raw_question: str) -> tuple[str, dict[str, str]]:
    text = raw_question.strip()
    valid = _extract_sequential_options(list(_LINE_OPTION_TOKEN_RE.finditer(text)))
    if len(valid) < 2:
        valid = _extract_sequential_options(list(_OPTION_TOKEN_RE.finditer(text)))

    if len(valid) < 2:
        # Handle True/False questions without explicit a)/b) prefixes
        if _TF_RE.search(text):
            return text, {"a": "Đúng", "b": "Sai"}
        return text, {}

    stem = text[: valid[0].start()].strip()
    options: dict[str, str] = {}
    for i, m in enumerate(valid):
        key = _match_opt_label(m)
        start = m.end()
        end = valid[i + 1].start() if i + 1 < len(valid) else len(text)
        options[key] = text[start:end].strip().rstrip(";")
    return stem, options


def normalize_question_type_label(raw_label: str | None) -> QuestionType | None:
    """Normalize Vietnamese/English question-type labels into canonical QuestionType."""
    if not raw_label:
        return None
    s = raw_label.strip().lower()
    if not s or s == "auto":
        return None
    if s in ("single", "single_negated", "multi", "tf"):
        return s  # type: ignore[return-value]
    if _TAG_MULTI_CUE_RE.search(s):
        return "multi"
    if _TAG_TF_CUE_RE.search(s):
        return "tf"
    if _TAG_NEG_CUE_RE.search(s):
        return "single_negated"
    if _TAG_SINGLE_CUE_RE.search(s):
        return "single"
    return None


def _extract_explicit_type_tag(raw_question: str) -> tuple[str, QuestionType | None]:
    """Extract and strip header/footer type annotations without touching valid option content."""
    detected: QuestionType | None = None
    lines = raw_question.strip().splitlines()
    kept_lines: list[str] = []

    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        # Only treat standalone label lines at top or bottom as metadata
        if (idx == 0 or idx == len(lines) - 1) and (m_line := _EXPLICIT_LINE_TAG_RE.match(stripped)):
            mapped = normalize_question_type_label(m_line.group(1))
            if mapped is not None:
                detected = detected or mapped
                continue
        if (idx == 0 or idx == len(lines) - 1) and len(lines) > 1:
            if (m_full := re.fullmatch(r"[\[\(]([^\]\)]+)[\]\)]", stripped)):
                mapped = normalize_question_type_label(m_full.group(1))
                if mapped is not None:
                    detected = detected or mapped
                    continue
        kept_lines.append(ln)

    cleaned = "\n".join(kept_lines).strip()
    if m_lead := _LEADING_BRACKET_TAG_RE.match(cleaned):
        if (mapped := normalize_question_type_label(m_lead.group(1))) is not None:
            detected = detected or mapped
            cleaned = cleaned[m_lead.end() :].strip()

    if m_trail := _TRAILING_BRACKET_TAG_RE.search(cleaned):
        if (mapped := normalize_question_type_label(m_trail.group(1))) is not None:
            detected = detected or mapped
            cleaned = cleaned[: m_trail.start()].strip()

    return cleaned or raw_question.strip(), detected


def parse_question(
    raw_question: str,
    question_type: QuestionType | Literal["auto"] | None = None,
) -> ParsedQuestion:
    """Parse raw question text into structured ParsedQuestion with decoupled is_calc and type."""
    cleaned_text, tag_type = _extract_explicit_type_tag(raw_question)
    stem, options = _split_stem_and_options(cleaned_text)

    has_neg = bool(_NEGATION_RE.search(stem))
    is_multi = bool(_MULTI_RE.search(cleaned_text))
    is_tf = (len(options) == 2 and set(options.values()) == {"Đúng", "Sai"}) or bool(_TF_RE.search(stem))
    has_compound = any(_COMPOUND_OPT_RE.search(v) for v in options.values())

    explicit_override = normalize_question_type_label(question_type) if question_type else None
    q_type: QuestionType
    if explicit_override is not None:
        q_type = explicit_override
    elif tag_type is not None:
        if tag_type == "multi":
            q_type = "multi"
        elif tag_type == "tf":
            q_type = "tf" if len(options) <= 2 else "multi"
        elif tag_type == "single_negated":
            q_type = "single_negated"
        else:
            # Tag like "[Trắc nghiệm]" still preserves negation check when stem asks for SAI/KHÔNG đúng
            q_type = "single_negated" if has_neg else "single"
    elif is_multi:
        q_type = "multi"
    elif is_tf:
        q_type = "tf" if len(options) <= 2 else "multi"
    elif has_neg:
        q_type = "single_negated"
    else:
        q_type = "single"

    # Gate is_calc on having BOTH calculation intent AND numeric/binary/unit operands (excluding section/table numbers)
    stem_for_nums = _REF_NUM_STRIP_RE.sub("", stem)
    num_count = len(re.findall(r"\d+(?:[.,]\d+)?", stem_for_nums))
    operand_matches = _CALC_OPERAND_RE.findall(stem_for_nums)
    has_intent = bool(_CALC_INTENT_RE.search(stem)) or (
        len(operand_matches) >= 2 and (q_type == "tf" or bool(re.search(r"\blà\s*$", stem)))
    )
    has_operands = bool(operand_matches) or (q_type != "tf" and num_count >= 2)
    is_table_lookup = bool(_CALC_TABLE_LOOKUP_RE.search(stem)) and not bool(_EXPLICIT_CALC_VERB_RE.search(stem))
    is_calc = bool(has_intent and has_operands and not is_table_lookup)

    refs = _REF_RE.findall(raw_question)

    return ParsedQuestion(
        raw_question=raw_question.strip(),
        stem=stem,
        options=options,
        type=q_type,
        is_calc=is_calc,
        has_negation_cue=has_neg,
        has_compound_option=has_compound,
        refs_mentioned=refs,
    )
