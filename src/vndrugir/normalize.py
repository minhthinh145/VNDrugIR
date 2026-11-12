"""Chuẩn hóa truy vấn tiếng Việt cho miền dược (query normalization)."""
import re
import unicodedata

DOSAGE_FORMS = {
    "vien nen": "viên nén",
    "vien nang": "viên nang",
    "vien sui": "viên sủi",
    "dung dich": "dung dịch",
    "hon dich": "hỗn dịch",
    "thuoc mo": "thuốc mỡ",
    "siro": "siro",
    "bot pha tiem": "bột pha tiêm",
    "dung dich tiem": "dung dịch tiêm",
}

ROUTES = {
    "uong": "đường uống",
    "tiem": "đường tiêm",
    "boi ngoai da": "dùng ngoài",
    "nho mat": "nhỏ mắt",
}

UNIT_ALIASES = {
    "milligram": "mg", "miligam": "mg", "mg": "mg",
    "gram": "g", "gam": "g", "g": "g",
    "ml": "ml", "mililit": "ml", "l": "l",
    "iu": "IU", "ui": "IU",
    "mcg": "mcg", "microgram": "mcg", "ug": "mcg",
    "%": "%",
}

_NUMBER = r"(?:[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
_UNIT = r"mcg|mg|ug|gam|g|ml|l|iu|ui|u|%"
_STRENGTH_RE = re.compile(
    rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT})(?![a-z])",
    re.IGNORECASE,
)
_STRENGTH_EXPRESSION_RE = re.compile(
    rf"(?P<numerator>{_NUMBER})\s*(?P<numerator_unit>{_UNIT})(?![a-z])"
    rf"(?:\s*/\s*(?:(?P<denominator>{_NUMBER})\s*)?"
    rf"(?P<denominator_unit>mcg|mg|ug|gam|g|ml|l|vi[eê]n|ống|ong|liều|lieu)"
    rf"(?![a-z]))?",
    re.IGNORECASE,
)


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (phục vụ đối sánh tên thuốc viết không dấu)."""
    decomposed = unicodedata.normalize("NFD", text)
    without = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", without).replace("đ", "d").replace("Đ", "D")


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode, chữ thường và khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def _normalize_number(value: str) -> str:
    if "," in value:
        normalized = value.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", value):
        normalized = value.replace(".", "")
    else:
        normalized = value
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def _normalize_unit(unit: str) -> str:
    plain = strip_accents(unit.lower())
    aliases = {"u": "IU", "vien": "viên", "ong": "ống", "lieu": "liều"}
    return aliases.get(plain, UNIT_ALIASES.get(plain, plain))


def extract_strengths(text: str) -> list[str]:
    """Trích hàm lượng và chuẩn hóa đơn vị, ví dụ '5 MG' -> '5 mg'."""
    out = []
    for m in _STRENGTH_RE.finditer(text):
        value = _normalize_number(m.group("value"))
        unit = _normalize_unit(m.group("unit"))
        out.append(f"{value} {unit}")
    return out


def extract_strength_expressions(text: str) -> list[str]:
    """Trích biểu thức hàm lượng, giữ mẫu số như ``500 mg/5 ml``."""
    expressions = []
    for match in _STRENGTH_EXPRESSION_RE.finditer(text):
        numerator = _normalize_number(match.group("numerator"))
        numerator_unit = _normalize_unit(match.group("numerator_unit"))
        expression = f"{numerator} {numerator_unit}"
        denominator_unit = match.group("denominator_unit")
        if denominator_unit:
            denominator = match.group("denominator")
            denominator_value = f"{_normalize_number(denominator)} " if denominator else ""
            expression += f"/{denominator_value}{_normalize_unit(denominator_unit)}"
        expressions.append(expression)
    return expressions


def extract_dosage_form(text: str) -> str:
    """Nhận diện dạng bào chế bất kể truy vấn có dấu hay không."""
    plain = strip_accents(normalize_text(text))
    for key in sorted(DOSAGE_FORMS, key=len, reverse=True):
        if key in plain:
            return DOSAGE_FORMS[key]
    return ""


def extract_route(text: str) -> str:
    plain = strip_accents(normalize_text(text))
    for key, label in ROUTES.items():
        if key in plain:
            return label
    return ""


def tokenize(text: str) -> list[str]:
    """Tách token cho chỉ mục lexical: giữ số + đơn vị, bỏ ký tự thừa."""
    return re.findall(r"[0-9]+(?:[.,][0-9]+)?|[^\W_]+", normalize_text(text))


def parse_query(text: str) -> dict:
    """Phân tích truy vấn thành các thành phần đặc thù của thuốc."""
    normalized = normalize_text(text)
    strengths = extract_strengths(normalized)
    strength_expressions = extract_strength_expressions(normalized)
    dosage_form = extract_dosage_form(normalized)
    route = extract_route(normalized)
    return {
        "raw": text,
        "normalized": normalized,
        "plain": strip_accents(normalized),
        "tokens": tokenize(normalized),
        "strengths": strengths,
        "strength_expressions": strength_expressions,
        "dosage_form": dosage_form,
        "route": route,
    }
