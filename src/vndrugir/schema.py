"""Lược đồ dữ liệu thuốc dùng chung cho toàn hệ thống."""
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Drug:
    """Một hồ sơ thuốc đã chuẩn hóa (DrugEntity)."""

    drug_id: str
    brand: str = ""
    ingredients: list[str] = field(default_factory=list)
    strength: str = ""
    dosage_form: str = ""
    route: str = ""
    registration_no: str = ""
    manufacturer: str = ""
    country: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def as_text(self) -> str:
        """Chuỗi đại diện dùng để lập chỉ mục lexical và sinh embedding."""
        parts = [
            self.brand,
            " ".join(self.ingredients),
            self.strength,
            self.dosage_form,
            self.route,
            self.registration_no,
            self.manufacturer,
            self.country,
        ]
        return " ".join(p for p in parts if p).strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
