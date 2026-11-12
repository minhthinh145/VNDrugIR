"""Shared guard against writing into frozen experiment output directories."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_FROZEN_DATA = _ROOT / "data/processed/vimedaqa-drug-2026-10-11"

FROZEN_OUTPUT_DIRS = tuple(
    (_FROZEN_DATA / name).resolve()
    for name in ("rag", "rag-v2", "rag-hu", "rag-smoke")
)

SNAPSHOT_ROOT = _FROZEN_DATA.resolve()
SNAPSHOT_RUNS = (_FROZEN_DATA / "runs").resolve()


def assert_not_frozen(path: Path, allow: bool = False) -> None:
    """Raise ``ValueError`` if ``path`` is a frozen output dir or inside one."""
    resolved = Path(path).resolve()
    if allow:
        return
    if resolved == SNAPSHOT_ROOT:
        raise ValueError(
            f"Refusing to write into the snapshot root {SNAPSHOT_ROOT}",
        )
    if resolved == SNAPSHOT_RUNS or resolved.is_relative_to(SNAPSHOT_RUNS):
        raise ValueError(
            f"Refusing to write into the frozen runs/ directory {SNAPSHOT_RUNS}",
        )
    for frozen in FROZEN_OUTPUT_DIRS:
        if resolved == frozen or resolved.is_relative_to(frozen):
            raise ValueError(
                f"Refusing to write into the frozen directory {frozen}; pass an "
                "output-dir copy instead, or --i-know-frozen with explicit "
                "owner approval",
            )
