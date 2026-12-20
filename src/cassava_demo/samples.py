from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Sample:
    path: Path
    folder: str

    @property
    def label(self) -> str:
        return config.DISPLAY_NAMES[self.folder]


def list_samples(root: Path | None = None, per_class: int | None = None) -> list[Sample]:
    root = Path(root) if root else config.SAMPLES_DIR
    out: list[Sample] = []
    for folder in config.CLASS_FOLDERS:
        files = sorted(p for p in (root / folder).glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if per_class is not None:
            files = files[:per_class]
        out.extend(Sample(p, folder) for p in files)
    return out
