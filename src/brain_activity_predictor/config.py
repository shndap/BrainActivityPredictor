from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = Path(".")
    narratives_dir: Path = Path("narratives")
    outputs_dir: Path = Path("outputs")

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"

    @property
    def data_dir(self) -> Path:
        return self.outputs_dir / "data"

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"


DEFAULT_PATHS = ProjectPaths()


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute() or base is None:
        return path
    return Path(base).expanduser() / path
