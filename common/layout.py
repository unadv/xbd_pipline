import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

DEFAULT_RUN_GROUP = "default"
DEFAULT_DATA_VARIANT = "full"
DEFAULT_ARTIFACT_ROOTS: Dict[str, str] = {
    "output": "output",
    "results": "results",
    "logs": "logs",
    "data_store": "data_store",
}


def parse_artifact_roots(raw: Optional[str]) -> Dict[str, str]:
    roots = dict(DEFAULT_ARTIFACT_ROOTS)
    if not raw:
        return roots
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key in roots and value:
            roots[key] = value
    return roots


def _legacy_data_candidates(project_root: Path, data_variant: str, stage: str):
    yield project_root / f"data_store_{data_variant}" / stage
    yield project_root / "data_store" / stage


@dataclass(frozen=True)
class LayoutConfig:
    project_root: Path
    run_group: str
    data_variant: str
    roots: Dict[str, str]

    @classmethod
    def from_env(
        cls,
        project_root: Path,
        run_group: Optional[str] = None,
        data_variant: Optional[str] = None,
        artifact_roots: Optional[str] = None,
    ) -> "LayoutConfig":
        env_run_group = run_group or os.getenv("RUN_GROUP") or DEFAULT_RUN_GROUP
        env_data_variant = data_variant or os.getenv("DATA_VARIANT") or DEFAULT_DATA_VARIANT
        roots = parse_artifact_roots(artifact_roots or os.getenv("ARTIFACT_ROOTS"))
        return cls(
            project_root=project_root.resolve(),
            run_group=env_run_group,
            data_variant=env_data_variant,
            roots=roots,
        )

    def artifact_root(self, kind: str) -> Path:
        if kind not in self.roots:
            raise KeyError(f"unknown artifact kind: {kind}")
        return self.project_root / self.roots[kind]

    def stage_dir(self, kind: str, stage: str, run_group: Optional[str] = None) -> Path:
        return self.artifact_root(kind) / stage / (run_group or self.run_group)

    def experiment_dir(self, kind: str, stage: str, exp_id: str, run_group: Optional[str] = None) -> Path:
        return self.stage_dir(kind=kind, stage=stage, run_group=run_group) / exp_id

    def data_stage_dir(self, stage: str, data_variant: Optional[str] = None, strict: bool = False) -> Path:
        variant = data_variant or self.data_variant
        canonical = self.artifact_root("data_store") / variant / stage
        if canonical.exists() or strict:
            return canonical
        for legacy in _legacy_data_candidates(self.project_root, variant, stage):
            if legacy.exists():
                return legacy
        return canonical


__all__ = [
    "DEFAULT_RUN_GROUP",
    "DEFAULT_DATA_VARIANT",
    "DEFAULT_ARTIFACT_ROOTS",
    "parse_artifact_roots",
    "LayoutConfig",
]
