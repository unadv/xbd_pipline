import argparse
import json
import os
import shutil
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def relpath(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def infer_stage_from_output_name(name: str) -> str:
    lower = name.lower()
    if lower.startswith("stage1-") or lower.startswith("stage1_"):
        return "stage1"
    if lower.startswith("stage2-") or lower.startswith("stage2_"):
        return "stage2"
    if lower.startswith("stage3-") or lower.startswith("stage3_"):
        return "stage3"
    if lower.startswith("1pct") or lower.startswith("5pct") or lower.startswith("10pct"):
        return "stage3"
    if "stage1" in lower and "t2i" in lower:
        return "stage1"
    if "stage2" in lower or "inpaint" in lower or "panel" in lower:
        return "stage2"
    return "stage2"


def infer_stage_from_log_name(name: str) -> str:
    lower = name.lower()
    if "stage3" in lower:
        return "stage3"
    if "stage1" in lower:
        return "stage1"
    if "stage2" in lower:
        return "stage2"
    if lower.startswith("fullflow"):
        return "stage2"
    return "stage2"


@dataclass
class LegacySpec:
    legacy_name: str
    kind: str
    run_group: str
    fixed_stage: Optional[str] = None
    stage_infer: Optional[Callable[[str], str]] = None


class Migrator:
    def __init__(self, project_root: Path, dry_run: bool = False):
        self.project_root = project_root.resolve()
        self.dry_run = dry_run
        self.report: Dict[str, object] = {
            "started_at": utc_now(),
            "project_root": str(self.project_root),
            "dry_run": dry_run,
            "moved": [],
            "linked": [],
            "skipped": [],
            "conflicts": [],
            "errors": [],
        }

    def _record(self, bucket: str, payload: Dict):
        assert bucket in self.report
        assert isinstance(self.report[bucket], list)
        self.report[bucket].append(payload)

    def _ensure_dir(self, path: Path):
        if path.exists() and not path.is_dir():
            self._record(
                "conflicts",
                {
                    "reason": "path_exists_not_dir",
                    "path": relpath(path, self.project_root),
                },
            )
            return
        if not path.exists() and not self.dry_run:
            path.mkdir(parents=True, exist_ok=True)

    def _remove_path(self, path: Path):
        if not path.exists() and not path.is_symlink():
            return
        if self.dry_run:
            return
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
            return
        shutil.rmtree(path)

    def _safe_symlink(self, link_path: Path, target_path: Path, reason: str):
        if not self.dry_run and not target_path.exists() and not target_path.is_symlink():
            self._record(
                "conflicts",
                {
                    "reason": "symlink_target_missing",
                    "link": relpath(link_path, self.project_root),
                    "target": relpath(target_path, self.project_root),
                },
            )
            return False

        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink():
                try:
                    if link_path.resolve() == target_path.resolve():
                        self._record(
                            "skipped",
                            {
                                "reason": "symlink_already_exists",
                                "link": relpath(link_path, self.project_root),
                                "target": relpath(target_path, self.project_root),
                            },
                        )
                        return True
                except FileNotFoundError:
                    pass
            if link_path.is_dir() and not any(link_path.iterdir()):
                self._remove_path(link_path)
            else:
                self._record(
                    "conflicts",
                    {
                        "reason": "link_path_exists",
                        "link": relpath(link_path, self.project_root),
                        "target": relpath(target_path, self.project_root),
                    },
                )
                return False

        rel_target = os.path.relpath(target_path, start=link_path.parent)
        if not self.dry_run:
            link_path.parent.mkdir(parents=True, exist_ok=True)
            link_path.symlink_to(rel_target)
        self._record(
            "linked",
            {
                "reason": reason,
                "link": relpath(link_path, self.project_root),
                "target": relpath(target_path, self.project_root),
                "relative_target": rel_target,
            },
        )
        return True

    def _safe_move(self, src: Path, dst: Path, reason: str) -> bool:
        if not src.exists() and not src.is_symlink():
            self._record(
                "skipped",
                {
                    "reason": "source_missing",
                    "src": relpath(src, self.project_root),
                    "dst": relpath(dst, self.project_root),
                },
            )
            return False

        if dst.exists() or dst.is_symlink():
            self._record(
                "conflicts",
                {
                    "reason": "destination_exists",
                    "src": relpath(src, self.project_root),
                    "dst": relpath(dst, self.project_root),
                },
            )
            return False

        if not self.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        self._record(
            "moved",
            {
                "reason": reason,
                "src": relpath(src, self.project_root),
                "dst": relpath(dst, self.project_root),
            },
        )
        return True

    def ensure_canonical_roots(self):
        for name in ["output", "results", "logs", "data_store"]:
            self._ensure_dir(self.project_root / name)

        for root_name in ["output", "results", "logs"]:
            for stage in ["stage1", "stage2", "stage3", "legacy_alias"]:
                self._ensure_dir(self.project_root / root_name / stage)

        for variant in ["full", "small"]:
            self._ensure_dir(self.project_root / "data_store" / variant)

    def _build_alias_dir(self, kind: str, legacy_name: str) -> Path:
        alias_dir = self.project_root / kind / "legacy_alias" / legacy_name
        self._ensure_dir(alias_dir)
        return alias_dir

    def migrate_legacy_root(self, spec: LegacySpec):
        src_root = self.project_root / spec.legacy_name
        if not src_root.exists() and not src_root.is_symlink():
            self._record(
                "skipped",
                {
                    "reason": "legacy_root_missing",
                    "root": spec.legacy_name,
                },
            )
            return

        if src_root.is_symlink():
            self._record(
                "skipped",
                {
                    "reason": "legacy_root_is_symlink",
                    "root": spec.legacy_name,
                },
            )
            return

        if not src_root.is_dir():
            self._record(
                "conflicts",
                {
                    "reason": "legacy_root_not_directory",
                    "root": spec.legacy_name,
                },
            )
            return

        alias_dir = self._build_alias_dir(spec.kind, spec.legacy_name)
        alias_links: List[Tuple[str, Path]] = []

        for child in sorted(src_root.iterdir(), key=lambda p: p.name):
            stage = spec.fixed_stage
            if stage is None and spec.stage_infer is not None:
                stage = spec.stage_infer(child.name)
            if stage is None:
                stage = "stage2"
            dst = self.project_root / spec.kind / stage / spec.run_group / child.name

            moved = self._safe_move(child, dst, reason=f"legacy_{spec.legacy_name}")
            if moved:
                alias_links.append((child.name, dst))

        for name, dst in alias_links:
            self._safe_symlink(alias_dir / name, dst, reason=f"alias_{spec.legacy_name}")

        if self.dry_run:
            self._record(
                "linked",
                {
                    "reason": "legacy_root_redirect",
                    "link": relpath(src_root, self.project_root),
                    "target": relpath(alias_dir, self.project_root),
                    "relative_target": os.path.relpath(alias_dir, start=src_root.parent),
                },
            )
            return

        leftover_entries = []
        if src_root.exists() and src_root.is_dir():
            leftover_entries = list(src_root.iterdir())

        if leftover_entries:
            self._record(
                "conflicts",
                {
                    "reason": "legacy_root_not_empty_after_move",
                    "root": relpath(src_root, self.project_root),
                    "leftover": [x.name for x in leftover_entries[:20]],
                },
            )
            return

        self._remove_path(src_root)
        self._safe_symlink(src_root, alias_dir, reason="legacy_root_redirect")

    def migrate_data_store_variant(self, legacy_name: str, variant: str):
        legacy_root = self.project_root / legacy_name
        canonical_root = self.project_root / "data_store" / variant

        if legacy_root.exists() and not legacy_root.is_symlink() and legacy_root.is_dir():
            self._ensure_dir(canonical_root)
            for child in sorted(legacy_root.iterdir(), key=lambda p: p.name):
                dst = canonical_root / child.name
                self._safe_move(child, dst, reason=f"legacy_{legacy_name}")

            if self.dry_run:
                self._record(
                    "linked",
                    {
                        "reason": "legacy_data_store_redirect",
                        "link": relpath(legacy_root, self.project_root),
                        "target": relpath(canonical_root, self.project_root),
                        "relative_target": os.path.relpath(canonical_root, start=legacy_root.parent),
                    },
                )
                return

            if legacy_root.exists() and legacy_root.is_dir() and not any(legacy_root.iterdir()):
                self._remove_path(legacy_root)
                self._safe_symlink(legacy_root, canonical_root, reason="legacy_data_store_redirect")
            else:
                self._record(
                    "conflicts",
                    {
                        "reason": "legacy_data_store_not_empty_after_move",
                        "root": relpath(legacy_root, self.project_root),
                    },
                )
        elif legacy_root.is_symlink():
            self._record(
                "skipped",
                {
                    "reason": "legacy_data_store_already_symlink",
                    "root": legacy_name,
                },
            )
        elif not legacy_root.exists():
            self._record(
                "skipped",
                {
                    "reason": "legacy_data_store_missing",
                    "root": legacy_name,
                },
            )
        else:
            self._record(
                "conflicts",
                {
                    "reason": "legacy_data_store_invalid",
                    "root": legacy_name,
                },
            )

    def alias_small_variant_to_flat_data_store(self):
        flat_root = self.project_root / "data_store"
        small_root = flat_root / "small"
        self._ensure_dir(small_root)

        for stage in ["stage1", "stage2", "stage3"]:
            legacy_stage = flat_root / stage
            small_stage = small_root / stage
            if small_stage.exists() or small_stage.is_symlink():
                continue
            if not legacy_stage.exists():
                continue
            rel_target = Path("..") / stage
            if not self.dry_run:
                small_stage.symlink_to(rel_target)
            self._record(
                "linked",
                {
                    "reason": "small_variant_alias",
                    "link": relpath(small_stage, self.project_root),
                    "target": relpath(legacy_stage, self.project_root),
                    "relative_target": str(rel_target),
                },
            )

        legacy_small = self.project_root / "data_store_small"
        if small_root.exists():
            self._safe_symlink(legacy_small, small_root, reason="legacy_data_store_small_redirect")

    def finalize_report(self) -> Dict:
        self.report["finished_at"] = utc_now()
        self.report["summary"] = {
            "moved": len(self.report["moved"]),
            "linked": len(self.report["linked"]),
            "skipped": len(self.report["skipped"]),
            "conflicts": len(self.report["conflicts"]),
            "errors": len(self.report["errors"]),
        }
        return self.report


def parse_args():
    p = argparse.ArgumentParser(description="Migrate project layout to canonical artifact/data hierarchy")
    p.add_argument("--project_root", type=str, default=str(ROOT))
    p.add_argument("--run_group_full", type=str, default="full_4000")
    p.add_argument("--run_group_stage3", type=str, default="stage3_changeos_ablation_v1")
    p.add_argument("--report_path", type=str, default="migration_report.json")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    migrator = Migrator(project_root=project_root, dry_run=args.dry_run)

    try:
        migrator.ensure_canonical_roots()

        migrator.migrate_data_store_variant("data_store_full", "full")
        migrator.migrate_data_store_variant("data_store_small", "small")
        migrator.alias_small_variant_to_flat_data_store()

        specs = [
            LegacySpec(
                legacy_name="output_full_4000",
                kind="output",
                run_group=args.run_group_full,
                stage_infer=infer_stage_from_output_name,
            ),
            LegacySpec(
                legacy_name="results_full_4000",
                kind="results",
                run_group=args.run_group_full,
                fixed_stage="stage2",
            ),
            LegacySpec(
                legacy_name="logs_full_4000",
                kind="logs",
                run_group=args.run_group_full,
                stage_infer=infer_stage_from_log_name,
            ),
            LegacySpec(
                legacy_name="output_stage3",
                kind="output",
                run_group=args.run_group_stage3,
                fixed_stage="stage3",
            ),
            LegacySpec(
                legacy_name="results_stage3",
                kind="results",
                run_group=args.run_group_stage3,
                fixed_stage="stage3",
            ),
            LegacySpec(
                legacy_name="logs_stage3",
                kind="logs",
                run_group=args.run_group_stage3,
                fixed_stage="stage3",
            ),
        ]

        for spec in specs:
            migrator.migrate_legacy_root(spec)

    except Exception as exc:
        migrator._record(
            "errors",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )

    report = migrator.finalize_report()
    report_path = Path(args.report_path)
    if not report_path.is_absolute():
        report_path = project_root / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"migration report written: {report_path}")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
