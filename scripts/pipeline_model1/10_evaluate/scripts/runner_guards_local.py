#!/usr/bin/env python3
"""runner_guards.py - shared library of runner self-defence guards

Shared guard functions for: false completion markers, OOM from stacking stages (shared use of one GPU), false positives of pgrep self-match, and
actual checks of the physical VRAM. Uses only the python3 stdlib. Usable both as an import and as a CLI.

Design: runner guards
Design: the default of the artifact count is non-recursive (follows the shared version)
"""
from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

_META_CHARS = set(".*+?()[]{}|^$\\")


class GuardError(RuntimeError):
    """Guard check failure. The message contains the check name, the measured value and the required value"""


def assert_artifacts(dir: str, glob: str, min_count: int, *, recursive: bool = False) -> int:
    """Artifact existence check. Returns the number of artifacts if it passes.
    By default only the files directly under --dir are counted (non-recursive).
    A caller that needs to count artifacts in subdirectories must explicitly specify recursive=True (CLI: --recursive)."""
    d = Path(dir)
    if not d.is_dir():
        raise GuardError(f"dir not found: {dir}")
    matches = d.rglob(glob) if recursive else d.glob(glob)
    n = len(list(matches))
    if n < min_count:
        msg = (f"artifacts {n} < required {min_count} "
               f"(dir={dir}, glob={glob}, recursive={recursive})")
        if not recursive:
            n_rec = len(list(d.rglob(glob)))
            if n_rec > n:
                msg += (f"; subdirectories contain {n_rec - n} more match(es) "
                        f"(recursive count={n_rec}). If the artifacts are meant to live in "
                        f"subdirectories, pass --recursive (recursive=True).")
        raise GuardError(msg)
    return n


def write_done_marker(
    dir: str, glob: str, min_count: int, marker: str = "ALL_DONE", *, recursive: bool = False
) -> Path:
    """Write the completion marker only if the check passes (the check and the writing of the marker are made inseparable)."""
    n = assert_artifacts(dir, glob, min_count, recursive=recursive)
    marker_path = Path(dir) / marker
    ts = datetime.datetime.now().astimezone().isoformat()
    marker_path.write_text(
        f"{ts} n={n} glob={glob} min_count={min_count} recursive={int(recursive)}\n"
    )
    return marker_path


def _parse_cuda_visible_devices(raw: str) -> Optional[List[int]]:
    """Only comma-separated integers are expected. Returns None if it cannot be parsed (fallback for targeting all GPUs)."""
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if not parts:
        return None
    indices: List[int] = []
    for p in parts:
        if not re.fullmatch(r"-?\d+", p):
            return None
        indices.append(int(p))
    return indices


def vram_precheck(min_free_gib: float, wait_minutes: float = 0) -> float:
    """Physical VRAM free-space check by nvidia-smi measurement."""

    def _measure() -> float:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GuardError(f"nvidia-smi not found: {exc}") from exc

        if proc.returncode != 0:
            raise GuardError(
                f"nvidia-smi exited with code {proc.returncode}: {proc.stderr.strip()}"
            )

        stdout = proc.stdout.strip()
        if not stdout:
            raise GuardError("nvidia-smi produced no output")

        import os

        target_indices = None
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd:
            target_indices = _parse_cuda_visible_devices(cvd)
            if target_indices is None:
                print(
                    "[GUARD] CUDA_VISIBLE_DEVICES unparsable, falling back to all GPUs",
                    file=sys.stderr,
                )

        free_values_mib: List[float] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            fields = [f.strip() for f in line.split(",")]
            if len(fields) != 2:
                raise GuardError(f"nvidia-smi output unparsable: {line!r}")
            idx_str, free_str = fields
            try:
                idx = int(idx_str)
                free_mib = float(free_str)
            except ValueError as exc:
                raise GuardError(
                    f"nvidia-smi output unparsable: {line!r}"
                ) from exc

            if target_indices is not None and idx not in target_indices:
                continue
            free_values_mib.append(free_mib)

        if not free_values_mib:
            raise GuardError(
                "nvidia-smi returned no matching GPU rows "
                f"(CUDA_VISIBLE_DEVICES={cvd!r})"
            )

        return max(free_values_mib) / 1024.0

    free_gib = _measure()
    if free_gib >= min_free_gib:
        return free_gib

    if wait_minutes <= 0:
        raise GuardError(
            f"VRAM free {free_gib:.1f} GiB < required {min_free_gib}"
        )

    deadline = time.monotonic() + wait_minutes * 60.0
    while True:
        print(
            f"[GUARD] waiting VRAM: free={free_gib:.1f} GiB (need {min_free_gib})",
            file=sys.stderr,
        )
        if time.monotonic() >= deadline:
            raise GuardError(
                f"VRAM free {free_gib:.1f} GiB < required {min_free_gib} "
                f"after waiting {wait_minutes} minutes"
            )
        time.sleep(60)
        free_gib = _measure()
        if free_gib >= min_free_gib:
            return free_gib
        if time.monotonic() >= deadline:
            raise GuardError(
                f"VRAM free {free_gib:.1f} GiB < required {min_free_gib} "
                f"after waiting {wait_minutes} minutes"
            )


def alive_pattern(name: str) -> str:
    """Generate a self-non-matching pattern for pgrep -f."""
    if not name:
        raise GuardError("alive_pattern: name must not be empty")
    first = name[0]
    if first in _META_CHARS:
        raise GuardError(
            f"alive_pattern: leading char {first!r} is a regex metachar (name={name!r})"
        )
    return f"[{first}]{name[1:]}"


def _cmd_assert_artifacts(args: argparse.Namespace) -> int:
    n = assert_artifacts(args.dir, args.glob, args.min_count, recursive=args.recursive)
    print(f"[PASS] artifacts n={n}")
    return 0


def _cmd_write_done_marker(args: argparse.Namespace) -> int:
    marker_path = write_done_marker(
        args.dir, args.glob, args.min_count, args.marker, recursive=args.recursive
    )
    print(str(marker_path.resolve()))
    return 0


def _cmd_vram_precheck(args: argparse.Namespace) -> int:
    free_gib = vram_precheck(args.min_free_gib, args.wait_minutes)
    print(f"[PASS] vram free={free_gib:.1f} GiB")
    return 0


def _cmd_alive_pattern(args: argparse.Namespace) -> int:
    pattern = alive_pattern(args.name)
    print(pattern)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="runner_guards.py",
        description="Shared library of runner self-defence guards",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_aa = sub.add_parser("assert-artifacts", help="artifact existence check")
    p_aa.add_argument("--dir", required=True)
    p_aa.add_argument("--glob", required=True)
    p_aa.add_argument("--min-count", required=True, type=int)
    p_aa.add_argument("--recursive", action="store_true", help="also count subdirectories recursively (default: only directly under --dir)")
    p_aa.set_defaults(func=_cmd_assert_artifacts)

    p_wd = sub.add_parser("write-done-marker", help="write the completion marker only if the check passes")
    p_wd.add_argument("--dir", required=True)
    p_wd.add_argument("--glob", required=True)
    p_wd.add_argument("--min-count", required=True, type=int)
    p_wd.add_argument("--marker", default="ALL_DONE")
    p_wd.add_argument("--recursive", action="store_true", help="also count subdirectories recursively (default: only directly under --dir)")
    p_wd.set_defaults(func=_cmd_write_done_marker)

    p_vp = sub.add_parser("vram-precheck", help="physical VRAM free-space check by nvidia-smi measurement")
    p_vp.add_argument("--min-free-gib", required=True, type=float)
    p_vp.add_argument("--wait-minutes", default=0, type=float)
    p_vp.set_defaults(func=_cmd_vram_precheck)

    p_ap = sub.add_parser("alive-pattern", help="generate a self-non-matching pattern for pgrep")
    p_ap.add_argument("--name", required=True)
    p_ap.set_defaults(func=_cmd_alive_pattern)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except GuardError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
