#!/usr/bin/env python3
"""runner_guards.py — ランナー自衛ガード共有ライブラリ

LESSONS.md B3（偽完了マーカ）・B4(1)（ステージ間相乗りOOM）・B4(2)（pgrep自己一致偽陽性）・
D6（物理VRAM実査）に対応する共有ガード関数群。python3 stdlib のみ使用。import・CLI両用。

設計図: docs/design/07_runner_guards.md
設計図: docs/design/37_runner_guards_local_nonrecursive_default.md（成果物計数の既定を非再帰へ。共有版 ${PROJECT_ROOT}/docs/design/74_runner_guards_nonrecursive_default.md に追従）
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
    """ガード検査失敗。メッセージに検査名・実測値・要求値を含める"""


def assert_artifacts(dir: str, glob: str, min_count: int, *, recursive: bool = False) -> int:
    """B3: 成果物実在検査。合格時は成果物数を返す。
    既定は --dir 直下のみを数える（非再帰・共有版 設計図74／本プロジェクト設計図37）。
    サブディレクトリの成果物を数える必要がある呼び出しは recursive=True（CLI: --recursive）を明示する。"""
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
    """B3: 検査合格時のみ完了マーカを書く（検査とマーカ書出しを不可分にする）。"""
    n = assert_artifacts(dir, glob, min_count, recursive=recursive)
    marker_path = Path(dir) / marker
    ts = datetime.datetime.now().astimezone().isoformat()
    marker_path.write_text(
        f"{ts} n={n} glob={glob} min_count={min_count} recursive={int(recursive)}\n"
    )
    return marker_path


def _parse_cuda_visible_devices(raw: str) -> Optional[List[int]]:
    """カンマ区切り整数のみ想定。パース不能ならNoneを返す（全GPU対象フォールバック用）。"""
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
    """B4(1)/D6: nvidia-smi実測による物理VRAM空き検査。"""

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
    """B4(2): pgrep -f 用の自己不一致パターン生成。"""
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
        description="ランナー自衛ガード共有ライブラリ（LESSONS B3/B4/D6対応）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_aa = sub.add_parser("assert-artifacts", help="成果物実在検査（B3）")
    p_aa.add_argument("--dir", required=True)
    p_aa.add_argument("--glob", required=True)
    p_aa.add_argument("--min-count", required=True, type=int)
    p_aa.add_argument("--recursive", action="store_true", help="サブディレクトリも再帰的に数える（既定は --dir 直下のみ・設計図74）")
    p_aa.set_defaults(func=_cmd_assert_artifacts)

    p_wd = sub.add_parser("write-done-marker", help="検査合格時のみ完了マーカ書出し（B3）")
    p_wd.add_argument("--dir", required=True)
    p_wd.add_argument("--glob", required=True)
    p_wd.add_argument("--min-count", required=True, type=int)
    p_wd.add_argument("--marker", default="ALL_DONE")
    p_wd.add_argument("--recursive", action="store_true", help="サブディレクトリも再帰的に数える（既定は --dir 直下のみ・設計図74）")
    p_wd.set_defaults(func=_cmd_write_done_marker)

    p_vp = sub.add_parser("vram-precheck", help="nvidia-smi実測による物理VRAM空き検査（B4(1)/D6）")
    p_vp.add_argument("--min-free-gib", required=True, type=float)
    p_vp.add_argument("--wait-minutes", default=0, type=float)
    p_vp.set_defaults(func=_cmd_vram_precheck)

    p_ap = sub.add_parser("alive-pattern", help="pgrep自己不一致パターン生成（B4(2)）")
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
