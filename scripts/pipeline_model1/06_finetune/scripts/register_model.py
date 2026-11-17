#!/usr/bin/env python3
"""Stage 6 model registration: checkpoint sha256 + val loss series.

Writes `model_state.json` and `metrics.csv` under the model's output
directory. This makes the checkpoint's identity (sha256) and the training's
health (val loss series) verifiable after the fact, and closes the
`gate_06_finetune` silent-fallback gap (design §2-5 E1/E3).

No silent fallback (LESSONS C1): any missing/ambiguous input (checkpoint
count != 1, unreadable netrc, unreachable W&B API, < 2 metrics rows) is a
non-zero exit. Dummy values / empty files are never written.

Design reference:
    docs/design/09_stage6_registration_and_g6_hardening.md §3-1/§3-2

Usage:
    python register_model.py --config config/pipeline.yaml
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import netrc
import os
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SHA256_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB (design §3-2 step 7: don't read 562MB whole)


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: config not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {path} did not parse to a mapping.")
    return config


def sha256_file(path: Path) -> str:
    """sha256 of `path`, read in SHA256_CHUNK_BYTES chunks (not one read())."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoints(out_dir: Path) -> tuple[Path, Path, str, str]:
    """Uniquely identify last.ckpt + best checkpoint under out_dir (design §2-5 E4).

    Returns:
        (last_ckpt, best_ckpt, run_id, project)

    Raises SystemExit if either glob does not resolve to exactly one file.
    """
    last_ckpts = sorted(out_dir.glob("**/checkpoints/last.ckpt"))
    if len(last_ckpts) != 1:
        sys.exit(
            f"ERROR: expected exactly 1 last.ckpt under {out_dir}, "
            f"found {len(last_ckpts)}: {last_ckpts}"
        )
    last_ckpt = last_ckpts[0]
    ckpt_dir = last_ckpt.parent
    run_id = ckpt_dir.parent.name  # e.g. "4zvw5bl6"
    project = ckpt_dir.parent.parent.name  # e.g. "mattergen-surface"

    best_candidates = sorted(p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt")
    if len(best_candidates) != 1:
        sys.exit(
            f"ERROR: expected exactly 1 best checkpoint in {ckpt_dir}, "
            f"found {best_candidates}"
        )
    best_ckpt = best_candidates[0]
    return last_ckpt, best_ckpt, run_id, project


def resolve_entity(out_dir: Path) -> str:
    """Read trainer.logger.entity from the run's own config.yaml (no hardcoding)."""
    config_yaml_path = out_dir / "config.yaml"
    if not config_yaml_path.exists():
        sys.exit(f"ERROR: {config_yaml_path} not found")
    with open(config_yaml_path, encoding="utf-8") as f:
        run_config = yaml.safe_load(f)
    entity = (run_config or {}).get("trainer", {}).get("logger", {}).get("entity")
    if not entity:
        sys.exit(f"ERROR: trainer.logger.entity not found in {config_yaml_path}")
    return entity


def set_wandb_api_key(netrc_path: Path) -> None:
    """Read the api.wandb.ai password from netrc_path into WANDB_API_KEY.

    Never prints/logs the key value itself.
    """
    if not netrc_path.exists():
        sys.exit(f"ERROR: netrc not found: {netrc_path}")
    try:
        parsed = netrc.netrc(str(netrc_path))
    except (OSError, netrc.NetrcParseError) as exc:
        sys.exit(f"ERROR: failed to parse netrc {netrc_path}: {exc}")
    auth = parsed.authenticators("api.wandb.ai")
    if auth is None or not auth[2]:
        sys.exit(f"ERROR: no api.wandb.ai credentials found in {netrc_path}")
    os.environ["WANDB_API_KEY"] = auth[2]


def fetch_val_loss_rows(entity: str, project: str, run_id: str) -> list[dict[str, Any]]:
    """Fetch the val-loss history rows via the W&B cloud API (primary path).

    Returns rows (dicts) from run.scan_history() where "loss_val" is not
    None. Raises SystemExit if the API call fails or returns zero such rows
    (no silent fallback / no dummy data, per design §3-2 step 5).
    """
    try:
        import wandb

        api = wandb.Api()
        run = api.run(f"{entity}/{project}/{run_id}")
        rows = [r for r in run.scan_history() if r.get("loss_val") is not None]
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim, not swallowed
        sys.exit(
            f"ERROR: wandb cloud API fetch failed for run {entity}/{project}/{run_id}: {exc}"
        )
    if not rows:
        sys.exit(
            f"ERROR: wandb cloud API returned 0 rows with a non-null loss_val "
            f"for run {entity}/{project}/{run_id}"
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 6: register model (sha256 + val loss series)")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    cfg = load_config(args.config)

    model_id = cfg["registry"]["model_id"]
    if not model_id:
        sys.exit("ERROR: registry.model_id is unset")
    out_dir = PROJECT_ROOT / "06_finetune" / "output" / str(model_id)
    if not out_dir.is_dir():
        sys.exit(f"ERROR: {out_dir} not found")

    last_ckpt, best_ckpt, run_id, project = resolve_checkpoints(out_dir)
    entity = resolve_entity(out_dir)

    netrc_path = Path(cfg["external"]["wandb_credentials"]["path"])
    set_wandb_api_key(netrc_path)

    # --- val loss series (wandb cloud API; primary and, in this
    # implementation, only path -- design §3-2 step 5 permits but does not
    # require a local-datastore fallback, and the primary path succeeded in
    # implementation-time verification, so no fallback path is implemented
    # here) ---
    rows = fetch_val_loss_rows(entity, project, run_id)
    metrics_source = "wandb_cloud_api"

    # order by _step ascending (scan_history is expected to already yield
    # rows in step order, but sort explicitly rather than assume it)
    rows = sorted(rows, key=lambda r: r["_step"])

    if all(r.get("epoch") is not None for r in rows):
        epoch_column_source = "epoch"
        pairs = [(r["epoch"], r["loss_val"]) for r in rows]
    else:
        epoch_column_source = "_step"
        pairs = [(r["_step"], r["loss_val"]) for r in rows]

    if len(pairs) < 2:
        sys.exit(
            f"ERROR: only {len(pairs)} val-loss row(s) available (need >= 2); "
            "refusing to write metrics.csv"
        )

    metrics_csv_path = out_dir / "metrics.csv"
    with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss_val"])
        writer.writerows(pairs)

    loss_values = [p[1] for p in pairs]
    val_loss_min = min(loss_values)
    val_loss_min_epoch = pairs[loss_values.index(val_loss_min)][0]
    val_loss_final = loss_values[-1]

    best_sha256 = sha256_file(best_ckpt)
    last_sha256 = sha256_file(last_ckpt)

    model_state = {
        "model_id": model_id,
        "checkpoint_sha256": best_sha256,
        "checkpoint_path": str(best_ckpt.relative_to(PROJECT_ROOT)),
        "last_ckpt_sha256": last_sha256,
        "last_ckpt_path": str(last_ckpt.relative_to(PROJECT_ROOT)),
        "wandb": {
            "entity": entity,
            "project": project,
            "run_id": run_id,
            "run_url": f"https://wandb.ai/{entity}/{project}/runs/{run_id}",
        },
        "metrics_csv": "metrics.csv",
        "metrics_source": metrics_source,
        "epoch_column_source": epoch_column_source,
        "n_metrics_rows": len(pairs),
        "val_loss_min": val_loss_min,
        "val_loss_min_epoch": val_loss_min_epoch,
        "val_loss_final": val_loss_final,
        "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    model_state_path = out_dir / "model_state.json"
    with open(model_state_path, "w", encoding="utf-8") as f:
        json.dump(model_state, f, indent=2)

    print(
        f"[register_model] model_id={model_id} best={best_ckpt.name} "
        f"sha256={best_sha256[:12]}... metrics_rows={len(pairs)}"
    )
    print(
        f"val_loss: min={val_loss_min} @epoch={val_loss_min_epoch}, "
        f"final={val_loss_final}, source={metrics_source}"
    )


if __name__ == "__main__":
    main()
