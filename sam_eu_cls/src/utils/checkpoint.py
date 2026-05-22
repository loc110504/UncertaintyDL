from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def checkpoint_dir(output_dir: str | Path, run_name: str) -> Path:
    path = Path(output_dir) / "checkpoints" / run_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)


def update_best_checkpoints(
    state: dict[str, Any],
    ckpt_dir: str | Path,
    metrics: dict[str, float],
    best_metrics: dict[str, float],
) -> dict[str, float]:
    ckpt_dir = Path(ckpt_dir)
    if metrics["accuracy"] >= best_metrics.get("accuracy", float("-inf")):
        best_metrics["accuracy"] = metrics["accuracy"]
        save_checkpoint(state, ckpt_dir / "best_acc.pt")

    if metrics["ece"] <= best_metrics.get("ece", float("inf")):
        best_metrics["ece"] = metrics["ece"]
        save_checkpoint(state, ckpt_dir / "best_ece.pt")

    if metrics["error_auroc"] >= best_metrics.get("error_auroc", float("-inf")):
        best_metrics["error_auroc"] = metrics["error_auroc"]
        save_checkpoint(state, ckpt_dir / "best_error_auroc.pt")

    return best_metrics
