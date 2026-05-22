from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.oxford_pet_binary import build_dataset_from_config
from src.models.classifier import build_classifier
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config, resolve_path
from src.utils.logging import save_json
from src.utils.runner import build_dataloader, evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def update_summary(summary_path: Path, run_name: str, metrics: dict[str, float]) -> None:
    row = {
        "run_name": run_name,
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "ece": metrics.get("ece"),
        "nll": metrics.get("nll"),
        "brier": metrics.get("brier"),
        "error_auroc": metrics.get("error_auroc"),
        "error_aupr": metrics.get("error_aupr"),
        "aurc": metrics.get("aurc"),
    }
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        df = df[df["run_name"] != run_name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(summary_path, index=False)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (PROJECT_ROOT / checkpoint_path).resolve()

    cfg = load_config(config_path)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_root = resolve_path(cfg.output_dir, PROJECT_ROOT)

    use_sam = cfg.loss.name == "sam_edl"
    dataset = build_dataset_from_config(
        cfg=cfg,
        split=args.split,
        project_root=PROJECT_ROOT,
        use_sam_cache=use_sam,
        use_segmentation=use_sam,
    )
    loader = build_dataloader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
    )

    model = build_classifier(
        backbone_name=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=False,
        output_type=cfg.model.output_type,
    ).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    result = evaluate_model(
        cfg=cfg,
        model=model,
        loader=loader,
        device=device,
        store_predictions=True,
    )

    run_dir = output_root / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(result["metrics"], run_dir / f"metrics_{args.split}.json")
    pd.DataFrame(result["predictions"]).to_csv(run_dir / f"predictions_{args.split}.csv", index=False)
    pd.DataFrame(
        {
            "coverage": result["risk_coverage"]["coverage"],
            "risk": result["risk_coverage"]["risk"],
        }
    ).to_csv(run_dir / f"risk_coverage_{args.split}.csv", index=False)
    update_summary(output_root / "runs" / "summary.csv", cfg.run_name, result["metrics"])


if __name__ == "__main__":
    main()
