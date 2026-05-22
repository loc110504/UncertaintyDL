# SAM-Guided Evidential Uncertainty Classification

Implementation of the `sam_eu_code_specs/` package for binary cat/dog classification on Oxford-IIIT Pet with:

- CE baseline
- Evidential Deep Learning baseline
- SAM-guided evidential uncertainty baseline

## Layout

```text
sam_eu_cls/
  configs/
  scripts/
  src/
  outputs/
```

## Quick start

```bash
cd sam_eu_cls
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use the local SAM repo, keep `sam.repo_path` pointing to `../segment-anything` or update the config accordingly.

If `sam.checkpoint` does not exist yet, the code now auto-downloads the official SAM checkpoint for the configured `sam.model_type` (`vit_b`, `vit_l`, `vit_h`, or `default`) into that path during SAM precompute.

## Main commands

```bash
python3 scripts/train.py --config configs/resnet50_ce.yaml --debug
python3 scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval
python3 scripts/evaluate.py --config configs/resnet50_sam_edl.yaml --checkpoint outputs/checkpoints/resnet50_sam_edl/best_error_auroc.pt --split test
python3 scripts/visualize_samples.py --config configs/resnet50_sam_edl.yaml --checkpoint outputs/checkpoints/resnet50_sam_edl/best_error_auroc.pt --num-samples 8
```
