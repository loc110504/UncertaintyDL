# CODE AGENT PROMPT — Implement SAM-Guided Evidential Uncertainty Classification

You are coding a PyTorch project for SAM-guided evidential uncertainty estimation in dog/cat image classification.

## Task

Implement the project exactly according to the specification files in this package.

## Must-have requirements

1. Use `torchvision.datasets.OxfordIIITPet` with `target_types=["binary-category", "segmentation"]`.
2. Implement ResNet50 and MobileNetV3-Large classifiers.
3. Implement CE, EDL, and SAM-EDL training modes.
4. Use a local `segment-anything` repo, not a pip-only assumption.
5. SAM must be frozen and used only in an offline mask precomputation script.
6. Training must load cached SAM masks from `.npz`.
7. Implement CAM from final convolutional features and final linear classifier weights.
8. Implement evidential uncertainty:
   - `evidence = softplus(logits)`
   - `alpha = evidence + 1`
   - `prob = alpha / alpha.sum(dim=1)`
   - `uncertainty = C / alpha.sum(dim=1)`
9. Implement losses:
   - CE
   - EDL NLL: `digamma(S)-digamma(alpha_y)`
   - Dirichlet KL to uniform with annealing
   - SAM-guided uncertainty loss
10. Support config-driven runs.

## Deliverables

Create:

```text
sam_eu_cls/
  requirements.txt
  configs/*.yaml
  scripts/precompute_sam_masks.py
  scripts/train.py
  scripts/evaluate.py
  scripts/visualize_samples.py
  src/data/oxford_pet_binary.py
  src/data/transforms.py
  src/data/sam_cache.py
  src/models/classifier.py
  src/models/cam.py
  src/losses/evidential.py
  src/losses/sam_uncertainty.py
  src/metrics/classification.py
  src/metrics/calibration.py
  src/metrics/uncertainty.py
  src/utils/*.py
```

## Do not

- Do not train SAM.
- Do not backpropagate through SAM.
- Do not run SAM online inside the training loop.
- Do not use random crop until synchronized transforms are implemented.
- Do not call selected SAM masks "ground-truth masks"; call them "selected SAM proposals" or "SAM-guided pseudo masks".

## First tests to run

```bash
python scripts/train.py --config configs/resnet50_ce.yaml --debug
python scripts/train.py --config configs/mobilenetv3_ce.yaml --debug

python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval --max-images 20
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split test --max-images 20

python scripts/train.py --config configs/resnet50_sam_edl.yaml --debug
```

## Acceptance checklist

- [ ] Dataloader returns `image`, `label`, `gt_mask`, `sam_masks`, `sam_valid`, `image_id`.
- [ ] CE runs without SAM cache.
- [ ] EDL runs without SAM cache.
- [ ] SAM-EDL requires SAM cache and provides a helpful error if missing.
- [ ] SAM precompute script creates `.npz` files.
- [ ] `sam_best_iou_mean` is logged.
- [ ] `cam_support_mean` is logged.
- [ ] `u_pred_mean` and `u_target_mean` are logged.
- [ ] Test evaluation saves JSON and CSV.
- [ ] ResNet50 and MobileNetV3-Large both work.
