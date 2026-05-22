# 09 — Detailed Agent Task Breakdown

## Phase A — Base project

1. Create package directories under `src/`.
2. Implement YAML config loader.
3. Implement seed utility.
4. Implement logger and TensorBoard writer.
5. Implement checkpoint save/load.

## Phase B — Dataset

1. Implement `OxfordPetBinarySAMDataset`.
2. Implement deterministic transforms.
3. Implement trimap to foreground mask conversion.
4. Implement SAM cache loading and padding.
5. Test dataloader with a single batch.

## Phase C — Models

1. Implement `CAMClassifier` class.
2. Add ResNet50 feature extractor.
3. Add MobileNetV3-Large feature extractor.
4. Add CE and EDL output modes.
5. Implement CAM function.
6. Unit-test output shapes.

## Phase D — Losses

1. Implement CE training path.
2. Implement EDL NLL.
3. Implement Dirichlet KL.
4. Implement SAM mask selection by GT IoU.
5. Implement SAM-guided uncertainty loss.
6. Unit-test with random tensors.

## Phase E — SAM cache

1. Implement SAM import from local repo path.
2. Implement precompute script.
3. Save `.npz`.
4. Implement debug visualization.

## Phase F — Training

1. Implement training loop.
2. Add AMP support.
3. Add debug mode.
4. Add TensorBoard logging.
5. Add checkpointing by best accuracy, ECE, and error AUROC.

## Phase G — Evaluation

1. Implement metrics.
2. Save JSON and CSV predictions.
3. Save summary table.
4. Implement risk-coverage curve.

## Phase H — Experiments

Run 6 core experiments and produce `outputs/runs/summary.csv`.
