# 08 — Run Commands

## 1. Install

```bash
cd sam_eu_cls
python -m venv .venv
source .venv/bin/activate

pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn matplotlib tqdm pyyaml pillow opencv-python tensorboard
pip install git+https://github.com/facebookresearch/segment-anything.git
```

If you want to use the local SAM repo instead of pip:

```bash
export PYTHONPATH=/path/to/segment-anything:$PYTHONPATH
```

## 2. Download/check SAM checkpoint

Example expected location:

```text
checkpoints/sam_vit_b_01ec64.pth
```

Update config if needed:

```yaml
sam:
  checkpoint: "/absolute/path/to/sam_vit_b_01ec64.pth"
  repo_path: "/absolute/path/to/segment-anything"
```

## 3. Smoke-test CE

```bash
python scripts/train.py --config configs/resnet50_ce.yaml --debug
python scripts/train.py --config configs/mobilenetv3_ce.yaml --debug
```

## 4. Precompute SAM masks

```bash
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split test
```

For quick test:

```bash
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval --max-images 20
```

## 5. Train all main models

```bash
python scripts/train.py --config configs/resnet50_ce.yaml
python scripts/train.py --config configs/resnet50_edl.yaml
python scripts/train.py --config configs/resnet50_sam_edl.yaml

python scripts/train.py --config configs/mobilenetv3_ce.yaml
python scripts/train.py --config configs/mobilenetv3_edl.yaml
python scripts/train.py --config configs/mobilenetv3_sam_edl.yaml
```

## 6. Evaluate

```bash
python scripts/evaluate.py --config configs/resnet50_sam_edl.yaml \
  --checkpoint outputs/checkpoints/resnet50_sam_edl/best_error_auroc.pt \
  --split test
```

## 7. Visualize

```bash
python scripts/visualize_samples.py --config configs/resnet50_sam_edl.yaml \
  --checkpoint outputs/checkpoints/resnet50_sam_edl/best_error_auroc.pt \
  --num-samples 16
```
