# 02 — SAM Mask Precomputation Specification

## 1. Goal

Precompute SAM mask proposals offline and cache them as `.npz` files. Do **not** run SAM during classifier training.

## 2. User setup assumption

The user already downloaded the `segment-anything` repository locally.

Expected environment variable or config field:

```yaml
sam:
  repo_path: "./segment-anything"
  checkpoint: "./checkpoints/sam_vit_b_01ec64.pth"
  model_type: "vit_b"
```

Training code should add the SAM repo path to Python path:

```python
import sys
sys.path.insert(0, cfg.sam.repo_path)
```

Then import:

```python
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
```

## 3. Script to implement

Create:

```text
scripts/precompute_sam_masks.py
```

CLI:

```bash
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split test
```

Arguments:

```python
--config
--split              # trainval or test
--overwrite          # optional
--max-images         # optional for debugging
--device             # cuda or cpu
```

## 4. SAM automatic mask generator config

Recommended default:

```yaml
sam:
  mask_generator:
    points_per_side: 32
    pred_iou_thresh: 0.88
    stability_score_thresh: 0.95
    crop_n_layers: 0
    crop_n_points_downscale_factor: 1
    min_mask_region_area: 100
  max_masks_per_image: 32
  sort_by: "predicted_iou"
```

## 5. Precompute algorithm

For each image:

1. Load original RGB image from OxfordIIITPet.
2. Convert PIL to RGB numpy array.
3. Run:

```python
anns = mask_generator.generate(image_np)
```

4. Sort annotations by selected key:

```python
if sort_by == "predicted_iou":
    anns = sorted(anns, key=lambda a: a.get("predicted_iou", 0), reverse=True)
elif sort_by == "area":
    anns = sorted(anns, key=lambda a: a.get("area", 0), reverse=True)
```

5. Keep top `max_masks_per_image`.
6. Save:

```python
np.savez_compressed(
    out_path,
    masks=np.stack([ann["segmentation"].astype(np.uint8) for ann in anns]),
    scores=np.array([ann.get("predicted_iou", 0.0) for ann in anns], dtype=np.float32),
    stability=np.array([ann.get("stability_score", 0.0) for ann in anns], dtype=np.float32),
    areas=np.array([ann.get("area", 0.0) for ann in anns], dtype=np.float32),
    boxes=np.array([ann.get("bbox", [0,0,0,0]) for ann in anns], dtype=np.float32),
    orig_size=np.array(image_np.shape[:2], dtype=np.int64),
)
```

If no masks are returned, save empty arrays and handle later.

## 6. Cache path

Use:

```text
data/sam_cache/{model_type}/oxford_pet/{split}/{image_id}.npz
```

Example:

```text
data/sam_cache/vit_b/oxford_pet/trainval/Abyssinian_1.npz
```

## 7. Sanity visualization

Implement:

```text
scripts/visualize_samples.py
```

It should save:

```text
outputs/visualizations/{image_id}_sam_overlay.png
```

Overlay:

- original image
- GT foreground mask
- top 3 SAM masks
- selected SAM mask
- classifier CAM after training

## 8. Performance notes

SAM automatic mask generation is expensive. For the first run:

```bash
python scripts/precompute_sam_masks.py --config configs/resnet50_sam_edl.yaml --split trainval --max-images 20
```

Then debug dataloader and mask selection before computing all masks.
