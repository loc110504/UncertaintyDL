# 01 — Dataset Specification

## 1. Dataset choice

Use:

```python
torchvision.datasets.OxfordIIITPet
```

with:

```python
target_types=["binary-category", "segmentation"]
```

This gives:

- binary cat/dog class label
- segmentation trimap for the pet foreground

## 2. Split protocol

Torchvision provides:

- `split="trainval"`
- `split="test"`

Create validation split from `trainval`:

```text
trainval -> train 80%, val 20%
test -> test
```

Use fixed seed:

```yaml
seed: 42
```

## 3. Dataset class to implement

Create:

```text
src/data/oxford_pet_binary.py
```

Class:

```python
class OxfordPetBinarySAMDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        image_size: int,
        sam_cache_dir: Optional[str],
        use_sam_cache: bool,
        use_segmentation: bool,
        foreground_mode: str,
        transform_mode: str,
        download: bool = True,
    ):
        pass
```

## 4. Returned sample dictionary

Each `__getitem__` must return:

```python
{
    "image": FloatTensor[3, H, W],
    "label": LongTensor[],                # 0/1 binary cat/dog label as provided by torchvision
    "gt_mask": FloatTensor[1, H, W],      # foreground pet mask from trimap
    "sam_masks": FloatTensor[K, H, W],    # cached SAM proposals, padded/truncated to max_masks
    "sam_valid": BoolTensor[K],           # valid mask indicator
    "image_id": str,                      # stable id, e.g. file stem
    "path": str,
}
```

## 5. Image preprocessing

For the first baseline, keep transforms deterministic so SAM masks, CAM, and GT masks are aligned.

Recommended:

```python
image:
    Resize((image_size, image_size))
    ToTensor()
    Normalize(mean=ImageNet mean, std=ImageNet std)

gt_mask and sam_masks:
    Resize((image_size, image_size), interpolation=NEAREST)
    Convert to float in {0,1}
```

Avoid random crop in the first implementation. If augmentation is later needed, use synchronized geometric transforms for image, gt_mask, and sam_masks.

## 6. Foreground mask extraction from trimap

Oxford trimaps are encoded as foreground/background/border. Make the mapping configurable.

Required function:

```python
def trimap_to_binary_mask(trimap: PIL.Image.Image, foreground_mode: str) -> np.ndarray:
    """
    foreground_mode:
      - "fg_only": foreground pixels only
      - "fg_plus_border": foreground + border pixels
    returns binary mask [H, W] in {0, 1}
    """
```

Recommended defaults:

```yaml
foreground_mode: "fg_plus_border"
```

Implementation must print or log unique values of the trimap for the first few samples to verify mapping.

Suggested robust implementation:

```python
arr = np.array(trimap)

if foreground_mode == "fg_only":
    # Oxford trimap convention is commonly foreground=1.
    mask = (arr == 1)
elif foreground_mode == "fg_plus_border":
    # Treat all non-background pixels as object support.
    # Background is commonly 2.
    mask = (arr != 2)
else:
    raise ValueError(...)
```

## 7. SAM cache loading

Each sample has a file:

```text
{sam_cache_dir}/{split}/{image_id}.npz
```

with keys:

```python
masks: uint8[K, H_original, W_original]
scores: float32[K]
areas: float32[K]
boxes: float32[K, 4]
orig_size: int64[2]
```

Dataset should:

1. load masks if file exists;
2. resize to `image_size x image_size`;
3. sort by `scores` or keep as precomputed;
4. pad/truncate to `max_masks`.

If missing cache and `use_sam_cache=True`, raise a clear error:

```text
SAM cache missing for image_id=xxx. Run scripts/precompute_sam_masks.py first.
```

## 8. Label names

Do not hard-code label names inside losses. Store names only for logging:

```python
class_names = ["cat", "dog"]  # verify mapping from torchvision binary target
```

The agent should verify the mapping by printing several file names and labels.
