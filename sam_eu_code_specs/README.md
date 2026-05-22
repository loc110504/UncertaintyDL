# SAM-Guided Evidential Uncertainty for Dog/Cat Image Classification

This is a **code specification package** for implementing the proposed method:

> Train an image classifier for dog/cat classification. In parallel, use a frozen Segment Anything Model (SAM) to obtain object mask proposals. Use the ground-truth class/foreground mask and the classifier's class activation map to construct a spatial reliability target. Train the classifier with (1) classification loss and (2) SAM-guided evidential uncertainty loss.

The target implementation should support:

- Dataset: `torchvision.datasets.OxfordIIITPet`
- Task: binary cat/dog image classification
- Optional segmentation supervision: use Oxford-IIIT Pet trimap only to select/evaluate the SAM proposal and create the SAM-guided reliability target
- Backbones:
  - ResNet50
  - MobileNetV3-Large
- Model family:
  - CE baseline
  - Evidential Deep Learning baseline
  - SAM-guided evidential uncertainty baseline
- SAM:
  - Use the user's local `segment-anything` repository
  - SAM is frozen
  - SAM masks should be precomputed and cached before classifier training

## Why Oxford-IIIT Pet?

Oxford-IIIT Pet has 37 pet categories with cats and dogs, roughly 200 images per class, and pixel-level trimap segmentation annotations. Torchvision exposes `target_types`, including `binary-category` and `segmentation`, which is ideal for this proof-of-concept.

## Expected project layout

```text
sam_eu_cls/
  README.md
  requirements.txt
  configs/
    resnet50_ce.yaml
    mobilenetv3_ce.yaml
    resnet50_edl.yaml
    mobilenetv3_edl.yaml
    resnet50_sam_edl.yaml
    mobilenetv3_sam_edl.yaml

  scripts/
    precompute_sam_masks.py
    train.py
    evaluate.py
    visualize_samples.py

  src/
    data/
      oxford_pet_binary.py
      transforms.py
      sam_cache.py

    models/
      classifier.py
      cam.py

    losses/
      evidential.py
      sam_uncertainty.py

    metrics/
      classification.py
      calibration.py
      uncertainty.py

    utils/
      config.py
      seed.py
      logging.py
      checkpoint.py
      masks.py

  outputs/
    runs/
    sam_cache/
    checkpoints/
    visualizations/
```

## High-level pipeline

```mermaid
flowchart LR
    X[Input image] --> C[Classifier backbone]
    C --> E[Evidence / Dirichlet alpha]
    E --> P[Class probability + uncertainty]
    C --> CAM[Class activation map for GT class]

    X --> SAM[Frozen SAM]
    SAM --> M[Candidate masks]

    M --> SEL[Select SAM proposal]
    CAM --> SEL
    GT[GT label + optional GT foreground mask] --> SEL

    SEL --> Q[Spatial reliability target]
    Q --> LUNC[SAM-guided uncertainty loss]
    E --> LUNC

    E --> LCLS[Evidential classification loss]
    LCLS --> LTOTAL[Total loss]
    LUNC --> LTOTAL
```

## Core objective

For image `x` with label `y`, classifier outputs evidence:

```math
e = softplus(f_\theta(x)), \quad \alpha = e + 1, \quad S=\sum_c \alpha_c
```

Predictive probability:

```math
p_c = \frac{\alpha_c}{S}
```

Evidential uncertainty:

```math
u_\text{pred} = \frac{C}{S}
```

Frozen SAM produces masks:

```math
\mathcal{M}(x)=\{m_1,\dots,m_K\}
```

For the proof-of-concept, select the SAM proposal closest to the Oxford trimap foreground:

```math
m^*=\arg\max_{m_k \in \mathcal{M}} IoU(m_k, g)
```

Compute CAM for the ground-truth class:

```math
A_y = CAM_\theta(x,y)
```

Compute spatial reliability:

```math
q = IoU(m^*,g) \cdot \frac{\sum_{u,v} A_y(u,v)m^*(u,v)}{\sum_{u,v}A_y(u,v)+\epsilon}
```

Target uncertainty:

```math
u_\text{target}=1-q
```

SAM-guided uncertainty loss:

```math
\mathcal{L}_{sam-unc} = \left(u_\text{pred}-stopgrad(u_\text{target})\right)^2
```

Final loss:

```math
\mathcal{L} =
\mathcal{L}_{edl-cls}
+
\lambda_{sam}\mathcal{L}_{sam-unc}
+
\lambda_{kl}(t)\mathcal{L}_{kl}
```

## References used by this spec

- Segment Anything repository: https://github.com/facebookresearch/segment-anything
- SAM automatic mask generator example: https://github.com/facebookresearch/segment-anything/blob/main/notebooks/automatic_mask_generator_example.ipynb
- Oxford-IIIT Pet official dataset page: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Torchvision OxfordIIITPet docs: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.OxfordIIITPet.html
- Torchvision ResNet50 docs: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html
- Torchvision MobileNetV3-Large docs: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_large.html
- Evidential Deep Learning paper: https://arxiv.org/abs/1806.01768
