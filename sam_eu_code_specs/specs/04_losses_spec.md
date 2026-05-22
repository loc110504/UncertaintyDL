# 04 — Loss Specification

## 1. Loss variants

Implement three training modes:

```yaml
loss:
  name: "ce"          # standard classifier
  name: "edl"         # evidential classifier
  name: "sam_edl"     # proposed baseline
```

## 2. CE loss

```math
\mathcal{L}_{ce}=CE(z,y)
```

Implementation:

```python
loss = F.cross_entropy(logits, labels)
```

## 3. Evidential classification loss

Use Dirichlet expected negative log-likelihood:

```math
\mathcal{L}_{edl-cls}
=
\psi(S)-\psi(\alpha_y)
```

where:

```math
S=\sum_c \alpha_c
```

Implementation:

```python
def edl_nll_loss(alpha, labels):
    S = alpha.sum(dim=1, keepdim=True)
    alpha_y = alpha.gather(1, labels[:, None])
    loss = torch.digamma(S) - torch.digamma(alpha_y)
    return loss.squeeze(1).mean()
```

## 4. Dirichlet KL regularization

Use KL from adjusted Dirichlet to uniform Dirichlet.

Adjusted alpha:

```math
\tilde{\alpha} = y + (1-y)\odot \alpha
```

This penalizes evidence assigned to incorrect classes.

Implementation target:

```python
def dirichlet_kl_to_uniform(alpha, labels, num_classes):
    onehot = F.one_hot(labels, num_classes).float()
    alpha_tilde = onehot + (1.0 - onehot) * alpha
    beta = torch.ones_like(alpha_tilde)
    return kl_dirichlet(alpha_tilde, beta).mean()
```

KL formula:

```math
KL(Dir(\alpha)||Dir(\beta)) =
\log\Gamma(\sum_i \alpha_i)
-\sum_i \log\Gamma(\alpha_i)
-\log\Gamma(\sum_i \beta_i)
+\sum_i \log\Gamma(\beta_i)
+
\sum_i(\alpha_i-\beta_i)
\left[\psi(\alpha_i)-\psi(\sum_j\alpha_j)\right]
```

Implementation:

```python
def kl_dirichlet(alpha, beta):
    alpha0 = alpha.sum(dim=1, keepdim=True)
    beta0 = beta.sum(dim=1, keepdim=True)

    lnB_alpha = torch.lgamma(alpha).sum(dim=1, keepdim=True) - torch.lgamma(alpha0)
    lnB_beta = torch.lgamma(beta).sum(dim=1, keepdim=True) - torch.lgamma(beta0)

    digamma_alpha = torch.digamma(alpha)
    digamma_alpha0 = torch.digamma(alpha0)

    kl = (lnB_beta - lnB_alpha) + ((alpha - beta) * (digamma_alpha - digamma_alpha0)).sum(dim=1, keepdim=True)
    return kl.squeeze(1)
```

KL annealing:

```python
def kl_weight(epoch, max_weight, anneal_epochs):
    return max_weight * min(1.0, epoch / float(anneal_epochs))
```

## 5. SAM-guided uncertainty loss

### Inputs

```python
alpha: Tensor[B, C]
features: Tensor[B, D, h, w]
classifier_weight: Tensor[C, D]
labels: Tensor[B]
gt_mask: Tensor[B, 1, H, W]
sam_masks: Tensor[B, K, H, W]
sam_valid: Tensor[B, K]
```

### Step 1: predicted uncertainty

```math
u_\text{pred} = \frac{C}{S}
```

Implementation:

```python
S = alpha.sum(dim=1)
u_pred = num_classes / S
```

### Step 2: select SAM mask

Use oracle IoU with ground-truth foreground mask for this proof-of-concept.

```math
m^*=\arg\max_{m_k} IoU(m_k, g)
```

Implementation:

```python
def select_sam_mask_by_gt_iou(sam_masks, sam_valid, gt_mask, eps=1e-6):
    # sam_masks: [B,K,H,W], gt_mask: [B,1,H,W]
    gt = gt_mask[:, 0] > 0.5
    pred = sam_masks > 0.5

    inter = (pred & gt[:, None]).float().sum(dim=(2,3))
    union = (pred | gt[:, None]).float().sum(dim=(2,3))
    iou = inter / (union + eps)

    iou = iou.masked_fill(~sam_valid, -1.0)
    best_idx = iou.argmax(dim=1)
    best_iou = iou.gather(1, best_idx[:, None]).squeeze(1).clamp(min=0.0)

    selected = sam_masks[torch.arange(sam_masks.size(0), device=sam_masks.device), best_idx]
    selected = selected[:, None]
    return selected.float(), best_iou
```

### Step 3: CAM support inside selected mask

Compute CAM for ground-truth class:

```math
A_y = CAM_\theta(x,y)
```

Then:

```math
r =
\frac{\sum A_y \cdot m^*}{\sum A_y + \epsilon}
```

Implementation:

```python
cam = class_activation_map(features, classifier_weight, labels, out_size=gt_mask.shape[-2:])
cam = cam.detach()

cam_support = (cam * selected_mask).sum(dim=(1,2,3)) / (cam.sum(dim=(1,2,3)) + eps)
```

### Step 4: spatial reliability score

```math
q = IoU(m^*,g) \cdot r
```

Implementation:

```python
q = (best_iou * cam_support).clamp(0.0, 1.0)
u_target = (1.0 - q).detach()
```

### Step 5: uncertainty loss

Use MSE by default:

```math
\mathcal{L}_{sam-unc}
=
\frac{1}{B}\sum_i
\left(u_{\text{pred},i}-u_{\text{target},i}\right)^2
```

Implementation:

```python
loss_sam_unc = F.mse_loss(u_pred, u_target)
```

## 6. Full loss

```python
if cfg.loss.name == "ce":
    loss = ce_loss

elif cfg.loss.name == "edl":
    loss_cls = edl_nll_loss(alpha, labels)
    loss_kl = dirichlet_kl_to_uniform(alpha, labels, C)
    loss = loss_cls + kl_w * loss_kl

elif cfg.loss.name == "sam_edl":
    loss_cls = edl_nll_loss(alpha, labels)
    loss_kl = dirichlet_kl_to_uniform(alpha, labels, C)
    loss_sam_unc, aux = sam_guided_uncertainty_loss(...)
    loss = loss_cls + kl_w * loss_kl + lambda_sam * loss_sam_unc
```

## 7. Logging items

Log the following every epoch:

```python
train/loss_total
train/loss_cls
train/loss_kl
train/loss_sam_unc
train/u_pred_mean
train/u_target_mean
train/sam_best_iou_mean
train/cam_support_mean
val/accuracy
val/ece
val/nll
val/brier
val/error_auroc
```

## 8. Stability safeguards

- Clamp alpha minimum indirectly with `alpha = softplus(logits)+1`.
- Clamp target uncertainty to `[0,1]`.
- If a sample has no valid SAM masks, set:
  - selected mask = zeros
  - best_iou = 0
  - u_target = 1
- Start with small `lambda_sam`, e.g. `0.1`.
- Use KL annealing.
