from __future__ import annotations

import torch
import torch.nn.functional as F


def edl_nll_loss(alpha: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    strength = alpha.sum(dim=1, keepdim=True)
    alpha_y = alpha.gather(1, labels[:, None])
    loss = torch.digamma(strength) - torch.digamma(alpha_y)
    return loss.squeeze(1).mean()


def kl_dirichlet(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    alpha0 = alpha.sum(dim=1, keepdim=True)
    beta0 = beta.sum(dim=1, keepdim=True)

    ln_b_alpha = torch.lgamma(alpha).sum(dim=1, keepdim=True) - torch.lgamma(alpha0)
    ln_b_beta = torch.lgamma(beta).sum(dim=1, keepdim=True) - torch.lgamma(beta0)

    digamma_alpha = torch.digamma(alpha)
    digamma_alpha0 = torch.digamma(alpha0)

    kl = (ln_b_beta - ln_b_alpha) + (
        (alpha - beta) * (digamma_alpha - digamma_alpha0)
    ).sum(dim=1, keepdim=True)
    return kl.squeeze(1)


def dirichlet_kl_to_uniform(
    alpha: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    onehot = F.one_hot(labels, num_classes=num_classes).float()
    alpha_tilde = onehot + (1.0 - onehot) * alpha
    beta = torch.ones_like(alpha_tilde)
    return kl_dirichlet(alpha_tilde, beta).mean()


def kl_weight(epoch: int, max_weight: float, anneal_epochs: int) -> float:
    if anneal_epochs <= 0:
        return max_weight
    return max_weight * min(1.0, epoch / float(anneal_epochs))
