# LwF (Learning without Forgetting) distillation loss for domain adaptation
# Adapted for YOLOv8/v11: operates on concatenated class logits (scores tensor)
# Uses KL divergence between old (teacher) and new (student) model class predictions

import torch
import torch.nn.functional as F


def distill_loss_v8(new_scores, old_scores, nc, temperature=1.0):
    old_cls = old_scores
    new_cls = new_scores
    if new_cls.dim() == 3 and old_cls.dim() == 3:
        if new_cls.shape[1] != nc:
            new_cls = new_cls[:, :nc, :]
        if old_cls.shape[1] != nc:
            old_cls = old_cls[:, :nc, :]

    old_probs = F.softmax(old_cls / temperature, dim=1).detach()
    new_log_probs = F.log_softmax(new_cls / temperature, dim=1)

    return F.kl_div(
        new_log_probs, old_probs, reduction="batchmean", log_target=False
    ) * (temperature ** 2)
