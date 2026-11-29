"""Evaluation of top-1 accuracy / loss."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += F.cross_entropy(out.float(), y, reduction="sum").item()
        correct += out.argmax(1).eq(y).sum().item()
        total += y.size(0)
    return loss_sum / total, 100.0 * correct / total
