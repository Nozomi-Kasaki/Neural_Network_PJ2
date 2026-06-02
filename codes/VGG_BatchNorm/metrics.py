"""
Metrics used by CIFAR-10 experiments.
"""
import torch


def accuracy_from_logits(logits, targets, topk=(1,)):
    """Return top-k accuracies as percentages."""
    with torch.no_grad():
        max_k = max(topk)
        batch_size = targets.size(0)
        _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))

        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            results.append(correct_k.mul_(100.0 / batch_size).item())
        return results


def count_parameters(model, trainable_only=True):
    parameters = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)
