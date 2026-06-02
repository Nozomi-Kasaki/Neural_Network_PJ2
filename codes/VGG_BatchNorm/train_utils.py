"""
Shared training utilities for CIFAR-10 experiments.
"""
import csv
from contextlib import nullcontext
import json
import os
import random
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from metrics import accuracy_from_logits


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        return ((1.0 - pt) ** self.gamma * ce_loss).mean()


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self):
        return self.sum / max(1, self.count)

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n


def set_random_seeds(seed_value=2026, deterministic=False):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_name='auto'):
    if device_name != 'auto':
        return torch.device(device_name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_criterion(name='cross_entropy', label_smoothing=0.0, focal_gamma=2.0):
    name = name.lower()
    if name == 'cross_entropy':
        return nn.CrossEntropyLoss()
    if name == 'label_smoothing':
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == 'focal':
        return FocalLoss(gamma=focal_gamma)
    raise ValueError('Unsupported loss function: {}'.format(name))


def build_optimizer(name, parameters, lr, weight_decay=0.0, momentum=0.9):
    name = name.lower()
    if name == 'sgd':
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    if name == 'adam':
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == 'adamw':
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == 'rmsprop':
        return torch.optim.RMSprop(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    raise ValueError('Unsupported optimizer: {}'.format(name))


def build_scheduler(name, optimizer, epochs, step_size=30, gamma=0.1):
    name = name.lower()
    if name == 'none':
        return None
    if name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
        )
    raise ValueError('Unsupported scheduler: {}'.format(name))


def l1_regularization(model):
    reg = None
    for param in model.parameters():
        if param.requires_grad:
            term = param.abs().sum()
            reg = term if reg is None else reg + term
    return reg


def train_one_epoch(model, loader, criterion, optimizer, device,
                    l1_lambda=0.0, amp=False):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    use_amp = amp and device.type == 'cuda'
    if hasattr(torch, 'amp'):
        try:
            scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        except TypeError:
            scaler = torch.amp.GradScaler(enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if hasattr(torch, 'amp'):
            autocast_context = torch.amp.autocast(device_type=device.type, enabled=use_amp)
        elif use_amp:
            autocast_context = torch.cuda.amp.autocast(enabled=True)
        else:
            autocast_context = nullcontext()
        with autocast_context:
            logits = model(inputs)
            loss = criterion(logits, targets)
            if l1_lambda > 0:
                loss = loss + l1_lambda * l1_regularization(model)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        acc1 = accuracy_from_logits(logits.detach(), targets, topk=(1,))[0]
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(acc1, batch_size)

    return {'loss': loss_meter.avg, 'accuracy': acc_meter.avg}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        batch_size = targets.size(0)
        acc1 = accuracy_from_logits(logits, targets, topk=(1,))[0]
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(acc1, batch_size)

    return {'loss': loss_meter.avg, 'accuracy': acc_meter.avg}


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_accuracy,
                    args_dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_accuracy': best_accuracy,
        'args': args_dict,
    }, str(path))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_history_csv(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'epoch',
        'lr',
        'train_loss',
        'train_accuracy',
        'val_loss',
        'val_accuracy',
        'best_val_accuracy',
    ]
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def plot_history(path, history, title='CIFAR-10 training'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row['epoch'] for row in history]
    train_loss = [row['train_loss'] for row in history]
    val_loss = [row['val_loss'] for row in history]
    train_acc = [row['train_accuracy'] for row in history]
    val_acc = [row['val_accuracy'] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label='train')
    axes[0].plot(epochs, val_loss, label='val')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].set_title('Loss')
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label='train')
    axes[1].plot(epochs, val_acc, label='val')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)


def make_run_name(args):
    parts = [
        args.model,
        'act-{}'.format(args.activation),
        'loss-{}'.format(args.loss),
        'opt-{}'.format(args.optimizer),
        'lr-{}'.format(args.lr),
        'wd-{}'.format(args.weight_decay),
    ]
    if args.model == 'residual':
        parts.extend([
            'base-{}'.format(args.base_channels),
            'depth-{}'.format(args.depth),
            'res-{}'.format(int(args.use_residual)),
        ])
    else:
        parts.append('ch-{}'.format(args.channels.replace(',', '-')))
    return '_'.join(parts)


def ensure_dirs(*paths):
    for path in paths:
        os.makedirs(path, exist_ok=True)
