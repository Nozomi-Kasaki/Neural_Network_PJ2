"""
Task 2 experiments: compare VGG-A with and without BatchNorm.

The script trains VGG-A and VGG-A-BatchNorm on CIFAR-10 for a set of learning
rates, records per-step losses and gradients, and plots:
  1. BN vs no-BN training curves.
  2. Loss landscape envelopes across learning rates.
  3. Gradient stability summaries.

Example:
python VGG_Loss_Landscape.py --epochs 20 --lrs 0.001,0.002,0.0001,0.0005

Quick smoke test:
python VGG_Loss_Landscape.py --quick --epochs 1 --lrs 0.001
"""
import argparse
import csv
import copy
import json
import random
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data.loaders import get_cifar_loader
from metrics import accuracy_from_logits, count_parameters
from models.vgg import VGG_A, VGG_A_BatchNorm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = MODULE_ROOT / 'data'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'reports' / 'task2_batchnorm'


MODEL_BUILDERS = {
    'no_bn': VGG_A,
    'bn': VGG_A_BatchNorm,
}


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(',') if item.strip()]


def parse_model_list(value):
    models = [item.strip() for item in value.split(',') if item.strip()]
    if value == 'both':
        return ['no_bn', 'bn']
    unknown = [model for model in models if model not in MODEL_BUILDERS]
    if unknown:
        raise ValueError('Unknown model(s): {}'.format(', '.join(unknown)))
    return models


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run BatchNorm comparison experiments for Project 2 Task 2.'
    )
    parser.add_argument('--models', default='both',
                        help='Comma-separated list from no_bn,bn, or "both".')
    parser.add_argument('--lrs', default='0.001,0.002,0.0001,0.0005',
                        help='Comma-separated learning rates for landscape.')
    parser.add_argument('--compare-lr', type=float, default=0.001,
                        help='Learning rate used for the BN vs no-BN curve plot.')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--optimizer', choices=['adam', 'sgd'], default='adam')
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--n-items-train', type=int, default=-1)
    parser.add_argument('--n-items-val', type=int, default=-1)
    parser.add_argument('--no-download', action='store_true',
                        help='Do not let torchvision download or re-extract CIFAR-10.')
    parser.add_argument('--fake-data', action='store_true',
                        help='Use synthetic data for pipeline smoke tests only.')
    parser.add_argument('--augment', action='store_true',
                        help='Use random crop/flip. Disabled by default for cleaner landscape curves.')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--vary-seed-by-lr', action='store_true',
                        help='Use different shuffle seeds for different learning rates. Disabled by default for fair LR comparisons.')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--smooth-window', type=int, default=25)
    parser.add_argument('--save-checkpoints', action='store_true')
    parser.add_argument('--quick', action='store_true',
                        help='Use tiny subsets and num_workers=0 for pipeline checks.')
    return parser.parse_args()


def set_random_seeds(seed_value=2026):
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)


def get_device(device_name='auto'):
    if device_name != 'auto':
        return torch.device(device_name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def ensure_dirs(*paths):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def build_model(model_name):
    return MODEL_BUILDERS[model_name]()


def build_fake_loader(n_items, batch_size, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n_items, 3, 32, 32, generator=generator)
    targets = torch.randint(0, 10, (n_items,), generator=generator)
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


def build_optimizer(name, model, lr, momentum=0.9, weight_decay=0.0):
    if name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == 'sgd':
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    raise ValueError('Unsupported optimizer: {}'.format(name))


def safe_lr_name(lr):
    return str(lr).replace('.', 'p').replace('-', 'm')


def run_name(model_name, lr):
    return '{}_lr{}'.format(model_name, safe_lr_name(lr))


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    acc_sum = 0.0
    count = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        batch_size = targets.size(0)
        acc = accuracy_from_logits(logits, targets, topk=(1,))[0]
        loss_sum += loss.item() * batch_size
        acc_sum += acc * batch_size
        count += batch_size
    return {
        'loss': loss_sum / max(1, count),
        'accuracy': acc_sum / max(1, count),
    }


def final_layer_gradient(model):
    layer = model.classifier[-1]
    if layer.weight.grad is None:
        return None
    return layer.weight.grad.detach().flatten().float().cpu()


def train_one_run(model, optimizer, criterion, train_loader, val_loader,
                  device, epochs, model_name, lr):
    model.to(device)
    epoch_rows = []
    step_rows = []
    best_accuracy = 0.0
    best_epoch = 0
    previous_grad = None
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        acc_sum = 0.0
        count = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()

            grad = final_layer_gradient(model)
            grad_norm = float(grad.norm().item()) if grad is not None else 0.0
            grad_cosine = ''
            grad_delta_norm = ''
            if grad is not None and previous_grad is not None:
                grad_cosine = float(F.cosine_similarity(
                    grad.unsqueeze(0),
                    previous_grad.unsqueeze(0),
                    dim=1,
                    eps=1e-12,
                ).item())
                grad_delta_norm = float((grad - previous_grad).norm().item())
            if grad is not None:
                previous_grad = grad.clone()

            optimizer.step()

            batch_size = targets.size(0)
            acc = accuracy_from_logits(logits.detach(), targets, topk=(1,))[0]
            loss_sum += loss.item() * batch_size
            acc_sum += acc * batch_size
            count += batch_size
            global_step += 1

            step_rows.append({
                'model': model_name,
                'lr': lr,
                'global_step': global_step,
                'epoch': epoch,
                'batch': batch_idx,
                'train_loss': loss.item(),
                'train_accuracy': acc,
                'grad_norm': grad_norm,
                'grad_cosine_to_previous': grad_cosine,
                'grad_delta_norm': grad_delta_norm,
            })

        train_loss = loss_sum / max(1, count)
        train_accuracy = acc_sum / max(1, count)
        val_metrics = evaluate(model, val_loader, criterion, device)

        if val_metrics['accuracy'] > best_accuracy:
            best_accuracy = val_metrics['accuracy']
            best_epoch = epoch

        epoch_rows.append({
            'model': model_name,
            'lr': lr,
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_accuracy,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'best_val_accuracy': best_accuracy,
        })

        print(
            '{} lr={} epoch {}/{} | train loss {:.4f} acc {:.2f}% | '
            'val loss {:.4f} acc {:.2f}% | best {:.2f}%'.format(
                model_name,
                lr,
                epoch,
                epochs,
                train_loss,
                train_accuracy,
                val_metrics['loss'],
                val_metrics['accuracy'],
                best_accuracy,
            )
        )

    return epoch_rows, step_rows, best_accuracy, best_epoch


def moving_average(values, window):
    arr = np.asarray(values, dtype=float)
    if window <= 1 or len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(arr, kernel, mode='same')


def build_loss_envelopes(step_rows_by_run, models):
    envelopes = {}
    for model_name in models:
        loss_lists = []
        for (run_model, _lr), rows in step_rows_by_run.items():
            if run_model != model_name:
                continue
            loss_lists.append([float(row['train_loss']) for row in rows])
        if not loss_lists:
            continue
        min_len = min(len(losses) for losses in loss_lists)
        stacked = np.asarray([losses[:min_len] for losses in loss_lists], dtype=float)
        envelopes[model_name] = {
            'min': stacked.min(axis=0),
            'max': stacked.max(axis=0),
            'mean': stacked.mean(axis=0),
        }
    return envelopes


def plot_loss_landscape(path, envelopes, smooth_window):
    colors = {
        'no_bn': '#b84a62',
        'bn': '#1f7a8c',
    }
    labels = {
        'no_bn': 'VGG-A without BN',
        'bn': 'VGG-A with BN',
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name, envelope in envelopes.items():
        steps = np.arange(1, len(envelope['mean']) + 1)
        min_curve = moving_average(envelope['min'], smooth_window)
        max_curve = moving_average(envelope['max'], smooth_window)
        mean_curve = moving_average(envelope['mean'], smooth_window)
        color = colors.get(model_name, None)
        ax.fill_between(steps, min_curve, max_curve, color=color, alpha=0.18)
        ax.plot(steps, mean_curve, color=color, linewidth=1.8,
                label=labels.get(model_name, model_name))
    ax.set_title('Loss Landscape Envelope Across Learning Rates')
    ax.set_xlabel('Training step')
    ax.set_ylabel('Training loss')
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)


def plot_training_curves(path, epoch_rows_by_run, compare_lr):
    selected = {}
    for (model_name, lr), rows in epoch_rows_by_run.items():
        if abs(float(lr) - float(compare_lr)) < 1e-12:
            selected[model_name] = rows
    if len(selected) < 1:
        return

    colors = {
        'no_bn': '#b84a62',
        'bn': '#1f7a8c',
    }
    labels = {
        'no_bn': 'without BN',
        'bn': 'with BN',
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model_name, rows in selected.items():
        epochs = [int(row['epoch']) for row in rows]
        train_loss = [float(row['train_loss']) for row in rows]
        val_loss = [float(row['val_loss']) for row in rows]
        train_acc = [float(row['train_accuracy']) for row in rows]
        val_acc = [float(row['val_accuracy']) for row in rows]
        color = colors.get(model_name, None)
        label = labels.get(model_name, model_name)
        axes[0].plot(epochs, train_loss, color=color, linestyle='-', label='train {}'.format(label))
        axes[0].plot(epochs, val_loss, color=color, linestyle='--', label='val {}'.format(label))
        axes[1].plot(epochs, train_acc, color=color, linestyle='-', label='train {}'.format(label))
        axes[1].plot(epochs, val_acc, color=color, linestyle='--', label='val {}'.format(label))

    axes[0].set_title('Loss at lr={}'.format(compare_lr))
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_title('Accuracy at lr={}'.format(compare_lr))
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)


def summarize_gradients(step_rows):
    cosine_values = []
    delta_values = []
    norm_values = []
    for row in step_rows:
        norm_values.append(float(row['grad_norm']))
        if row['grad_cosine_to_previous'] != '':
            cosine_values.append(float(row['grad_cosine_to_previous']))
        if row['grad_delta_norm'] != '':
            delta_values.append(float(row['grad_delta_norm']))
    return {
        'mean_grad_norm': float(np.mean(norm_values)) if norm_values else 0.0,
        'mean_grad_cosine': float(np.mean(cosine_values)) if cosine_values else 0.0,
        'mean_grad_delta_norm': float(np.mean(delta_values)) if delta_values else 0.0,
        'max_grad_delta_norm': float(np.max(delta_values)) if delta_values else 0.0,
    }


def plot_gradient_summary(path, summary_rows):
    if not summary_rows:
        return
    grouped = {}
    for row in summary_rows:
        grouped.setdefault(row['model'], []).append(row)

    models = list(grouped.keys())
    mean_cosines = [
        np.mean([float(row['mean_grad_cosine']) for row in grouped[model]])
        for model in models
    ]
    mean_deltas = [
        np.mean([float(row['mean_grad_delta_norm']) for row in grouped[model]])
        for model in models
    ]

    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(x, mean_cosines, color=['#b84a62' if m == 'no_bn' else '#1f7a8c' for m in models])
    axes[0].set_xticks(x, models)
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_title('Gradient Predictiveness')
    axes[0].set_ylabel('Mean cosine to previous step')
    axes[0].grid(True, axis='y', alpha=0.25)

    axes[1].bar(x, mean_deltas, color=['#b84a62' if m == 'no_bn' else '#1f7a8c' for m in models])
    axes[1].set_xticks(x, models)
    axes[1].set_title('Gradient Change')
    axes[1].set_ylabel('Mean gradient delta norm')
    axes[1].grid(True, axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)


def write_envelope_csv(path, envelopes):
    rows = []
    for model_name, envelope in envelopes.items():
        for idx in range(len(envelope['mean'])):
            rows.append({
                'model': model_name,
                'global_step': idx + 1,
                'min_loss': float(envelope['min'][idx]),
                'max_loss': float(envelope['max'][idx]),
                'mean_loss': float(envelope['mean'][idx]),
            })
    write_csv(path, rows, ['model', 'global_step', 'min_loss', 'max_loss', 'mean_loss'])


def main():
    args = parse_args()
    models = parse_model_list(args.models)
    lrs = parse_float_list(args.lrs)
    device = get_device(args.device)

    if args.quick:
        args.epochs = max(1, args.epochs)
        if args.n_items_train < 0:
            args.n_items_train = 512
        if args.n_items_val < 0:
            args.n_items_val = 256
        args.num_workers = 0

    output_dir = Path(args.output_dir)
    log_dir = output_dir / 'logs'
    figure_dir = output_dir / 'figures'
    model_dir = output_dir / 'models'
    ensure_dirs(output_dir, log_dir, figure_dir)
    if args.save_checkpoints:
        ensure_dirs(model_dir)

    save_json(output_dir / 'task2_config.json', vars(args).copy())

    print('Device:', device)
    print('Models:', ', '.join(models))
    print('Learning rates:', ', '.join(str(lr) for lr in lrs))

    if args.fake_data:
        train_n = args.n_items_train if args.n_items_train > 0 else 512
        val_n = args.n_items_val if args.n_items_val > 0 else 256
        train_loader = build_fake_loader(train_n, args.batch_size, True, args.seed)
        val_loader = build_fake_loader(val_n, args.batch_size, False, args.seed + 1)
    else:
        train_loader = get_cifar_loader(
            root=args.data_root,
            batch_size=args.batch_size,
            train=True,
            shuffle=True,
            num_workers=args.num_workers,
            n_items=args.n_items_train,
            augment=args.augment,
            download=not args.no_download,
            pin_memory=device.type == 'cuda',
        )
        val_loader = get_cifar_loader(
            root=args.data_root,
            batch_size=args.batch_size,
            train=False,
            shuffle=False,
            num_workers=args.num_workers,
            n_items=args.n_items_val,
            augment=False,
            download=not args.no_download,
            pin_memory=device.type == 'cuda',
        )

    criterion = nn.CrossEntropyLoss()
    summary_rows = []
    epoch_rows_by_run = {}
    step_rows_by_run = {}

    for model_name in models:
        set_random_seeds(args.seed)
        initial_model = build_model(model_name)
        initial_state = copy.deepcopy(initial_model.state_dict())
        parameter_count = count_parameters(initial_model)

        for lr_index, lr in enumerate(lrs):
            run_seed = args.seed + lr_index if args.vary_seed_by_lr else args.seed
            set_random_seeds(run_seed)
            model = build_model(model_name)
            model.load_state_dict(initial_state)
            optimizer = build_optimizer(
                args.optimizer,
                model,
                lr=lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )

            name = run_name(model_name, lr)
            print('\nRun:', name)
            print('Parameters:', parameter_count)

            epoch_rows, step_rows, best_accuracy, best_epoch = train_one_run(
                model,
                optimizer,
                criterion,
                train_loader,
                val_loader,
                device,
                args.epochs,
                model_name,
                lr,
            )
            epoch_rows_by_run[(model_name, lr)] = epoch_rows
            step_rows_by_run[(model_name, lr)] = step_rows

            write_csv(
                log_dir / '{}_history.csv'.format(name),
                epoch_rows,
                [
                    'model',
                    'lr',
                    'epoch',
                    'train_loss',
                    'train_accuracy',
                    'val_loss',
                    'val_accuracy',
                    'best_val_accuracy',
                ],
            )
            write_csv(
                log_dir / '{}_steps.csv'.format(name),
                step_rows,
                [
                    'model',
                    'lr',
                    'global_step',
                    'epoch',
                    'batch',
                    'train_loss',
                    'train_accuracy',
                    'grad_norm',
                    'grad_cosine_to_previous',
                    'grad_delta_norm',
                ],
            )

            gradient_summary = summarize_gradients(step_rows)
            final_row = epoch_rows[-1]
            summary = {
                'run_name': name,
                'model': model_name,
                'lr': lr,
                'optimizer': args.optimizer,
                'parameters': parameter_count,
                'epochs': args.epochs,
                'best_epoch': best_epoch,
                'best_val_accuracy': best_accuracy,
                'best_val_error': 100.0 - best_accuracy,
                'final_train_loss': final_row['train_loss'],
                'final_train_accuracy': final_row['train_accuracy'],
                'final_val_loss': final_row['val_loss'],
                'final_val_accuracy': final_row['val_accuracy'],
            }
            summary.update(gradient_summary)
            summary_rows.append(summary)

            if args.save_checkpoints:
                torch.save(
                    {
                        'model_state_dict': model.state_dict(),
                        'args': vars(args).copy(),
                        'model': model_name,
                        'lr': lr,
                        'best_val_accuracy': best_accuracy,
                        'best_epoch': best_epoch,
                    },
                    str(model_dir / '{}_last.pth'.format(name)),
                )

    write_csv(
        output_dir / 'summary.csv',
        summary_rows,
        [
            'run_name',
            'model',
            'lr',
            'optimizer',
            'parameters',
            'epochs',
            'best_epoch',
            'best_val_accuracy',
            'best_val_error',
            'final_train_loss',
            'final_train_accuracy',
            'final_val_loss',
            'final_val_accuracy',
            'mean_grad_norm',
            'mean_grad_cosine',
            'mean_grad_delta_norm',
            'max_grad_delta_norm',
        ],
    )

    envelopes = build_loss_envelopes(step_rows_by_run, models)
    write_envelope_csv(output_dir / 'loss_landscape_envelope.csv', envelopes)
    plot_loss_landscape(
        figure_dir / 'loss_landscape_bn_vs_no_bn.png',
        envelopes,
        args.smooth_window,
    )
    plot_training_curves(
        figure_dir / 'bn_vs_no_bn_curves.png',
        epoch_rows_by_run,
        args.compare_lr,
    )
    plot_gradient_summary(
        figure_dir / 'gradient_stability_summary.png',
        summary_rows,
    )

    print('\nSummary saved to:', output_dir / 'summary.csv')
    print('Figures saved to:', figure_dir)


if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    main()
