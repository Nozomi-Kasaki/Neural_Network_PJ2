"""
Train a configurable CIFAR-10 classifier for Project 2 Task 1.

Example:
python train_cifar.py --epochs 120 --model residual --base-channels 64 \
  --depth 3 --activation relu --loss label_smoothing --label-smoothing 0.1 \
  --optimizer adamw --lr 0.001 --weight-decay 0.0005 --dropout 0.1
"""
import argparse
from pathlib import Path

import torch

from data.loaders import get_cifar_loader
from models.vgg import CIFARConvNet, CIFARResidualNet
from metrics import count_parameters
from train_utils import (
    build_criterion,
    build_optimizer,
    build_scheduler,
    ensure_dirs,
    evaluate,
    get_device,
    make_run_name,
    plot_history,
    save_checkpoint,
    save_history_csv,
    save_json,
    set_random_seeds,
    train_one_epoch,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = MODULE_ROOT / 'data'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'reports' / 'task1_cifar'


def parse_channels(channels):
    return tuple(int(value.strip()) for value in channels.split(',') if value.strip())


def build_model(args):
    if args.model == 'residual':
        return CIFARResidualNet(
            base_channels=args.base_channels,
            depth=args.depth,
            activation=args.activation,
            use_batch_norm=args.use_batch_norm,
            dropout=args.dropout,
            use_residual=args.use_residual,
        )
    if args.model == 'convnet':
        return CIFARConvNet(
            channels=parse_channels(args.channels),
            activation=args.activation,
            use_batch_norm=args.use_batch_norm,
            dropout=args.dropout,
        )
    raise ValueError('Unsupported model: {}'.format(args.model))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train a configurable CIFAR-10 classifier.'
    )

    parser.add_argument('--model', choices=['residual', 'convnet'], default='residual')
    parser.add_argument('--base-channels', type=int, default=64,
                        help='Width of the residual model. Try 32, 48, 64.')
    parser.add_argument('--depth', type=int, default=3,
                        help='Residual blocks per stage. Try 2, 3, 4.')
    parser.add_argument('--channels', default='64,128,256',
                        help='Comma separated channels for --model convnet.')
    parser.add_argument('--activation',
                        choices=['relu', 'leaky_relu', 'elu', 'gelu', 'silu', 'mish'],
                        default='relu')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--no-batch-norm', action='store_true')
    parser.add_argument('--no-residual', action='store_true')

    parser.add_argument('--loss',
                        choices=['cross_entropy', 'label_smoothing', 'focal'],
                        default='label_smoothing')
    parser.add_argument('--label-smoothing', type=float, default=0.1)
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument('--optimizer',
                        choices=['sgd', 'adam', 'adamw', 'rmsprop'],
                        default='adamw')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='L2 regularization through the optimizer.')
    parser.add_argument('--l1-lambda', type=float, default=0.0,
                        help='Optional L1 regularization coefficient.')
    parser.add_argument('--scheduler', choices=['none', 'cosine', 'step'],
                        default='cosine')
    parser.add_argument('--step-size', type=int, default=40)
    parser.add_argument('--gamma', type=float, default=0.1)

    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--n-items-train', type=int, default=-1,
                        help='Use a positive value for quick debugging.')
    parser.add_argument('--n-items-val', type=int, default=-1,
                        help='Use a positive value for quick debugging.')
    parser.add_argument('--no-augment', action='store_true')
    parser.add_argument('--cutout', type=int, default=0,
                        help='Enable RandomErasing-style cutout when > 0.')

    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--run-name', default='')

    args = parser.parse_args()
    args.use_batch_norm = not args.no_batch_norm
    args.use_residual = not args.no_residual
    args.augment = not args.no_augment
    if not args.run_name:
        args.run_name = make_run_name(args)
    return args


def main():
    args = parse_args()
    set_random_seeds(args.seed, deterministic=args.deterministic)
    device = get_device(args.device)

    output_dir = Path(args.output_dir)
    model_dir = output_dir / 'models' / args.run_name
    log_dir = output_dir / 'logs'
    figure_dir = output_dir / 'figures'
    ensure_dirs(model_dir, log_dir, figure_dir)

    train_loader = get_cifar_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=True,
        shuffle=True,
        num_workers=args.num_workers,
        n_items=args.n_items_train,
        augment=args.augment,
        pin_memory=device.type == 'cuda',
        cutout=args.cutout,
    )
    val_loader = get_cifar_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=False,
        shuffle=False,
        num_workers=args.num_workers,
        n_items=args.n_items_val,
        augment=False,
        pin_memory=device.type == 'cuda',
    )

    model = build_model(args).to(device)
    criterion = build_criterion(
        args.loss,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
    )
    optimizer = build_optimizer(
        args.optimizer,
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
    )
    scheduler = build_scheduler(
        args.scheduler,
        optimizer,
        epochs=args.epochs,
        step_size=args.step_size,
        gamma=args.gamma,
    )

    args_dict = vars(args).copy()
    args_dict['parameter_count'] = count_parameters(model)
    args_dict['device_resolved'] = str(device)
    save_json(log_dir / '{}_config.json'.format(args.run_name), args_dict)

    history = []
    best_val_accuracy = 0.0
    best_path = model_dir / 'best.pth'
    last_path = model_dir / 'last.pth'

    print('Run:', args.run_name)
    print('Device:', device)
    print('Parameters:', args_dict['parameter_count'])

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            l1_lambda=args.l1_lambda,
            amp=args.amp,
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step()

        best_val_accuracy = max(best_val_accuracy, val_metrics['accuracy'])
        row = {
            'epoch': epoch,
            'lr': current_lr,
            'train_loss': train_metrics['loss'],
            'train_accuracy': train_metrics['accuracy'],
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'best_val_accuracy': best_val_accuracy,
        }
        history.append(row)

        if val_metrics['accuracy'] >= best_val_accuracy:
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_accuracy,
                args_dict,
            )

        print(
            'Epoch {}/{} | lr {:.6g} | train loss {:.4f} acc {:.2f}% | '
            'val loss {:.4f} acc {:.2f}% | best {:.2f}%'.format(
                epoch,
                args.epochs,
                current_lr,
                train_metrics['loss'],
                train_metrics['accuracy'],
                val_metrics['loss'],
                val_metrics['accuracy'],
                best_val_accuracy,
            )
        )

    save_checkpoint(
        last_path,
        model,
        optimizer,
        scheduler,
        args.epochs,
        best_val_accuracy,
        args_dict,
    )
    save_history_csv(log_dir / '{}_history.csv'.format(args.run_name), history)
    plot_history(
        figure_dir / '{}_curves.png'.format(args.run_name),
        history,
        title=args.run_name,
    )
    print('Best validation accuracy: {:.2f}%'.format(best_val_accuracy))
    print('Best checkpoint:', best_path)


if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    main()
