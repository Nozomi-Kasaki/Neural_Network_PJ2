"""
Run Task 1 ablation experiments.

Use --dry-run first to inspect commands:
python run_ablation.py --dry-run

Quick smoke run:
python run_ablation.py --quick --only recommended,activation_gelu
"""
import argparse
import subprocess
import sys
from pathlib import Path

from train_cifar import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_DIR


SCRIPT = Path(__file__).resolve().parent / 'train_cifar.py'


EXPERIMENTS = {
    # All experiments keep the recommended augmentation/regularization setup
    # unless that setting is the variable being tested.
    'recommended': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--label-smoothing', '0.1',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'cutout_0': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--label-smoothing', '0.1',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
    ],
    'cutout_4': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--label-smoothing', '0.1',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '4',
    ],
    'filters_32': [
        '--model', 'residual',
        '--base-channels', '32',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'filters_48': [
        '--model', 'residual',
        '--base-channels', '48',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'activation_gelu': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'gelu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'activation_silu': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'silu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'loss_ce': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'cross_entropy',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'loss_focal': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'focal',
        '--focal-gamma', '2.0',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'optimizer_sgd': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--optimizer', 'sgd',
        '--lr', '0.1',
        '--momentum', '0.9',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
    'no_residual': [
        '--model', 'residual',
        '--base-channels', '64',
        '--depth', '3',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.1',
        '--scheduler', 'cosine',
        '--cutout', '16',
        '--no-residual',
    ],
    'plain_convnet': [
        '--model', 'convnet',
        '--channels', '64,128,256',
        '--activation', 'relu',
        '--loss', 'label_smoothing',
        '--optimizer', 'adamw',
        '--lr', '0.001',
        '--weight-decay', '0.0005',
        '--dropout', '0.2',
        '--scheduler', 'cosine',
        '--cutout', '16',
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(description='Run CIFAR-10 ablations.')
    parser.add_argument('--only', default='',
                        help='Comma-separated experiment names. Empty means all.')
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--quick', action='store_true',
                        help='Use tiny subsets and 2 epochs to test the pipeline.')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args()


def selected_experiments(only):
    if not only:
        return list(EXPERIMENTS.keys())
    names = [name.strip() for name in only.split(',') if name.strip()]
    unknown = [name for name in names if name not in EXPERIMENTS]
    if unknown:
        raise ValueError('Unknown experiments: {}'.format(', '.join(unknown)))
    return names


def main():
    args = parse_args()
    names = selected_experiments(args.only)

    for name in names:
        command = [
            sys.executable,
            str(SCRIPT),
            '--run-name',
            name,
            '--epochs',
            str(2 if args.quick else args.epochs),
            '--batch-size',
            str(args.batch_size),
            '--num-workers',
            str(0 if args.quick else args.num_workers),
            '--data-root',
            args.data_root,
            '--output-dir',
            args.output_dir,
            '--device',
            args.device,
        ]
        if args.quick:
            command.extend([
                '--n-items-train', '512',
                '--n-items-val', '256',
                '--no-augment',
            ])
        command.extend(EXPERIMENTS[name])

        print(' '.join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
