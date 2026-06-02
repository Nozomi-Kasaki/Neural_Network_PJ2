"""
Evaluate a trained CIFAR-10 checkpoint.

Example:
python eval_cifar.py --checkpoint ../../reports/task1_cifar/models/my_run/best.pth
"""
import argparse
from argparse import Namespace
from pathlib import Path

import torch

from data.loaders import get_cifar_loader
from metrics import count_parameters
from train_cifar import DEFAULT_DATA_ROOT, build_model
from train_utils import build_criterion, evaluate, get_device, save_json


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a CIFAR-10 checkpoint.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--n-items-test', type=int, default=-1)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-json', default='')
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_args = Namespace(**checkpoint['args'])
    model = build_model(model_args).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    criterion = build_criterion(
        getattr(model_args, 'loss', 'cross_entropy'),
        label_smoothing=getattr(model_args, 'label_smoothing', 0.0),
        focal_gamma=getattr(model_args, 'focal_gamma', 2.0),
    )
    test_loader = get_cifar_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=False,
        shuffle=False,
        num_workers=args.num_workers,
        n_items=args.n_items_test,
        augment=False,
        pin_memory=device.type == 'cuda',
    )
    metrics = evaluate(model, test_loader, criterion, device)
    result = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'device': str(device),
        'parameters': count_parameters(model),
        'test_loss': metrics['loss'],
        'test_accuracy': metrics['accuracy'],
        'test_error': 100.0 - metrics['accuracy'],
    }

    print('Checkpoint:', result['checkpoint'])
    print('Parameters:', result['parameters'])
    print('Test loss: {:.4f}'.format(result['test_loss']))
    print('Test accuracy: {:.2f}%'.format(result['test_accuracy']))
    print('Test error: {:.2f}%'.format(result['test_error']))

    if args.output_json:
        save_json(args.output_json, result)


if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    main()
