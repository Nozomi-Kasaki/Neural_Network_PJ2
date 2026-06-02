"""
Data loaders for CIFAR-10 experiments.
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.datasets as datasets


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class PartialDataset(Dataset):
    """Wrap a dataset and expose only the first n_items samples."""

    def __init__(self, dataset, n_items=10):
        self.dataset = dataset
        self.n_items = n_items

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return min(self.n_items, len(self.dataset))


def build_cifar_transform(train=True, augment=True, cutout=0):
    transform_steps = []
    if train and augment:
        transform_steps.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    transform_steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    if train and cutout > 0:
        transform_steps.append(transforms.RandomErasing(
            p=0.5,
            scale=(0.02, min(0.25, cutout / 32.0)),
            ratio=(0.5, 2.0),
            value=0,
        ))
    return transforms.Compose(transform_steps)


def get_cifar_dataset(root='../data/', train=True, augment=True, n_items=-1, download=True, cutout=0):
    dataset = datasets.CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=build_cifar_transform(train=train, augment=augment, cutout=cutout),
    )
    if n_items > 0:
        dataset = PartialDataset(dataset, n_items)
    return dataset


def get_cifar_loader(root='../data/', batch_size=128, train=True, shuffle=None,
                     num_workers=4, n_items=-1, augment=True, download=True,
                     pin_memory=True, cutout=0):
    if shuffle is None:
        shuffle = train
    dataset = get_cifar_dataset(
        root=root,
        train=train,
        augment=augment,
        n_items=n_items,
        download=download,
        cutout=cutout,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader


if __name__ == '__main__':
    train_loader = get_cifar_loader()
    for X, y in train_loader:
        print(X[0])
        print(y[0])
        print(X[0].shape)
        img = np.transpose(X[0], [1, 2, 0])
        plt.imshow(np.clip(img * CIFAR10_STD + CIFAR10_MEAN, 0, 1))
        plt.savefig('sample.png')
        print(X[0].max())
        print(X[0].min())
        break
