import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import numpy as np

def load_cifar10(batch_size=32, num_workers=0):
    """Load CIFAR-10 dataset with proper preprocessing."""

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='data/cifar10',
        train=True,
        download=True,
        transform=transform_train
    )

    testset = torchvision.datasets.CIFAR10(
        root='data/cifar10',
        train=False,
        download=True,
        transform=transform_test
    )

    # Split train into train/val
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_set, val_set = random_split(trainset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

def load_mnist(batch_size=32, num_workers=0):
    """Load MNIST dataset."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    trainset = torchvision.datasets.MNIST(
        root='data/mnist',
        train=True,
        download=True,
        transform=transform
    )

    testset = torchvision.datasets.MNIST(
        root='data/mnist',
        train=False,
        download=True,
        transform=transform
    )

    # Split train into train/val
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_set, val_set = random_split(trainset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

def load_fashion_mnist(batch_size=32, num_workers=0):
    """Load Fashion MNIST dataset."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2859,), (0.3530,)),
    ])

    trainset = torchvision.datasets.FashionMNIST(
        root='data/fashion_mnist',
        train=True,
        download=True,
        transform=transform
    )

    testset = torchvision.datasets.FashionMNIST(
        root='data/fashion_mnist',
        train=False,
        download=True,
        transform=transform
    )

    # Split train into train/val
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_set, val_set = random_split(trainset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

def get_dataset_info(dataset_name):
    """Get dataset input/output dimensions."""
    if dataset_name == 'cifar10':
        return 3 * 32 * 32, 10  # Flattened CIFAR-10 images
    elif dataset_name == 'mnist':
        return 1 * 28 * 28, 10
    elif dataset_name == 'fashion_mnist':
        return 1 * 28 * 28, 10
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
