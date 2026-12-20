"""CIFAR-10 loading, augmentation and train/validation/test splits."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def build_transforms(image_size: int = 32, augment: bool = False):
    """Return (train_transform, eval_transform).

    Augmentation (random crop with padding + horizontal flip) is applied to
    the training split only. Images are resized when a pretrained network
    needs a larger input than the native 32x32.
    """
    resize = [transforms.Resize(image_size)] if image_size != 32 else []
    finish = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]

    train_ops = []
    if augment:
        train_ops += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    train_tf = transforms.Compose(train_ops + resize + finish)
    eval_tf = transforms.Compose(resize + finish)
    return train_tf, eval_tf


def get_loaders(data_dir: str = "data", batch_size: int = 128, image_size: int = 32,
                augment: bool = False, val_size: int = 5000, seed: int = 42,
                num_workers: int = 2, subset: int = None):
    """Build train / validation / test loaders.

    The 50,000 training images are split into 45,000 train and 5,000
    validation images with a fixed seed so every experiment sees the same
    split. The official 10,000-image test set is used only for final scoring.
    `subset` limits the number of training images (useful for quick checks).
    """
    train_tf, eval_tf = build_transforms(image_size, augment)

    train_full = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_tf)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=generator).tolist()
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    if subset:
        train_idx = train_idx[:subset]
        val_idx = val_idx[: max(1, subset // 9)]
        test_set = Subset(test_set, list(range(max(1, subset // 5))))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=256,
                            shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return {"train": train_loader, "val": val_loader, "test": test_loader}
