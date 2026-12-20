"""Experiment definitions.

The four runs form a progression: each one adds a single idea on top of the
previous run, so the effect of every change can be read off directly.
"""

COMMON = {
    "batch_size": 128,
    "weight_decay": 5e-4,
    "num_workers": 2,
    "seed": 42,
    "subset": None,
}

EXPERIMENTS = [
    {
        **COMMON,
        "name": "cnn_baseline",
        "label": "CNN baseline",
        "model": "cnn",
        "epochs": 15,
        "lr": 1e-3,
        "image_size": 32,
        "augment": False,
        "use_batchnorm": False,
        "dropout": 0.0,
        "pretrained": False,
    },
    {
        **COMMON,
        "name": "cnn_bn_dropout",
        "label": "CNN + BatchNorm + Dropout",
        "model": "cnn",
        "epochs": 15,
        "lr": 1e-3,
        "image_size": 32,
        "augment": False,
        "use_batchnorm": True,
        "dropout": 0.4,
        "pretrained": False,
    },
    {
        **COMMON,
        "name": "cnn_augmented",
        "label": "CNN + BatchNorm + Dropout + Augmentation",
        "model": "cnn",
        "epochs": 15,
        "lr": 1e-3,
        "image_size": 32,
        "augment": True,
        "use_batchnorm": True,
        "dropout": 0.4,
        "pretrained": False,
    },
    {
        **COMMON,
        "name": "resnet18_finetuned",
        "label": "ResNet18 fine-tuned (ImageNet weights)",
        "model": "resnet18",
        "epochs": 5,
        "lr": 3e-4,
        "image_size": 64,
        "augment": True,
        "use_batchnorm": True,
        "dropout": 0.0,
        "pretrained": True,
    },
]
