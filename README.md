# CIFAR-10: CNN from Scratch vs Transfer Learning

Image classification on CIFAR-10 in PyTorch. A convolutional network is trained from scratch and improved step by step (BatchNorm + Dropout, then data augmentation). It is then compared against a ResNet18 fine-tuned from ImageNet weights. Each step changes one thing, so its effect on overfitting and accuracy can be read directly from the results.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour images of 32x32 pixels in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- 45,000 images for training and 5,000 for validation (fixed random split, seed 42)
- 10,000 official test images, used once at the end of each run
- The checkpoint from the epoch with the best validation accuracy is the one scored on the test set

## Experiments

| Run | Model | What changes | Input size | Epochs |
|---|---|---|---|---|
| `cnn_baseline` | 3-block CNN | plain Conv-ReLU network, no regularisation | 32x32 | 15 |
| `cnn_bn_dropout` | 3-block CNN | adds BatchNorm and Dropout (0.4) | 32x32 | 15 |
| `cnn_augmented` | 3-block CNN | adds random crop (padding 4) and horizontal flip | 32x32 | 15 |
| `resnet18_finetuned` | ResNet18 | ImageNet weights, new 10-class head, all layers fine-tuned, same augmentation | 64x64 | 5 |

Common settings: AdamW with weight decay 5e-4, cosine learning-rate schedule, batch size 128, mixed precision on GPU, seed 42. See `src/config.py` for the exact values.

## Project structure

```
cifar10-cnn-vs-transfer-learning/
├── README.md
├── requirements.txt
├── run_all.py                  # runs all experiments, then builds the report
├── notebooks/
│   └── cifar10_cnn_vs_resnet18.ipynb
├── src/
│   ├── config.py               # experiment definitions
│   ├── data.py                 # CIFAR-10 loading, augmentation, splits
│   ├── models.py               # BaselineCNN and ResNet18 builder
│   ├── train.py                # training loop and single-run runner
│   ├── evaluate.py             # loss, accuracy, per-class accuracy, confusion matrix
│   ├── report.py               # plots, metrics.json and the results section below
│   └── utils.py                # seeding, device, JSON I/O, plotting helpers
├── results/                    # run logs, plots and metrics.json are written here
└── saved_models/               # best checkpoint of every run
```

## Setup and usage

```bash
pip install -r requirements.txt

# train all four models and generate every plot, metric and the results section below
python run_all.py

# or train a single model
python -m src.train --name resnet18_finetuned
```

CIFAR-10 and the ResNet18 ImageNet weights download automatically on first use. On a free Colab or Kaggle GPU the full run takes roughly 15-25 minutes; on a CPU it is much slower, so use a GPU runtime. For a short end-to-end check, run `python run_all.py --epochs 2 --subset 5000`.

`run_all.py` writes:

- `results/runs/<run>.json`: full training history, per-class accuracy and confusion matrix of each run
- `results/metrics.json`: summary of all runs
- `results/accuracy_comparison.png`, `results/training_curves.png`, `results/confusion_matrix.png`
- the results section of this README (between the markers below)

## Results

<!-- RESULTS_START -->
Results appear here after running `python run_all.py`.
<!-- RESULTS_END -->

## How it works

- **Baseline CNN:** three blocks of two 3x3 convolutions plus max-pooling (32 -> 64 -> 128 channels, spatial size 32 -> 16 -> 8 -> 4), followed by a 256-unit fully connected layer and a 10-way output.
- **BatchNorm and Dropout:** BatchNorm stabilises and speeds up training; Dropout in the classifier reduces overfitting.
- **Augmentation:** random crops and horizontal flips on the training images only, so the network sees a slightly different version of each image every epoch.
- **Transfer learning:** ResNet18 pretrained on ImageNet already knows generic edges, textures and shapes. Its final layer is replaced for 10 classes and the whole network is fine-tuned at a low learning rate. Images are upscaled to 64x64 so the pretrained filters have more spatial detail to work with.

## Tech stack

Python, PyTorch, torchvision, scikit-learn, matplotlib, Jupyter.
