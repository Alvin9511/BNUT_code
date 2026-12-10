# BNUT

**Bounded Non-ideality-Unaware Training** for memristive spiking neural networks (MemSINN).

This repository contains the code and figures associated with the paper *BNUT: Bounded Non-ideality-Unaware Training for Memristive Spiking Neural Networks*.

## Experiments

| Script | Dataset | Model |
|---|---|---|
| `bnut_exp1_fc_snn_mnist.py` | MNIST | Fully-connected SNN |
| `bnut_exp2_small_conv_mnist.py` | MNIST | Small convolutional SNN |
| `bnut_exp3_vgg5_cifar10.py` | CIFAR-10 | VGG5 |

## Datasets

MNIST and CIFAR-10 are downloaded automatically by the scripts on first run. Dataset files are intentionally excluded from this repository (see `.gitignore`).

## Figures

- `fig1_bnut_mechanism.py` — mechanism illustration of BNUT.
- `plot_paper_figs.py` — reproduces the figures used in the paper (`fig_paper/`).

## License

Released for academic use. Please cite the associated paper if you use this code.
