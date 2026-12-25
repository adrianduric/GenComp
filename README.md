# GenComp

Code for the ICLR 2027 paper "[Layer-wise Adaptive Gradient Compression with Generalized Error Estimation](https://arxiv.org/abs/2612.40589)".

GenComp selects a compression level per layer (PowerSGD rank, top-k ratio or QSGD bit width) by measuring the error that compression causes, either on the gradients directly (GenComp-G) or on the layer outputs after a simulated update (GenComp-A), with one of five error measures (L2 norm, cosine similarity, KL divergence, Cauchy–Schwarz divergence, MMD), and solving a dynamic program under a communication budget, once (one-shot) or periodically (cyclic).

## Layout

| Folder | Content |
|---|---|
| `src/communication_hooks/` | DDP communication hooks: `powersgd.py`, `topk.py`, `qsgd.py` (one per compression scheme), `gencomp.py` (the profile selection they share), `distances.py` (the error measures), `powerSGD_hook.py` (PyTorch's PowerSGD hook, uniform rank) |
| `src/Transformer-XL/` | Transformer-XL on WikiText-103, from NVIDIA's DeepLearningExamples; training script `pytorch/train.py` |
| `src/ResNet18/` | ResNet-18 on CIFAR-100; training script `cifar_train.py` |
| `src/ResNet50/` | ResNet-50 on ImageNet, from NVIDIA's DeepLearningExamples; training script `main.py` |

## Installation

```bash
pip install -r requirements.txt
```

Runs log to the Weights & Biases project GenComp (run wandb login first); set WANDB_PROJECT to change the project or WANDB_MODE=disabled to run without W&B.

## Data

- WikiText-103: `cd src/Transformer-XL && python fetch_wt103.py`.
- CIFAR-100: download and pass its folder with `--dataset_dir`.
- ImageNet: `train/` and `val/` folders are passed as the first argument of `main.py`.

## Running

`train.sh` starts a training script with `torchrun` on one or more nodes:

```bash
NNODES=1 NPROC_PER_NODE=4 bash train.sh src/Transformer-XL/pytorch/train.py --comp_scheme powersgd --adaptive_comp_framework gencomp_a --error_measure CSDiv
```

For more than one node, also set `MASTER_ADDR` and `MASTER_PORT`. Every script takes:

- `--comp_scheme`: `none`, `powersgd`, `topk`, `qsgd`;
- `--adaptive_comp_framework`: `uniform` (one rank/ratio/bit width for all layers), `gencomp_g`, `gencomp_a`, and for Transformer-XL and ResNet-18 also the baselines `legacy` and `accordion`;
- `--error_measure`: `L2Norm`, `CosSim`, `KLDiv`, `CSDiv`, `MMD` (for `gencomp_g` and `gencomp_a`);
- `--one_shot_dp` to select the profile once instead of every `--adjust_freq` iterations.

L-GreCo functionality is obtained as `gencomp_g` with `L2Norm`, cyclic. Run a script with `--help` for all options.

Each run writes `metrics.csv`, `config.json`, `step_timings.csv` and the selected profiles (`rank_history.jsonl`, `k_ratio_history.jsonl` or `bit_width_history.jsonl`) to its log folder.

## License

MIT (`LICENSE.md`).

Our code is originally built on the L-GreCo code (https://github.com/LGrCo/L-GreCo) and is published with permission from its authors.

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@inproceedings{duric2027layerwise,
  title     = {Layer-wise Adaptive Gradient Compression with Generalized Error Estimation},
  author    = {Duric, Adrian and Castberg, Preben Nicholai and Simensen, Oskar H{\o}gberg and Karlstad, Ola and Wickstr{\o}m, Kristoffer Knutsen and Runkel, Christina and Ramezani-Kebrya, Ali},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
