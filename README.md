# [AAAI 2026] Rectified Noise: A Generative Model Using Positive-incentive Noise

![Visualization of the $\pi$-noise by $\Delta$RN.](assests/visual.png)

<br>
<a href="https://arxiv.org/pdf/2511.07911"><img src="https://img.shields.io/static/v1?label=Paper&message=2511.07911&color=red&logo=arxiv"></a>
<a href="https://huggingface.co/xiangzai/recitified_noise"><img src="https://img.shields.io/badge/🤗_HuggingFace-Model-ffbd45.svg" alt="HuggingFace"></a>

## Introduction
This is a [Pytorch](https://pytorch.org) implementation of **Rectified Noise**, a generative model using positive-incentive noise to enhance model's sampling.

![Overview of Rectified Noise](assests/pipeline.png)

## Setup

We provide an `environment.yml` file that can be used to create a Conda environment.

```bash
conda env create -f environment.yml
conda activate RN
```

## Usage

### Training
1. We provide a training script for RN in  `train_rectified_noise.py`

   Run:

```bash
torchrun --nnodes=1 --nproc_per_node=4 train_rectified_noise.py \
  --data-path /path/to/data \
  --num-classes 3 \
  --path-type Linear \
  --prediction velocity \
  --ckpt /path/to/pretrained_model \
  --model SiT-B/2 \
  --learn-mu \
  --depth 1
```

You can find relevant checkpoint files from the previous Hugging Face link.

2. Parameters:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data-path` | str | `-` | Path to the dataset. |
| `--num-classes` | int | `3` | Number of classes. |
| `--path-type` | str | `Linear` | Interpolation path (`Linear`, `GVP`, or `VP`). |
| `--prediction` | str | `velocity` | Output type of network. |
| `--ckpt` | str | `-` | Path to pretrained model checkpoint. |
| `--model` | str | `SiT-XL/2` | Model type, any option from the model list. |
| `--learn-mu` | bool | `True` | Whether to learn the mu parameter. |
| `--depth` | int | `2` | Number of extra SiT blocks in SiTF2. |

**Sampling**

The following commands use 100 sampling steps by default. Set `--depth` to 0, 1, or 2 to select a released head.

```bash
torchrun --standalone --nproc-per-node=2 sample_rectified_noise.py SDE --dataset afhq --depth 1
torchrun --standalone --nproc-per-node=2 sample_rectified_noise.py SDE --dataset celebahq --depth 1
torchrun --standalone --nproc-per-node=4 sample_rectified_noise.py SDE --dataset imagenet --depth 1
```

## Ackownledgement
This repo benefits from [SiT](https://github.com/willisma/SiT). Thanks for their excellent works.

## Contact
If you have any question about this project, please contact mguzhenyu@outlook.com.

## Citation

If you find the code useful for your research, please consider citing our work:

```
@misc{gu2025rectifiednoisegenerativemodel,
      title={Rectified Noise: A Generative Model Using Positive-incentive Noise}, 
      author={Zhenyu Gu and Yanchen Xu and Sida Huang and Yubin Guo and Hongyuan Zhang},
      year={2025},
      eprint={2511.07911},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.07911}, 
}
```
