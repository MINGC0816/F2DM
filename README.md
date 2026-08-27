# Frequency-Domain Divide-and-Conquer Modulation for Underwater Image Enhancement (PRCAI)

Ming Chen

[![PRCAI](https://img.shields.io/badge/PRCAI-Paper-blue.svg)](https://github.com/MINGC0816/F2DM)

<hr />

> **Abstract:** *Underwater images often suffer from color distortion, low contrast, and blurred details due to wavelength-dependent light absorption and scattering. Most existing underwater image enhancement (UIE) methods operate primarily in the spatial domain, which limits their ability to exploit frequency-domain degradation patterns. In this paper, we propose **F2DM** (Frequency-domain Divide-and-Conquer Modulation), a novel UIE framework that performs divide-and-conquer processing in the frequency domain. F2DM decomposes underwater images into high- and low-frequency components via wavelet transform, and applies dedicated modulation branches to refine each band. A cross-frequency interaction module further fuses complementary information between branches, enabling more effective restoration of both global color/contrast and fine-grained textures. Built upon the BasicSR framework, F2DM achieves competitive performance on standard underwater benchmarks including UIEB and LSUI.*

<hr />

## Overview

F2DM adopts a **frequency-domain divide-and-conquer** strategy:

- **Frequency decomposition:** Wavelet transform separates the input into high- and low-frequency sub-bands.
- **Divide-and-conquer modulation:** Independent enhancement branches process each frequency band with tailored modulation.
- **Cross-frequency fusion:** Interaction modules fuse complementary information across bands for coherent restoration.

## Environment

```bash
conda create -n f2dm python=3.8
conda activate f2dm
pip install -r requirements.txt
python setup.py develop
```

## Datasets

We evaluate F2DM on **UIEB** and **LSUI**. Please organize the datasets as follows:

```
dataset_IR/
├── UIEB/
│   ├── train/
│   │   ├── input/
│   │   └── target/
│   └── test/
│       ├── input/
│       └── target/
└── LSUI/
    └── test/
        ├── input/
        └── GT/
```

| Dataset | Download |
|---------|----------|
| UIEB    | [Baidu Pan](https://pan.baidu.com/s/1BWtIPz-xUDaatsncOFCJHg?pwd=f2dm) |
| LSUI    | [Baidu Pan](https://pan.baidu.com/s/1-Nk8iqmOVIl3ulZTHkdpbQ?pwd=f2dm) |

提取码: `f2dm`

> **Note:** The above links point to the pre-processed train/test splits used in our experiments. You may also use the original UIEB and LSUI datasets and split them following the same directory structure.

## Pretrained Models

| Model  | UIEB | LSUI |
|--------|------|------|
| F2DM   | [Download](https://pan.baidu.com/s/1iLPj2qeI4iMzBzx_CArIDA?pwd=f2dm) | [Download](https://pan.baidu.com/s/1ppM2CserR_hUOJcuDH7RvQ?pwd=f2dm) |

提取码: `f2dm`

After downloading, place the checkpoint at:

```
experiments/F2DM-train-UIEB-bs16/models/net_g_latest.pth
```

## Training

```bash
# Linux
CUDA_VISIBLE_DEVICES=0 python basicsr/train.py -opt options/train/train_F2DM.yml

# Windows (PowerShell)
$env:CUDA_VISIBLE_DEVICES=0; python basicsr/train.py -opt options/train/train_F2DM.yml
```

## Testing

```bash
# Linux
CUDA_VISIBLE_DEVICES=0 python basicsr/test.py -opt options/test/test_F2DM.yml

# Windows (PowerShell)
$env:CUDA_VISIBLE_DEVICES=0; python basicsr/test.py -opt options/test/test_F2DM.yml
```

Enhanced results will be saved under `results/F2DM-test/`.

## Citation

If you find F2DM useful in your research, please cite:

```bibtex
@inproceedings{chen2024f2dm,
  title={Frequency-Domain Divide-and-Conquer Modulation for Underwater Image Enhancement},
  author={Chen, Ming},
  booktitle={Proceedings of the Pacific Rim International Conference on Artificial Intelligence (PRCAI)},
  year={2024}
}
```

## Contact

For questions or issues, please open a [GitHub Issue](https://github.com/MINGC0816/F2DM/issues) or contact the author.

## Acknowledgements

This project is built upon [BasicSR](https://github.com/XPixelGroup/BasicSR). We thank the authors for their open-source contributions.
