# RSMIF Project

## Remote Sensing Multimodal Image Fusion

**A research-oriented collection of remote sensing image fusion implementations, experimental utilities, and research resources.**

[![GitHub stars](https://img.shields.io/github/stars/JUSTM0VE0N/RSMIF_Project?style=social)](https://github.com/JUSTM0VE0N/RSMIF_Project) [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) [![Visitors](https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2FJUSTM0VE0N%2FRSMIF_Project&label=Visitors&icon=github&color=%230a58ca&message=&style=flat&tz=Asia%2FShanghai)](https://hitscounter.dev/)

------------------------------------------------------------------------

## Overview

RSMIF Project is a research code repository for remote sensing multimodal image fusion. It brings together model implementations, data-processing utilities, evaluation tools, and research resources used in multispectral and hyperspectral image fusion.

The repository is organized into two main model collections:

- **MSIP — Multispectral Image Fusion:** multispectral image fusion implementations and related network code.
- **HSIP — Hyperspectral Image Fusion:** hyperspectral image fusion and pansharpening implementations, including several independently maintained research projects.

The repository also contains a shared training/testing code path, network modules, dataset documentation, checkpoint notes, and figures associated with selected publications.

> **Implementation scope.** The repository is a collection of research implementations rather than a claim that every method uses one unified training pipeline. Some subprojects have their own dependencies, configurations, and entry points. Check the documentation of each method before running it.

## Contents

- [Model Zoo](#model-zoo)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Training and Testing](#training-and-testing)
- [Datasets](#datasets)
- [Evaluation](#evaluation)
- [Checkpoints](#checkpoints)
- [Publications](#publications)
- [Citation and License](#citation-and-license)
- [Contact](#contact)

------------------------------------------------------------------------

## Model Zoo

### Multispectral Image Fusion (MSIP)

The MSIP directory contains the following source files. The table distinguishes source-file availability from confirmed publication metadata; a filename alone should not be interpreted as proof that a file is a complete, independently runnable model.

For the complete source inventory and model-documentation conventions, see [models/MSIP/README.md](models/MSIP/README.md).

### Hyperspectral Image Fusion (HSIP)


See [models/HSIP/README.md](models/HSIP/README.md) for project-specific notes.

### Related publication figures

The `charts/` directory contains figures for methods. Figure availability does not necessarily mean that the corresponding complete source implementation is present in the current model directories. See [Publications](#publications) and the source inventory before assuming code availability.

------------------------------------------------------------------------

## Selected Research Methods

| Method     | Paper Title                                                                                                                                                    | Journal                                                                          |
|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| **MMAPP**  | [MMAPP: Multi-branch and Multi-scale Adaptive Progressive Pyramid Network for Multispectral Image Pansharpening](https://doi.org/10.1109/JSTARS.2024.3490755)  | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing |
| **RSANet** | [Recursive Self-Attention Modules-Based Network for Panchromatic and Multispectral Image Fusion](https://doi.org/10.1109/JSTARS.2023.3327167)                  | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing |
| **CF2N**   | [A novel cross fusion model with fine-grained detail reconstruction for remote sensing image pan-sharpening](https://doi.org/10.1080/10095020.2024.2416899)    | Geo-spatial Information Science                                                  |
| **RAMSF**  | [RAMSF: A Novel Generic Framework for Optical Remote Sensing Multimodal Spatial-Spectral Fusion](https://doi.org/10.1109/TGRS.2025.3552937)                    | IEEE Transactions on Geoscience and Remote Sensing                               |
| **UDPE**   | [Revisiting detail injection models for remote sensing multimodal image fusion via prior-consistent refinement](https://doi.org/10.1080/10095020.2026.2694245) | Geo-spatial Information Science                                                  |
| **UCLN**   | [Interpretable pan-sharpening via explicit spatial-spectral closed-loop priors](https://doi.org/10.1016/j.patcog.2026.114301)                                  | Pattern Recognition                                                              |
| **DAMoE**  | [Prior-guided multi-domain mixture-of-experts for multimodal Earth observation data gaps](https://doi.org/10.1016/j.isprsjprs.2026.06.034)                     | ISPRS Journal of Photogrammetry and Remote Sensing                               |
| **OCSC**   | [Unified Hyperspectral Fusion in Earth Observation: An observation-conditioned semantic closed-loop framework](https://doi.org/10.1109/MGRS.2026.3743303)      | IEEE Geoscience and Remote Sensing Magazine                                      |
| **SDSI-Net**   | [---]()      | ---                                     |

## Repository Structure

``` text
RSMIF_Project/
├── README.md
├── LICENSE
├── requirements.yaml
├── option.yml
├── train.py
├── test.py
│
├── models/
│   ├── README.md
│   ├── MSIP/
│   └── HSIP/
│
├── modules/                 # Shared or reusable network modules
├── data/                    # Data-loading code
├── datasets/                # Dataset notes and local dataset location
├── checkpoints/              # Checkpoint documentation and local weights
├── solver/                  # Shared training/testing solver code
├── utils/                   # Utilities and evaluation functions
└── charts/                  # Architecture and research figures
```

| Path                | Purpose                                            |
|:--------------------|:---------------------------------------------------|
| `models/MSIP/`      | Multispectral fusion source files                  |
| `models/HSIP/`      | Hyperspectral fusion subprojects                   |
| `modules/`          | Reusable network modules                           |
| `data/`             | Data-loading code                                  |
| `datasets/`         | Dataset documentation and local data location      |
| `checkpoints/`      | Checkpoint documentation and local model weights   |
| `solver/`           | Shared training and testing solver implementations |
| `utils/`            | General utilities and evaluation functions         |
| `charts/`           | Network architecture and research figures          |
| `option.yml`        | Example configuration for the shared runner        |
| `requirements.yaml` | Recorded Conda environment specification           |

------------------------------------------------------------------------

## Installation

### Environment recorded in this repository

The current `requirements.yaml` records a legacy Linux environment with Python 3.7.16, PyTorch 1.11.0+cu113, and torchvision 0.12.0+cu113. The environment name is `PS`.

On a compatible Linux machine, the intended environment-creation commands are:

``` bash
git clone https://github.com/JUSTM0VE0N/RSMIF_Project.git
cd RSMIF_Project

conda env create -f requirements.yaml
conda activate PS
```

**Portability note:** The current environment export contains Linux-specific packages and a machine-specific `prefix` entry. It is not a portable Windows environment specification. If Conda reports a prefix or platform conflict on another machine, create a clean environment file for that platform rather than assuming this export is cross-platform.

**Compatibility note:** Several HSIP subprojects include their own `requirements.txt` or use independent dependencies. Their local requirements and original instructions take precedence over the shared environment when they conflict.

------------------------------------------------------------------------

## Training and Testing

The repository contains shared entry scripts:

- `train.py` calls `solver.solver.Solver`.
- `test.py` calls `solver.testsolver.Testsolver`.
- Both scripts accept `--option_path`; the default is `option.yml`.

The command pattern is:

``` bash
# Training
python train.py --option_path option.yml

# Testing
python test.py --option_path option.yml
```

### Important integration note

These commands are entry points for the shared runner, not universal commands for every model in `models/MSIP/` and `models/HSIP/`.

The current shared solver resolves a model through the `models.<model_name>` import path and expects a `Network` class. The example `option.yml` selects `CF2N` and uses local WV-III dataset paths. Before running it, verify that:

1.  The selected model is registered at the import path expected by the solver.
2.  The model exposes the constructor and `Network` interface expected by the solver.
3.  Dataset paths and file names match the local data.
4.  The selected RR/FR protocol and test settings match the experiment.
5.  The model-specific dependencies are installed.

The current directory organization places the MSIP and HSIP source files in subdirectories. Therefore, do not assume that the legacy example configuration runs unchanged with every source file. Independently maintained HSIP projects should be run according to their own README and scripts.

### TensorBoard

If an experiment writes TensorBoard events, launch TensorBoard with the corresponding log directory:

``` bash
tensorboard --logdir ./logs
```

Replace `./logs` with the actual output directory configured by the experiment.

------------------------------------------------------------------------

## Datasets

Datasets are not distributed as part of this repository. Obtain them from their official sources and follow the corresponding dataset and method licenses.

| Data resource      | Intended data type / use                                 | Link                                                                  |
|:-------------------|:---------------------------------------------------------|:----------------------------------------------------------------------|
| PanCollection      | Multispectral and panchromatic image fusion benchmarks   | [GitHub](https://github.com/liangjiandeng/PanCollection)              |
| HyperPanCollection | Hyperspectral and panchromatic image fusion resources    | [GitHub](https://github.com/liangjiandeng/HyperPanCollection)         |
| SEN2MS-CR          | Sentinel-2 multispectral data for cloud-removal research | [Project page](https://patricktum.github.io/cloud_removal/sen12mscr/) |

### Dataset preparation checklist

For each experiment, document:

- Dataset name and download source.
- Sensor and band information.
- Spatial resolution and scale ratio.
- Training, validation, and testing splits.
- Preprocessing and normalization procedures.
- Reduced-resolution (RR) degradation settings, when applicable.
- Full-resolution (FR) evaluation settings, when applicable.
- Reference availability and evaluation metrics.
- Any dataset-specific restrictions or license terms.

Dataset directory layouts can differ between methods. Follow the relevant project configuration instead of assuming that all methods share one fixed layout.

See [datasets/readme.md](datasets/readme.md) for the dataset-management notes.

------------------------------------------------------------------------

## Evaluation

Evaluation utilities are located primarily in:

``` text
utils/
├── metrics.py
└── FS_index/
    ├── HQNR.py
    ├── my_q2n.py
    ├── MTF.py
    ├── MTF_pan.py
    ├── imresize.py
    ├── indexes_evaluation_FS.py
    └── ...
```

Use the metric implementation and evaluation protocol specified by the corresponding method. For reproducible comparisons, report the dataset, sensor, scale, preprocessing, RR/FR protocol, metric definitions, and checkpoint-selection rule.

Do not compare results produced under different protocols as if they were directly equivalent.

------------------------------------------------------------------------

## Checkpoints

The `checkpoints/` directory is reserved for model-weight documentation and locally stored checkpoints. The repository tree may not contain pretrained weights for every method.

Before using or sharing a checkpoint, record:

- Model and code version.
- Dataset and sensor.
- RR or FR setting, if relevant.
- Training epoch or checkpoint-selection criterion.
- Framework and environment versions.
- Original download/source URL and license.
- File checksum when distributing weights.

Large weights should be distributed through an appropriate release or large-file hosting mechanism rather than committed blindly to ordinary Git history.

See [checkpoints/readme.md](checkpoints/readme.md).

------------------------------------------------------------------------

## Publications

The following publications are associated with the research methods presented in this repository. Please cite the corresponding work when using a method.

### MMAPP

**MMAPP: Multi-branch and Multi-scale Adaptive Progressive Pyramid Network for Multispectral Image Pansharpening.**

*IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 2024.

``` bibtex
@ARTICLE{10741347,
  author={Zhang, Zhiqi and Liu, Chuang and Wei, Lu and Xiang, Shao},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  title={MMAPP: Multi-branch and Multi-scale Adaptive Progressive Pyramid Network for Multispectral Image Pansharpening},
  year={2024},
  doi={10.1109/JSTARS.2024.3490755}
}
```

### RSANet

**Recursive Self-Attention Modules-Based Network for Panchromatic and Multispectral Image Fusion.**

*IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 2023.

``` bibtex
@ARTICLE{10294268,
  author={Liu, Chuang and Wei, Lu and Zhang, Zhiqi and Feng, Xiaoxiao and Xiang, Shao},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  title={Recursive Self-Attention Modules-Based Network for Panchromatic and Multispectral Image Fusion},
  year={2023},
  volume={16},
  pages={10067-10083},
  doi={10.1109/JSTARS.2023.3327167}
}
```

### CF2N

**A novel cross fusion model with fine-grained detail reconstruction for remote sensing image pan-sharpening.**

*Geo-spatial Information Science*, 2024.

``` bibtex
@article{doi:10.1080/10095020.2024.2416899,
  author={Chuang Liu and Zhiqi Zhang and Mi Wang and Shao Xiang and Guangqi Xie},
  title={A novel cross fusion model with fine-grained detail reconstruction for remote sensing image pan-sharpening},
  journal={Geo-spatial Information Science},
  year={2024},
  doi={10.1080/10095020.2024.2416899}
}
```

### RAMSF

**RAMSF: A Novel Generic Framework for Optical Remote Sensing Multimodal Spatial-Spectral Fusion.**

*IEEE Transactions on Geoscience and Remote Sensing*, 2025.

``` bibtex
@ARTICLE{10934049,
  author={Liu, Chuang and Zhang, Zhiqi and Wang, Mi},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={RAMSF: A Novel Generic Framework for Optical Remote Sensing Multimodal Spatial-Spectral Fusion},
  year={2025},
  volume={63},
  pages={1-22},
  doi={10.1109/TGRS.2025.3552937}
}
```

### UDPE

**Revisiting detail injection models for remote sensing multimodal image fusion via prior-consistent refinement.**

*Geo-spatial Information Science*, 2026.

``` bibtex
@article{liu2026udpe,
  author={Liu, Chuang and Guo, Jianhua and Wu, Xiao and Zhang, Zhiqi and Wang, Mi and Wu, Qianyu},
  title={Revisiting detail injection models for remote sensing multimodal image fusion via prior-consistent refinement},
  journal={Geo-spatial Information Science},
  year={2026},
  doi={10.1080/10095020.2026.2694245}
}
```

### UCLN

**Interpretable pan-sharpening via explicit spatial-spectral closed-loop priors.**

*Pattern Recognition*, 2026.

``` bibtex
@article{liu2026ucln,
  author={Liu, Chuang and Zhang, Zhiqi and Ye, Zhiwei and Wu, Xiao and Wang, Mi and Guo, Jianhua},
  title={Interpretable pan-sharpening via explicit spatial-spectral closed-loop priors},
  journal={Pattern Recognition},
  year={2026},
  doi={10.1016/j.patcog.2026.114301}
}
```

### DAMoE

**Prior-guided multi-domain mixture-of-experts for multimodal Earth observation data gaps.**

*ISPRS Journal of Photogrammetry and Remote Sensing*, 2026.

``` bibtex
@article{liu2026damoe,
  author={Liu, Chuang and Pi, Yingdong and Wu, Xiao and Zhang, Zhiqi and Chen, Ru and Wang, Xinyi and Wang, Mi},
  title={Prior-guided multi-domain mixture-of-experts for multimodal Earth observation data gaps},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  year={2026},
  doi={10.1016/j.isprsjprs.2026.06.034}
}
```

### OCSC

**Unified Hyperspectral Fusion in Earth Observation: An observation-conditioned semantic closed-loop framework.**

*IEEE Geoscience and Remote Sensing Magazine*, 2026.

``` bibtex
@article{liu2026ocsc,
  author={Liu, Chuang and Guo, Jianhua and Wu, Xiao and Zhang, Zhiqi and Wang, Mi},
  title={Unified Hyperspectral Fusion in Earth Observation: An observation-conditioned semantic closed-loop framework},
  journal={IEEE Geoscience and Remote Sensing Magazine},
  year={2026},
  doi={10.1109/MGRS.2026.3743303}
}
```

## Citation and License

If you use a method in this repository, cite its corresponding publication and comply with the license of the relevant implementation.

The top-level repository includes an Apache-2.0 license. Some independently maintained subprojects may include their own license files or attribution requirements. Check the license in the relevant subdirectory before redistribution or reuse.

## Contact

For questions about the repository or research collaboration:

**Chuang Liu**  
Email: <chuang.liu@whu.edu.cn>

------------------------------------------------------------------------

*RSMIF Project — Research resources for remote sensing multimodal image fusion.*
