<div align="center">

# CMIS-AL: Cross-Modal Evidence-Driven Active Learning for Label-Efficient HSI–SAR Land-Cover Classification

**Qian Weng** · **Yi Lin** · **Cairen Jian** · **Liming Deng** · **Jiawen Lin**

[![Python](https://img.shields.io/badge/Python-3.12.14-3776AB.svg?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%20CPU-EE4C2C.svg?logo=pytorch&logoColor=white)](#installation)
[![IEEE](https://img.shields.io/badge/IEEE-JMASS-00629B.svg)](https://doi.org/10.1109/JMASS.2026.3759377)
[![Results](https://img.shields.io/badge/Results-Augsburg%20%7C%20Berlin-24796B.svg)](#results)

PyTorch implementation of CMIS-AL for active learning with paired HSI and SAR images.

[Paper](https://doi.org/10.1109/JMASS.2026.3759377) · [Usage](USAGE.md) · [Protocol](PROTOCOL.md)

</div>

---

## 📖 Overview

Which pixels should an annotator label next when hyperspectral imagery (HSI) and synthetic aperture radar (SAR) give different predictions? CMIS-AL uses this disagreement alongside uncertainty and spatial structure to select paired patches for land-cover classification.

- **SGFF** learns joint representations from paired patches and supplies the predictions used for acquisition.
- **CMIS** scores individual candidates and then selects a batch under class and spatial constraints.

<div align="center">
<a href="Figure/CMIS-AL.png"><img src="Figure/CMIS-AL.png" width="100%" alt="SGFF evidence learning and the two CMIS stages"></a>
<br>
<sub><b>Figure 1.</b> SGFF evidence learning and the two CMIS stages. Newly annotated samples enter the labeled set for the next round.</sub>
</div>

---

## ✨ Highlights

- Compare HSI-only and SAR-only predictions from the same SGFF network.
- Track every acquired pixel through saved coordinates and cumulative labeled sets.
- Compare CMIS, entropy sampling and random sampling with matched seeds.

---

## 🧠 Method

### 1. Cross-modal evidence scoring

Compute $I_i = U_i + \alpha C_i + \beta R_i$ from predictive uncertainty, disagreement between modality-masked posteriors and spatial structure. Default weights are (0.20, 0.05) for Augsburg and (0.30, 0.00) for Berlin.

### 2. Constrained batch construction

Class-aware reweighting adjusts priority. A separate quota constraint and spatial suppression guide selection, with a ranked fallback to fill the batch. These operations leave $I_i$ unchanged.

---

<a id="results"></a>
## 📊 Results

### Classification accuracy

CMIS leads on all three Augsburg metrics. On Berlin, it gains 3.30 OA points over Random while AA falls by 3.86 points.

These values come from the paper. The portable cumulative runner supports CMIS, Random and Entropy. It passed [synthetic CPU tests](TEST_RESULTS.txt). Real-data reproduction remains unverified. See [protocol differences](PROTOCOL.md).

### Ablation study

Table VII reports the effect of removing individual components on Augsburg. Removing cross-modal disagreement lowers OA by 2.86 percentage points. Removing spatial suppression increases AA while reducing OA.

| Variant | OA (%) | AA (%) | κ × 100 |
|:---|---:|---:|---:|
| Full CMIS | **95.62** | 79.20 | **93.70** |
| Without uncertainty | 93.52 | 75.12 | 90.70 |
| Without cross-modal disagreement | 92.76 | 77.39 | 89.71 |
| Without spatial structure | 92.11 | 70.01 | 88.73 |
| Without class-aware reweighting | 92.91 | 74.42 | 89.77 |
| Without reweighting and quota constraint | 91.39 | 67.05 | 87.54 |
| Without spatial suppression | 94.28 | **82.36** | 91.85 |

### Comparison with representative methods

Table V compares seven strategies after 600 additional labels. **Bold** marks the best result and <ins>underlining</ins> marks the second best in each column.

<table align="center">
<thead>
<tr><th rowspan="2">Method</th><th colspan="3">Augsburg</th><th colspan="3">Berlin</th></tr>
<tr><th>OA (%)</th><th>AA (%)</th><th>κ × 100</th><th>OA (%)</th><th>AA (%)</th><th>κ × 100</th></tr>
</thead>
<tbody>
<tr><td align="center">Random</td><td align="center">93.33</td><td align="center">74.14</td><td align="center">90.50</td><td align="center">79.01</td><td align="center">67.37</td><td align="center">67.41</td></tr>
<tr><td align="center">Entropy</td><td align="center"><ins>95.26</ins></td><td align="center"><ins>76.01</ins></td><td align="center"><ins>93.16</ins></td><td align="center">81.92</td><td align="center">69.08</td><td align="center">71.42</td></tr>
<tr><td align="center">Margin</td><td align="center">94.92</td><td align="center">74.44</td><td align="center">92.72</td><td align="center">74.78</td><td align="center">67.17</td><td align="center">61.78</td></tr>
<tr><td align="center">Core-set</td><td align="center">93.89</td><td align="center">71.11</td><td align="center">91.20</td><td align="center"><ins>82.74</ins></td><td align="center"><strong>72.95</strong></td><td align="center"><ins>72.88</ins></td></tr>
<tr><td align="center">BADGE</td><td align="center">94.49</td><td align="center">70.04</td><td align="center">92.04</td><td align="center"><strong>83.25</strong></td><td align="center"><ins>71.07</ins></td><td align="center"><strong>73.00</strong></td></tr>
<tr><td align="center">Modality-QBC</td><td align="center">93.16</td><td align="center">72.18</td><td align="center">90.20</td><td align="center">72.55</td><td align="center">69.05</td><td align="center">60.64</td></tr>
<tr><td align="center"><strong>CMIS</strong></td><td align="center"><strong>95.62</strong></td><td align="center"><strong>79.20</strong></td><td align="center"><strong>93.70</strong></td><td align="center">82.31</td><td align="center">63.51</td><td align="center">71.08</td></tr>
</tbody>
</table>

### Qualitative results

<div align="center">
<a href="Figure/Augsburg.png"><img src="Figure/Augsburg.png" width="88%" alt="Augsburg HSI false color (a) and SAR intensity (b)"></a>
<br>
<sub><b>Figure 2.</b> Augsburg HSI false color (a) and SAR intensity (b). Red points mark entropy (c), Core-set (d) and CMIS (e) queries. Panels (f) and (g) show model-generated disagreement and informativeness maps.</sub>
</div>

---

## 📁 Structure

```text
CMIS-AL/
├── Figure/                   # Paper figures
├── model.py                  # SGFF backbone
├── cmis_al.py                # Evidence scoring and batch construction
├── data.py                   # MAT loader
├── make_demo_data.py         # Synthetic scenes
├── run_active.py             # Single active-learning run
├── run_suite.py              # Matched-seed experiments
├── evaluate_checkpoint.py    # Held-out evaluation
├── predict_scene.py          # Full-scene prediction
├── tests/                    # Unit and workflow tests
└── PROTOCOL.md               # Evaluation protocols
```

---

<a id="installation"></a>
## ⚙️ Installation

Use Python 3.10+ in a dedicated environment:

```bash
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install -e .
python -m unittest discover -s tests -v
python run_active.py --help
```

For CUDA, install a PyTorch build appropriate for your hardware. Dependency ranges
are not the historical paper environment lockfile.

---

## 🗂️ Data preparation

Obtain Augsburg/Berlin from the benchmark providers with permission; this repository
does not redistribute them. Consult the benchmark cited by the paper (Hong et al.,
ISPRS J. Photogrammetry and Remote Sensing 178, 68–80, 2021).
Prepare already co-registered arrays with the following layout:

```text
data/
  Augsburg/
    data_HS_LR.mat
    data_SAR_HR.mat
    TrainImage.mat
    TestImage.mat
  Berlin/
    ... same four filenames ...
```

Each MAT file must contain exactly one numeric data variable (ambiguous files are
rejected by the new loader). HSI/SAR are H x W x channels; label maps are H x W, with
background 0 and classes 1..K. Input MAT v7.3/HDF5 is not supported by this loader.
HSI/SAR must already have the same spatial dimensions; no resampling is performed.
Per-channel min–max normalization uses the complete scene, a transductive setting.

---

## 🚀 Training

Start with synthetic data on CPU.

```bash
cmis-demo-data --output data/demo
cmis-train --dataset Augsburg --data-root data/demo --output results/demo --epochs 1 --budget 6 --step 3
```

For real datasets with CUDA, use the following examples.

```bash
python run_active.py --dataset Augsburg --data-root data --output results/augsburg_cmis_s0 --method cmis --seed 0 --device cuda
python run_active.py --dataset Berlin --data-root data --output results/berlin_cmis_s0 --method cmis --seed 0 --device cuda
```

Outputs: split coordinates, query coordinates, labeled snapshots, checkpoint per
budget, confusion matrices, configuration and OA/AA/Kappa x100. Output directories
must be empty to prevent overwriting prior runs. CPU is the default device.
Ground-truth pool labels simulate annotation only after query selection.

### Key settings

| Dataset | α | β | Additional labels | Queries per round |
|---|---:|---:|---:|---:|
| Augsburg | 0.20 | 0.05 | 600 | 100 |
| Berlin | 0.30 | 0.00 | 600 | 100 |

The default runner holds out 15% of initial labels per class for validation and retrains from scratch at each budget. Use `--method random` or `--method entropy` for baselines.

---

## 🔍 Evaluation

Evaluate the demo checkpoint and generate a full-scene map.

```bash
cmis-evaluate --run results/demo --data-root data/demo --budget 6
cmis-predict --run results/demo --data-root data/demo --budget 6 --output results/demo/prediction.npy
```

---

## 📐 Metrics

Overall accuracy (OA) measures the fraction of correct predictions. Average accuracy (AA) averages class recalls. Cohen’s kappa is scaled by 100. See [multi-seed evaluation](USAGE.md#validation-and-multi-seed-operation).

---

## 📝 Citation

```bibtex
@article{weng2026cmis,
  author = {Weng, Qian and Lin, Yi and Jian, Cairen and Deng, Liming and Lin, Jiawen},
  title = {Cross-Modal Evidence-Driven Active Learning for Label-Efficient {HSI–SAR} Land-Cover Classification},
  journal = {IEEE Journal on Miniaturization for Air and Space Systems},
  year = {2026},
  doi = {10.1109/JMASS.2026.3759377}
}
```

---

## 🙏 Acknowledgements

We thank the Augsburg and Berlin benchmark providers. Dataset use is subject to their terms.
