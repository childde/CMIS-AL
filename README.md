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

When a hyperspectral image (HSI) and a synthetic aperture radar (SAR) image suggest different land-cover classes for the same pixel, is that pixel worth labeling? CMIS-AL uses the difference between their class probabilities as one cue. It also considers uncertainty in the fused prediction, local spatial transitions and the other candidates competing for the same annotation budget.

The framework has three blocks. A **SAR-guided feature fusion (SGFF)** backbone learns from co-registered patches. **Cross-modal informativeness sampling (CMIS)** uses the next two blocks to score candidates and construct a query batch.

<div align="center">
<a href="Figure/CMIS-AL.png"><img src="Figure/CMIS-AL.png" width="100%" alt="Paired patches pass through SGFF, evidence scoring and constrained batch construction before annotation."></a>
<br>
<sub><b>Figure 1.</b> Block 1 learns multimodal evidence. Blocks 2 and 3 implement CMIS Stages 1 and 2. Newly annotated samples enter the next training round.</sub>
</div>

---

## ✨ Highlights

- **Cross-modal evidence for active learning.** The model compares HSI-only and SAR-only decisions in a shared class-probability space. This lets the acquisition policy distinguish disagreement between sensors from uncertainty in the fused prediction.
- **Two-stage sampling.** CMIS scores each pixel using three evidence cues, then considers class representation and spatial redundancy when choosing which pixels to label together.
- **A compact fusion backbone.** A single SGFF model provides the fused prediction and both modality-masked predictions. The extra passes run during sample selection, leaving the classification path unchanged.

---

## 🧠 Method

### 1. SGFF evidence learning backbone

The [SGFF encoders](model.py) process paired HSI and SAR patches. SAR features guide the spatial and channel responses of the HSI branch. Pooled HSI features in turn weight the SAR channels. The network concatenates the refined features and predicts the land-cover class through a fused head.

Two auxiliary heads supervise the branches during training. For acquisition, CMIS reads the **same fused head** three times, first with both inputs, then with the SAR input zeroed and finally with the HSI input zeroed (Section III-A, Eq. 5).

### 2. Cross-modal informativeness modeling · CMIS Stage 1

For each unlabeled pixel $i$, [evidence scoring](cmis_al.py) combines three cues (Section III-C, Eq. 16).

$$
I_i = U_i + \alpha C_i + \beta R_i
$$

- $U_i$ measures uncertainty using the Shannon entropy of the fused prediction.
- $C_i$ measures cross-modal disagreement using the Jensen–Shannon divergence between the HSI-only and SAR-only class distributions.
- $R_i$ combines normalized gradient magnitudes from the two channel-averaged images. It highlights local transitions, which can also occur within a single class.

### 3. Annotation allocation and query selection · CMIS Stage 2

[Batch construction](cmis_al.py) uses the fused prediction to assign a provisional class to each candidate (Section III-D, Eqs. 25–28).

1. **Class-aware reweighting** uses the current labeled class counts to turn $I_i$ into a selection priority $S_i = I_i w_{\hat{y}_i}$.
2. **A separate quota constraint** reserves a fraction of the batch for predicted classes according to labeled counts and candidate availability. The remaining slots follow the global priority ranking.
3. **Spatial suppression** discourages nearby queries within each class list and within the residual global list. If a pass leaves slots open, the highest-ranked remaining candidates fill them without the distance test.

These operations change batch membership while preserving the Stage 1 score. The [active-learning loop](run_active.py) adds the queried labels to the training set and removes those coordinates from the pool.

---

<a id="results"></a>

## 📊 Results

**Reproduction update.** On an NVIDIA A40, seed-zero CMIS retraining matched the archived OA, AA and κ × 100 at all ten evaluation points to two decimals. See [GPU commands and checkpoint details](REPRODUCE.md#a40-verification). The Berlin run reached 82.31% OA at 400 additional training labels and finished at 77.18% with 600.

The following results come from the [paper](https://doi.org/10.1109/JMASS.2026.3759377). See the [experiment guide](REPRODUCE.md) for all seven acquisition strategies, offline replay, ablations and timing. Historical trajectory records passed the coordinate audit. Fresh CPU training produced different scores.

### Fixed-budget comparison

Table V reports seven strategies with a total query budget of 600. The historical Berlin CMIS checkpoint at epoch 60 had used 400 additional labels. Its reported score cannot establish a matched 600-label training comparison. See the [checkpoint audit](REPRODUCE.md#evidence-and-limits). **Bold** and <ins>underlining</ins> mark the two highest reported values in each column.

<div align="center">
<table align="center">
<thead>
<tr><th align="center" rowspan="2">Method</th><th align="center" colspan="3">Augsburg</th><th align="center" colspan="3">Berlin</th></tr>
<tr><th align="center">OA (%)</th><th align="center">AA (%)</th><th align="center">κ × 100</th><th align="center">OA (%)</th><th align="center">AA (%)</th><th align="center">κ × 100</th></tr>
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
</div>

### Cumulative label efficiency

Table VI tracks three seeds with 100 new labels per round and retraining from scratch at each budget. On Berlin, the mean area under the OA learning curve (OA-AULC) rises from 70.30 ± 2.02 for Random to 73.42 ± 2.97 for CMIS. On Augsburg, OA-AULC is similar (92.83 ± 0.69 vs. 92.28 ± 0.57), while CMIS improves final-budget AA by 7.40 points. The ± values denote standard deviations across seeds.

### Ablation study

Table VII reports Augsburg results. Removing cross-modal disagreement reduces OA by 2.86 points. Removing spatial suppression raises AA while reducing OA. **Bold** marks the highest value in each column.

<div align="center">
<table align="center">
<thead>
<tr><th align="center">Variant</th><th align="center">OA (%)</th><th align="center">AA (%)</th><th align="center">κ × 100</th></tr>
</thead>
<tbody>
<tr><td align="center">Full CMIS</td><td align="center"><strong>95.62</strong></td><td align="center">79.20</td><td align="center"><strong>93.70</strong></td></tr>
<tr><td align="center">Without uncertainty</td><td align="center">93.52</td><td align="center">75.12</td><td align="center">90.70</td></tr>
<tr><td align="center">Without cross-modal disagreement</td><td align="center">92.76</td><td align="center">77.39</td><td align="center">89.71</td></tr>
<tr><td align="center">Without spatial structural evidence</td><td align="center">92.11</td><td align="center">70.01</td><td align="center">88.73</td></tr>
<tr><td align="center">Without class-aware reweighting</td><td align="center">92.91</td><td align="center">74.42</td><td align="center">89.77</td></tr>
<tr><td align="center">Without class-aware reweighting and quota constraint</td><td align="center">91.39</td><td align="center">67.05</td><td align="center">87.54</td></tr>
<tr><td align="center">Without spatial suppression</td><td align="center">94.28</td><td align="center"><strong>82.36</strong></td><td align="center">91.85</td></tr>
</tbody>
</table>
</div>

### When is disagreement useful?

In the Augsburg analysis (Table VIII), Modality-QBC draws 52.33% of its queries from the top 30% of pixels by disagreement, yet its OA is 0.17 points below Random. CMIS draws 44.67% from that group and gains 2.29 OA points over Random. A higher concentration of high-disagreement queries alone does not guarantee a more useful batch.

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
├── REPRODUCE.md              # Table-specific commands and limitations
├── experiments.py            # Multi-run paper suites
├── paper.py                  # Fixed budget, generation and buffered replay
├── audit_curves.py           # Coordinate checks and OA-AULC
├── analyze.py                # Table summaries
├── check_weights.py          # Evaluate archived SGFF checkpoints
├── benchmark.py              # Matched acquisition timing
├── figure2.py                # Seven-panel Augsburg visualization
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

### Key settings for the portable demo

The [reference runner](run_active.py) uses the following cumulative defaults. The quota ratio η controls the reserved fraction of each batch. On Berlin, β = 0 disables spatial evidence in Stage 1. Spatial suppression remains active in Stage 2.

<div align="center">
<table align="center">
<thead>
<tr><th align="center">Dataset</th><th align="center">α</th><th align="center">β</th><th align="center">Quota ratio η</th><th align="center">Additional labels</th><th align="center">Queries per round</th></tr>
</thead>
<tbody>
<tr><td align="center">Augsburg</td><td align="center">0.20</td><td align="center">0.05</td><td align="center">0.20</td><td align="center">600</td><td align="center">100</td></tr>
<tr><td align="center">Berlin</td><td align="center">0.30</td><td align="center">0.00</td><td align="center">0.35</td><td align="center">600</td><td align="center">100</td></tr>
</tbody>
</table>
</div>

The runner reserves approximately 15% of each class’s initial labels for validation and retrains from scratch at each budget. It selects checkpoints by validation OA without a spatial buffer. Use `--method random` or `--method entropy` for baselines.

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
