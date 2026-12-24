# Experiment guide

Run from the repository root after following [installation and data preparation](README.md#installation).
Use fresh output directories. Omit `--device cuda` for CPU. Run `python -m pip install "matplotlib==3.9.4"` for Fig. 2 in an environment with the tested NumPy version.
Raw benchmark images, archived query files, experiment logs and weights are excluded.

## A40 verification

The fixed CMIS runs below were retrained from scratch on one NVIDIA A40 with Python 3.10.13, PyTorch 2.1.0 and CUDA 11.8. Use a fresh Linux environment with the four MAT files per scene described in README. The version pins describe the core packages observed on the server. A fresh installation has not been independently tested.

```bash
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-a40.txt
python paper.py fixed --dataset Augsburg --device cuda --seed 0 --output results/aug
python paper.py fixed --dataset Berlin --device cuda --seed 0 --output results/ber
python verify_fixed.py results/aug results/ber
```

The verifier compares epoch, actual training budget and three metrics with the archived logs at epochs 20, 40, 60, 80 and 100. We also compared the Augsburg epoch 100 and Berlin epoch 60 confusion CSVs byte for byte against the archived matrices. Both matched.

<div align="center">
<table align="center">
<tr><th>Scene</th><th>Epoch</th><th>Added training labels</th><th>OA (%)</th><th>AA (%)</th><th>κ × 100</th></tr>
<tr><td align="center">Augsburg</td><td align="center">100</td><td align="center">600</td><td align="center">95.62</td><td align="center">79.20</td><td align="center">93.70</td></tr>
<tr><td align="center">Berlin</td><td align="center">60</td><td align="center">400</td><td align="center">82.31</td><td align="center">63.51</td><td align="center">71.08</td></tr>
<tr><td align="center">Berlin</td><td align="center">100</td><td align="center">600</td><td align="center">77.18</td><td align="center">68.22</td><td align="center">65.72</td></tr>
</table>
</div>

For Berlin, inspect the epoch 60 row in metrics.csv and epoch_60_cm.csv. The cycle-end model_400.pt is saved at epoch 75. The earlier metric is a retrospective observation and should not be used to select a deployment model.

## Evidence and limits

The historical review scripts used different training paths. The drivers below reconstruct these paths with the original SGFF and selector functions. Verification covers the two seed-zero fixed CMIS runs above. The paper tables in README are transcriptions.

- **Tables I–III.** The official training map supplies initial labels. A stratified 30% of the official test map supplies the acquisition pool. The remainder is held out. Inspect `split.npz` and per-epoch confusion matrices. The full set of third-party classifiers is unavailable here.
- **Table IV.** The control suite implements an SGFF fixed random-subset comparison with buffered validation. It does not reproduce every historical classifier or claim the exact archived Table IV split.
- **Table V.** Training continues across 3 cycles on Augsburg (300 queries per round) or 4 on Berlin (200 per round). `metrics.csv` associates each evaluated epoch with the number of additional labels already used. The legacy comparison script picked the highest evaluation OA across epochs. Such a maximum uses test feedback and can precede the final query. In particular, the recorded Berlin epoch 60 had 400 additional training labels. The released summary uses epoch 100 after all 600 and never selects by test OA. Keep these estimands separate.
- **Table VI.** The original acquisition run used 105 epochs in seven cycles. The replay starts from scratch for each budget. A fixed per-class cluster around a seeded anchor provides validation labels (15%). Remove all training centers within Chebyshev distance 3 of any validation center, including new queries. Train for up to 300 epochs with validation every 5 epochs, minimum 100 epochs and patience 50. Training counts can differ from acquisition counts. Inspect per-class support after buffering.
- **Tables VII–XI.** Ablation, disagreement, grid, paired class attribution and timing scripts use the inputs described below. Historical scores may reflect a different checkpoint. A new training run is a new measurement.

## Fixed budget and fixed labels

```bash
python paper.py fixed --dataset Augsburg --method cmis --output results/single --device cuda
python experiments.py fixed --output results/fixed --device cuda
python analyze.py 5 results/fixed
python experiments.py control --output results/control --device cuda
```

The fixed suite covers seven methods. Core-set uses the archived posterior plus standardized coordinates. BADGE uses a posterior-gradient proxy and greedy farthest-first selection. Both skip previously selected points when distances tie. Modality-QBC uses auxiliary heads. CMIS uses the fused head with modality masking. These are the project variants. The fixed and generation paths draw two dummy inputs before training to mimic the profiler's RNG use. Pass `--skip-profile-inputs` for a run without those draws. Device-specific random streams and kernels may differ.

## Cumulative acquisition and offline replay

```bash
python experiments.py curves --output results/curves --device cuda
python analyze.py 10 results/curves
```

This generates queries before replaying both methods across two scenes and seeds 0, 1, 2. The selection pass has access to official initial labels. Validation and buffering apply to retraining. The summary integrates OA with the trapezoidal rule divided by 600 for each seed before averaging. Table X output uses paired CMIS minus Random recall differences and their OA/AA contributions.

For an archived replay use `--queries PATH` with a flat directory containing 72 files named like `selection_augsburg_sgff_cmis_full_cycle1_seed0.csv` with zero-based Row and Col. The audit accepts 12 original CSV logs named like `retrain_augsburg_cmis_seed0.csv` or the generated run directories. It checks pool membership, uniqueness, sorted coordinate hashes and sample counts. It cannot certify that a logged metric came from a particular weight file.

```bash
python audit_curves.py --root data --queries queries --logs logs --output checked.csv
python paper.py replay --dataset Augsburg --queries queries --output results/replay --device cuda
python check_weights.py --data-root data --dataset Augsburg results/replay/model_600.pt
```

## Ablations, sensitivity and timing

```bash
python experiments.py ablation --output results/ablation --device cuda
python analyze.py 7 results/ablation
python experiments.py grid --output results/grid --device cuda
python analyze.py 9 results/grid
python analyze.py 8 results/fixed --checkpoint results/fixed/Augsburg/cmis/model_0.pt
python benchmark.py --data-root data --checkpoint results/fixed/Augsburg/cmis/model_0.pt --output results/time
python figure2.py --data-root data --runs results/fixed/Augsburg --checkpoint results/fixed/Augsburg/cmis/model_0.pt --output results/figure2
```

The grid has eight pairs per scene and three seeds. Table VIII uses one shared model to rank the initial pool and measures the fraction of each method's queries above the 70th percentile. The timing script retains the archived diagnostic settings (masked QBC and quota ratio 0.35), distinct from the Table V auxiliary QBC and Augsburg ratio 0.20. It uses one warm-up and five timed repeats. CPU GPU-memory fields are zero. The example model is a new first-round checkpoint. Original maps and diagnostics used a separate archived ablation checkpoint. Load only trusted weights.

## Verification scope

The offline audit covered 84 budget points. All coordinate hashes and training/validation counts matched. Recomputed mean OA-AULC matched Table VI at two decimals. CPU training diverged before the first query. Third-party classifiers, the complete grid and multi-seed retraining remain unverified. See [protocol history](PROTOCOL.md).
