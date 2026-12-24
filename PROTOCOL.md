# Protocol history

For fixed-budget runs and buffered replay use [the paper drivers](REPRODUCE.md). The original portable runner below refers only to run_active.py.

## Model and acquisition

SGFF uses width 48. Auxiliary supervised loss is weighted by 0.2 with the two
branch losses averaged. Acquisition disagreement uses the **fused output under
modality masking**, not the auxiliary heads. Stage 1 combines entropy, JS
disagreement and input-gradient structural evidence. Stage 2 reweights by predicted
class, applies quotas and uses spatial selection with rank-based fallback.
The historical selector suppresses within separate selection passes; it does not
guarantee a global minimum distance across the entire final batch. Fallback can
also relax spatial separation. Do not claim a hard global distance constraint.

## Historical protocols are different

- **Fixed budget (CMIS-FB):** continual training with larger acquisition batches
  (Augsburg 300, Berlin 200). Archived audit reports a Berlin paper checkpoint at
  epoch 60, before the final query batch entered training. The audit itself contains
  inconsistent intermediate epoch descriptions; resolve against original logs and
  checkpoints before claiming exact budget equivalence. A final selected-count field
  is not proof of the checkpoint's actual training budget.
- **Cumulative evaluation (CMIS-CT):** 100 new coordinates per round, three seeds,
  retraining from scratch. Validation-controlled historical runs use an initial-label
  validation subset. Query CSVs, validation construction and checkpoint policy must
  all match; copying headline hyperparameters is insufficient.
- Earlier final-epoch and later validation-selected records must not be pooled.
- Archived clustered-validation radius-3 filtering can remove all initial training
  support for Augsburg class 6. Radius 3 does not ensure nonoverlapping 7x7 patches.

## This package's NEW reference runner

The runner uses a clearly named **cumulative reference**:
100 new labels per round, retraining from scratch, 100 epochs, Adam, learning rate
0.0005, weight decay 0.005, batch 64, patch 7. By default, a fixed random per-class
15% subset of initial labels is reserved for validation (at least one validation and
one training sample per class). Checkpoint selection uses validation OA every five
epochs and at the final epoch. No spatial buffer is applied. `--val-ratio 0` uses
final-epoch selection instead. This is NOT historical clustered-validation replay or CMIS-FB.
It must not be used to claim exact published-result reproduction. No test metric is
used for checkpoint selection. Test metrics are reported after each trained budget.

Class-stratified partitioning uses benchmark labels offline to create a 30% query
pool from the official test map, with the remainder held out. This is a transductive
benchmark protocol, not an unlabeled deployment split. Spatially shared input pixels
are possible even though coordinate sets are disjoint. The original split helper
retains a legacy overlapping mode for provenance; the runner never uses it.

Weights are taken from the archived `paper_main_experiment_settings.md` (Augsburg
alpha=0.2, beta=0.05, quota ratio=0.2; Berlin alpha=0.3, beta=0.0, quota ratio=0.35),
not tuned on this runner's test outputs. Other settings: balance=0.5, radius=5.
These fixed-budget settings do not establish the exact later cumulative protocol.

## Not included / not yet established

- Exact original query CSVs and full paper-table provenance are not packaged.
- No historical runtime, GPU-memory or paper accuracy claims have been revalidated.
- Model checkpoints, raw scenes and third-party classifier sources are excluded.
- An MIT license is proposed; contributor/institution rights clearance remains an
  author responsibility before public upload.
