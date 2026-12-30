# CCR-DRP

**Conditional contribution regularization for drug response prediction**

CCR-DRP predicts how sensitive a cancer cell line is to a drug. A model can mistake tissue differences in a screen for evidence that a particular cell will respond to a drug. To reduce reliance on such associations, CCR compares **the same drug in molecularly similar cells from different tissues** during training.

The predictor combines a drug effect **B**, a cell-line effect **C**, a pathway interaction **P** and a joint drug–cell interaction **J**. CCR measures how the loss would change if the model gave more weight to P or J. It penalizes disagreement across tissues separately for these two contributions.

## Quick start

Use Python 3.10 or newer. The only dependencies are NumPy and PyTorch. A CUDA-enabled build of PyTorch is recommended for full training.

**Linux and macOS**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --smoke-test --device cpu
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --smoke-test --device cpu
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below if the environment is inactive.

The smoke test runs two short warm-up updates, one calibration draw, one CCR update and a validation pass on real data. It prints `Smoke test passed` and leaves the test set and output directory untouched.

## Training

Run commands from the repository root. The prepared inputs are in `data/`. Training requires no downloads or external checkpoints.

```bash
# Train and evaluate one fold
python train.py --split mixed --fold 0 --output single_run

# Run all ten folds of each setting
python train.py --split mixed --fold all
python train.py --split cell-blind --fold all
python train.py --split drug-blind --fold all
```

`--device auto` selects CUDA when available and otherwise uses CPU. To choose explicitly, pass `--device cuda` or `--device cpu`. The ten folds run sequentially. Use a new `--output` directory to repeat a run. Existing fold directories are protected against overwriting.

| Split | What is held out | Batch size | Learning rate | Dropout | Weight decay | Epoch cap | Patience |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed` | Drug–cell pairs | 512 | 5e-5 | 0.20 | 0 | 400 | 30 |
| `cell-blind` | Cell lines | 512 | 3.5e-5 | 0.20 | 0 | 400 | 30 |
| `drug-blind` | Drug names | 1024 | 1e-3 | 0.10 | 1e-4 | 600 | 180 |

Fold `k` is the test fold, `(k + 1) % 10` is the validation fold and the remaining eight folds form the training set. Drug-blind splitting uses drug names. Two names may refer to the same chemical structure.

These are the main training settings. For a shorter run or a smaller device, `--epochs`, `--patience` and `--batch-size` override the defaults. Changing them can change the results. `python train.py --help` lists all options.

## Training protocol

1. Fit label and feature statistics on the training partition. Standardize the response as `t = -(y - mean) / sd`, where `y` is the supplied log IC50. A higher `t` means greater sensitivity.
2. Center the contributions using eight training drugs and twelve training cell lines sampled once per fold. Use training pathway scores to identify nearby cell lines. Group neighbors by tissue and require at least three measured cells per drug in each tissue and sixteen shared drugs per tissue triple.
3. Train with Adam and mean squared error for two epochs. Use 32 training panels to set the median CCR gradient norm to 6% of the median task gradient norm. From epoch three, apply CCR every fourth batch, starting with the first batch of each epoch. Clip the combined gradient norm at 1.
4. Select the checkpoint with the lowest validation RMSE and evaluate it once on the test partition. Report RMSE, MAE and Pearson correlation on the original log IC50 scale.

The implementation fixes seeds for initialization, reference selection, minibatch order, dropout and CCR sampling. CPU checks used Python 3.13.3, NumPy 2.5.1 and PyTorch 2.9.1. Hardware and library versions can affect floating-point results.

## Outputs

A run writes to `runs/<split>/fold_<k>/` by default.

| File | Contents |
| --- | --- |
| `best.pt` | Model state, training recipe, split, fold and selected epoch |
| `history.csv` | Training MSE on the standardized scale and validation RMSE by epoch |
| `metrics.json` | Training configuration, CCR calibration, best epoch and test metrics |
| `predictions.csv` | Drug, cell line, measured log IC50 and predicted log IC50 |

`--fold all` also writes `runs/<split>/summary.json` with the unweighted mean and sample standard deviation of each metric across the ten folds.

## Data

The benchmark contains **141,222 measurements, 233 named drugs and 688 cell lines**. The five compressed NumPy archives use zero-based indices and load with `allow_pickle=False`. All drug and cell arrays follow the entity order in `responses.npz`.

| File | Contents |
| --- | --- |
| `responses.npz` | Drug and cell names, row-to-entity indices and log IC50 values |
| `folds.npz` | Ten ordered test-index arrays per split. The loader reconstructs the other partitions. |
| `drugs.npz` | 512 Morgan fingerprint bits (radius 2) and 12 RDKit descriptors per drug |
| `genes.npz` | Expression, copy number and damaging mutations with gene names, cell ModelIDs and gene–pathway membership edges |
| `neighborhoods.npz` | Tissue codes, tissue names and three sets of 619 pathway scores for neighborhood matching |

## Code guide

| Module | Role |
| --- | --- |
| [data.py](ccr_drp/data.py) | Load the selected fold and scale features |
| [model.py](ccr_drp/model.py) and [initialization.py](ccr_drp/initialization.py) | Build and initialize the four-term predictor |
| [sampling.py](ccr_drp/sampling.py) | Find comparable cells and draw cross-tissue panels |
| [ccr.py](ccr_drp/ccr.py) | Compute and calibrate the two CCR terms |
| [training.py](ccr_drp/training.py) | Train, save the checkpoint and evaluate the model |

## Data sources and attribution

- The response table, split definitions and pathway scores follow the [PASO benchmark](https://github.com/queryang/PASO) from [Wu, Chen and Qin (2025)](https://doi.org/10.1371/journal.pcbi.1012905). Responses originate from [GDSC](https://doi.org/10.1093/nar/gks1111). The tables were aligned by drug and cell-line name and stored as indexed arrays.
- [CCLE](https://doi.org/10.1038/nature11003) molecular measurements come from [DepMap, Broad Institute, 23Q2 Public](https://figshare.com/articles/dataset/DepMap_23Q2_Public/22765112) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We aligned the selected cell lines and retained the measured pathway genes.
- The 619 KEGG MEDICUS gene sets come from [MSigDB v2023.2.Hs](https://docs.gsea-msigdb.org/MSigDB/Release_Notes/MSigDB_2023.2.Hs/). The membership arrays intersect these sets with available protein-coding genes and encode the resulting edges. KEGG MEDICUS gene sets © 2009–2023 Kanehisa Laboratories. The derived membership annotations are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) in accordance with the [MSigDB terms](https://gsea-msigdb.org/gsea/msigdb_license_terms.jsp).

The underlying datasets retain their respective terms. Check the source permissions before redistributing the benchmark or using it for another purpose.
