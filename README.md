# Rethinking Graph Neural Networks for Out-of-distribution Brain Age Regression

**Authors:** [Author names]
**Paper:** [Link to paper / arXiv]

## Abstract

Machine learning models, including the recently popularized graph neural networks (GNNs), have been extensively adapted to neuroimaging under the independent and identically distributed assumption. However, systematic comparison of traditional machine learning baselines against vanilla GNNs in the out-of-distribution (OOD) setting remains understudied. In this work, we systematically compare three vanilla GNN architectures to three traditional machine learning models, including single- and multimodal variants that merge fMRI and sMRI data, in terms of their OOD performance. Specifically, we evaluate each variant's performance using a leave-one-study-out evaluation across the five studies in the Reproducible Brain Charts dataset, reporting averages over four of them, as no model generalized to the fifth (CCNP). Through such analysis, we show how the strongest traditional baseline exceeded vanilla GNNs under distribution shift despite the GNNs' greater architectural complexity and search grids containing models of substantially larger parameter counts: the fMRI-only Ridge Regression (test Pearson correlation 0.580) outperformed both fMRI-only GNN models (0.488 and 0.481). Fusing sMRI improved the performance of baselines while hurting the GNNs, except for the concatenation-based GAT on test $r$. Our findings highlight the persistence of in-distribution criticisms of GNNs into the OOD case for the task of age regression in developmental neuroimaging.

## Project Structure

```
rbc-brain-age-ood/
│
├── src/                                  # Core source code
│   ├── gnn.py                            # GNN layer definitions (VanilleGCN, VanillaGAT)
│   ├── model.py                          # fMRINet model (GNN backbone + regression head)
│   ├── Training_multimodality.py         # Training script (single trial, called by runner)
│   ├── Testing_multimodality.py          # Testing script (evaluates a trained trial)
│   ├── runner.py                         # LOO experiment orchestrator (launches training)
│   ├── run_testing.py                    # Runs testing for top-K trials per LOO split
│   ├── smri_fmri_mapping_check.py        # Validates subject overlap between fMRI and sMRI data
│   └── pre_processing_util.py            # Preprocessing utilities (FC matrix loading, normalization)
│
├── helper_scripts/                       # Operational utilities
│   ├── compute_val_metrics.py            # Computes val r/MAE from saved .npy predictions
│   ├── refit_top5_baselines.py           # Refits the top-5 baseline configs per split (validation r), saves predictions
│   ├── run_xgb_allcfg.py                 # XGBoost on the original split, test r/MAE for every configuration
│   ├── count_parameters.py               # Parameter counts per model setup (min/max over the grid)
│   ├── downloading_data.ipynb            # DataLad download notebook for all study datasets
│   ├── acq_coverage.py                   # Checks acquisition protocol coverage across NKI subjects
│   └── explore_acq_params.py             # Explores acquisition parameter distributions in NKI
│
├── Figures/                              # Output figures
│   ├── test_r_heatmap_R.pdf              # Test-set Pearson r heatmap (LOO splits × models), top-5 by validation r
│   ├── delta_r_heatmap_R.pdf             # Δr heatmap (val r − test r generalization gap), top-5 by validation r
│   ├── test_r_heatmap.pdf                # Earlier version (selection by validation MSE)
│   └── delta_r_heatmap.pdf               # Earlier version (selection by validation MSE)
│
├── analysis_of_results_MSE.ipynb         # Earlier analysis, GNN trials selected by validation MSE
├── analysis_of_results_R.ipynb           # Current analysis: GNNs and baselines selected by validation r, top-5 mean
├── baseline_OOD_training.ipynb           # Baseline (Ridge/SVR/XGBoost) training; participant-grouped NKI split check
├── study_splitting.ipynb                 # Subject-level train/val/test split construction
├── saved_variables.json                  # Serialized LOO subject splits (used by download script)
│
└── .gitignore
```

## Data

All datasets are part of the [Reproducible Brain Charts (RBC)](https://reproduciblebrainchart.github.io/) initiative and are publicly available via [DataLad](https://www.datalad.org/) through FCP-INDI. The five studies used are:

| Study | Modalities |
|-------|-----------|
| NKI Rockland Sample (NKI) | fMRI, sMRI |
| Brain Health Research Cohort (BHRC) | fMRI, sMRI |
| Healthy Brain Network (HBN) | fMRI, sMRI |
| Chinese Color Nest Project (CCNP) | fMRI, sMRI |
| Philadelphia Neurodevelopmental Cohort (PNC) | fMRI, sMRI |

See `helper_scripts/downloading_data.ipynb` for the DataLad download workflow. Subject-level train/val/test splits are pre-computed in `saved_variables.json`.

## Requirements

- Python ≥ 3.9
- [PyTorch](https://pytorch.org/) ≥ 1.12
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- scikit-learn
- xgboost *(baselines)*
- scipy
- pandas
- numpy
- datalad *(for data download only)*
- tqdm
- matplotlib

Install the core dependencies:

```bash
pip install torch torch-geometric scikit-learn xgboost scipy pandas numpy tqdm matplotlib
```

## Usage

**1. Download the data**

Run `helper_scripts/downloading_data.ipynb` cell by cell for each study. Requires DataLad and access to FCP-INDI.

**2. Construct subject splits**

Run `study_splitting.ipynb` to build and inspect the train/val/test splits per LOO fold. The output is already saved in `saved_variables.json`.

**3. Train GNN models (leave-one-study-out)**

```bash
# Replace NKI with BHRC, CCNP, HBN, or PNC to run each LOO fold
python src/runner.py --test_set NKI

# Run only specific architectures (gcn_fmri, gcn_multi, gat_fmri, gat_multi, gcn_concat, gat_concat)
# Omitting --trial runs the four original types; the concat types must be requested explicitly
python src/runner.py --test_set NKI --trial gcn_fmri gat_fmri gcn_concat gat_concat

# Disable degree normalization for GCN variants
python src/runner.py --test_set NKI --no-degree_norm

# Preview the commands without running them / run a short smoke test
python src/runner.py --test_set NKI --dry_run
python src/runner.py --test_set NKI --smoke 3
```

Node-feature inputs: `fmri` uses each ROI's FC row; `multi` ("replace") uses the seven z-scored sMRI features
as node features with FC as edges; `concat` uses `[FC row | sMRI features]` as node features.

**4. Run testing on top-K trials**

```bash
python src/run_testing.py
```

This evaluates the top-5 trials per architecture group per LOO split, ranked by validation Pearson r
(`METRIC = "val_r"` in the script; set it to `"val_loss"` for validation-MSE ranking).

**5. Compute validation metrics**

```bash
python helper_scripts/compute_val_metrics.py
```

Reads saved `.npy` predictions and writes `best_val_r` / `best_val_mae` back into each split's `results_table.csv`.

**6. Train and refit the baselines**

`baseline_OOD_training.ipynb` fits Ridge, SVR and XGBoost (fMRI-only and fMRI+sMRI) for one leave-one-study-out
fold, set on the `_train_studies, _test_studies` line. To obtain the top-5 configurations per split (selected by
validation r) with saved test predictions, run:

```bash
python helper_scripts/refit_top5_baselines.py --plan     # list the configurations, no fitting
python helper_scripts/refit_top5_baselines.py            # refit all folds (output: BaselineExperiments_top5/)
python helper_scripts/run_xgb_allcfg.py                  # XGBoost test r/MAE for every configuration
```

Depth-8 XGBoost fits on about 46,000 features need roughly 40 GB of RAM in one allocation; each fold runs in its
own process.

**7. Analyse results**

Open `analysis_of_results_R.ipynb` for the result tables and figures (test-r heatmap, Δr heatmap). For every model,
including the baselines, each split's value is the mean of the top-5 configurations or trials selected by
validation Pearson r; the ± is the sample standard deviation (ddof=1) across the per-study means. Per-split tables
report the within-study spread over the top five. `analysis_of_results_MSE.ipynb` is the earlier analysis with GNN
selection by validation MSE.

**8. Parameter counts**

```bash
python helper_scripts/count_parameters.py [--csv counts.csv]
```

Reports the minimum and maximum parameter count over each GNN grid and the Ridge parameter counts (SVR and XGBoost
counts depend on the fitted model, so only bounds are given). Requires PyTorch.

**Participant-grouped NKI check.** NKI has repeated sessions per participant, so a scan-level train/validation split
can place scans of the same participant on both sides. Setting `GROUP_NKI_BY_PARTICIPANT = True` in
`baseline_OOD_training.ipynb` reassigns NKI scans by participant (same number of NKI validation scans) and writes to
`BaselineExperiments_grouped/`. The saved outputs of that notebook are from the grouped BHRC run.

## Citation

If you use this code, please cite:

```bibtex
@article{[citekey],
  title   = {Rethinking Graph Neural Networks for Out-of-distribution Brain Age Regression},
  author  = {[Authors]},
  journal = {[Journal / Conference]},
  year    = {[Year]},
  url     = {[Link]}
}
```