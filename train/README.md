# CorrVoxel GNN training and inference

`train.py` fits a GAT-1024 classifier and its linear SVM constellation model for 36-month MCI progression. It is a standalone script for Python 3.10 or later. Install the dependencies in a Python environment with a PyTorch build appropriate for your CPU or CUDA device.

```bash
python -m pip install numpy pandas scipy scikit-learn nibabel torch torch-geometric joblib openpyxl statsmodels
```

## Training inputs

```text
resources/
  data_v143.xlsx
  rlpba40.nii
  GM/
    case001.nii
    case002.nii.gz
```

`data_v143.xlsx` uses its first worksheet. It needs one row per subject, a unique `subject` matching the NIfTI filename stem, a `label` of `0` for sMCI or `1` for pMCI, and each of the 137 numerical columns listed in `FEATURE_COLUMNS` in the script. That list contains the CAT12 morphometric features and baseline age and sex used by this model. The strings `sMCI` and `pMCI` are also accepted as labels. The atlas and modulated CAT12 gray-matter volumes use the project's `169 × 205 × 169` voxel grid and indexing. Use one `.nii` or `.nii.gz` file per workbook row.

## Train

```bash
python train.py train --resources resources --model-dir output/pmci_smci
```

Every row in the training workbook is used for voxel selection, scaling, graph construction and classifier fitting. The same fitted classifier generates constellations from the training cases. Eligible clusters from those cases train the SVM. The graph and classifier configuration come from the v1.7.2 GAT-1024 run with seed 512. The full-cohort fit uses the archived mean best epoch of 14, the original 200-epoch cosine schedule and the archived validation cutoff of 0.37. The SVM uses the eight constellation features with granularity 4, an unlimited distance threshold, at least five nodes per cluster, standardized inputs and a balanced linear SVM with `C=1.0`.

`--device` defaults to `auto`. Use `cpu`, `cuda` or a device such as `cuda:0` to select it explicitly. Full-size GAT graphs and repeated integrated gradients require substantial memory and compute. The output directory must be new. It receives the fitted classifier under `classifier/gat_1024` and the constellation model under `cluster_similarity/gat_1024/agg_4__dist_inf`. The temporary voxel matrix is stored on the same drive as the output directory during training. Allow about 6 GB of scratch space for the 243-volume ADNI cohort.

## Predict

```bash
python train.py infer --model-dir output/pmci_smci --features cases.xlsx --gm-dir cases/GM --output predictions.json
```

`cases.xlsx` uses the same feature columns and subject identifiers. A label column is optional and only the specified predictor columns are read into the model. Supply the corresponding CAT12 gray-matter files in `--gm-dir`. The command loads the fitted scalers, graph and weights. It returns each subject's pMCI probability, assigned class and the probabilities for their eligible clusters. Omit `--output` to print JSON to standard output. Use a model bundle from a trusted source because the saved scalers and SVM use Python serialization.
