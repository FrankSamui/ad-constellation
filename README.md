# AD Constellation

AD Constellation analyzes CAT12-processed structural MRI and tabular features with CorrVoxel GNN. It predicts progression from mild cognitive impairment (MCI), or distinguishes Alzheimer’s disease (AD) from MCI when an AD/MCI model is selected. The software reports regional, whole-brain and voxel-constellation attributions for research use.

## Windows desktop

1. Download the Windows x64 setup file from [GitHub Releases](https://github.com/FrankSamui/ad-constellation/releases).
2. Run the installer and start **AD Constellation** from the Start menu.
3. Prepare one original T1-weighted NIfTI, the associated CAT12 modulated gray matter image and the deformation field. Keep all three files together. For example, use `case001.nii`, `mwp1case001.nii` and `y_case001.nii`.
4. Prepare an XLSX workbook with a `subject` column and one matching row per case. The row for the example must use `case001`. Use the model's `classifier/<model-key>/feature_columns.json` for the required numeric fields.
5. Choose **File → Open Original NIfTI**, then **File → Open Excel**.
6. Choose **Inference → Run Inference**. Select the model directory, model key, classification target and explanation precision. Use the target the selected model was trained for.
7. Review the prediction and attribution overlays. Choose **Output Report** to save a PDF.

**Preprocessing.** Use **Preprocessing → DCM to NII** to convert a T1 DICOM series. Use **CAT12 Segment** to process T1 NIfTI files after setting up the supported CAT12 standalone executable and its MATLAB Runtime. Use **CAT12 XML to XLSX** to combine CAT12 XML metrics and covariates. The **Preprocessing** menu provides the CAT12 setup workflow, and **Settings → Default Paths** lets you point the application at an existing installation.

**Model inputs.** Match the processed gray matter grid and deformation field to the chosen model. The shape and feature list are in `model_config.json` and `feature_columns.json` under its classifier directory. Use trusted model bundles because the application loads Python-serialized model components.

## Linux headless report

Download `AD_Constellation_v2_1_Linux_Report.tar.gz` from [GitHub Releases](https://github.com/FrankSamui/ad-constellation/releases). The archive contains the report command, model bundles and a CPU container build for Linux. Install Docker Engine and make the input folder available to Docker.

```bash
tar -xzf AD_Constellation_v2_1_Linux_Report.tar.gz
cd AD_Constellation_v2_1_Linux_Report
docker build -f Dockerfile.report -t ad-constellation-report:2.1 .
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/cases:/cases" ad-constellation-report:2.1 \
  --nifti /cases/case001.nii --features /cases/features.xlsx \
  --output /cases/case001-report.pdf
```

Prepare the same input triplet and workbook used by the Windows application. By default, the command uses the included pMCI/sMCI GAT-1024 bundle and writes one English PDF with three rendered views. Use `--help` to see options for other models and explanation precision.

## Build from source

Build the headless Linux image from the repository root with `docker build -f Dockerfile.report -t ad-constellation-report:2.1 .`.

For Windows, install 64-bit Python 3.11 and Inno Setup 6. Download the Windows embeddable package for the same Python version and the x64 Visual C++ Redistributable. Install the dependencies from the repository root. [Python on Windows](https://docs.python.org/3.11/using/windows.html) and [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

```powershell
python -m pip install -r requirements.txt
python package_windows.py --build build/windows --output release --version 2.1.1 `
  --python-embed path/to/python-embed-amd64.zip --vc-redist path/to/VC_redist.x64.exe `
  --iscc "C:/Program Files (x86)/Inno Setup 6/ISCC.exe"
```

Use a fresh build directory when changing Python or its dependencies. The installer is written to the specified output directory.

## Training

The standalone training entry point reproduces the pMCI/sMCI classifier and its constellation model. See the [training and inference guide](train/README.md) for the workbook schema, expected NIfTI grid and command-line examples. Obtain training data under the applicable ADNI data-use terms.

## Related software

[AD Constellation Nexus](https://github.com/FrankSamui/ad-constellation-nexus) provides a web interface for managing MRI examinations, clinical records, predictions and reports.
