# Systematic validation of published radiomics models

Code and supporting data for the manuscript **“Title”**.

This repository provides a framework for the systematic reconstruction and independent evaluation of published radiomics models for outcome prediction in locally advanced rectal cancer (LARC). The validation uses a multicentre cohort of 245 patients and considers two complementary approaches:

- **Coefficient-based direct validation:** application of published model specifications using the reported coefficients and other required model parameters.
- **Signature-based retraining:** reconstruction of published radiomics signatures and retraining using the independent validation cohort, with performance estimated by bootstrap resampling.

Additional analyses investigate reporting quality, associations between study characteristics and validation performance, the impact of feature extraction software, and comparisons with clinical predictors.

## Repository structure

```text
.
├── 00_studies_for_validation/  # Study-specific configurations, data and results
├── notebooks/                 # Study-specific validation pipeline
├── notebooks_analysis/        # Analysis across studies and figure generation
├── data_analysis/
│   ├── data/                  # Summary tables and calculated analysis results
│   └── figures/               # Generated figures
├── resources/                 # Patient data and supporting study information
├── src/                       # Reusable Python functions
├── scripts/                   # Batch execution scripts
├── examples/                  # Template for additional studies
├── requirements.txt           # Main Python environment
├── requirements_pyradiomics.txt # Separate PyRadiomics environment
└── README.md
```

### Study-specific folders

Each published study has its own directory containing the information needed for reconstruction and validation:

| Directory | Contents |
| --- | --- |
| `1_config_files/` | General study information and patient/model selection configurations (YAML) |
| `2_patient_selection/` | Study-specific patient selection and outcome tables (CSV) |
| `3_mirp_config_files/` | MIRP feature extraction configurations (XML) |
| `4_feature_data/` | Extracted radiomics features (CSV) |
| `5_model_files/` | Signature and model specifications (YAML) |
| `6_signatures/` | Reconstructed model signatures (CSV) |
| `7_results/` | Validation results (YAML) |
| `8_notebooks/` | Executed notebooks from batch processing, where retained |
| `9_pyradiomics/` | Corresponding configurations, features, signatures and results for the additional PyRadiomics analysis, where applicable |

## Installation and software requirements

The repository is designed to be executed using Jupyter notebooks. The notebooks import reusable functions from `src/` by adding the repository root to the Python search path. Installation of the repository itself as a Python package is not required.

### Main environment

Python version:  tested on **3.11.15**.

Install the dependencies into a dedicated Python environment:

```bash
python -m pip install -r requirements.txt
```

Select this environment as the Jupyter kernel for the main validation pipeline and all analysis notebooks.

### PyRadiomics environment

PyRadiomics feature extraction was performed using a separate Python environment because of software compatibility requirements.

Python version: **3.6.15**.

Install the dependencies in that environment:

```bash
python -m pip install -r requirements_pyradiomics.txt
```

Use the corresponding Jupyter kernel for `02_feature_extraction_pyradiomics.ipynb`. The subsequent signature calculation, model validation and analysis of the PyRadiomics results can be performed in the main environment. The separate environment is not required when using the provided PyRadiomics feature data or saved analysis results.

## Data availability

The repository provides study-specific configurations, extracted radiomics features, reconstructed signatures, validation results and supporting patient-level information needed for the analyses. Original MRI images and tumour segmentations are not included.

The `resources/patient_data.csv` table contains the 245 patients in the final validation cohort, including clinical predictors and outcome information. To reduce the risk of identifying individual patients, all calendar dates for a given patient were shifted by the same randomly selected number of days, with different offsets across patients. Missing dates and within-patient time intervals are preserved. The shifted calendar dates do not represent actual dates and should not be used to investigate calendar-time trends.


## Study-specific validation pipeline

The pipeline is implemented in `notebooks/`. Run the notebooks from a working directory within the repository, and set the study path (`path`) in the configuration cell to the study to be evaluated.

| Step | Notebook | Purpose |
| --- | --- | --- |
| 1 | `01_patient_selection.ipynb` | Apply study-specific eligibility criteria and define outcomes. |
| 2 | `02_feature_extraction.ipynb` | Extract radiomics features using MIRP. Notebook needs adjustment if you want to use it on other data. |
| 2 (alternative) | `02_feature_extraction_pyradiomics.ipynb` | Extract features using PyRadiomics for the software comparison. |
| 3 | `03_signature.ipynb` | Construct signatures using the extracted features, patient selection and model specifications. |
| 4 | `04_validation_classification.ipynb` | Evaluate classification models. |
| 4 | `04_validation_survival.ipynb` | Evaluate survival models. |

The notebooks write their outputs to the corresponding study-specific directories. For signature calculation and validation based on PyRadiomics, use the relevant `9_pyradiomics/` study directory.

### Reproducing model validation using provided features

Original MRI images are not required for this workflow:

1. Use the provided patient selection tables and extracted feature data. Patient selection can also be regenerated using `01_patient_selection.ipynb` and `resources/patient_data.csv`.
2. Run `03_signature.ipynb` if the signatures need to be reconstructed; otherwise use the provided signatures.
3. Run the classification or survival validation notebook, depending on the outcome.
4. Repeat for the relevant studies or use the batch execution scripts.
5. Regenerate the summary tables and run the analysis notebooks described below.

### Repeating feature extraction from images

To start from imaging data, access to the original MRI images and segmentations or a compatible independent imaging dataset is required. Set the image directory (`VALIDATION_IMAGE_DIR` in the supplied extraction notebooks) and study path before execution. The image-loading and patient-matching code assumes the original image directory structure, identifier conventions and ROI names; adaptations may be necessary for other datasets or operating systems.

### Batch execution

The scripts in `scripts/` use Papermill to execute the validation notebooks across study directories. Review the study root, notebook selection, kernel and number of parallel jobs before execution. The batch feature extraction notebook can be used for extracting MIRP features across studies.

## Reproduction of manuscript analyses and figures

The notebooks in `notebooks_analysis/` use the study-specific outputs and supporting data. If the provided analysis tables are used, it is not necessary to repeat feature extraction or model validation.

| Notebook | Analysis |
| --- | --- |
| `01_generate_summary_tables.ipynb` | Aggregate study-specific validation results and study metadata; generate tables for both validation approaches and combined results. |
| `02_study_characteristics.ipynb` | Summarise included studies and evaluate reporting quality (METRICS). |
| `03_validation_results.ipynb` | Compare published and validated performance and investigate associations with study/model characteristics. |
| `04_pyradiomics_comparison.ipynb` | Compare MIRP and PyRadiomics performance and feature correlations, including feature families and image filters. |
| `05_clinical_and_correlation_analysis.ipynb` | Evaluate clinical predictors for pCR, gR, DFS and DMFS; analyse feature correlations and compare selected radiomics models with clinical predictors using paired bootstrapping. |

The first notebook generates the summary tables used by the subsequent analyses:

| Table | Contents |
| --- | --- |
| `results_all.csv` | All evaluated model results |
| `results_identical.csv` | Included coefficient-based validation results |
| `results_retrained.csv` | Included signature-based retraining results |
| `general_data.csv` | Study characteristics and METRICS scores |
| `results_final.csv` | Combined results selecting the better-performing approach for each model specification represented in the retraining table, with study metadata |
| `results_final_retrained.csv` | Signature-based retraining results with study metadata |

Supporting input tables (including `outcome.csv` and `Studies_used_software.xlsx`) are located in `resources/`.

### Reusing previously calculated results

To inspect or regenerate figures without repeating the calculations, enable the relevant loading options in the notebook configuration cells:

| Notebook | Loading options |
| --- | --- |
| 01 | `LOAD_SAVED_TABLES = True` |
| 02 and 03 | Read the saved summary tables directly. |
| 04 | `LOAD_SAVED_PERFORMANCE = True`, `LOAD_SAVED_CORRELATIONS = True` |
| 05 | `LOAD_SAVED_CLINICAL = True`, `LOAD_SAVED_CORRELATIONS = True`, `LOAD_SAVED_BOOTSTRAP = True` |

Notebook 05 also provides `LOAD_SAVED_SIGNATURES` to reuse the combined feature and radiomics score tables when recalculating the correlation or bootstrap analysis.

Set the corresponding loading options to `False` to recalculate results. `SAVE_TABLES = True`, where available, saves newly calculated analysis tables to `data_analysis/data/`. `SAVE = True` enables figure export to `data_analysis/figures/`. Summary tables in notebook 01 are saved automatically when regenerated.

Recalculate the affected tables if patient selection, model definitions, endpoint definitions or other analysis inputs change. Saved tables must correspond to the same analysis configuration.

## Applying the framework to additional studies

Use the study directory template in `examples/` as a starting point. Define the study-specific patient eligibility criteria, outcomes, image preprocessing and feature extraction settings, radiomics signatures and model specifications in the corresponding configuration files. Run the validation pipeline in the order described above. Study-specific feature or model implementations, if required, can be added to the reusable functions in `src/`.

## Citation

If you use this repository, please cite the accompanying manuscript:

**[Insert author list, manuscript citation and DOI when available.]**

Repository archive: **[Insert versioned archive DOI when available.]**

## Licence

See `LICENSE` for the terms of reuse of the source code. Any conditions governing reuse of the accompanying data are specified separately: **CC BY 4.0**.

## Contact

For questions about the repository or the validation methodology, please contact **[name and institutional email address]**.
