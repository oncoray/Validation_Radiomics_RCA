from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]

import os
from joblib import Parallel, delayed
import papermill as pm

import warnings
warnings.filterwarnings('ignore')

def run_notebooks(folder):
    """Execute classification notebook, fallback to survival notebook if needed.
    Returns folder name if both fail, else None."""
    path = os.path.join(root_path, folder)
    output_dir = os.path.join(path, "8_notebooks")
    os.makedirs(output_dir, exist_ok=True)

    notebook_class = str(ROOT_DIR / "notebooks/04_validation_classification.ipynb")
    notebook_surv = str(ROOT_DIR / "notebooks/04_validation_survival.ipynb")

    output_notebook_class = os.path.join(output_dir, "4_validation_classification.ipynb")
    output_notebook_surv = os.path.join(output_dir, "4_validation_survival.ipynb")

    try:
        pm.execute_notebook(
            notebook_class,
            output_notebook_class,
            parameters=dict(path=path),
            cwd=str(ROOT_DIR),
            log_output=True
        )
        print(f"Completed with classification script: {folder}")
        return None  # success

    except Exception as e_class:
        print(f"Classification failed for {folder}: {e_class}")
        print(f"Attempting survival evaluation for {folder}...")
        try:
            pm.execute_notebook(
                notebook_surv,
                output_notebook_surv,
                parameters=dict(path=path),
                cwd=str(ROOT_DIR),
                log_output=True
            )
            print(f"Completed with survival script: {folder}")
            return None  # success
        except Exception as e_surv:
            print(f"Both notebooks failed for {folder}: {e_surv}")
            return folder  # failed


root_path = str(ROOT_DIR / "00_studies_for_validation")  # set your root path

folders = os.listdir(root_path)
failed_folders = []

# Run in parallel
num_jobs = 20  # or -1 to use all CPU cores
results = Parallel(n_jobs=num_jobs)(
    delayed(run_notebooks)(folder) for folder in folders
)

# Collect failed folders
failed_folders = [f for f in results if f is not None]

print("\nAll folders processed.")
if failed_folders:
    print("The following folders failed:")
    for f in failed_folders:
        print("  -", f)
else:
    print("No errors encountered.")
