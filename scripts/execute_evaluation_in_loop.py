from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]

import papermill as pm
from pathlib import Path
import os
import yaml

# List of your input folders
root_path = str(ROOT_DIR / "00_studies_for_validation")
folders = os.listdir(root_path)

failed_folders = []  # to store any that cause errors


print(folders)


# Name of the notebook to execute
notebook_class = str(ROOT_DIR / "notebooks/04_validation_classification.ipynb")
notebook_surv = str(ROOT_DIR / "notebooks/04_validation_survival.ipynb")


for folder in folders:
    print(f"\n Running notebook for: {folder}")
    path = os.path.join(root_path,folder)
    output_dir = os.path.join(path,"8_notebooks")
    os.makedirs(output_dir,exist_ok=True)
    output_notebook_class = os.path.join(output_dir,"4_validation_classification.ipynb")
    output_notebook_surv = os.path.join(output_dir,"4_validation_survival.ipynb")


    try:
        # Try first classification script
        pm.execute_notebook(
            notebook_class,       # your source notebook
            output_notebook_class,            # new notebook for outputs
            parameters=dict(path=path),
            cwd=str(ROOT_DIR),
            log_output=True             # stream notebook printouts
        )
        print(f" Completed with classification script: {folder}")

    except Exception as e_a:
        print(f"Classification failed for {folder}: {e_a}")
        print(f"Attempting survival evaluation for {folder}...")
        try:
            # Fallback to script_b.ipynb
            pm.execute_notebook(
                notebook_surv,
                output_notebook_surv,
                parameters=dict(path=path),
                cwd=str(ROOT_DIR),
                log_output=True
            )
            print(f"Completed with survival script: {folder}")
        
        except Exception as e_b:
            print(f" Both notebooks failed for {folder}: {e_b}")
            failed_folders.append(folder)
            continue  # move to the next folder
        
print("\nAll folders processed.")
if failed_folders:
    print("The following folders failed:")
    for f in failed_folders:
        print("  -", f)
else:
    print("No errors encountered.")
