from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]

import papermill as pm
from pathlib import Path
import os

# List of your input folders
root_path = str(ROOT_DIR / "00_studies_for_validation")
folders = os.listdir(root_path)

failed_folders = []  # to store any that cause errors
skip_folders = []

print(folders)

notebook_name = "03_signature.ipynb"
# Name of the notebook to execute
notebook = str(ROOT_DIR / f"notebooks/{notebook_name}")
print(notebook)
for folder in folders:
    print(f"\n Running notebook {notebook} for: {folder}")
    path = os.path.join(root_path,folder)
    output_dir = os.path.join(path,"8_notebooks")
    os.makedirs(output_dir,exist_ok=True)
    output_notebook = os.path.join(output_dir,f"{notebook_name}")
    try:
        pm.execute_notebook(
            notebook,       # your source notebook
            output_notebook,            # new notebook for outputs
            parameters=dict(path=path),
            cwd=str(ROOT_DIR),
            log_output=True             # stream notebook printouts
        )
        print(f" Completed: {folder}")

    except Exception as e:
        print(f"Error in {folder}: {e}")
        failed_folders.append(folder)
        continue  # proceed with the next folder

print("\nAll folders processed.")
if failed_folders:
    print("The following folders failed:")
    for f in failed_folders:
        print("  -", f)
else:
    print("No errors encountered.")
