"""
Download MedSG-Bench Dataset from HuggingFace

This script downloads the MedSG-Bench training dataset from HuggingFace Hub.
The dataset contains medical imaging tasks with paired images and annotations.

Usage:
    python download_dataset.py

The script will download the MedSG-Train subset to ./medSG/ directory.
After download, the directory structure will be:
    medSG/
    └── MedSG-Train/
        ├── Task1/
        ├── Task2/
        └── ...

Requirements:
    - huggingface_hub package installed
    - Sufficient disk space (dataset is several GB)
    - Internet connection for download
"""

from huggingface_hub import snapshot_download
import os

# Target directory for dataset download
# Change this path if you want to download to a different location
target_dir = os.path.expanduser("./medSG")

# Download MedSG-Bench dataset from HuggingFace Hub
# This pulls only files that match MedSG-Train/* pattern from the repository
# The dataset contains medical imaging tasks with paired images and annotations
local_path = snapshot_download(
    repo_id="MedSG-Bench/MedSG-Bench",      # HuggingFace dataset repository
    repo_type="dataset",                      # Specify this is a dataset (not a model)
    revision="main",                          # Use main branch
    allow_patterns=["MedSG-Train/*"],         # Only download MedSG-Train subfolder
    local_dir=target_dir,                    # Download to target directory
    local_dir_use_symlinks=False             # Create actual copies (not symlinks to HF cache)
)

print(f"Dataset downloaded successfully to: {local_path}")
print(f"Expected structure: {local_path}/MedSG-Train/Task*/")
