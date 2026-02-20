# Example Data Files

This directory contains sample entries from the dataset files to demonstrate the data structure and format used in this project.

## Files

### `example_medsg_train_task1.json`
Sample entries from the original MedSG-Bench training data (Task1). This shows the raw format of the dataset before synthetic data generation.

**Structure:**
- Each entry contains:
  - `id`: Unique identifier
  - `task`: Task type (e.g., "Registered_Diff")
  - `images`: List of image paths
  - `instruction`: Original instruction text
  - Additional task-specific fields

### `example_synthetic_data_task1.json`
Sample entries from the generated synthetic training data (Task1). This shows the format after data augmentation using the VLM.

**Structure:**
- Each entry contains:
  - `id`: Unique identifier
  - `task`: Task type
  - `images`: List of image paths
  - `instruction1` through `instruction5`: Five generated instruction variations
  - `reasoning`: Generated explanation for tool selection

### `example_synthetic_data_task3.json`
Sample entries from generated synthetic test data (Task3), showing variety across different tasks.

## Usage

These examples can be used to:
- Understand the data format expected by the training scripts
- Test data loading and preprocessing functions
- Verify data structure before running full training/evaluation

## Note

These are small samples (2-3 entries each). The full dataset files are much larger (1-33MB each) and are excluded from the repository via `.gitignore`.

