# MedAgent: Vision-Language Model for Medical Image Analysis

This project fine-tunes Vision-Language Models (VLMs) for medical image analysis on the MedSG-Bench dataset. The model learns to select appropriate analysis tools (e.g., Registered_Diff, Non_Registered_Diff, multi_view) given medical imaging scenarios with paired images and instructions.

## Table of Contents

- [Background](#background)
- [Problem Statement](#problem-statement)
- [Installation](#installation)
- [Dataset Download](#dataset-download)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Data Generation](#data-generation)
  - [Training](#training)
  - [Evaluation](#evaluation)
- [Demo](#demo)
- [Results](#results)
- [Credits](#credits)

## Background

Medical image analysis requires selecting appropriate computational tools based on the imaging scenario. This project addresses the challenge of automated tool selection for medical imaging tasks using Vision-Language Models. The model is trained to understand medical imaging contexts and recommend the most suitable analysis tool from a predefined set of 8 tools.

### Why is this important?

- **Clinical Efficiency**: Automates the tool selection process, reducing manual decision-making time
- **Consistency**: Provides standardized tool recommendations across different clinicians
- **Scalability**: Can handle large volumes of medical imaging cases

### Why is it challenging?

- **Multimodal Understanding**: Requires simultaneous understanding of images and text instructions
- **Medical Domain Specificity**: Needs domain knowledge to distinguish between similar tools
- **Limited Training Data**: Medical imaging datasets are often smaller than general vision datasets

## Problem Statement

Given a pair of medical images and a natural language instruction, the model must:
1. Understand the visual content of both images
2. Interpret the clinical instruction
3. Select the most appropriate analysis tool from 8 available tools:
   - `Registered_Diff`: Analyze change patterns in spatially aligned image pairs
   - `Non_Registered_Diff`: Detect variations when images show positional displacement
   - `multi_view`: Identify corresponding anatomy across imaging perspectives
   - `object_tracking`: Monitor structures through sequential observations
   - `concept`: Recognize morphological or textural characteristics
   - `patch`: Locate specific segments within broader image contexts
   - `crossmodal`: Align semantic information between imaging techniques
   - `referring`: Associate linguistic descriptions with visual regions

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- At least 16GB RAM (32GB+ recommended)
- 50GB+ free disk space for dataset and models

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd final_code
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Install Optional Dependencies

For Flash Attention (faster training, optional):
```bash
pip install flash-attn --no-build-isolation
```

For Qwen Vision-Language utilities (if using Qwen models):
```bash
pip install qwen-vl-utils
```

## Dataset Download

The project uses the MedSG-Bench dataset from HuggingFace.

### Automatic Download

Run the download script:

```bash
python code/download_dataset.py
```

This will download the MedSG-Train subset to `./medSG/MedSG-Train/`.

### Manual Download

Alternatively, you can download directly from HuggingFace:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="MedSG-Bench/MedSG-Bench",
    repo_type="dataset",
    local_dir="./medSG",
    allow_patterns=["MedSG-Train/*"]
)
```

### Dataset Structure

After download, the directory structure should be:

```
medSG/
└── MedSG-Train/
    ├── Task1/
    │   ├── image1.png
    │   ├── image2.png
    │   └── ...
    ├── Task2/
    └── ...
```

The original task JSON files should be in `data/medsg_train/`:
```
data/
└── medsg_train/
    ├── Task1.json
    ├── Task2.json
    └── ...
```

## Project Structure

```
final_code/
├── code/                          # Main code directory
│   ├── finetune_medsg_qwen_vl.py # Main training script
│   ├── eval_qwen3_medroute.py     # Evaluation script for Qwen3-VL
│   ├── eval_internvl2_5.py        # Evaluation script for InternVL2.5
│   ├── eval_internvlm.py          # Evaluation script for InternVL
│   ├── eval_vlm_bench.py          # General VLM evaluation
│   ├── mantis_eval.py             # Evaluation script for Mantis model
│   ├── vlm_data_gen.py            # Synthetic data generation
│   ├── download_dataset.py        # Dataset download utility
│   ├── fix_img_paths.py           # Image path fixing utility
│   ├── benchmarking_data_gen.py   # Benchmarking data generation
│   └── medsg_vllm_client.py       # vLLM server client
├── data/                          # Data directory
│   ├── medsg_train/               # Original MedSG training JSON files
│   ├── generated_data_train/      # Generated synthetic training data
│   ├── generated_data_test/       # Generated synthetic test data
│   ├── processed_data/            # Processed data files
│   └── raw_data/                  # Raw data files
├── results/                       # Training results and checkpoints
│   ├── qwen3vl_full_lora_e3/      # Example fine-tuned model
│   └── opengvlab_intervl_8b/      # Example evaluation results
├── demo.py                        # Demo script (see Demo section)
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

### File Descriptions

- **`code/finetune_medsg_qwen_vl.py`**: Main training script. Supports full fine-tuning and LoRA, DDP training, and evaluation.
- **`code/eval_qwen3_medroute.py`**: Evaluates Qwen3-VL models on test set with tool accuracy metrics.
- **`code/vlm_data_gen.py`**: Generates synthetic training data using Qwen2.5-VL to create instruction variations.
- **`code/download_dataset.py`**: Downloads MedSG-Bench dataset from HuggingFace.
- **`code/fix_img_paths.py`**: Utility to fix image paths in JSON files.
- **`code/benchmarking_data_gen.py`**: Generates benchmarking data using Gemini API.
- **`code/medsg_vllm_client.py`**: Client for vLLM server evaluation.

## Usage

### Data Generation

Before training, you may want to generate synthetic training data with instruction variations:

```bash
python code/vlm_data_gen.py \
    --dataset_dir ./medSG/MedSG-Train \
    --input_json_dir ./data/medsg_train \
    --output_json_dir ./data/generated_data_train \
    --tasks 1-8 \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --batch_percent 25 \
    --vlm_batch_size 4
```

This will generate synthetic data in batches. Use `--batches "1,2"` to run specific batches only.

### Training

#### Single GPU Training with LoRA

```bash
python code/finetune_medsg_qwen_vl.py \
    --model-id Qwen/Qwen3-VL-3B-Instruct \
    --data-root ./data/generated_data_train \
    --image-root ./medSG/MedSG-Train \
    --train-batches "1-8" \
    --val-batches "9-10" \
    --tasks "1-8" \
    --lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --epochs 3 \
    --batch-size 1 \
    --gradient-accumulation 8 \
    --learning-rate 1e-4 \
    --output-dir ./results/qwen3vl_medsg_trainval
```

#### Multi-GPU Training

```bash
torchrun --nproc_per_node=4 code/finetune_medsg_qwen_vl.py \
    --model-id Qwen/Qwen3-VL-3B-Instruct \
    --data-root ./data/generated_data_train \
    --image-root ./medSG/MedSG-Train \
    --train-batches "1-8" \
    --tasks "1-8" \
    --lora \
    --batch-size 2 \
    --gradient-accumulation 4 \
    --output-dir ./results/qwen3vl_medsg_trainval
```

#### Key Training Arguments

- `--model-id`: Base model from HuggingFace (e.g., `Qwen/Qwen3-VL-3B-Instruct`)
- `--lora`: Enable LoRA fine-tuning (parameter-efficient)
- `--lora-r`: LoRA rank (default: 16)
- `--lora-alpha`: LoRA alpha scaling (default: 32)
- `--epochs`: Number of training epochs
- `--batch-size`: Batch size per GPU
- `--gradient-accumulation`: Gradient accumulation steps
- `--learning-rate`: Learning rate (default: 1e-4)
- `--bf16` or `--fp16`: Use mixed precision training
- `--wandb`: Enable Weights & Biases logging

### Evaluation

#### Evaluate Fine-tuned Model

```bash
python code/finetune_medsg_qwen_vl.py \
    --eval-only \
    --model-id Qwen/Qwen3-VL-3B-Instruct \
    --load-path ./results/qwen3vl_medsg_trainval/best \
    --test-root ./data/generated_data_test \
    --test-image-root ./medSG/MedSG-Train \
    --tasks "1-8" \
    --eval-batch-size 4 \
    --output-dir ./results/eval_results
```

#### Evaluate with Dedicated Script

```bash
python code/eval_qwen3_medroute.py \
    --model-id Qwen/Qwen3-VL-8B-Instruct \
    --load-path ./results/qwen3vl_medsg_trainval/best \
    --test-root ./data/generated_data_test \
    --test-image-root ./medSG/MedSG-Train \
    --tasks "1-8" \
    --instructions "1,3,5" \
    --batch-size 4 \
    --max-samples 1000 \
    --output-dir ./results/qwen3vl_eval
```

#### Multi-GPU Evaluation

```bash
torchrun --nproc_per_node=8 code/eval_qwen3_medroute.py \
    --model-id Qwen/Qwen3-VL-8B-Instruct \
    --load-path ./results/qwen3vl_medsg_trainval/best \
    --test-root ./data/generated_data_test \
    --tasks "1-8" \
    --batch-size 4
```

## Demo

A demo script is provided to demonstrate model inference on sample inputs.

### Running the Demo

```bash
python demo.py
```

The demo script:
1. Loads a fine-tuned model (or base model if no checkpoint provided)
2. Processes sample medical images and instructions
3. Displays the model's tool selection and reasoning

See `demo.py` for details on customizing inputs.

### Example Output

```
Input Images: image1.png, image2.png
Instruction: Compare these two medical images and identify any changes.

Model Output:
{
    "tool_choice": "Registered_Diff",
    "why": "Compares spatially aligned image pairs to detect changes."
}
```

## Results

Training results and checkpoints are saved in the `results/` directory:

```
results/
└── qwen3vl_medsg_trainval/
    ├── adapter_config.json          # LoRA adapter configuration
    ├── adapter_model.safetensors    # LoRA weights
    ├── best/                         # Best checkpoint (if --save-best)
    ├── ckpt_step20/                  # Checkpoint at step 20
    ├── tool_eval_final/              # Final evaluation results
    │   ├── Task1.json
    │   ├── Task2.json
    │   └── tool_accuracy.csv         # Accuracy summary
    └── test_metrics.json             # Test set metrics
```

### Interpreting Results

- **`tool_accuracy.csv`**: Per-task and average tool selection accuracy
- **`tool_eval_final/Task{N}.json`**: Detailed predictions for each task
- **`test_metrics.json`**: Overall test set loss and perplexity

## Credits

### Base Models

- **Qwen3-VL**: [Qwen/Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL) by Alibaba Cloud
- **Qwen2.5-VL**: [Qwen/Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL) by Alibaba Cloud
- **InternVL2.5**: [OpenGVLab/InternVL2](https://huggingface.co/OpenGVLab/InternVL2) by OpenGVLab
- **Mantis**: [TIGER-Lab/Mantis-8B-Idefics2](https://huggingface.co/TIGER-Lab/Mantis-8B-Idefics2) by TIGER-Lab

### Dataset

- **MedSG-Bench**: [MedSG-Bench/MedSG-Bench](https://huggingface.co/datasets/MedSG-Bench/MedSG-Bench) - Medical imaging benchmark dataset

### Libraries and Frameworks

- **PyTorch**: Deep learning framework
- **Transformers**: HuggingFace Transformers library for model loading and training
- **PEFT**: Parameter-Efficient Fine-Tuning library for LoRA
- **Datasets**: HuggingFace Datasets library
- **Weights & Biases**: Experiment tracking (optional)

### Code Attribution

This project builds upon the HuggingFace Transformers library and follows standard practices for VLM fine-tuning. The code structure and training pipeline are original implementations for the MedSG-Bench dataset.



