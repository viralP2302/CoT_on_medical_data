"""
Benchmarking Data Generation using Gemini API

Generates synthetic training data for MedSG-Bench tasks using Google's Gemini
Flash 1.5 API. For each sample, generates:
- 5 clinical instruction variations (2 with tool mention, 3 from clinical perspective)
- Chain-of-thought reasoning explaining tool selection

This is an alternative to vlm_data_gen.py that uses an external API instead
of a local VLM model.

Requirements:
    pip install google-generativeai pillow tqdm

Environment Setup:
    export GOOGLE_API_KEY="your_key_here"

Usage:
    python benchmarking_data_gen.py

Note: This script requires a Google API key and may incur API usage costs.
"""

import os
import json
import time
import re
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import google.generativeai as genai

# ------------------ CONFIG ------------------
BASE_DIR = Path("/Users/ashutoshganguly/Desktop/Experiments/benchmarking")
PROCESSED_DATA_DIR = BASE_DIR / "processed_data"
RAW_DATA_DIR = BASE_DIR / "raw_data"  # Images are in raw_data/Task{N}/ directories
OUTPUT_DIR = BASE_DIR / "generated_data"

google_api_key = ""

genai.configure(api_key=google_api_key)
MODEL_NAME = "gemini-flash-latest"
MAX_SAMPLES = 10000  # Configurable: process all samples by default

# Task list - Only Task1 to Task4
TASKS = [f"Task{i}" for i in range(1, 9)]

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = genai.GenerativeModel(MODEL_NAME)

# ------------------ HELPER FUNCTIONS ------------------

def load_image_from_local(image_path, task_name):
    """
    Load an image from local directory.
    Handle paths like "raw_data/Task{N}/Task{N}/filename.png" (relative to BASE_DIR).
    All paths are relative to the benchmarking folder (BASE_DIR).
    """
    try:
        # Paths are relative to BASE_DIR (benchmarking folder)
        # e.g., "raw_data/Task1/filename.png"
        if isinstance(image_path, str):
            # If path is relative, resolve it from BASE_DIR
            if not os.path.isabs(image_path):
                local_path = BASE_DIR / image_path
            else:
                local_path = Path(image_path)
        else:
            local_path = Path(image_path)
        
        if not local_path.exists():
            print(f"Warning: Image not found at {local_path}")
            print(f"  (resolved from: {image_path})")
            return None
            
        return Image.open(local_path)
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None

def find_resume_index(dataset, last_id):
    """
    Find the index in the dataset where we should resume processing.
    Returns the index of the entry AFTER the last_id, or 0 if not found.
    """
    for idx, entry in enumerate(dataset):
        if entry.get('id') == last_id:
            print(f"✓ Found last processed ID at index {idx}")
            return idx + 1  # Resume from the next entry
    print(f"⚠️  Last ID '{last_id}' not found in dataset. Starting from beginning.")
    return 0

def generate_instructions_and_reasoning(imgA, imgB, task_type, original_query):
    """
    Generate 5 clinical instruction variations AND reasoning in a single API call.
    - 2 instructions with direct tool mention
    - 3 instructions from clinical perspective
    - Chain-of-thought reasoning explaining tool selection
    """
    prompt = f"""You are a medical AI assistant. Given these two medical images and the task type "{task_type}", generate both:

PART 1: 5 different instruction variations that a clinician might use to request this analysis.

Original query for reference: "{original_query}"

IMPORTANT: The original query may mention coordinates, bounding boxes, or positions - please REMOVE all such references in your generated instructions.

Instruction Requirements:
- Generate exactly 5 instructions
- Instructions 1-2: Should directly mention using the "{task_type}" tool or method
- Instructions 3-5: Should be from a clinical perspective without mentioning technical tools
- NO mention of coordinates, bounding boxes, positions, or specific locations
- Use natural clinical language like a doctor would speak
- Vary the level of specificity and formality
- Keep each instruction concise (1-2 sentences)
- Focus on clinical questions like "What changed?", "Are there any differences?", "Compare these scans"

PART 2: Chain-of-thought reasoning explaining why the "{task_type}" tool is appropriate.

Reasoning Requirements:
1. What you observe in the images (general description)
2. Why the {task_type} approach is specifically needed for this comparison
3. Clinical relevance and what this analysis helps determine
4. Any technical considerations (e.g., alignment, registration, etc.)
- Provide clear, step-by-step reasoning (2-4 sentences). Be specific to these images.

Return ONLY valid JSON in this exact format:
{{
  "instruction1": "...",
  "instruction2": "...",
  "instruction3": "...",
  "instruction4": "...",
  "instruction5": "...",
  "reasoning": "..."
}}"""

    try:
        resp = model.generate_content(
            [prompt, imgA, imgB],
            generation_config={
                "temperature": 0.7,
                "top_p": 0.9,
                "response_mime_type": "application/json"
            },
            request_options={"timeout": 360}
        )
        result = json.loads(resp.text)
        return result
    except Exception as e:
        print(f"Error generating instructions and reasoning: {e}")
        return None

def process_task(task_name):
    """
    Process a single task to generate synthetic data.
    
    Args:
        task_name: Name of the task (e.g., "Task1")
    """
    print("\n" + "="*60)
    print(f"Processing {task_name}")
    print("="*60)
    
    # File paths
    input_file = PROCESSED_DATA_DIR / f"{task_name}_subset.json"
    output_file = OUTPUT_DIR / f"synthetic_data_{task_name.lower()}.json"
    
    if not input_file.exists():
        print(f"⚠️  Input file not found: {input_file}")
        return
    
    # Load dataset
    print(f"Loading dataset from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} samples from {task_name}")
    
    # Load existing results if file exists (for resume capability)
    results = []
    processed_ids = set()
    start_index = 0
    
    if output_file.exists():
        try:
            with open(output_file, "r", encoding='utf-8') as f:
                results = json.load(f)
                processed_ids = {r["id"] for r in results}
            
            if results:
                # Get the last processed ID
                last_id = results[-1]["id"]
                print(f"📂 Loaded {len(results)} existing records from {output_file}")
                print(f"🔍 Last processed ID: {last_id}")
                
                # Find where to resume in the dataset
                start_index = find_resume_index(dataset, last_id)
                print(f"🔄 Resuming from index {start_index} (after last processed entry)\n")
            else:
                print(f"📂 Found existing file but it's empty. Starting fresh...\n")
        except Exception as e:
            print(f"⚠️  Could not load existing file: {e}")
            print(f"   Starting fresh...\n")
            results = []
            processed_ids = set()
            start_index = 0
    else:
        print(f"📝 No existing output file found. Starting fresh...\n")
    
    success_count = len(results)
    failed_count = 0
    
    def save_results():
        """Save current results to JSON file."""
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Process dataset starting from resume index
    dataset_slice = dataset[start_index:start_index + MAX_SAMPLES]
    total_remaining = len(dataset_slice)
    
    for i, entry in enumerate(tqdm(dataset_slice, desc=f"Generating {task_name}", initial=success_count, total=success_count + total_remaining)):
        try:
            # Calculate actual index in full dataset for progress tracking
            actual_index = start_index + i
            
            # Extract entry data
            entry_id = entry['id']
            
            # Double-check: Skip if already processed (safety check)
            if entry_id in processed_ids:
                print(f"⚠️  Skipping {entry_id}: Already processed (duplicate check)")
                continue
            
            task_type = entry['task']
            img_paths = entry['images']
            original_query = entry.get('instruction', '')
            
            # Load images from local directory
            imgA = load_image_from_local(img_paths[0], task_name)
            imgB = load_image_from_local(img_paths[1], task_name)
            
            if imgA is None or imgB is None:
                print(f"Skipping entry {entry_id}: Missing images")
                failed_count += 1
                continue
            
            # Generate instructions and reasoning in a single API call
            result = generate_instructions_and_reasoning(imgA, imgB, task_type, original_query)
            
            # Close images immediately to free memory
            imgA.close()
            imgB.close()
            del imgA, imgB
            
            if result is None:
                print(f"Skipping entry {entry_id}: Failed to generate data")
                failed_count += 1
                continue
            
            # Construct output record
            record = {
                "id": entry_id,
                "task": task_type,
                "images": img_paths,
                "instruction1": result.get("instruction1", ""),
                "instruction2": result.get("instruction2", ""),
                "instruction3": result.get("instruction3", ""),
                "instruction4": result.get("instruction4", ""),
                "instruction5": result.get("instruction5", ""),
                "reasoning": result.get("reasoning", "")
            }
            
            results.append(record)
            processed_ids.add(entry_id)
            success_count += 1
            
            # Save incrementally after each successful generation
            save_results()
            
            # Rate limiting - be gentle with API
            time.sleep(1)
            
        except Exception as e:
            print(f"Error processing entry at index {actual_index} (ID: {entry.get('id', 'unknown')}): {e}")
            failed_count += 1
            continue
    
    # Final summary for this task
    print(f"\n{'='*60}")
    print(f"✅ {task_name} Processing Complete!")
    print(f"{'='*60}")
    print(f"Total processed: {success_count + failed_count}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"JSON saved to: {output_file}")
    print(f"{'='*60}\n")

def main():
    """Process all tasks."""
    print("="*60)
    print("MedSG-Bench Synthetic Data Generation")
    print("="*60)
    print(f"Processing {len(TASKS)} tasks (Task1 to Task4)")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    for task in TASKS:
        process_task(task)
    
    print("\n" + "="*60)
    print("✅ All Tasks Processing Complete!")
    print("="*60)

if __name__ == "__main__":
    main()