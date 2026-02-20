#!/usr/bin/env python3
"""
Demo Script for MedAgent Tool Selection

This script demonstrates how to use a fine-tuned Qwen3-VL model for medical image
analysis tool selection. It loads a model (base or fine-tuned) and performs inference
on sample medical images with instructions.

Usage:
    # Use base model
    python demo.py

    # Use fine-tuned model
    python demo.py --load-path results/qwen3vl_medsg_trainval/best

    # Use custom images
    python demo.py --image1 path/to/image1.png --image2 path/to/image2.png --instruction "Your instruction here"
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

# Try to import Qwen3-VL specific classes
try:
    from transformers import Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None
    Qwen2_5_VLForConditionalGeneration = None

# System prompt for tool selection
SYSTEM_PROMPT = """MedAgent – Image Analysis Tool Classifier

You are MedAgent. Given a medical imaging scenario, select the most appropriate analysis tool.

Tools:
1. Registered_Diff - Analyze change patterns in spatially aligned image pairs
2. Non_Registered_Diff - Detect variations when images show positional displacement
3. multi_view - Identify corresponding anatomy across imaging perspectives
4. object_tracking - Monitor structures through sequential observations
5. concept - Recognize morphological or textural characteristics
6. patch - Locate specific segments within broader image contexts
7. crossmodal - Align semantic information between imaging techniques
8. referring - Associate linguistic descriptions with visual regions

Output JSON only:
{"tool_choice":"<one_of_above>","why":"<brief justification>"}
"""

# Tool normalization (simplified version)
ALLOWED_TOOLS = {
    "Registered_Diff", "Non_Registered_Diff", "multi_view", "object_tracking",
    "concept", "patch", "crossmodal", "referring"
}

def load_model_and_processor(model_id: str, load_path: Optional[Path] = None, device: str = "cuda"):
    """
    Load model and processor, optionally with fine-tuned adapters.
    
    Args:
        model_id: Base model identifier from HuggingFace
        load_path: Path to fine-tuned checkpoint (LoRA or full model)
        device: Device to load model on ("cuda" or "cpu")
    
    Returns:
        model, processor, model_name
    """
    # Load processor
    processor = AutoProcessor.from_pretrained(
        str(load_path) if load_path and (load_path / "preprocessor_config.json").exists() else model_id,
        trust_remote_code=True
    )
    
    # Determine model class
    if load_path and (load_path / "adapter_config.json").exists():
        # LoRA adapters
        from peft import PeftModel
        if Qwen3VLForConditionalGeneration:
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        else:
            from transformers import AutoModelForCausalLM
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        model = PeftModel.from_pretrained(base_model, str(load_path))
        model_name = f"{model_id}+LoRA@{load_path}"
    elif load_path and (load_path / "config.json").exists():
        # Full fine-tuned model
        if Qwen3VLForConditionalGeneration:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(load_path), torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                str(load_path), torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        model_name = str(load_path)
    else:
        # Base model only
        if Qwen3VLForConditionalGeneration:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
            )
        model_name = model_id
    
    model.eval()
    return model, processor, model_name

def parse_json_response(text: str) -> dict:
    """
    Parse JSON response from model, handling common formatting issues.
    
    Args:
        text: Model-generated text
    
    Returns:
        Dictionary with tool_choice and why, or None if parsing fails
    """
    import re
    # Try to find JSON object
    json_match = re.search(r'\{[^}]*"tool_choice"[^}]*"why"[^}]*\}', text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except:
            pass
    
    # Fallback: try to extract tool and why separately
    tool_match = re.search(r'"tool_choice"\s*:\s*"([^"]+)"', text)
    why_match = re.search(r'"why"\s*:\s*"([^"]+)"', text)
    
    if tool_match or why_match:
        return {
            "tool_choice": tool_match.group(1) if tool_match else None,
            "why": why_match.group(1) if why_match else None
        }
    
    return {"tool_choice": None, "why": None}

def predict_tool(model, processor, image1_path: Path, image2_path: Path, instruction: str) -> dict:
    """
    Predict tool selection for given images and instruction.
    
    Args:
        model: Loaded model
        processor: Loaded processor
        image1_path: Path to first image
        image2_path: Path to second image
        instruction: Instruction text
    
    Returns:
        Dictionary with tool_choice and why
    """
    # Load images
    image1 = Image.open(image1_path).convert("RGB")
    image2 = Image.open(image2_path).convert("RGB")
    
    # Build messages
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}]
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image1},
                {"type": "image", "image": image2},
                {"type": "text", "text": instruction}
            ]
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    text = text + "{"  # Prefill JSON opening
    
    # Process inputs
    inputs = processor(
        text=[text],
        images=[[image1, image2]],
        return_tensors="pt",
        padding=True
    )
    
    # Move to device
    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=processor.tokenizer.eos_token_id
        )
    
    # Decode
    tokenizer = processor.tokenizer
    generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    
    # Parse response
    result = parse_json_response(generated_text)
    
    # Normalize tool name
    if result["tool_choice"]:
        tool = result["tool_choice"].strip()
        # Simple normalization
        tool_lower = tool.lower().replace("-", "_").replace(" ", "_")
        for allowed in ALLOWED_TOOLS:
            if tool_lower == allowed.lower():
                result["tool_choice"] = allowed
                break
    
    return result

def main():
    parser = argparse.ArgumentParser(description="Demo script for MedAgent tool selection")
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen3-VL-3B-Instruct",
        help="Base model identifier from HuggingFace"
    )
    parser.add_argument(
        "--load-path",
        type=Path,
        default=None,
        help="Path to fine-tuned checkpoint (LoRA or full model)"
    )
    parser.add_argument(
        "--image1",
        type=Path,
        default=None,
        help="Path to first image (default: use sample if available)"
    )
    parser.add_argument(
        "--image2",
        type=Path,
        default=None,
        help="Path to second image (default: use sample if available)"
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Compare these two medical images and identify any changes or differences.",
        help="Instruction text for the model"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("MedAgent Tool Selection Demo")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model: {args.model_id}")
    if args.load_path:
        print(f"  Fine-tuned checkpoint: {args.load_path}")
    else:
        print("  Using base model (no fine-tuning)")
    
    try:
        model, processor, model_name = load_model_and_processor(
            args.model_id, args.load_path, args.device
        )
        print(f"✓ Model loaded: {model_name}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nNote: If using a fine-tuned checkpoint, ensure --load-path points to")
        print("      a valid checkpoint directory (e.g., results/qwen3vl_medsg_trainval/best)")
        return
    
    # Load images
    if args.image1 and args.image2:
        image1_path = args.image1
        image2_path = args.image2
    else:
        # Try to find sample images in data directory
        data_dir = Path("data/medsg_train")
        if data_dir.exists():
            # Look for any task directory with images
            sample_found = False
            for task_dir in data_dir.parent.rglob("Task*"):
                if task_dir.is_dir():
                    images = list(task_dir.glob("*.png")) + list(task_dir.glob("*.jpg"))
                    if len(images) >= 2:
                        image1_path = images[0]
                        image2_path = images[1]
                        sample_found = True
                        break
            if not sample_found:
                print("\n✗ No sample images found. Please provide --image1 and --image2")
                print("\nExample usage:")
                print("  python demo.py --image1 path/to/image1.png --image2 path/to/image2.png")
                return
        else:
            print("\n✗ No sample images found. Please provide --image1 and --image2")
            print("\nExample usage:")
            print("  python demo.py --image1 path/to/image1.png --image2 path/to/image2.png")
            return
    
    if not image1_path.exists() or not image2_path.exists():
        print(f"\n✗ Images not found:")
        print(f"  Image 1: {image1_path} ({'exists' if image1_path.exists() else 'missing'})")
        print(f"  Image 2: {image2_path} ({'exists' if image2_path.exists() else 'missing'})")
        return
    
    print(f"\nInput Images:")
    print(f"  Image 1: {image1_path}")
    print(f"  Image 2: {image2_path}")
    print(f"\nInstruction: {args.instruction}")
    
    # Run inference
    print("\n" + "-" * 70)
    print("Running inference...")
    print("-" * 70)
    
    try:
        result = predict_tool(model, processor, image1_path, image2_path, args.instruction)
        
        print("\nModel Output:")
        print(json.dumps(result, indent=2))
        
        if result["tool_choice"]:
            print(f"\n✓ Selected Tool: {result['tool_choice']}")
            if result["why"]:
                print(f"  Reasoning: {result['why']}")
        else:
            print("\n⚠ Warning: Could not parse tool selection from model output")
            print("  This may indicate the model needs fine-tuning or the output format is unexpected")
        
    except Exception as e:
        print(f"\n✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 70)
    print("Demo completed!")
    print("=" * 70)

if __name__ == "__main__":
    main()

