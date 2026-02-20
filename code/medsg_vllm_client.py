#!/usr/bin/env python3
"""
MedSG vLLM Server Client

Client script for evaluating models via a vLLM server endpoint. This is useful
for evaluating models served through vLLM (a high-throughput LLM serving engine)
rather than loading models directly.

The script:
1. Loads MedSG-Bench task data from HuggingFace
2. Sends requests to a vLLM server endpoint
3. Parses bounding box predictions from model responses
4. Saves results in JSONL format

Requirements:
    pip install datasets huggingface-hub fsspec openai tqdm

Usage:
    # Start vLLM server first (separate terminal):
    # python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-VL-7B-Instruct
    
    # Then run this client:
    python medsg_vllm_client.py \
        --repo MedSG-Bench/MedSG-Bench \
        --task Task1 \
        --base_url http://localhost:8000/v1 \
        --limit 100 \
        --out preds_vllm.jsonl
"""

import argparse, base64, json, re
from typing import Any, Dict, List, Optional

from datasets import load_dataset
from huggingface_hub import hf_hub_download
import fsspec
from tqdm import tqdm
from openai import OpenAI

JSON_RE = re.compile(r'\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]?')

def parse_bbox(s: str) -> Optional[List[int]]:
    m = JSON_RE.search(s or "")
    return [int(m.group(i)) for i in range(1,5)] if m else None

def extract_sample_fields(ex: Dict[str, Any]):
    imgs = None
    for k in ["images", "imgs", "image_paths", "img_paths", "pair", "input"]:
        if k in ex and isinstance(ex[k], list) and len(ex[k]) >= 2 and isinstance(ex[k][0], str):
            imgs = ex[k][:2]; break
    if imgs is None:
        for v in ex.values():
            if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, str) and x.lower().endswith(".png") for x in v[:2]):
                imgs = v[:2]; break

    instr = None
    for k in ["instruction", "question", "prompt", "text"]:
        if k in ex and isinstance(ex[k], str):
            instr = ex[k]; break
    if instr is None:
        instr = "Compare these two images and return the bounding box of the difference as JSON."

    bbox = None
    for k in ["bbox", "label", "gt_bbox", "answer"]:
        if k in ex and isinstance(ex[k], (list, tuple)) and len(ex[k]) == 4:
            bbox = list(map(int, ex[k])); break

    return imgs, instr, bbox

def _inner_from_task_path(path_str: str, task_name: str) -> str:
    needle = f"{task_name}/"
    idx = path_str.find(needle)
    if idx != -1:
        return path_str[idx + len(needle):]
    return path_str.split("/")[-1]

def make_zip_opener(local_zip_path: str, task_name: str):
    def read_bytes(repo_path_str: str) -> bytes:
        inner = _inner_from_task_path(repo_path_str, task_name)
        with fsspec.open(f"zip://{task_name}/{inner}::{local_zip_path}", "rb") as f:
            return f.read()
    return read_bytes

def b64_data_url(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="MedSG-Bench/MedSG-Bench")
    ap.add_argument("--task", default="Task1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--out", default="preds_vllm.jsonl")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    args = ap.parse_args()

    # annotations + zip
    task_json = f"MedSG-Bench/{args.task}.json"
    task_zip  = f"MedSG-Bench/{args.task}.zip"
    ann_path  = hf_hub_download(args.repo, task_json, repo_type="dataset")
    zip_path  = hf_hub_download(args.repo, task_zip,  repo_type="dataset")

    # load dataset
    try:
        ds = load_dataset("json", data_files=ann_path, split="train")
    except Exception:
        ds = load_dataset("json", data_files=ann_path, split="train", field="data")

    read_from_zip = make_zip_opener(zip_path, args.task)
    total = len(ds) if args.limit is None else min(args.limit, len(ds))

    # OpenAI client -> vLLM server
    client = OpenAI(base_url=args.base_url, api_key="dummy-key")

    with open(args.out, "w") as fw:
        for i in tqdm(range(total)):
            ex = ds[i]
            imgs, instr, gold = extract_sample_fields(ex)
            if not imgs or len(imgs) < 2:
                continue

            # bytes -> base64 data URLs
            pngA = read_from_zip(imgs[0])
            pngB = read_from_zip(imgs[1])

            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text":
                        instr + "\n\nReturn ONLY a JSON object exactly like "
                        '{"bbox":[x1,y1,x2,y2]} with integer pixels. No extra text.'
                    },
                    {"type": "image_url", "image_url": {"url": b64_data_url(pngA)}},
                    {"type": "image_url", "image_url": {"url": b64_data_url(pngB)}},
                ],
            }]

            resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=0.0,
                max_tokens=64,
            )
            text = resp.choices[0].message.content
            pred = parse_bbox(text or "")
            fw.write(json.dumps({
                "index": i,
                "pred_text": text,
                "pred_bbox": pred,
                "gold_bbox": gold
            }) + "\n")

    print(f"Saved to {args.out}")

if __name__ == "__main__":
    main()
