#!/usr/bin/env python3
"""
MedSG Synthetic Data Generator using Qwen2.5-VL

Generates synthetic training data for MedSG-Bench by using a Vision-Language Model
to create instruction variations and reasoning explanations for each task example.

This script:
1. Loads raw MedSG-Bench examples (images + basic instructions)
2. Uses Qwen2.5-VL to generate 5 instruction variations per example
3. Generates reasoning explanations for tool selection
4. Saves synthetic data in JSON format for training

Features:
- Percentage-based batching for large datasets
- Mini-batched VLM generation for efficient VRAM usage
- Resume-safe processing (can continue from interruptions)
- DDP support for multi-GPU generation
- Qwen-safe image preprocessing (pads to multiples of 28)
- Global and per-batch ETA tracking

Usage:
    # Generate data for all tasks
    python vlm_data_gen.py \
        --dataset_dir ./medSG/MedSG-Train \
        --input_json_dir ./data/medsg_train \
        --output_json_dir ./data/generated_data_train \
        --tasks 1-8 \
        --model Qwen/Qwen2.5-VL-7B-Instruct

    # Generate specific batches only
    python vlm_data_gen.py \
        --dataset_dir ./medSG/MedSG-Train \
        --input_json_dir ./data/medsg_train \
        --output_json_dir ./data/generated_data_train \
        --tasks 1-8 \
        --batch_percent 25 \
        --batches "1,2"

Output Format:
    generated_data_train/batch{N}/synthetic_data_task{K}.json
    Each record contains:
        - "id": unique identifier
        - "task": task type
        - "images": image paths
        - "instruction1" through "instruction5": generated instruction variations
        - "reasoning": generated explanation for tool selection
"""

import argparse, json, os, re, time, hashlib, math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Prefer SDPA on both NVIDIA & ROCm unless overridden outside.
os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", "sdpa")

import torch
from PIL import Image, ImageFile, ImageOps
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    StoppingCriteria,
    StoppingCriteriaList,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ------------------ DDP ------------------

def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        import torch.distributed as dist
        backend = "nccl"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = int(os.environ["RANK"]); world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0

# ------------------ Config / utils ------------------

INSTR_KEYS = [f"instruction{i}" for i in range(1, 6)]
_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp")

# Qwen vision tower expects spatial sizes aligned to its patch factors.
QWEN_FACTOR = 28                  # minimum required side
QWEN_MULTIPLE = 28                # align to this multiple
QWEN_MIN_MULTIPLE_FALLBACK = 4    # on retry, enforce at least 4×28 = 112 min side

def map_dtype(name: str):
    name = name.lower()
    if name == "bf16": return torch.bfloat16
    if name == "fp16": return torch.float16
    if name == "fp32": return torch.float32
    return "auto"

def parse_tasks_arg(tasks_arg: str) -> List[str]:
    out = []
    for part in tasks_arg.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            for i in range(int(a), int(b) + 1):
                out.append(f"Task{i}")
        else:
            out.append(f"Task{int(part)}")
    return out

def parse_batches_arg(batches_arg: str, num_batches: int) -> List[int]:
    """Return 1-based batch indices to run."""
    if not batches_arg or not batches_arg.strip():
        return list(range(1, num_batches + 1))
    out: List[int] = []
    for part in batches_arg.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            for i in range(int(a), int(b) + 1):
                if 1 <= i <= num_batches: out.append(i)
        else:
            i = int(part)
            if 1 <= i <= num_batches: out.append(i)
    return sorted(set(out))

# ------------------ Robust field extraction ------------------

def _norm_pathlike(x: Any) -> Optional[str]:
    return str(x) if isinstance(x, (str, Path)) else None

def _pair_from_two_keys(sample: Dict[str, Any], a: str, b: str) -> Optional[List[str]]:
    va, vb = _norm_pathlike(sample.get(a)), _norm_pathlike(sample.get(b))
    if va and vb: return [va, vb]
    return None

def _pair_from_list_like(val) -> Optional[List[str]]:
    if isinstance(val, list) and len(val) >= 2 and all(isinstance(x, str) for x in val[:2]):
        return val[:2]
    if isinstance(val, list) and len(val) >= 2 and all(isinstance(x, dict) for x in val[:2]):
        c = []
        for d in val[:2]:
            for kk in ("path","image","file","url","image_path","img","img_path"):
                v = d.get(kk)
                if isinstance(v, str):
                    c.append(v); break
        if len(c) == 2: return c
    return None

def _pair_from_dict_like(val) -> Optional[List[str]]:
    if isinstance(val, dict) and len(val) >= 2:
        items = list(val.items())
        def sk(it):
            k = str(it[0]); m = re.search(r"(\d+)$", k)
            return (int(m.group(1)) if m else 999, k.lower())
        items.sort(key=sk)
        c = []
        for _, v in items[:2]:
            if isinstance(v, str): c.append(v)
        if len(c) == 2: return c
    return None

def _pair_from_delimited_string(s: str) -> Optional[List[str]]:
    parts = [p for p in re.split(r"[|,; \t]+", s) if p]
    parts = [p for p in parts if p.lower().endswith(_IMG_EXT)]
    return parts[:2] if len(parts) >= 2 else None

def extract_sample_fields(sample: Dict[str, Any]) -> Tuple[Optional[List[str]], str, str, Optional[str]]:
    imgs = None
    for k in ["images","imgs","image_paths","img_paths","pair","pairs","inputs","input"]:
        if k in sample:
            v = sample[k]
            imgs = _pair_from_list_like(v) or _pair_from_dict_like(v)
            if imgs: break
    if not imgs:
        for a,b in [
            ("image1","image2"), ("img1","img2"), ("image_1","image_2"),
            ("left","right"), ("before","after"), ("pre","post"),
            ("source","target"), ("A","B"), ("a","b"), ("path1","path2")
        ]:
            imgs = _pair_from_two_keys(sample, a, b)
            if imgs: break
    if not imgs:
        for k in ["pair","pair_paths","pair_str","images","imgs","image_paths"]:
            v = sample.get(k)
            if isinstance(v, str):
                imgs = _pair_from_delimited_string(v)
                if imgs: break

    instr = None
    for k in ["instruction","question","prompt","text","query","caption"]:
        v = sample.get(k)
        if isinstance(v, str) and v.strip():
            instr = v; break
    if not instr:
        instr = "Compare these two images."

    task = sample.get("task") or sample.get("task_type") or sample.get("type") or "Registered_Diff"

    sid = None
    for k in ["id","sample_id","uid","guid","sid"]:
        v = sample.get(k)
        if isinstance(v, str) and v.strip():
            sid = v; break

    return imgs, instr, task, sid

# ------------------ STRICT JSON discovery / loading ------------------

def _find_task_files(input_json_dir: Path, task: str) -> List[Path]:
    candidates: List[Path] = []
    task_dir = input_json_dir / task
    if task_dir.is_dir():
        candidates += sorted(task_dir.rglob("*.json"))
        candidates += sorted(task_dir.rglob("*.jsonl"))
    for pat in (f"{task}*.json", f"{task}*.jsonl",
                f"{task.lower()}*.json", f"{task.lower()}*.jsonl",
                f"{task.upper()}*.json", f"{task.upper()}*.jsonl"):
        candidates += sorted(input_json_dir.glob(pat))
    seen = set(); out: List[Path] = []
    for p in candidates:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key); out.append(p)
    return out

def _read_json_any(path: Path) -> List[Dict[str, Any]]:
    def _attach_src(x: Dict[str, Any]) -> Dict[str, Any]:
        x = dict(x)
        x["__src_dir__"] = str(path.parent)
        return x
    try:
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if isinstance(data, list):
                    return [_attach_src(x) for x in data if isinstance(x, dict)]
                if isinstance(data, dict):
                    if isinstance(data.get("data"), list):
                        return [_attach_src(x) for x in data["data"] if isinstance(x, dict)]
                    return [_attach_src(data)]
            except json.JSONDecodeError:
                f.seek(0)
                rows = []
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict): rows.append(_attach_src(obj))
                    except Exception:
                        pass
                return rows
    except Exception as e:
        print(f"⚠️  Could not read {path}: {e}")
    return []

def _collect_task_entries(input_json_dir: Path, task: str) -> Tuple[List[Dict[str, Any]], List[Path]]:
    files = _find_task_files(input_json_dir, task)
    dataset: List[Dict[str, Any]] = []
    for p in files:
        dataset.extend(_read_json_any(p))
    return dataset, files

# ------------------ Image path resolution ------------------

def resolve_img_path(dataset_dir: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    return (dataset_dir / rel_or_abs)

# ------------------ Stable ID ------------------

def stable_id(sample: Dict[str, Any], task_name: str) -> Optional[str]:
    if isinstance(sample.get("id"), str) and sample["id"].strip():
        return sample["id"]
    imgs, _, _, _ = extract_sample_fields(sample)
    if imgs and len(imgs) >= 2:
        raw = f"{task_name}|{imgs[0]}|{imgs[1]}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()
    return None

# ------------------ Qwen-safe image guards ------------------

def _ceil_to_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m

def pad_to_min_multiple(img: Image.Image, factor: int = QWEN_FACTOR, multiple: int = QWEN_MULTIPLE) -> Image.Image:
    """Center-pad so each side >= factor and aligned to `multiple`."""
    w, h = img.size
    tgt_w = max(w, factor)
    tgt_h = max(h, factor)
    if multiple and multiple > 1:
        tgt_w = _ceil_to_multiple(tgt_w, multiple)
        tgt_h = _ceil_to_multiple(tgt_h, multiple)
    if tgt_w == w and tgt_h == h:
        return img
    left = (tgt_w - w) // 2
    top = (tgt_h - h) // 2
    right = tgt_w - w - left
    bottom = tgt_h - h - top
    return ImageOps.expand(img, border=(left, top, right, bottom), fill=0)

def upscale_to_min_multiple(img: Image.Image, multiple: int = QWEN_MULTIPLE, min_mult: int = QWEN_MIN_MULTIPLE_FALLBACK) -> Image.Image:
    """Upscale (bicubic) so each side >= min_mult*multiple and aligned to `multiple`."""
    w, h = img.size
    min_side = min_mult * multiple
    tgt_w = max(w, min_side)
    tgt_h = max(h, min_side)
    tgt_w = _ceil_to_multiple(tgt_w, multiple)
    tgt_h = _ceil_to_multiple(tgt_h, multiple)
    if tgt_w == w and tgt_h == h:
        return img
    return img.resize((tgt_w, tgt_h), Image.BICUBIC)

def qwen_safe(img: Image.Image) -> Image.Image:
    """Pad to minimal constraints (fast path)."""
    return pad_to_min_multiple(img, factor=QWEN_FACTOR, multiple=QWEN_MULTIPLE)

def qwen_safe_retry(img: Image.Image) -> Image.Image:
    """Fallback if processor still complains: upscale to ≥112×112 and align."""
    return upscale_to_min_multiple(img, multiple=QWEN_MULTIPLE, min_mult=QWEN_MIN_MULTIPLE_FALLBACK)

def transform_images_in_msgs(msgs: List[Dict[str, Any]], transform_fn) -> List[Dict[str, Any]]:
    """Return a deep-copied messages list with PIL images transformed by transform_fn."""
    new_msgs = []
    for m in msgs:
        new_content = []
        for part in m.get("content", []):
            if part.get("type") == "image" and isinstance(part.get("image"), Image.Image):
                new_content.append({"type": "image", "image": transform_fn(part["image"])})
            else:
                new_content.append(dict(part))
        nm = dict(m); nm["content"] = new_content
        new_msgs.append(nm)
    return new_msgs

def transform_images_in_msgs_batch(batch_msgs: List[List[Dict[str, Any]]], transform_fn) -> List[List[Dict[str, Any]]]:
    return [transform_images_in_msgs(msgs, transform_fn) for msgs in batch_msgs]

# ------------------ Balanced-JSON stopping (batched) ------------------

class BalancedJSONStoppingBatch(StoppingCriteria):
    """Stop when *all* sequences in the batch have a balanced top-level JSON object."""
    def __init__(self, tokenizer, prompt_lens: List[int]):
        super().__init__()
        self.tok = tokenizer
        self.prompt_lens = [int(x) for x in prompt_lens]

    @staticmethod
    def _balanced_json(text: str) -> bool:
        in_string = False; escape = False; depth = 0; started = False
        for ch in text:
            if in_string:
                if escape: escape = False
                elif ch == '\\': escape = True
                elif ch == '"': in_string = False
            else:
                if ch == '"': in_string = True
                elif ch == '{': depth += 1; started = True
                elif ch == '}':
                    if depth > 0:
                        depth -= 1
                        if started and depth == 0:
                            # don't require anything after, allow early stop
                            pass
        return started and depth == 0

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.ndim != 2:  # (B, T)
            return False
        B = input_ids.shape[0]
        for b in range(B):
            gen = input_ids[b, self.prompt_lens[b]:].tolist()
            if not gen:
                return False
            txt = self.tok.decode(gen, skip_special_tokens=True)
            if not self._balanced_json(txt):
                return False
        return True

# ------------------ Prompts ------------------

def prompt_instructions(task_type: str, original_query: str) -> str:
    return f"""
You are a medical AI assistant specialized in multimodal clinical image reasoning.
You are given one or more medical images and a defined task type "{task_type}".
Your job is to generate ONLY 5 step-by-step instructions that progress logically from a technical application
of the "{task_type}" method to high-level clinical interpretation, written in natural professional medical language.

- Exactly five instructions.
- Each 1–2 sentences; no filler or explanations outside the JSON.
- No coordinates, pixels, bounding boxes, or model internals.
- Return JSON ONLY with keys "instruction1"..."instruction5".
Original query (for context; do NOT reuse):
"{original_query}"
"""

def prompt_explanation(task_type: str, original_query: str) -> str:
    return f"""You are a medical AI assistant specialized in multimodal clinical image interpretation.
Write a concise explanation for task "{task_type}".
Rules: Exactly 3 sentences, one paragraph (~55–95 words). No coordinates/pixels/model internals.
Return JSON ONLY with key "reasoning".
Context (do NOT quote): "{original_query}"
"""

# ------------------ Media helpers ------------------

def extract_media_from_single_msgs(msgs: List[Dict[str, Any]]) -> Tuple[List[Image.Image], List[Any]]:
    imgs, vids = [], []
    for part in msgs[0].get("content", []) if msgs else []:
        pass  # keep type checker happy
    for msg in msgs:
        for part in msg.get("content", []):
            t = part.get("type")
            if t == "image":
                src = part.get("image") or part.get("image_url") or part.get("url")
                if isinstance(src, Image.Image):
                    imgs.append(src)
            elif t == "video":
                vids.append(part.get("video") or part.get("path") or part.get("url"))
    return imgs, vids

def extract_media_from_msgs_batch(batch_msgs: List[List[Dict[str, Any]]]) -> Tuple[List[List[Image.Image]], List[List[Any]]]:
    images_nested, videos_nested = [], []
    for msgs in batch_msgs:
        imgs, vids = extract_media_from_single_msgs(msgs)
        images_nested.append(imgs)
        videos_nested.append(vids)
    return images_nested, videos_nested

# ------------------ Gen helpers (batched) ------------------

def find_json_objects(text: str) -> List[str]:
    out = []; in_string = False; escape = False; depth = 0; start = -1
    for i,ch in enumerate(text):
        if in_string:
            if escape: escape = False
            elif ch == "\\": escape = True
            elif ch == '"': in_string = False
        else:
            if ch == '"': in_string = True
            elif ch == "{":
                if depth == 0: start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start != -1:
                        out.append(text[start:i+1]); start = -1
    return out

def parse_first_valid_json(text: str, required_keys: List[str]) -> Optional[Dict[str, Any]]:
    for cand in find_json_objects(text):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if all(k in obj for k in required_keys):
            return obj
    return None

def build_msgs(imgA: Image.Image, imgB: Image.Image, prompt: str):
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": imgA},
            {"type": "image", "image": imgB},
            {"type": "text",  "text": prompt},
        ],
    }]

def build_msgs_batch(A_list: List[Image.Image], B_list: List[Image.Image], prompts: List[str]) -> List[List[Dict[str, Any]]]:
    out = []
    for a, b, p in zip(A_list, B_list, prompts):
        out.append(build_msgs(a, b, p))
    return out

def _processor_and_generate_batch(model, processor, msgs_batch, required_keys, max_new_tokens):
    images_nested, videos_nested = extract_media_from_msgs_batch(msgs_batch)
    # Prepare chat template texts
    texts = processor.apply_chat_template(msgs_batch, add_generation_prompt=True, tokenize=False)
    if isinstance(texts, str):
        texts = [texts]
    proc_kwargs = dict(text=texts, return_tensors="pt", padding=True)
    if images_nested and any(images_nested):
        proc_kwargs["images"] = images_nested
    if videos_nested and any(videos_nested):
        proc_kwargs["videos"] = videos_nested

    inputs = processor(**proc_kwargs)
    # Move tensors
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    # Compute prompt lengths per sample using attention_mask
    if "attention_mask" in inputs:
        prompt_lens = inputs["attention_mask"].sum(-1).tolist()
    else:
        # Fallback: assume all same length
        prompt_lens = [int(inputs["input_ids"].shape[1])] * inputs["input_ids"].shape[0]

    stopper = StoppingCriteriaList([BalancedJSONStoppingBatch(processor.tokenizer, prompt_lens)])

    if torch.cuda.is_available(): torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=None,
        pad_token_id=processor.tokenizer.eos_token_id,
        stopping_criteria=stopper,
    )
    if torch.cuda.is_available(): torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    decoded = processor.batch_decode(outputs, skip_special_tokens=True)
    if not decoded:
        raise RuntimeError("batch_decode returned empty")

    objs = [parse_first_valid_json(txt, required_keys) for txt in decoded]
    return objs, dt, decoded

def generate_json_for_msgs_batch(model, processor, msgs_batch, required_keys, max_new_tokens, debug_dir: Optional[Path] = None, debug_prefix: str = ""):
    try:
        objs, dt, decoded = _processor_and_generate_batch(model, processor, msgs_batch, required_keys, max_new_tokens)
    except ValueError as ve:
        if "factor:28" in str(ve):
            # Retry after upscaling
            msgs_retry = transform_images_in_msgs_batch(msgs_batch, qwen_safe_retry)
            objs, dt, decoded = _processor_and_generate_batch(model, processor, msgs_retry, required_keys, max_new_tokens)
        else:
            raise

    if debug_dir:
        for i, (obj, txt) in enumerate(zip(objs, decoded)):
            if not obj:
                debug_dir.mkdir(parents=True, exist_ok=True)
                with open(debug_dir / f"{debug_prefix}_item{i}.txt", "w", encoding="utf-8") as f:
                    f.write(txt)
    return objs, dt

# ------------------ IO helpers ------------------

def _atomic_write_json(path: Path, items: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def save_results(path: Path, items: List[Dict[str, Any]]):
    _atomic_write_json(path, items)

def merge_dedupe_by_id(existing: List[Dict[str, Any]], additions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []; seen = set()
    for rec in existing + additions:
        rid = rec.get("id")
        if rid is None or rid in seen: continue
        seen.add(rid); out.append(rec)
    return out

def load_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists(): return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []

def gather_processed_ids(output_path: Path, world_size: int) -> Tuple[List[Dict[str, Any]], set]:
    final_records = load_json_list(output_path)
    processed = {r.get("id") for r in final_records if isinstance(r, dict) and r.get("id")}
    for r in range(max(1, world_size)):
        rp = output_path.with_suffix(output_path.suffix + f".rank{r}.tmp")
        shard = load_json_list(rp)
        for rec in shard:
            rid = rec.get("id")
            if rid: processed.add(rid)
    return final_records, processed

def on_the_fly_merge(output_path: Path, world_size: int):
    existing, _ = gather_processed_ids(output_path, world_size)
    merged = existing[:]
    for r in range(world_size):
        rp = output_path.with_suffix(output_path.suffix + f".rank{r}.tmp")
        shard = load_json_list(rp)
        if shard:
            merged = merge_dedupe_by_id(merged, shard)
    save_results(output_path, merged)

# ------------------ Percentage batching ------------------

def compute_batch_percents(batch_percent: float) -> List[float]:
    p = max(0.0001, min(100.0, float(batch_percent)))
    whole = int(100 // p)
    remainder = 100.0 - whole * p
    percs = [p] * whole
    if remainder > 1e-9:
        percs.append(remainder)
    if not percs:
        percs = [100.0]
    return percs

def _sizes_by_percent(n: int, percs: List[float]) -> List[int]:
    if n <= 0: return [0] * len(percs)
    ideals = [n * (pp / 100.0) for pp in percs]
    floors = [int(math.floor(x)) for x in ideals]
    rem = n - sum(floors)
    if rem > 0:
        fracs = [(ideals[i] - floors[i], i) for i in range(len(percs))]
        fracs.sort(key=lambda t: (-t[0], t[1]))
        for j in range(rem):
            _, idx = fracs[j]
            floors[idx] += 1
    return floors

def percent_split(data: List[Dict[str, Any]], percs: List[float]) -> List[List[Dict[str, Any]]]:
    n = len(data)
    sizes = _sizes_by_percent(n, percs)
    out, i = [], 0
    for sz in sizes:
        out.append(data[i:i+sz]); i += sz
    return out

def prepare_batches_cache(input_json_dir: Path, tasks: List[str], max_samples: int, batch_percs: List[float]):
    B = len(batch_percs)
    batches: List[Dict[str, List[Dict[str, Any]]]] = [ {} for _ in range(B) ]
    for task in tasks:
        full, _ = _collect_task_entries(input_json_dir, task)
        data = full[:max_samples] if max_samples > 0 else full
        splits = percent_split(data, batch_percs)
        for bi in range(B):
            batches[bi][task] = splits[bi]
    return batches

def plan_batches(output_json_dir: Path, batches: List[Dict[str, List[Dict[str,Any]]]],
                 tasks: List[str], world_size: int, batch_percs: List[float]):
    k = len(batches)
    plan = []
    for i in range(k):
        batch_name = f"batch{i+1}"
        batch_dir = output_json_dir / batch_name
        batch_dir.mkdir(parents=True, exist_ok=True)
        per_task = {}
        total_batch = 0
        remaining_batch = 0
        for task in tasks:
            out_path = batch_dir / f"synthetic_data_{task.lower()}.json"
            _, processed_ids = gather_processed_ids(out_path, world_size)
            total = len(batches[i][task])
            remaining = 0
            for e in batches[i][task]:
                eid = stable_id(e, task)
                if (not eid) or (eid not in processed_ids):
                    remaining += 1
            per_task[task] = {
                "total_in_batch": total,
                "processed_in_batch": len(processed_ids),
                "remaining_in_batch": remaining
            }
            total_batch += total
            remaining_batch += remaining
        plan.append({
            "batch": batch_name,
            "percent": batch_percs[i],
            "tasks": per_task,
            "total_in_batch": total_batch,
            "remaining_in_batch": remaining_batch
        })
    return plan

# ------------------ Stats ------------------

class RunStats:
    def __init__(self, total_entries_planned: int, warmup_entries: int, eta_every: int = 50, is_master: bool = True):
        self.total_entries_planned = int(total_entries_planned)
        self.warmup_entries = int(max(0, warmup_entries))
        self.eta_every = max(1, eta_every)
        self.processed_entries = 0
        self.sum_model_sec = 0.0
        self.start_wall = time.time()
        self.is_master = is_master
    def _fmt_hms(self, secs: float) -> str:
        secs = max(0, int(secs)); h = secs // 3600; m = (secs % 3600) // 60; s = secs % 60
        return f"{h:d}h {m:02d}m {s:02d}s"
    def update_and_maybe_print(self, entry_model_sec: float, tag: str = "GLOBAL"):
        if not self.is_master: return
        self.processed_entries += 1; self.sum_model_sec += float(entry_model_sec)
        ready = self.processed_entries >= self.warmup_entries
        periodic = (self.processed_entries % self.eta_every) == 0
        just_warmed = (self.processed_entries == self.warmup_entries)
        if ready and (periodic or just_warmed):
            avg_sec = self.sum_model_sec / max(1, self.processed_entries)
            remain_entries = max(0, self.total_entries_planned - self.processed_entries)
            est_remain_sec = avg_sec * remain_entries
            eta_str = self._fmt_hms(est_remain_sec)
            finish_wall = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + est_remain_sec))
            print(f"[{tag}] After {self.processed_entries} entries "
                  f"(avg {avg_sec:.2f}s/entry): ~{eta_str} remaining; ETA ≈ {finish_wall}")

# ------------------ Per-task generation (per batch) ------------------

def process_task_for_batch(
    task_name: str, dataset_dir: Path, batch_dir: Path,
    model, processor, entries_for_this_batch: List[Dict[str, Any]],
    sleep_sec: float, dtype_note: str, skip_missing: bool,
    max_new_tokens_instr: int, max_new_tokens_expl: int,
    debug_dir: Optional[Path], run_stats: RunStats, batch_stats: RunStats,
    warmup_entries_task: int, is_dist: bool, rank: int, world_size: int,
    vlm_batch_size: int,
):
    output_path = batch_dir / f"synthetic_data_{task_name.lower()}.json"
    rank_tmp_path = output_path.with_suffix(output_path.suffix + f".rank{rank}.tmp")
    if debug_dir: debug_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    # Ensure files exist now
    if not output_path.exists():
        save_results(output_path, [])
    if not rank_tmp_path.exists():
        save_results(rank_tmp_path, [])

    # Resume: load processed IDs for this batch
    _, processed_ids = gather_processed_ids(output_path, world_size)

    # DDP slice after filtering out processed
    unprocessed: List[Dict[str, Any]] = []
    for entry in entries_for_this_batch:
        eid = stable_id(entry, task_name)
        if (not eid) or (eid not in processed_ids):
            unprocessed.append(entry)

    dataset_slice = unprocessed[rank::world_size] if (is_dist and world_size > 1) else unprocessed

    if rank == 0:
        print("\n" + "-"*66)
        print(f"[{batch_dir.name}] {task_name}: in_batch={len(entries_for_this_batch)} | remaining_now={len(unprocessed)} | rank{rank}_slice={len(dataset_slice)}")
        print("-"*66)

    # Resume within our rank
    existing_rank = load_json_list(rank_tmp_path)
    rank_results: List[Dict[str, Any]] = existing_rank[:]
    rank_have = {rec.get("id") for rec in existing_rank if isinstance(rec, dict)}

    task_successes = 0; task_model_sec_sum = 0.0; task_eta_announced = False

    # Iterate in micro-batches
    total_items = len(dataset_slice)
    pbar = tqdm(range(0, total_items, vlm_batch_size), desc=f"[{batch_dir.name}][rank {rank}] {task_name}", disable=(rank != 0), total=(total_items + vlm_batch_size - 1)//vlm_batch_size)

    for start in pbar:
        chunk = dataset_slice[start:start+vlm_batch_size]
        if not chunk:
            break

        # Filter out anything that was written by this rank already (resume mid-chunk)
        ids_chunk = [stable_id(e, task_name) for e in chunk]
        idx_keep = []
        for i, eid in enumerate(ids_chunk):
            if eid and (eid in processed_ids or eid in rank_have):
                continue
            idx_keep.append(i)
        if not idx_keep:
            continue

        # Load and guard images
        A_list: List[Image.Image] = []
        B_list: List[Image.Image] = []
        meta: List[Tuple[str, Optional[str], str, Dict[str, Any]]] = []  # (eid, sid, task_type, entry)
        for i in idx_keep:
            entry = chunk[i]
            eid = ids_chunk[i]
            imgs_rel, orig_query, task_type, sid = extract_sample_fields(entry)
            if not imgs_rel or len(imgs_rel) < 2:
                if rank == 0:
                    shape = type(entry.get("images")).__name__ if isinstance(entry, dict) else "?"
                    print(f"[skip] {task_name} idx {start+i} id={sid or eid or '?'}: could not extract two image paths (images={shape}).")
                continue

            img0 = resolve_img_path(dataset_dir, str(imgs_rel[0]))
            img1 = resolve_img_path(dataset_dir, str(imgs_rel[1]))
            if not img0.exists() or not img1.exists():
                msg = f"image not found ({img0} or {img1})"
                if skip_missing:
                    if rank == 0: print(f"[warn] {sid or eid or '?'}: {msg}")
                    continue
                else:
                    raise FileNotFoundError(msg)

            with Image.open(img0) as im0: imgA = im0.convert("RGB").copy()
            with Image.open(img1) as im1: imgB = im1.convert("RGB").copy()

            # Qwen-safe guard
            imgA = qwen_safe(imgA)
            imgB = qwen_safe(imgB)

            A_list.append(imgA)
            B_list.append(imgB)
            meta.append((eid or (sid or f"{task_name}_idx{start+i}_rank{rank}"), sid, task_type, entry))

        if not meta:
            continue

        # ---------- A) instructions (batched) ----------
        instr_prompts = [prompt_instructions(m[2], extract_sample_fields(m[3])[1]) for m in meta]
        msgsA_batch = build_msgs_batch(A_list, B_list, instr_prompts)
        objsA, dtA = generate_json_for_msgs_batch(
            model, processor, msgsA_batch, INSTR_KEYS, max_new_tokens_instr,
            debug_dir=debug_dir, debug_prefix=f"{batch_dir.name}_{task_name}_instr_{start}"
        )

        # ---------- B) explanation (batched) ----------
        expl_prompts = [prompt_explanation(m[2], extract_sample_fields(m[3])[1]) for m in meta]
        msgsB_batch = build_msgs_batch(A_list, B_list, expl_prompts)
        objsB, dtB = generate_json_for_msgs_batch(
            model, processor, msgsB_batch, ["reasoning"], max_new_tokens_expl,
            debug_dir=debug_dir, debug_prefix=f"{batch_dir.name}_{task_name}_expl_{start}"
        )

        # Compose outputs; account time per-record
        per_item_sec = (dtA + dtB) / max(1, len(meta))
        to_write: List[Dict[str, Any]] = []
        for j, ((eid, sid, task_type, entry), objA, objB) in enumerate(zip(meta, objsA, objsB)):
            if not objA:
                if rank == 0: print(f"[warn] {sid or eid or '?'}: could not parse instructions JSON; skipping.")
                continue
            if not objB:
                # allow empty reasoning if needed, but we prefer to skip noisy empties
                pass

            imgs_rel, _, _, _ = extract_sample_fields(entry)
            rec = {
                "id": eid,
                "task": task_type,
                "images": [str(imgs_rel[0]), str(imgs_rel[1])],
                **{k: objA.get(k, "") for k in INSTR_KEYS},
                "reasoning": (objB.get("reasoning", "") if objB else ""),
            }
            to_write.append(rec)

        if not to_write:
            # still update ETA a little to avoid undercounting
            continue

        # Update stats and write
        for _ in to_write:
            run_stats.update_and_maybe_print(per_item_sec, tag="GLOBAL")
            batch_stats.update_and_maybe_print(per_item_sec, tag=f"{batch_dir.name}")
            task_successes += 1; task_model_sec_sum += per_item_sec

        if (rank == 0) and (not task_eta_announced) and (task_successes >= max(1, warmup_entries_task)):
            per_entry = task_model_sec_sum / task_successes
            remaining = max(0, total_items - (start + vlm_batch_size))
            est = int(per_entry * remaining)
            print(f"[{batch_dir.name}][{task_name}] After {task_successes} entries (avg {per_entry:.2f}s): "
                  f"~{est//3600}h {(est%3600)//60:02d}m {est%60:02d}s left.")
            task_eta_announced = True

        rank_results.extend(to_write)
        for rec in to_write:
            rank_have.add(rec["id"])

        # Immediate write & merge
        save_results(rank_tmp_path, rank_results)
        if (not is_dist) or (rank == 0):
            on_the_fly_merge(output_path, world_size)

        if sleep_sec > 0: time.sleep(sleep_sec)

    # Final merge
    save_results(rank_tmp_path, rank_results)
    if (not is_dist) or (rank == 0):
        on_the_fly_merge(output_path, world_size)

# ------------------ Main ------------------

def main():
    is_dist, rank, world_size, local_rank = init_dist()
    is_master = (rank == 0)

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, required=True,
                    help="Root folder with Task1/, Task2/, ... images (e.g., MedSG-Train).")
    ap.add_argument("--input_json_dir", type=str, required=True,
                    help="Folder containing MedSG JSON annotations (strict search limited here).")
    ap.add_argument("--output_json_dir", type=str, default="generated_data")
    ap.add_argument("--tasks", default="1-8", help="e.g., 1-8 or 1,3,5")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--dtype", default="fp16", choices=["auto","bf16","fp16","fp32"])
    ap.add_argument("--batch_percent", type=float, default=25.0,
                    help="Approximate percent per batch (e.g., 10 -> ~10%%/batch). Last batch uses remainder.")
    ap.add_argument("--batches", type=str, default="",
                    help='Which batches to run (1-based), e.g. "1", "2-3", "1,4". Default: all.')
    ap.add_argument("--vlm_batch_size", type=int, default=4,
                    help="Mini-batch size for VLM forwards (increase to use more VRAM).")
    ap.add_argument("--max_samples", type=int, default=10_000,
                    help="Per-task cap BEFORE splitting; set large to keep all.")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--skip_missing", action="store_true")
    ap.add_argument("--max_new_tokens_instr", type=int, default=240)
    ap.add_argument("--max_new_tokens_expl", type=int, default=260)
    ap.add_argument("--json_debug_dir", type=str, default=None)
    ap.add_argument("--warmup_entries_task", type=int, default=10)
    ap.add_argument("--warmup_entries_global", type=int, default=30)
    ap.add_argument("--eta_every", type=int, default=50)
    # Batch ETA knobs
    ap.add_argument("--warmup_entries_batch", type=int, default=15,
                    help="How many entries to observe before first batch ETA print.")
    ap.add_argument("--eta_every_batch", type=int, default=50,
                    help="Print batch ETA every N processed entries (rank0).")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    input_json_dir = Path(args.input_json_dir).resolve()
    output_json_dir = Path(args.output_json_dir).resolve()
    output_json_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(args.json_debug_dir).resolve() if args.json_debug_dir else None

    tasks = parse_tasks_arg(args.tasks)

    # Compute batch percents and number of batches
    batch_percs = compute_batch_percents(args.batch_percent)
    num_batches = len(batch_percs)
    which_batches = parse_batches_arg(args.batches, num_batches)

    if is_master:
        perc_str = ", ".join([f"{p:.2f}%" for p in batch_percs])
        print(f"📂 JSON root: {input_json_dir}")
        print(f"🗂️ Dataset dir: {dataset_dir}")
        print(f"🧩 Tasks: {tasks}")
        print(f"📦 Batch percents (sum=100%): [{perc_str}]  → total batches: {num_batches}")
        print(f"🧱 Batches to run: {which_batches} of {num_batches}")
        print(f"✂️  Per-task max_samples before split: {args.max_samples}")

    # Load & split once (deterministic)
    batches = prepare_batches_cache(input_json_dir, tasks, args.max_samples, batch_percs)

    # Plan (resume-aware) per batch
    plan = plan_batches(output_json_dir, batches, tasks, world_size, batch_percs)
    if is_master:
        print("\n==== Resume-aware batch plan ====")
        for i, info in enumerate(plan, start=1):
            print(f"- {info['batch']} (~{info['percent']:.2f}%): total={info['total_in_batch']}, remaining_now={info['remaining_in_batch']}")
            for t in tasks:
                ti = info["tasks"][t]
                print(f"    {t}: in_batch={ti['total_in_batch']}, remaining={ti['remaining_in_batch']}")
        print("=================================\n")

    # Count total planned across selected batches (for GLOBAL ETA)
    total_planned_global = 0
    per_batch_planned: Dict[int, int] = {}
    for idx in which_batches:
        bi = idx - 1
        rem = 0
        for t in tasks:
            batch_dir = output_json_dir / f"batch{idx}"
            out_path = batch_dir / f"synthetic_data_{t.lower()}.json"
            _, processed_ids = gather_processed_ids(out_path, world_size)
            for e in batches[bi][t]:
                eid = stable_id(e, t)
                if (not eid) or (eid not in processed_ids):
                    rem += 1
        per_batch_planned[idx] = rem
        total_planned_global += rem

    torch_dtype = map_dtype(args.dtype)
    if is_master:
        print(f"[DDP] is_dist={is_dist} world_size={world_size} rank={rank} local_rank={local_rank}")
        print(f"Model: {args.model} (dtype={args.dtype})")
        print(f"Will write to: {output_json_dir}/batch*/synthetic_data_task*.json")
        print(f"Planned new generations across selected batches: {total_planned_global}")

    device_map = f"cuda:{local_rank}" if (is_dist and torch.cuda.is_available()) else "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)

    # GLOBAL stats
    run_stats = RunStats(total_entries_planned=total_planned_global,
                         warmup_entries=args.warmup_entries_global,
                         eta_every=args.eta_every,
                         is_master=is_master)

    # Generate per batch (sequentially), each batch mixes all tasks
    for idx in which_batches:
        bi = idx - 1
        batch_dir = output_json_dir / f"batch{idx}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        # BATCH stats
        batch_planned = per_batch_planned.get(idx, 0)
        batch_stats = RunStats(total_entries_planned=batch_planned,
                               warmup_entries=args.warmup_entries_batch,
                               eta_every=args.eta_every_batch,
                               is_master=is_master)

        if is_master:
            print("\n" + "="*72)
            print(f"🚀 Starting {batch_dir.name} (~{batch_percs[bi]:.2f}% of each task) — planned new entries: {batch_planned}")
            print("="*72)

        for task in tasks:
            process_task_for_batch(
                task_name=task, dataset_dir=dataset_dir, batch_dir=batch_dir,
                model=model, processor=processor,
                entries_for_this_batch=batches[bi][task],
                sleep_sec=args.sleep, dtype_note=args.dtype, skip_missing=args.skip_missing,
                max_new_tokens_instr=args.max_new_tokens_instr, max_new_tokens_expl=args.max_new_tokens_expl,
                debug_dir=debug_dir, run_stats=run_stats, batch_stats=batch_stats,
                warmup_entries_task=args.warmup_entries_task,
                is_dist=is_dist, rank=rank, world_size=world_size,
                vlm_batch_size=max(1, int(args.vlm_batch_size)),
            )

        # Clean up rank shards for this batch after sync
        if is_dist and world_size > 1:
            import torch.distributed as dist
            dist.barrier()
            if rank == 0:
                for task in tasks:
                    out_path = batch_dir / f"synthetic_data_{task.lower()}.json"
                    for r in range(world_size):
                        try: (out_path.with_suffix(out_path.suffix + f".rank{r}.tmp")).unlink()
                        except: pass
            dist.barrier()

        if is_master:
            elapsed = time.time() - batch_stats.start_wall
            h = int(elapsed // 3600); m = int((elapsed % 3600)//60); s = int(elapsed % 60)
            done = batch_stats.processed_entries
            avg = (batch_stats.sum_model_sec / max(1, done)) if done else 0.0
            print(f"✅ Completed {batch_dir.name} — processed {done}/{batch_planned} entries "
                  f"(avg {avg:.2f}s/entry). Elapsed: {h}h {m:02d}m {s:02d}s")

    if is_master:
        elapsed = time.time() - run_stats.start_wall
        h = int(elapsed // 3600); m = int((elapsed % 3600)//60); s = int(elapsed % 60)
        print(f"\nAll selected batches done. Elapsed: {h}h {m:02d}m {s:02d}s")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
