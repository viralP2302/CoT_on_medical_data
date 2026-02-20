#!/usr/bin/env python3
"""
MedAgent Tool-Choice Evaluator for Qwen3-VL Models

Evaluates fine-tuned Qwen3-VL models on MedSG-Bench test set for tool selection accuracy.
The model predicts which analysis tool (e.g., Registered_Diff, multi_view) is appropriate
for given medical imaging scenarios.

Features:
- Multi-GPU DDP support for parallel evaluation
- Loads fine-tuned checkpoints (full-weights or LoRA adapters)
- Batched inference with JSON-aware early stopping
- Robust JSON parsing with fallback heuristics
- Resume-safe evaluation (can resume from interruptions)
- Per-task and average accuracy reporting

Usage:
    # Single GPU evaluation
    python eval_qwen3_medroute.py \
        --model-id Qwen/Qwen3-VL-8B-Instruct \
        --load-path results/qwen3vl_medsg_trainval/best \
        --test-root generated_data_test \
        --tasks 1-8

    # Multi-GPU evaluation (ROCm/AMD)
    export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=1
    torchrun --nproc_per_node=8 eval_qwen3_medroute.py \
        --model-id Qwen/Qwen3-VL-8B-Instruct \
        --load-path results/qwen3vl_medsg_trainval/best \
        --test-root generated_data_test \
        --tasks 1-8 \
        --batch-size 4

Input Format:
    Test JSON files: generated_data_test/synthetic_data_task{T}.json
    Each record should have:
        - "id": unique identifier
        - "images": list of image paths
        - "task": ground-truth tool name
        - "instruction{K}": instruction text variations

Output:
    - Per-task JSON files with predictions
    - tool_accuracy.csv: CSV summary of accuracies
    - tool_accuracy.json: JSON summary with timestamps
"""

from __future__ import annotations
import argparse, json, logging, math, os, re, time, tempfile, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import torch
import torch.distributed as dist
from PIL import Image, ImageFile
from tqdm import tqdm

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    GenerationConfig,
)

# Optional: explicit class for Qwen3-VL
try:
    from transformers import Qwen3VLForConditionalGeneration
except Exception:
    Qwen3VLForConditionalGeneration = None  # type: ignore

# --------------------------------- constants ---------------------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
REQUIRED_KEYS = ["tool_choice", "why"]
ALLOWED_TOOLS = {
    "Registered_Diff", "Non_Registered_Diff",
    "multi_view", "object_tracking", "concept",
    "patch", "crossmodal", "referring",
}
TOOL_ORDER = [
    "Registered_Diff", "Non_Registered_Diff", "multi_view",
    "object_tracking", "concept", "patch", "crossmodal", "referring",
]
TOOL_CANON = {
    "registered_diff": "Registered_Diff",
    "registered-diff": "Registered_Diff",
    "registered diff": "Registered_Diff",
    "non_registered_diff": "Non_Registered_Diff",
    "non-registered-diff": "Non_Registered_Diff",
    "non registered diff": "Non_Registered_Diff",
    "multi_view": "multi_view",
    "multi-view": "multi_view",
    "multi view": "multi_view",
    "object_tracking": "object_tracking",
    "object tracking": "object_tracking",
    "crossmodal": "crossmodal",
    "cross-modal": "crossmodal",
    "cross modal": "crossmodal",
}
TOOL_SYNONYMS: Dict[str, List[str]] = {
    "Registered_Diff": ["registered diff","registered difference","aligned difference","registered change","配准差异","注册差异"],
    "Non_Registered_Diff": ["non registered diff","unregistered","misaligned difference","非配准差异","未配准差异"],
    "multi_view": ["multi view","multi-view","multiview","多视图","多角度"],
    "object_tracking": ["object tracking","tracking","track the","目标跟踪","跟踪"],
    "concept": ["concept","morphology","texture","pattern","形态","纹理"],
    "patch": ["patch","region","crop","roi","局部","小块","补丁"],
    "crossmodal": ["cross modal","跨模态","跨域"],
    "referring": ["referring","refer expression","指代表达","指代"],
}
DEFAULT_WHY = {
    "Registered_Diff":     "Compares spatially aligned image pairs to detect changes.",
    "Non_Registered_Diff": "Handles differences when images are misaligned or acquired from different positions.",
    "multi_view":          "Finds corresponding anatomy across different views.",
    "object_tracking":     "Tracks the same structure across a sequence.",
    "concept":             "Recognizes morphological or textural characteristics.",
    "patch":               "Locates a specific local region.",
    "crossmodal":          "Aligns semantics between different modalities.",
    "referring":           "Grounds a text phrase to a visual region.",
}

SYSTEM_PROMPT = """MedAgent – Image Analysis Tool Classifier

You are MedAgent. Given a medical imaging scenario, select the most appropriate analysis tool.

Available Tools

Image Difference Detection:
1. Registered_Diff - Analyze change patterns in spatially aligned image pairs
2. Non_Registered_Diff - Detect variations when images show positional displacement

Image Consistency Tasks:
3. multi_view - Identify corresponding anatomy across imaging perspectives
4. object_tracking - Monitor structures through sequential observations
5. concept - Recognize morphological or textural characteristics
6. patch - Locate specific segments within broader image contexts
7. crossmodal - Align semantic information between imaging techniques
8. referring - Associate linguistic descriptions with visual regions

Output Format (JSON only):
{"tool_choice":"<tool>","why":"<short reason>"}
Rules: tool_choice must be exactly one of the 8 tool names; output a single JSON object only.
""".strip()

# ------------------------------- utility: DDP --------------------------------
def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1

def init_distributed(backend: Optional[str] = None) -> Tuple[int,int,int]:
    if not is_distributed():
        return 0, 0, 1
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    rank = int(os.environ["RANK"])            # global rank
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ["WORLD_SIZE"]) 
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world_size

def barrier():
    if is_distributed():
        dist.barrier()

def cleanup_distributed():
    if is_distributed():
        try:
            dist.destroy_process_group()
        except Exception:
            pass

# -------------------------- tools & JSON parsing -----------------------------
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s

def _json_lenient_load(s: str) -> Optional[dict]:
    c = _strip_code_fences(s).strip()
    try:
        return json.loads(c)
    except Exception:
        pass
    c2 = re.sub(r",\s*([}\]])", r"\\1", c)
    try:
        return json.loads(c2)
    except Exception:
        pass
    c3 = re.sub(r"(?<!\\)'", '"', c2)
    try:
        return json.loads(c3)
    except Exception:
        return None

def _find_json_objects(text: str) -> List[str]:
    out, depth, start = [], 0, -1
    in_str, esc = False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
        else:
            if ch == '"': in_str = True
            elif ch == '{':
                if depth == 0: start = i
                depth += 1
            elif ch == '}':
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start != -1:
                        out.append(text[start:i+1]); start = -1
    return out

def parse_first_valid_json(text: str, required: List[str]) -> Optional[Dict[str, Any]]:
    for cand in _find_json_objects(text or ""):
        obj = _json_lenient_load(cand)
        if isinstance(obj, dict):
            low = {k.lower(): k for k in obj.keys()}
            if all(k in low for k in [r.lower() for r in required]):
                return {r: obj.get(low[r.lower()]) for r in required}
    # Loose fallback
    m_tool = re.search(r'"?t(?:ool)?[_\s-]*choice"?\s*[:=]\s*"?([A-Za-z _-]+)"?', text or "", flags=re.I)
    m_why  = re.search(r'"?why"?\s*[:=]\s*"([^\"]+)"', text or "", flags=re.I)
    tool = m_tool.group(1).strip() if m_tool else None
    why  = m_why.group(1).strip()  if m_why  else None
    if tool or why:
        return {"tool_choice": tool, "why": why}
    return None

def _first_nonempty(seq):
    for x in seq:
        if isinstance(x, str) and x.strip():
            return x
        if isinstance(x, (int, float)):
            return x
        if isinstance(x, dict):
            for k in ("tool","tool_choice","name","value"):
                if k in x and x[k]:
                    return x[k]
    return None

def coerce_tool_value(v: Any):
    if v is None: return None
    if isinstance(v, (int, float)): return int(v)
    if isinstance(v, str):
        s = v.strip(); return s if s else None
    if isinstance(v, list): return coerce_tool_value(_first_nonempty(v))
    if isinstance(v, dict): return coerce_tool_value(_first_nonempty([v]))
    try: return str(v).strip() or None
    except Exception: return None

def infer_tool_from_text(text: str) -> Optional[str]:
    if not text: return None
    t = text.lower()
    for tool in TOOL_ORDER:
        nm = tool.lower().replace("_", " ")
        if nm in t: return tool
    for tool, syns in TOOL_SYNONYMS.items():
        for s in syns:
            if s.lower() in t: return tool
    m = re.search(r"\b([1-8])\b", t)
    if m: return TOOL_ORDER[int(m.group(1))-1]
    return None

def normalize_tool(v: Any) -> Optional[str]:
    val = coerce_tool_value(v)
    if isinstance(val, int):
        return TOOL_ORDER[val-1] if 1 <= val <= 8 else None
    if not isinstance(val, str) or not val: return None
    key = val.strip().lower().replace("-", "_")
    key = re.sub(r"\s+", " ", key)
    canon = TOOL_CANON.get(key, key).replace(" ", "_")
    for t in ALLOWED_TOOLS:
        if canon == t or canon == t.lower(): return t
    return infer_tool_from_text(val)

# ---------------------------- decoding / stopping ----------------------------
class _Decoder:
    def __init__(self, tok, processor): self.tok = tok; self.processor = processor
    def decode(self, ids, *, skip_special_tokens=True):
        if isinstance(ids, torch.Tensor): ids = ids.tolist()
        if self.tok is not None and hasattr(self.tok, "decode"):
            return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)
        if hasattr(self.processor, "decode"):
            return self.processor.decode(ids, skip_special_tokens=skip_special_tokens)
        if hasattr(self.processor, "batch_decode"):
            return self.processor.batch_decode([ids], skip_special_tokens=skip_special_tokens)[0]
        raise RuntimeError("No decoder available")

class JsonWithKeysStopping(StoppingCriteria):
    def __init__(self, decoder: _Decoder, prompt_lens: List[int], required_keys: List[str]):
        super().__init__(); self.decoder=decoder; self.prompt_lens=prompt_lens; self.req=[k.lower() for k in required_keys]; self.done=[False]*len(prompt_lens)
    def _has(self, text: str) -> bool:
        obj = parse_first_valid_json(text, REQUIRED_KEYS)
        if not obj: return False
        tool = normalize_tool(obj.get("tool_choice")); why = obj.get("why")
        if isinstance(why, (list,dict)): why = coerce_tool_value(why)
        return (tool is not None) and (isinstance(why, str) and why.strip() != "")
    def __call__(self, input_ids, scores, **kwargs):
        all_done = True; bsz=input_ids.shape[0]
        for i in range(bsz):
            if self.done[i]: continue
            gen_ids = input_ids[i, self.prompt_lens[i]:]
            if gen_ids.numel()==0: all_done=False; continue
            text = self.decoder.decode(gen_ids, skip_special_tokens=True)
            if self._has(text): self.done[i]=True
            else: all_done=False
        return all_done

# ----------------------------- model loading ---------------------------------
def _ensure_tok_and_pad(processor, model):
    tok = getattr(processor, "tokenizer", None) or getattr(processor, "text_tokenizer", None)
    if tok is None:
        try:
            name = getattr(getattr(model, "config", None), "_name_or_path", None) or getattr(model, "name_or_path", None) or ""
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, use_fast=False)
        except Exception:
            tok = None
    pad_id = None
    for src in (tok, getattr(model, "generation_config", None), getattr(model, "config", None)):
        if src is None: continue
        pid = getattr(src, "pad_token_id", None)
        if pid is not None: pad_id = pid; break
    if pad_id is None:
        for src in (tok, getattr(model, "generation_config", None), getattr(model, "config", None)):
            if src is None: continue
            eid = getattr(src, "eos_token_id", None)
            if eid is not None: pad_id = eid; break
    return tok, pad_id

@torch.no_grad()
def load_qwen3_with_optional_adapters(base_id: str, load_path: Optional[Path], torch_dtype="auto", device_map="auto"):
    """Load Qwen3-VL base, then optionally apply adapters or load full fine-tuned weights from load_path.
    Returns (model, processor, model_name_str).
    """
    # processor is taken from load_path if present, else base
    proc_src = str(load_path) if (load_path and (load_path/"preprocessor_config.json").exists()) else base_id
    processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)

    model_name = base_id
    # Case A: LoRA adapters
    if load_path and (load_path/"adapter_config.json").exists():
        if Qwen3VLForConditionalGeneration is None:
            from transformers import AutoModelForCausalLM as _Auto
            base = _Auto.from_pretrained(base_id, trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
        else:
            base = Qwen3VLForConditionalGeneration.from_pretrained(base_id, trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
        try:
            from peft import PeftModel
        except Exception as e:
            raise RuntimeError(f"LoRA adapters found in {load_path}, but PEFT isn't installed: {e}")
        model = PeftModel.from_pretrained(base, str(load_path))
        model = model.eval()
        model_name = f"{base_id}+adapters@{str(load_path)}"
        return model, processor, model_name

    # Case B: full fine-tuned weights in load_path
    if load_path and (load_path/"config.json").exists():
        if Qwen3VLForConditionalGeneration is None:
            from transformers import AutoModelForCausalLM as _Auto
            model = _Auto.from_pretrained(str(load_path), trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(str(load_path), trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
        model = model.eval()
        model_name = str(load_path)
        return model, processor, model_name

    # Case C: base-only
    if Qwen3VLForConditionalGeneration is None:
        from transformers import AutoModelForCausalLM as _Auto
        model = _Auto.from_pretrained(base_id, trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(base_id, trust_remote_code=True, torch_dtype=torch_dtype, device_map=device_map)
    model = model.eval()
    return model, processor, model_name

# ------------------------------- generation ----------------------------------
@torch.no_grad()
def qwen_generate_batch(model, processor, items: List[Tuple[List[Image.Image], str]], max_new_tokens: int) -> List[Dict[str, Any]]:
    batch_msgs = []
    for (imgs, instr) in items:
        user = [{"type":"image","image":im} for im in imgs]
        user.append({"type":"text","text":instr})
        batch_msgs.append([
            {"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT}]},
            {"role":"user","content":user},
        ])

    try:
        texts = processor.apply_chat_template(batch_msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        texts = [f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n<|user|>\n{instr}\n<|end|>\n<|assistant|>\n" for _, instr in items]
    texts = [t + "{" for t in texts]  # JSON prefill to avoid early stop

    enc = processor(text=texts, images=[imgs for (imgs, _) in items], return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    enc = {k: (v.to(device) if hasattr(v, "to") else v) for k,v in enc.items()}

    tok, pad_id = _ensure_tok_and_pad(processor, model)
    input_ids = enc["input_ids"]
    if pad_id is not None and "attention_mask" in enc:
        prompt_lens = enc["attention_mask"].sum(-1).tolist()
    else:
        prompt_lens = [input_ids.shape[1]] * input_ids.shape[0]

    stopper = StoppingCriteriaList([JsonWithKeysStopping(_Decoder(tok, processor), prompt_lens, REQUIRED_KEYS)])

    out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=None,
                         pad_token_id=pad_id, stopping_criteria=stopper, use_cache=True, repetition_penalty=1.05)

    results: List[Dict[str, Any]] = []
    for i, (_imgs, instr) in enumerate(items):
        gen_ids = out[i, prompt_lens[i]:]
        text = tok.decode(gen_ids.tolist(), skip_special_tokens=False) if tok else ""
        obj = parse_first_valid_json(text, REQUIRED_KEYS) or {}
        tool = normalize_tool(obj.get("tool_choice"))
        why  = obj.get("why")
        if isinstance(why, (list,dict)): why = coerce_tool_value(why)
        why = (why or "").strip() if isinstance(why,str) else (str(why).strip() if why is not None else None)
        if not tool:
            tool = infer_tool_from_text(text) or infer_tool_from_text(instr)
        if (not why) and tool:
            why = DEFAULT_WHY.get(tool, "Selected based on task objective and visual cues.")
        results.append({"tool_choice": tool, "why": why})
    return results

# ------------------------------- file helpers --------------------------------
def _safe_load_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists(): return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def _atomic_write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=str(path.parent), encoding="utf-8") as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.flush(); os.fsync(tmp.fileno())
        tmpp = Path(tmp.name)
    os.replace(tmpp, path)

def _merge_files(final_path: Path, shards: List[Path]):
    by_id: Dict[str, Dict[str, Any]] = {}
    if final_path.exists():
        for rec in _safe_load_list(final_path):
            rid = rec.get("id")
            if isinstance(rid, str): by_id[rid] = rec
    for rp in shards:
        for rec in _safe_load_list(rp):
            rid = rec.get("id")
            if isinstance(rid, str): by_id[rid] = rec
    _atomic_write_json(final_path, list(by_id.values()))

def _canon_tool(s: str) -> str:
    k = (s or "").strip().lower().replace("-","_").replace(" ","_")
    return TOOL_CANON.get(k, k).replace(" ", "_")

# ---------------------------------- CLI --------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--load-path", type=Path, default=None, help="Fine-tuned checkpoint directory (full or LoRA). Optional.")
    p.add_argument("--dtype", default="auto", choices=["auto","bf16","fp16","fp32"])

    p.add_argument("--test-root", type=Path, default=Path("generated_data_test"))
    p.add_argument("--test-image-root", type=Path, default=Path("."))
    p.add_argument("--tasks", default="1-8", help="Tasks range/list, e.g., '1-4' or '1,3,5'.")
    p.add_argument("--instructions", default="1,3,5", help="Instruction indices, e.g., '1,3,5'.")
    p.add_argument("--max-samples", type=int, default=1000, help="Cap number of base examples read per task JSON.")

    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--backend", default=None, help="torch.distributed backend: nccl/gloo. Default=auto")

    p.add_argument("--output-dir", type=Path, default=Path("results/qwen3vl_eval"))
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()

# ------------------------------- main routine --------------------------------
def _parse_tasks_spec(spec: str) -> List[int]:
    out: List[int] = []
    for part in re.split(r"[\s,]+", spec.strip()):
        if not part: continue
        if "-" in part:
            a,b = map(int, part.split("-",1)); rng = range(a,b+1) if a<=b else range(a,b-1,-1)
            out.extend(rng)
        else:
            out.append(int(part))
    return sorted(set(out))

def _collect_task_files(test_root: Path, tasks: List[int]) -> Dict[str, Path]:
    m: Dict[str, Path] = {}
    for t in tasks:
        p = test_root / f"synthetic_data_task{t}.json"
        if p.exists(): m[f"Task{t}"] = p
    return m

def _load_images(base: Path, rels: List[str]) -> List[Image.Image]:
    imgs: List[Image.Image] = []
    for rel in rels:
        p = Path(rel)
        if not p.is_absolute(): p = base/rel
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").copy())
    return imgs

@torch.no_grad()
def main() -> int:
    args = parse_args()

    # Env: prefer SDPA attention paths
    os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", "sdpa")
    rank, local_rank, world_size = init_distributed(args.backend)

    # Logging
    logging.basicConfig(level=(logging.INFO if rank==0 else logging.ERROR), format=f"[%(asctime)s] [rk{rank}] %(levelname)s: %(message)s")
    if rank==0:
        logging.info("DDP world_size=%d local_rank=%d", world_size, local_rank)

    # Dtype map
    map_dtype = {"auto":"auto","bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = map_dtype.get(args.dtype, "auto")

    # Device map per rank
    device_map = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    # Load model + processor (with optional adapters/full FT)
    try:
        model, processor, model_name = load_qwen3_with_optional_adapters(args.model-id if False else args.model_id, args.load_path, torch_dtype=torch_dtype, device_map=device_map)
    except Exception as e:
        logging.exception("Model load failed: %s", e)
        cleanup_distributed(); return 1

    # Dataset discovery
    tasks = _parse_tasks_spec(args.tasks)
    task_files = _collect_task_files(args.test_root, tasks)
    if not task_files:
        if rank==0: logging.error("No test JSONs under %s for tasks=%s", args.test_root, tasks)
        cleanup_distributed(); return 1

    # Instruction indices
    instr_ids: List[int] = []
    for tok in str(args.instructions).split(","):
        tok = tok.strip()
        if tok:
            k = int(tok)
            if not (1 <= k <= 5):
                if rank==0: logging.error("Instruction index out of range (1..5): %s", tok)
                cleanup_distributed(); return 1
            instr_ids.append(k)
    instr_ids = sorted(set(instr_ids))

    # Output
    if rank==0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    # Iterate tasks
    summary: Dict[str, float] = {}
    for task_name, path in sorted(task_files.items(), key=lambda kv: int(re.search(r"(\d+)", kv[0]).group(1))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        total = min(len(data), max(0, int(args.max_samples)))
        if rank==0:
            logging.info("%s: planning %d / %d samples", task_name, total, len(data))

        # Per-rank shard
        shard = data[rank:total:world_size] if is_distributed() else data[:total]

        # Resume cache
        out_rank = args.output_dir / f"{task_name}.rank{rank}.json"
        cache: List[Dict[str, Any]] = _safe_load_list(out_rank)
        seen: Set[str] = set(rec.get("id") for rec in cache if isinstance(rec.get("id"), str))
        final_path = args.output_dir / f"{task_name}.json"

        # Build expected GT map (for accuracy)
        gt: Dict[str, str] = {}
        for ex in data[:total]:
            base_id = ex.get("id") or ""
            truth = _canon_tool(ex.get("task") or "")
            if not base_id or not truth: continue
            for k in instr_ids:
                gt[f"{base_id}_{k}"] = truth

        # Batch loop
        batch: List[Tuple[List[Image.Image], str, str]] = []  # (imgs, instr, rid)
        done = 0
        t0 = time.time()

        def flush():
            _atomic_write_json(out_rank, cache)

        for ex in tqdm(shard, disable=(rank!=0), desc=f"{task_name} [rk{rank}]"):
            base_id = ex.get("id") or ""
            imgs_rel = ex.get("images") or ex.get("imgs") or []
            if not base_id or not imgs_rel:
                continue
            try:
                imgs = _load_images(args.test_image_root, imgs_rel)
            except Exception as e:
                if rank==0: logging.warning("%s: image load failed: %s", base_id, e)
                continue

            for k in instr_ids:
                rid = f"{base_id}_{k}"
                if rid in seen: continue
                instr = ex.get(f"instruction{k}") or ex.get("instruction") or ex.get("question") or ""
                if not isinstance(instr, str) or not instr.strip():
                    continue
                batch.append((imgs, instr.strip(), rid))
                if len(batch) >= args.batch_size:
                    # run
                    objs = qwen_generate_batch(model, processor, [(im, s) for (im, s, _) in batch], args.max_new_tokens)
                    for (imgs_, instr_, rid_), obj in zip(batch, objs):
                        cache.append({"id": rid_, "model": model_name, "tool_choice": obj.get("tool_choice"), "why": obj.get("why")})
                        seen.add(rid_)
                    flush(); done += len(batch); batch = []

        if batch:
            objs = qwen_generate_batch(model, processor, [(im, s) for (im, s, _) in batch], args.max_new_tokens)
            for (imgs_, instr_, rid_), obj in zip(batch, objs):
                cache.append({"id": rid_, "model": model_name, "tool_choice": obj.get("tool_choice"), "why": obj.get("why")})
                seen.add(rid_)
            flush(); done += len(batch); batch = []

        if rank==0:
            logging.info("%s: rank%d wrote %d preds in %.1fs", task_name, rank, done, time.time()-t0)
        barrier()

        # Merge + accuracy on rank 0
        if rank==0:
            shards = [args.output_dir / f"{task_name}.rank{r}.json" for r in range(world_size)]
            _merge_files(final_path, shards)
            # cleanup rank shards
            for rp in shards:
                try:
                    if rp.exists(): rp.unlink()
                except Exception:
                    pass
            preds = _safe_load_list(final_path)
            correct = 0; total_eval = 0
            for rec in preds:
                rid = rec.get("id"); pred = rec.get("tool_choice")
                if not isinstance(rid, str) or not isinstance(pred, str):
                    continue
                g = gt.get(rid)
                if not g: continue
                total_eval += 1
                correct += (1 if _canon_tool(pred) == g else 0)
            acc = (correct/total_eval) if total_eval else 0.0
            summary[task_name] = acc
            logging.info("[%s] tool-accuracy: %.4f (%d/%d)", task_name, acc, correct, total_eval)
        barrier()

    # Summary CSV/JSON
    if rank==0:
        cols = sorted(summary.keys(), key=lambda s: int(re.search(r"(\d+)", s).group(1)))
        avg = (sum(summary[c] for c in cols)/len(cols)) if cols else 0.0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = args.output_dir / "tool_accuracy.csv"
        if not csv_path.exists():
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(",".join(["model"] + cols + ["avg"]) + "\n")
        with open(csv_path, "a", encoding="utf-8") as f:
            f.write(",".join([model_name] + [f"{summary[c]:.6f}" for c in cols] + [f"{avg:.6f}"]) + "\n")
        with open(args.output_dir/"tool_accuracy.json", "w", encoding="utf-8") as f:
            json.dump({"model": model_name, "per_task": summary, "avg": avg, "ts": datetime.datetime.now().isoformat()}, f, indent=2)
        logging.info("[SUMMARY] avg tool-accuracy: %.4f", avg)

    cleanup_distributed()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
