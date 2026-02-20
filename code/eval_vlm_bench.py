#!/usr/bin/env python3
"""
MedAgent tool-choice evaluator — DDP + on-the-fly saving + batched inference + robust resume + fast ETA.

Fixes vs. previous version:
- ✅ Pass SYSTEM_PROMPT to MiniCPM-V and mPLUG-Owl3 backends (MiniCPM doesn't accept "system" role, so we inline it).
- ✅ Smarter stopping: stop only when a JSON object containing *required keys* appears (prevents early "{}" stops).
- ✅ Much more tolerant JSON parsing: repairs code fences, single quotes, trailing commas; falls back to regex extraction.
- ✅ Tool name normalization + inference (handles strings, lists, numbers; English & Chinese synonyms; numeric answers).
- ✅ Optional debug snippet printing for unparsable generations.
- ✅ Qwen path: prefill assistant with "{" and set eos_token_id=None to avoid premature stop on small checkpoints.
"""

import argparse, json, os, re, tempfile, time, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import torch
from PIL import Image, ImageFile
from tqdm import tqdm

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoModelForCausalLM,
    StoppingCriteria,
    StoppingCriteriaList,
)

# Optional Qwen helper
try:
    from qwen_vl_utils import process_vision_info as qwen_process_vision_info
except Exception:
    qwen_process_vision_info = None

# Qwen2.5-VL explicit class
try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except Exception:
    Qwen2_5_VLForConditionalGeneration = None

ImageFile.LOAD_TRUNCATED_IMAGES = True

REQUIRED_KEYS = ["tool_choice", "why"]
ALLOWED_TOOLS = {
    "Registered_Diff", "Non_Registered_Diff",
    "multi_view", "object_tracking", "concept",
    "patch", "crossmodal", "referring",
}
# canonical tool order as shown in the prompt (for numeric mapping)
TOOL_ORDER = [
    "Registered_Diff",
    "Non_Registered_Diff",
    "multi_view",
    "object_tracking",
    "concept",
    "patch",
    "crossmodal",
    "referring",
]
# common normalizations -> canonical form
TOOL_CANON = {
    "registered_diff": "Registered_Diff",
    "non_registered_diff": "Non_Registered_Diff",
    "non-registered-diff": "Non_Registered_Diff",
    "registered-diff": "Registered_Diff",
    "multi-view": "multi_view",
    "multi view": "multi_view",
    "object tracking": "object_tracking",
    "cross-modal": "crossmodal",
    "cross modal": "crossmodal",
}
# English/Chinese synonyms the smaller models often produce
TOOL_SYNONYMS: Dict[str, List[str]] = {
    "Registered_Diff": [
        "registered diff","registered difference","aligned difference","registered change",
        "配准差异","配准变化","注册差异"
    ],
    "Non_Registered_Diff": [
        "non registered diff","unregistered diff","misaligned difference","non-registered difference",
        "未配准差异","非配准差异"
    ],
    "multi_view": [
        "multi view","multi-view","multiview","多视图","多角度"
    ],
    "object_tracking": [
        "object tracking","tracking","track the object","目标跟踪","对象跟踪","跟踪"
    ],
    "concept": [
        "concept","morphology","texture","pattern","概念","形态","纹理","模式"
    ],
    "patch": [
        "patch","region","crop","local patch","局部","小块","补丁","区域"
    ],
    "crossmodal": [
        "crossmodal","cross-modal","cross modal","跨模态","跨域"
    ],
    "referring": [
        "referring","refer expression","referring expression","language referring",
        "指代","指向","指代表达"
    ],
}

# ---------------- DDP helpers ----------------
def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0

def barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

def bcast_object(obj, src=0):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        import torch.distributed as dist
        obj_list = [obj]
        dist.broadcast_object_list(obj_list, src=src)
        return obj_list[0]
    return obj

# ---------------- System prompt ----------------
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

Output Format in JSON only

{
  "tool_choice": "<tool_name>",
  "why": "<brief justification>"
}

Selection Criteria

Evaluate the spatial configuration, temporal sequence, modality type, and semantic objective to determine the appropriate tool.

Rules:
- "tool_choice" MUST be exactly one of:
  Registered_Diff, Non_Registered_Diff, multi_view, object_tracking, concept, patch, crossmodal, referring
- Do NOT output angle-bracket placeholders; replace with actual values.
- Output ONLY a single JSON object, no extra text.
""".strip()

# ---------------- JSON helpers ----------------
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s

def find_json_objects(text: str) -> List[str]:
    out, depth, start = [], 0, -1
    in_string, escape = False, False
    for i, ch in enumerate(text):
        if in_string:
            if escape: escape = False
            elif ch == "\\": escape = True
            elif ch == '"':  in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0: start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start != -1:
                        out.append(text[start:i+1]); start = -1
    return out

def _json_loads_lenient(candidate: str) -> Optional[dict]:
    cand = _strip_code_fences(candidate).strip()
    try:
        return json.loads(cand)
    except Exception:
        pass
    cand2 = re.sub(r",\s*([}\]])", r"\1", cand)  # remove trailing commas
    try:
        return json.loads(cand2)
    except Exception:
        pass
    cand3 = re.sub(r'(?<!\\)\'', '"', cand2)  # swap simple single quotes
    try:
        return json.loads(cand3)
    except Exception:
        return None

def parse_first_valid_json(text: str, required_keys: List[str]) -> Optional[Dict[str, Any]]:
    for cand in find_json_objects(text):
        obj = _json_loads_lenient(cand)
        if not isinstance(obj, dict):
            continue
        low = {k.lower(): k for k in obj.keys()}
        if all(k in low for k in [rk.lower() for rk in required_keys]):
            return {rk: obj.get(low.get(rk.lower())) for rk in required_keys}
    # fallback: very loose key picking from text
    tool = None
    m_tool = re.search(r'"?tool[_\s-]*choice"?\s*[:=]\s*"?([A-Za-z _-]+)"?', text, flags=re.I)
    if m_tool:
        tool = m_tool.group(1).strip()
    m_why = re.search(r'"?why"?\s*[:=]\s*"([^"]+)"', text, flags=re.I)
    why = m_why.group(1).strip() if m_why else None
    if tool or why:
        return {"tool_choice": tool, "why": why}
    return None

# --------- Coercion + inference for tool_choice / why ---------
def _first_nonempty(seq):
    for x in seq:
        if isinstance(x, str) and x.strip():
            return x
        if isinstance(x, (int, float)):
            return x
        if isinstance(x, dict):
            for k in ("tool", "tool_choice", "name", "value"):
                if k in x and x[k]:
                    return x[k]
    return None

def coerce_tool_value(v: Any):
    """
    Accepts str | int | float | list | dict | None and returns either:
      - a string candidate (still to be normalized)
      - an integer 1..8 (to be mapped)
      - or None.
    """
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        return s if s else None
    if isinstance(v, list):
        return coerce_tool_value(_first_nonempty(v))
    if isinstance(v, dict):
        return coerce_tool_value(_first_nonempty([v]))
    try:
        return str(v).strip() or None
    except Exception:
        return None

def infer_tool_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    t = text.lower()
    # 1) canonical names (with/without underscore)
    for tool in TOOL_ORDER:
        nm = tool.lower().replace("_", " ")
        if nm in t:
            return tool
    # 2) synonyms
    for tool, syns in TOOL_SYNONYMS.items():
        for s in syns:
            if s.lower() in t:
                return tool
    # 3) numeric "1..8"
    m = re.search(r"\b([1-8])\b", t)
    if m:
        return TOOL_ORDER[int(m.group(1)) - 1]
    # 4) simple Chinese numerals
    zh_map = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8}
    for ch, num in zh_map.items():
        if ch in text:
            return TOOL_ORDER[num-1]
    return None

def normalize_tool(value: Any) -> Optional[str]:
    """
    Normalize tool choice: supports str/list/dict/number & synonyms.
    """
    val = coerce_tool_value(value)

    # numeric
    if isinstance(val, int):
        if 1 <= val <= 8:
            return TOOL_ORDER[val - 1]
        return None

    if not isinstance(val, str) or not val:
        return None

    key = val.lower()
    key = re.sub(r"\s+", " ", key)
    key = key.replace("-", "_")

    # canonical map
    canon = TOOL_CANON.get(key, key)
    for t in ALLOWED_TOOLS:
        if canon == t.lower() or canon == t:
            return t

    # inference from free text
    return infer_tool_from_text(val)

# --------------- Stopping (batch-aware) ---------------
class JsonWithKeysStopping(StoppingCriteria):
    """Stop when the generated segment contains a JSON object that has REQUIRED_KEYS.
       If `prefill` is provided (e.g., "{"), it is prepended before parsing.
    """
    def __init__(self, tokenizer, prompt_lens: List[int], required_keys: List[str], prefill: str = ""):
        super().__init__()
        self.tok = tokenizer
        self.prompt_lens = prompt_lens
        self.req = [k.lower() for k in required_keys]
        self.done = [False] * len(prompt_lens)
        self.prefill = prefill or ""

    def _has_keys(self, text: str) -> bool:
        if self.prefill:
            text = self.prefill + text
        obj = parse_first_valid_json(text, REQUIRED_KEYS)
        if not obj:
            return False
        tool = normalize_tool(obj.get("tool_choice"))
        # require recognizable tool + non-empty why
        why = obj.get("why")
        if isinstance(why, (list, dict)):
            why = coerce_tool_value(why)
        why_ok = (isinstance(why, str) and why.strip() != "")
        return tool is not None and why_ok

    def __call__(self, input_ids, scores, **kwargs):
        all_done = True
        bsz = input_ids.shape[0]
        for i in range(bsz):
            if self.done[i]:
                continue
            gen_ids = input_ids[i, self.prompt_lens[i]:].tolist()
            if not gen_ids:
                all_done = False
                continue
            text = self.tok.decode(gen_ids, skip_special_tokens=True)
            if self._has_keys(text):
                self.done[i] = True
            else:
                all_done = False
        return all_done

# --------------- Family detection & backends ---------------
def detect_family(model_id: str) -> str:
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    t = (getattr(cfg, "model_type", "") or "").lower()
    mid = model_id.lower()
    if "mplugowl3" in t or "mplug-owl3" in mid:
        return "mplug-owl3"
    if "minicpm" in t or "minicpm-v" in mid or "minicpm-o" in mid:
        return "minicpm-v"
    if "qwen" in t:
        return "qwen"
    return "generic"

def load_model_and_processor(model_id: str, torch_dtype="auto", device_map="auto") -> Dict[str, Any]:
    fam = detect_family(model_id)

    if fam == "mplug-owl3":
        from transformers import AutoTokenizer, AutoModel
        model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch_dtype, device_map=device_map
        ).eval()
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        processor = model.init_processor(tok)
        return {"family": fam, "model": model, "processor": processor, "tokenizer": tok}

    if fam == "minicpm-v":
        from transformers import AutoTokenizer, AutoModel
        model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=(torch.bfloat16 if torch_dtype == "auto" else torch_dtype),
            device_map=device_map
        ).eval()
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        return {"family": fam, "model": model, "processor": None, "tokenizer": tok}

    # Qwen / generic causal-lm
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if getattr(cfg, "model_type", "") == "qwen2_5_vl":
        if Qwen2_5_VLForConditionalGeneration is None:
            raise RuntimeError("Transformers missing Qwen2_5_VLForConditionalGeneration. Upgrade transformers.")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True
        ).eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return {"family": "qwen", "model": model, "processor": processor, "tokenizer": processor.tokenizer}

# --------------- Inference (batched) ---------------
def qwen_generate_batch(
    model, processor, items: List[Tuple[List[Image.Image], str]], max_new_tokens: int, debug: bool = False
) -> List[Dict[str, Any]]:
    # Build chat messages per item (system+user blocks)
    batch_msgs = []
    for (pimgs, instr) in items:
        user_content = [{"type": "image", "image": img} for img in pimgs]
        user_content.append({"type": "text", "text": instr})
        batch_msgs.append([
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user",   "content": user_content},
        ])

    try:
        texts = processor.apply_chat_template(batch_msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        texts = []
        for _pimgs, instr in items:
            sys_txt = SYSTEM_PROMPT
            texts.append(f"<|system|>\n{sys_txt}\n<|end|>\n<|user|>\n{instr}\n<|end|>\n<|assistant|>\n")

    cfg_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    is_qwen = "qwen" in cfg_type

    if debug and is_qwen and qwen_process_vision_info is None:
        print("[debug] qwen_vl_utils not found — using generic image path; install qwen_vl_utils for best Qwen-VL formatting.")

    videos, video_kwargs = None, {}
    if is_qwen and qwen_process_vision_info is not None:
        try:
            images, videos, video_kwargs = qwen_process_vision_info(batch_msgs, return_video_kwargs=True)
        except TypeError:
            res = qwen_process_vision_info(batch_msgs)
            if isinstance(res, tuple):
                if len(res) == 3: images, videos, video_kwargs = res
                elif len(res) == 2: images, videos = res; video_kwargs = {}
                else: images, videos, video_kwargs = res, None, {}
            else:
                images, videos, video_kwargs = res, None, {}
    else:
        images = [pimgs for (pimgs, _) in items]

    # --- Assistant prefill to anchor JSON ---
    assistant_prefill = "{"
    texts = [t + " " + assistant_prefill for t in texts]

    kwargs = dict(text=texts, images=images, return_tensors="pt", padding=True)

    enc = None
    if is_qwen and videos is not None:
        try:
            enc = processor(videos=videos, **kwargs, **(video_kwargs or {}))
        except TypeError:
            enc = processor(**kwargs)
    else:
        try:
            enc = processor(**kwargs)
        except TypeError:
            if hasattr(processor, "image_processor"):
                flat_images = [im for sample_imgs in images for im in sample_imgs]
                img_inputs = processor.image_processor(images=flat_images, return_tensors="pt")
                text_inputs = processor.apply_chat_template(batch_msgs, add_generation_prompt=True, tokenize=True,
                                                            return_tensors="pt", padding=True)
                # Add the prefill to tokenized assistant for this fallback path as well:
                # We assume the chat template ends with the assistant prefix; we append '{' as text input tokens.
                # (If this fallback path is used, models are usually robust enough; we still keep consistency.)
                if "input_ids" in text_inputs:
                    # naive: append '{' token id to the end of each row
                    tok = processor.tokenizer
                    brace_ids = tok("{", add_special_tokens=False, return_tensors="pt")["input_ids"]
                    text_inputs["input_ids"] = torch.cat(
                        [text_inputs["input_ids"], brace_ids.repeat(text_inputs["input_ids"].size(0), 1)], dim=1
                    )
                    if "attention_mask" in text_inputs:
                        am_row = torch.ones((text_inputs["attention_mask"].size(0), 1), dtype=text_inputs["attention_mask"].dtype)
                        text_inputs["attention_mask"] = torch.cat([text_inputs["attention_mask"], am_row], dim=1)
                enc = {**text_inputs, **img_inputs}
            else:
                raise

    device = next(model.parameters()).device
    enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}

    tok = processor.tokenizer
    pad_id = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)

    input_ids = enc["input_ids"]
    prompt_lens = (input_ids != pad_id).sum(dim=1).tolist() if pad_id is not None else [input_ids.shape[1]] * input_ids.shape[0]

    if debug:
        try:
            print(f"[debug] enc['input_ids'].shape={tuple(input_ids.shape)}")
            for key in ("pixel_values", "image_inputs", "images"):
                val = enc.get(key, None)
                if val is not None and hasattr(val, "shape"):
                    print(f"[debug] enc['{key}'].shape: {tuple(val.shape)}")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                alloc = torch.cuda.memory_allocated(device)
                print(f"[debug] GPU mem allocated: {alloc/1024/1024:.1f} MB")
        except Exception as e:
            print(f"[debug] shape print failed: {e}")

    stopper = StoppingCriteriaList([JsonWithKeysStopping(tok, prompt_lens, REQUIRED_KEYS, prefill=assistant_prefill)])

    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=None,          # <-- IMPORTANT for Qwen 3B: avoid premature EOS
            pad_token_id=pad_id,
            stopping_criteria=stopper,
            use_cache=True,
        )

    results: List[Dict[str, Any]] = []
    for i in range(out.shape[0]):
        gen_ids = out[i, prompt_lens[i]:]
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        gen_text_full = assistant_prefill + gen_text  # put the "{" back for parsing
        obj = parse_first_valid_json(gen_text_full, REQUIRED_KEYS) or {}
        tool = normalize_tool(obj.get("tool_choice"))
        why = obj.get("why")
        if isinstance(why, (list, dict)):
            why = coerce_tool_value(why)
        why = (why or "").strip() if isinstance(why, str) else (str(why).strip() if why is not None else None)
        if why == "": why = None

        if tool is None:
            # infer from free-form text
            tool = infer_tool_from_text(gen_text_full)
            if tool and not why:
                why = "Selected from the model’s textual explanation."

        if tool is None or not why:
            if debug:
                print("[debug] unparsable/invalid response:\n", gen_text_full[:200], "...\n")

        results.append({"tool_choice": tool, "why": why})
    return results

def _parse_json_loose(text: Any) -> Dict[str, Optional[str]]:
    if not isinstance(text, str):
        text = str(text)
    obj = parse_first_valid_json(text or "", REQUIRED_KEYS) or {}
    tool = normalize_tool(obj.get("tool_choice"))
    why = obj.get("why")
    if isinstance(why, (list, dict)):
        why = coerce_tool_value(why)
    why = (why or "").strip() if isinstance(why, str) else (str(why).strip() if why is not None else None)
    if why == "": why = None

    if tool is None:
        tool = infer_tool_from_text(text)
        if tool and not why:
            why = "Selected from the model’s textual explanation."

    return {"tool_choice": tool, "why": why}

def generate_batch_backend(
    backend: Dict[str, Any],
    items: List[Tuple[List[Image.Image], str]],
    max_new_tokens: int,
    debug: bool = False
) -> List[Dict[str, Any]]:
    fam = backend["family"]
    model = backend["model"]
    tok = backend["tokenizer"]
    proc = backend["processor"]

    if fam == "mplug-owl3":
        out: List[Dict[str, Any]] = []
        dev = next(model.parameters()).device
        for (pimgs, instr) in items:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "<|image|>\n" + instr},
                {"role": "assistant", "content": ""},
            ]
            inputs = proc(messages, images=pimgs, videos=None)
            inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
            text = model.generate(**inputs, tokenizer=tok, max_new_tokens=max_new_tokens, decode_text=True)
            out.append(_parse_json_loose(text))
        return out

    if fam == "minicpm-v":
        out: List[Dict[str, Any]] = []
        for (pimgs, instr) in items:
            # MiniCPM only allows "user"/"assistant"; inline the system prompt in user content.
            merged_text = f"{SYSTEM_PROMPT}\n\n{instr}"
            msgs = [{'role': 'user', 'content': [*pimgs, merged_text]}]
            try:
                text = model.chat(image=None, msgs=msgs, tokenizer=tok)
            except AssertionError:
                # fallback shape (text before images) for stricter forks
                msgs = [{'role': 'user', 'content': [merged_text, *pimgs]}]
                text = model.chat(image=None, msgs=msgs, tokenizer=tok)
            out.append(_parse_json_loose(text))
        return out

    # Qwen / generic path
    return qwen_generate_batch(model, proc, items, max_new_tokens, debug)

# --------------- IO + ETA helpers ---------------
def sanitize_out_dir_name(model_id: str) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").lower()
    return f"{base}_eval_responses"

def parse_tasks_arg(tasks_arg: str, generated_dir: Path) -> List[str]:
    if tasks_arg and tasks_arg.lower() != "auto":
        out = []
        for part in tasks_arg.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                for i in range(int(a), int(b)+1): out.append(f"Task{i}")
            else:
                out.append(f"Task{int(part)}")
        return sorted(set(out))
    found = []
    for p in sorted(generated_dir.glob("synthetic_data_task*.json")):
        m = re.search(r"synthetic_data_(task\d+)\.json$", p.name, flags=re.I)
        if m: found.append(m.group(1).title())
    return sorted(set(found))

def load_images(base_dir: Path, rels: List[str]) -> List[Image.Image]:
    imgs = []
    for rel in rels:
        p = Path(rel)
        if not p.is_absolute(): p = base_dir / rel
        with Image.open(p) as im: imgs.append(im.convert("RGB").copy())
    return imgs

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
        tmppath = Path(tmp.name)
    os.replace(tmppath, path)

def _merge_into_list(records: List[Dict[str, Any]], rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    rid = rec.get("id")
    if rid is None: return records
    for i, r in enumerate(records):
        if r.get("id") == rid:
            records[i] = rec; return records
    records.append(rec); return records

def _merge_files_to_final(final_path: Path, rank_paths: List[Path]):
    merged: List[Dict[str, Any]] = _safe_load_list(final_path)
    by_id = {r.get("id"): r for r in merged if r.get("id") is not None}
    for rp in rank_paths:
        recs = _safe_load_list(rp)
        for rec in recs:
            rid = rec.get("id")
            if rid is None: continue
            by_id[rid] = rec
    merged = list(by_id.values())
    _atomic_write_json(final_path, merged)

def _load_global_seen(final_path: Path, shard_paths: List[Path]) -> Set[str]:
    seen: Set[str] = set()
    for rec in _safe_load_list(final_path):
        rid = rec.get("id")
        if isinstance(rid, str): seen.add(rid)
    for sp in shard_paths:
        for rec in _safe_load_list(sp):
            rid = rec.get("id")
            if isinstance(rid, str): seen.add(rid)
    return seen

def _count_done_for_task(expected_ids: Set[str], final_path: Path, shard_paths: List[Path]) -> int:
    present: Set[str] = set()
    for rec in _safe_load_list(final_path):
        rid = rec.get("id")
        if isinstance(rid, str) and rid in expected_ids: present.add(rid)
    for sp in shard_paths:
        for rec in _safe_load_list(sp):
            rid = rec.get("id")
            if isinstance(rid, str) and rid in expected_ids: present.add(rid)
    return len(present)

def _format_eta(seconds: float) -> str:
    if seconds <= 0 or not (seconds < 10**9):
        return "00:00:00"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _read_progress_files(progress_paths: List[Path]) -> Tuple[int, float]:
    total_done = 0
    total_rate = 0.0
    for pp in progress_paths:
        if not pp.exists(): continue
        try:
            with open(pp, "r", encoding="utf-8") as f:
                obj = json.load(f)
            total_done += int(obj.get("done", 0))
            total_rate += float(obj.get("ema_rate", 0.0))
        except Exception:
            continue
    return total_done, total_rate

# --------------- Main ---------------
def main():
    is_dist, rank, world_size, local_rank = init_dist()

    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".", help="Project root containing generated_data/ and raw_data/")
    ap.add_argument("--model", required=True, help="HF repo or local path of the VLM (trust_remote_code used)")
    ap.add_argument("--dtype", default="auto", choices=["auto","bf16","fp16","fp32"])
    ap.add_argument("--tasks", default="auto", help="Task IDs, e.g. '1-4' or '1,3'; default=auto (scan generated_data)")
    ap.add_argument("--instructions", default="1,3,5", help="Instruction indices to evaluate, e.g. '1,3,5' or '2'")
    ap.add_argument("--max_samples", type=int, default=10_000, help="Cap per task (after file order)")
    ap.add_argument("--out_dir_name", default=None, help="Override output folder name")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4, help="Batch size for generation")
    ap.add_argument("--flush_every", type=int, default=8, help="Write to disk after this many new records")
    ap.add_argument("--debug_batch", action="store_true", help="Print batch shapes and GPU memory + bad outputs")
    ap.add_argument("--eta_every", type=float, default=10.0, help="Seconds between ETA prints (rank 0)")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    gen_dir  = base_dir / "generated_data"
    out_root = base_dir / (args.out_dir_name or sanitize_out_dir_name(args.model))

    map_dtype = {"auto":"auto","bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = map_dtype.get(args.dtype, "auto")

    device_map = f"cuda:{local_rank}" if is_dist else "auto"
    print(f"[DDP] is_dist={is_dist} rank={rank} world_size={world_size} local_rank={local_rank}")
    print(f"Loading model: {args.model} (dtype={args.dtype}) ...")
    backend = load_model_and_processor(args.model, torch_dtype=torch_dtype, device_map=device_map)
    print(f"✓ Backend loaded. family={backend['family']}")

    tasks = parse_tasks_arg(args.tasks, gen_dir)
    if not tasks:
        raise SystemExit("No tasks found under generated_data/.")
    if rank == 0:
        print(f"Tasks: {tasks}")

    # Instruction indices
    instr_ids: List[int] = []
    for tok in str(args.instructions).split(","):
        tok = tok.strip()
        if not tok: continue
        k = int(tok)
        if not (1 <= k <= 5): raise SystemExit(f"Instruction index out of range: {k} (must be 1..5)")
        instr_ids.append(k)
    instr_ids = sorted(set(instr_ids))
    if rank == 0:
        print(f"Evaluating instruction indices: {instr_ids}")

    # Map task -> file path
    task_file_map: Dict[str, Path] = {}
    for p in gen_dir.glob("synthetic_data_task*.json"):
        m = re.search(r"(task\d+)", p.name, flags=re.I)
        if not m: continue
        task_name = m.group(1).title()
        if task_name in tasks:
            task_file_map[task_name] = p
    if not task_file_map:
        raise SystemExit("No matching synthetic_data_task*.json files for the requested tasks.")

    # ----- Precompute expected ids per task (and initial overall done) -----
    overall_expected = 0
    per_task_expected: Dict[str, Set[str]] = {}
    for task in tasks:
        task_path = task_file_map.get(task)
        if not task_path or not task_path.exists():
            continue
        with open(task_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        total = min(len(dataset), args.max_samples)
        expected_ids: Set[str] = set()
        for sample in dataset[:total]:
            base_id = sample.get("id") or "unknown_id"
            for k in instr_ids:
                instr_text = sample.get(f"instruction{k}") or sample.get("instruction") or sample.get("question") or ""
                if isinstance(instr_text, str) and instr_text.strip():
                    expected_ids.add(f"{base_id}_{k}")
        per_task_expected[task] = expected_ids
        overall_expected += len(expected_ids)

    overall_done_start = 0
    for t in tasks:
        final = out_root / f"{t}.json"
        shards = [out_root / f"{t}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE", "1"))))]
        overall_done_start += _count_done_for_task(per_task_expected.get(t, set()), final, shards)

    if rank == 0:
        print(f"Overall expected items across tasks: {overall_expected}")
        print(f"Already done before start: {overall_done_start}")

    run_start_time = time.time()
    overall_done_baseline = overall_done_start

    for task in tasks:
        task_path = task_file_map.get(task)
        if not task_path or not task_path.exists():
            if rank == 0: print(f"⚠️  Missing file for {task}; skipping.")
            continue

        with open(task_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        total = min(len(dataset), args.max_samples)
        if rank == 0:
            print(f"\n=== {task}: {total} samples planned (from {task_path.name}) ===")

        out_root.mkdir(parents=True, exist_ok=True)
        final_path = out_root / f"{task}.json"
        shard_paths = [out_root / f"{task}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE", "1"))))]
        progress_paths = [out_root / f"{task}.rank{r}.progress.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE", "1"))))]

        if rank == 0:
            for pp in progress_paths:
                try:
                    if pp.exists(): pp.unlink()
                except Exception:
                    pass

        expected_ids = per_task_expected.get(task, set())
        if rank == 0:
            global_seen: Set[str] = _load_global_seen(final_path, shard_paths)
        else:
            global_seen = set()
        global_seen = set(bcast_object(global_seen, src=0))

        expected_total = len(expected_ids)
        done_start = len(expected_ids & global_seen)

        if expected_total and done_start >= expected_total:
            if rank == 0:
                print(f"✓ {task}: already complete ({expected_total}/{expected_total}). Skipping.")
            continue
        else:
            if rank == 0:
                print(f"{task}: resuming — {done_start}/{expected_total} already done, {expected_total - done_start} to go.")

        dataset_slice = dataset[rank:total:world_size] if is_dist else dataset[:total]

        out_path_rank = out_root / f"{task}.rank{rank}.json"
        cache: List[Dict[str, Any]] = _safe_load_list(out_path_rank)
        seen_ids: Set[str] = set(global_seen)
        for rec in cache:
            rid = rec.get("id")
            if isinstance(rid, str): seen_ids.add(rid)

        def flush(force: bool = False):
            if not hasattr(flush, "dirty"): flush.dirty = 0
            if force or flush.dirty >= args.flush_every:
                _atomic_write_json(out_path_rank, cache)
                flush.dirty = 0
        flush.dirty = 0  # type: ignore

        progress_path = out_root / f"{task}.rank{rank}.progress.json"
        local_done = 0
        ema_rate = 0.0
        alpha = 0.30
        last_eta_print = time.time()

        batch_items: List[Tuple[List[Image.Image], str, str, str]] = []  # (images, instr, record_id, model_str)

        def write_progress():
            payload = {"done": int(local_done), "ema_rate": float(ema_rate), "ts": time.time()}
            _atomic_write_json(progress_path, payload)

        def run_batch():
            nonlocal cache, batch_items, local_done, ema_rate
            if not batch_items:
                return
            t0 = time.time()
            gen_inputs = [(imgs, instr) for (imgs, instr, _, _) in batch_items]
            objs = generate_batch_backend(
                backend=backend,
                items=gen_inputs,
                max_new_tokens=args.max_new_tokens,
                debug=args.debug_batch,
            )
            dt = max(time.time() - t0, 1e-6)
            bsz = len(batch_items)
            inst_rate = bsz / dt
            ema_rate = inst_rate if ema_rate <= 0 else (alpha * inst_rate + (1.0 - alpha) * ema_rate)
            local_done += bsz

            for (_, _, rid, model_str), obj in zip(batch_items, objs):
                rec = {"id": rid, "model": model_str, "tool_choice": obj.get("tool_choice"), "why": obj.get("why")}
                cache = _merge_into_list(cache, rec)
                seen_ids.add(rid)
                flush.dirty += 1  # type: ignore
            flush()
            write_progress()
            batch_items = []

        pbar = tqdm(dataset_slice, desc=f"{task} [rank {rank}]", disable=(rank != 0))
        for sample in pbar:
            base_id = sample.get("id") or "unknown_id"
            imgs_rel = sample.get("images") or sample.get("imgs") or []
            if not imgs_rel:
                for v in sample.values():
                    if isinstance(v, list) and v and all(isinstance(x, str) and x.lower().endswith((".png",".jpg",".jpeg",".bmp",".webp")) for x in v):
                        imgs_rel = v; break
            if not imgs_rel:
                continue

            try:
                pil_images = load_images(base_dir, imgs_rel)
            except Exception as e:
                if rank == 0: print(f"[warn] {base_id}: could not load images: {e}")
                continue

            for k in instr_ids:
                rid = f"{base_id}_{k}"
                if rid in seen_ids:
                    continue
                instr_text = sample.get(f"instruction{k}") or sample.get("instruction") or sample.get("question") or ""
                if not isinstance(instr_text, str) or not instr_text.strip():
                    continue

                batch_items.append((pil_images, instr_text.strip(), rid, args.model))
                if len(batch_items) >= args.batch_size:
                    run_batch()

            # ----- Fast ETA prints (rank 0; read tiny progress files) -----
            if rank == 0 and (time.time() - last_eta_print) >= args.eta_every:
                prog_done, prog_rate = _read_progress_files(progress_paths)
                task_done_now = done_start + prog_done
                task_remaining = max(expected_total - task_done_now, 0)
                if prog_rate > 1e-6:
                    task_eta_sec = task_remaining / prog_rate
                    task_eta = _format_eta(task_eta_sec)
                    task_finish = datetime.datetime.fromtimestamp(time.time() + task_eta_sec).strftime("%Y-%m-%d %H:%M:%S")
                else:
                    task_eta, task_finish = "estimating...", None
                msg = f"[ETA][{task}] {task_done_now}/{expected_total} | rate={prog_rate:.2f} it/s | ETA={task_eta}"
                if task_finish: msg += f" (~{task_finish})"
                print(msg)

                overall_done_now = overall_done_baseline + (task_done_now - done_start)
                overall_remaining = max(overall_expected - overall_done_now, 0)
                if prog_rate > 1e-6:
                    overall_eta_sec = overall_remaining / prog_rate
                    overall_eta = _format_eta(overall_eta_sec)
                    overall_finish = datetime.datetime.fromtimestamp(time.time() + overall_eta_sec).strftime("%Y-%m-%d %H:%M:%S")
                else:
                    overall_eta, overall_finish = "estimating...", None
                gmsg = f"[ETA][ALL] {overall_done_now}/{overall_expected} | rate={prog_rate:.2f} it/s | ETA={overall_eta}"
                if overall_finish: gmsg += f" (~{overall_finish})"
                print(gmsg)

                last_eta_print = time.time()

        run_batch()
        flush(force=True)

        barrier()

        if rank == 0:
            rank_paths = [out_root / f"{task}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE", "1"))))]
            existing = [p for p in rank_paths if p.exists()]
            if existing or final_path.exists():
                _merge_files_to_final(final_path, existing)
                for rp in existing:
                    try:
                        if rp.exists(): rp.unlink()
                    except Exception:
                        pass

            done_final = _count_done_for_task(expected_ids, final_path, shard_paths=[])
            print(f"[ETA][{task}] Final: {done_final}/{expected_total} done.")

            for pp in progress_paths:
                try:
                    if pp.exists(): pp.unlink()
                except Exception:
                    pass

            overall_done_baseline += max(expected_total - done_start, 0)

        barrier()

    if rank == 0:
        elapsed = time.time() - run_start_time
        print(f"\n✅ Done. Results saved under: {out_root.resolve()}")
        print(f"Total elapsed time: {_format_eta(elapsed)}")

if __name__ == "__main__":
    main()
