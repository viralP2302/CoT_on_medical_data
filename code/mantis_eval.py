#!/usr/bin/env python3
"""
MedAgent tool-choice evaluator — Mantis-8B-Idefics2 specialization
(prefetch + bucketing + batched generate; videos as multi-image; SDPA/FA2 selectable).

Now with "no-null" guarantee:
A) JSON-forced generation (prefill '{', stop on '}')
B) Micro forced-words classification repair (returns only a tool name)
C) Deterministic NLL ranking across the 8 tools (no free-gen)  <-- NEW FINAL BACKSTOP
"""

import argparse, json, os, re, tempfile, time, datetime, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed, Future

# ---- Prefer SDPA unless user overrides
os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", "sdpa")

import torch
from PIL import Image, ImageFile
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    StoppingCriteria,
    StoppingCriteriaList,
)

# Optional video
try:
    from decord import VideoReader, cpu as decord_cpu
    HAVE_DECORD = True
except Exception:
    HAVE_DECORD = False

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ---------------- constants & parsing ----------------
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
    "non_registered_diff": "Non_Registered_Diff",
    "non-registered-diff": "Non_Registered_Diff",
    "registered-diff": "Registered_Diff",
    "multi-view": "multi_view",
    "multi view": "multi_view",
    "object tracking": "object_tracking",
    "cross-modal": "crossmodal",
    "cross modal": "crossmodal",
}
TOOL_SYNONYMS: Dict[str, List[str]] = {
    "Registered_Diff": ["registered diff","registered difference","aligned difference","registered change","配准差异","配准变化","注册差异"],
    "Non_Registered_Diff": ["non registered diff","unregistered diff","misaligned difference","non-registered difference","未配准差异","非配准差异"],
    "multi_view": ["multi view","multi-view","multiview","多视图","多角度"],
    "object_tracking": ["object tracking","tracking","track the object","目标跟踪","对象跟踪","跟踪"],
    "concept": ["concept","morphology","texture","pattern","概念","形态","纹理","模式"],
    "patch": ["patch","region","crop","local patch","局部","小块","补丁","区域"],
    "crossmodal": ["crossmodal","cross-modal","cross modal","跨模态","跨域"],
    "referring": ["referring","refer expression","referring expression","language referring","指代","指向","指代表达"],
}
DEFAULT_WHY = {
    "Registered_Diff":     "Compares spatially aligned image pairs to detect changes.",
    "Non_Registered_Diff": "Handles differences when images are misaligned or acquired from different positions.",
    "multi_view":          "Finds corresponding anatomy across different views or projections.",
    "object_tracking":     "Tracks the same structure across a temporal sequence.",
    "concept":             "Recognizes morphological or textural characteristics.",
    "patch":               "Locates a specific local region within a larger image.",
    "crossmodal":          "Aligns semantics between different imaging modalities.",
    "referring":           "Grounds a text phrase to a specific region in the image.",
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

Output Format in JSON only
{
  "tool_choice": "<tool_name>",
  "why": "<brief justification>"
}

Rules:
- "tool_choice" MUST be exactly one of:
  Registered_Diff, Non_Registered_Diff, multi_view, object_tracking, concept, patch, crossmodal, referring
- Output ONLY a single JSON object, no extra text.
- If uncertain, pick the single best tool; never output null/None or empty strings.
""".strip()

# Classification-only repair prompt (tiny decode)
REPAIR_SYSTEM = """You are a strict classifier. Output EXACTLY ONE tool name from this list:
Registered_Diff, Non_Registered_Diff, multi_view, object_tracking, concept, patch, crossmodal, referring
No quotes, no punctuation, no extra words."""
REPAIR_USER_SUFFIX = "Answer with only the tool name."

# Accept more JSON key names (defensive)
KEY_SYNONYMS = {
    "tool_choice": ["tool_choice","tool","selected_tool","choice","name","toolname","tool-name","tool_choice_name","chosen_tool"],
    "why": ["why","reason","rationale","justification","because","explanation","desc","explain","rationale_text"],
}

# ---------------- tolerant JSON parsing ----------------
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s

def find_json_objects(text: str) -> List[str]:
    out, depth, start = [], 0, -1
    in_string, esc = False, False
    for i, ch in enumerate(text or ""):
        if in_string:
            if esc: esc = False
            elif ch == "\\": esc = True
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

def _json_lenient(candidate: str) -> Optional[dict]:
    cand = _strip_code_fences(candidate).strip()
    try:
        return json.loads(cand)
    except Exception:
        pass
    cand2 = re.sub(r",\s*([}\]])", r"\1", cand)
    try:
        return json.loads(cand2)
    except Exception:
        pass
    cand3 = re.sub(r'(?<!\\)\'', '"', cand2)
    try:
        return json.loads(cand3)
    except Exception:
        return None

def _pick_key(obj: dict, field: str):
    low = {k.lower(): k for k in obj.keys()}
    for k in KEY_SYNONYMS.get(field, [field]):
        if k in low:
            v = obj.get(low[k])
            if v is not None and (not isinstance(v, str) or v.strip()):
                return v
    return None

def parse_first_valid_json(text: str, required_keys: List[str]) -> Optional[Dict[str, Any]]:
    for cand in find_json_objects(text):
        obj = _json_lenient(cand)
        if isinstance(obj, dict):
            tool_v = _pick_key(obj, "tool_choice")
            why_v  = _pick_key(obj, "why")
            if tool_v is not None or why_v is not None:
                return {"tool_choice": tool_v, "why": why_v}
    # Regex fallback
    m_tool = re.search(r'"?(?:t(?:ool)?(?:[_\s-]*choice)?)"?\s*[:=]\s*"?([A-Za-z _-]+)"?', text or "", flags=re.I)
    m_why  = re.search(r'"?(?:why|reason|rationale|justification|because|explanation)"?\s*[:=]\s*"([^"]+)"', text or "", flags=re.I)
    if m_tool or m_why:
        return {"tool_choice": (m_tool.group(1).strip() if m_tool else None),
                "why": (m_why.group(1).strip() if m_why else None)}
    return None

def _first_nonempty(seq):
    for x in seq:
        if isinstance(x, str) and x.strip(): return x
        if isinstance(x, (int, float)): return int(x)
        if isinstance(x, dict):
            for k in ("tool","tool_choice","name","value"):
                if k in x and x[k]: return x[k]
    return None

def coerce_tool_value(v: Any):
    if v is None: return None
    if isinstance(v, (int, float)): return int(v)
    if isinstance(v, str): return v.strip() or None
    if isinstance(v, list): return coerce_tool_value(_first_nonempty(v))
    if isinstance(v, dict): return coerce_tool_value(_first_nonempty([v]))
    try: return str(v).strip() or None
    except Exception: return None

def infer_tool_from_text(text: str) -> Optional[str]:
    if not text: return None
    t = text.lower()
    t_unders = re.sub(r"[\s\-]+", "_", t)
    t_spaces = re.sub(r"[_\-]+", " ", t)

    for tool in ALLOWED_TOOLS:
        tok = tool.lower()
        if tok in t_unders or tok in t_spaces or tok in t: return tool

    for tool in TOOL_ORDER:
        nm = tool.lower().replace("_", " ")
        if nm in t_spaces: return tool
    for tool, syns in TOOL_SYNONYMS.items():
        for s in syns:
            s_norm = s.lower().replace("-", " ").replace("_", " ")
            if s_norm in t_spaces: return tool

    m = re.search(r"\b([1-8])\b", t)
    if m: return TOOL_ORDER[int(m.group(1)) - 1]

    zh_map = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8}
    for ch, num in zh_map.items():
        if ch in text: return TOOL_ORDER[num-1]
    return None

def normalize_tool(value: Any) -> Optional[str]:
    val = coerce_tool_value(value)
    if isinstance(val, int):
        return TOOL_ORDER[val - 1] if 1 <= val <= 8 else None
    if not isinstance(val, str) or not val: return None
    key = re.sub(r"\s+", " ", val.strip().lower()).replace("-", "_")
    canon = TOOL_CANON.get(key, key)
    for t in ALLOWED_TOOLS:
        if canon == t.lower() or canon == t: return t
    return infer_tool_from_text(val)

def parse_prediction(text: str) -> Dict[str, Optional[str]]:
    obj = parse_first_valid_json(text or "", REQUIRED_KEYS) or {}
    tool_raw = obj.get("tool_choice")
    tool = normalize_tool(tool_raw) if tool_raw is not None else None
    if not tool:
        tool = infer_tool_from_text(text)

    why  = obj.get("why")
    if isinstance(why, (list, dict)): why = coerce_tool_value(why)
    why = (why or "").strip() if isinstance(why, str) else (str(why).strip() if why is not None else None)
    if tool and not why:
        why = DEFAULT_WHY.get(tool, "Selected based on the task’s described objective and visual context.")
    return {"tool_choice": tool, "why": why}

# --------- Bucketing & Collation ----------
_TEXT_KEYS = ("input_ids", "attention_mask")

def _tensor_signature(name: str, t: torch.Tensor) -> Tuple[str, Tuple[int, ...], torch.dtype]:
    return (name, tuple(t.shape), t.dtype)

def make_bucket_key(inputs: Dict[str, Any]) -> Tuple[Tuple[str, Tuple[int, ...], torch.dtype], ...]:
    sigs: List[Tuple[str, Tuple[int, ...], torch.dtype]] = []
    for k, v in inputs.items():
        if k in _TEXT_KEYS:  # text is padded; no need in bucket signature
            continue
        if isinstance(v, torch.Tensor):
            sigs.append(_tensor_signature(k, v))
    sigs.sort(key=lambda x: x[0])
    return tuple(sigs)

def _ensure_2d_ids(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 2 and t.shape[0] == 1:
        return t.squeeze(0)
    return t

def collate_mantis(inputs_list: List[Dict[str, Any]], tokenizer) -> Dict[str, Any]:
    if not inputs_list:
        raise ValueError("Empty inputs_list")

    text_pack = []
    for s in inputs_list:
        item: Dict[str, torch.Tensor] = {}
        for k in _TEXT_KEYS:
            if k in s:
                item[k] = _ensure_2d_ids(s[k])
        if "input_ids" not in item:
            raise ValueError("Missing input_ids in processed sample.")
        text_pack.append(item)
    text_pad = tokenizer.pad(text_pack, padding=True, return_tensors="pt")
    batch: Dict[str, Any] = dict(text_pad)

    first = inputs_list[0]
    for k, v in first.items():
        if k in _TEXT_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            tt_list = []
            for s in inputs_list:
                t = s[k]
                if not isinstance(t, torch.Tensor):
                    raise ValueError(f"Key {k} not tensor across samples.")
                tt_list.append(t)
            try:
                batch[k] = torch.cat(tt_list, dim=0) if v.ndim >= 1 else torch.stack(tt_list, dim=0)
            except Exception:
                batch[k] = torch.stack(tt_list, dim=0)
    return batch

def move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out

# ---------------- video/images ----------------
def load_images(base_dir: Path, rels: List[str]) -> List[Image.Image]:
    imgs = []
    for rel in rels:
        p = Path(rel)
        if not p.is_absolute(): p = base_dir / rel
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").copy())
    return imgs

def sample_video_frames(video_path: str, max_frames: int = 16) -> List[Image.Image]:
    if not HAVE_DECORD:
        raise RuntimeError("decord not installed. pip install decord")
    vr = VideoReader(video_path, ctx=decord_cpu(0))
    if len(vr) == 0: return []
    if max_frames >= len(vr):
        idxs = list(range(len(vr)))
    else:
        gap = len(vr) / max_frames
        idxs = [int(i * gap + gap / 2) for i in range(max_frames)]
    frames = vr.get_batch(idxs).asnumpy()
    return [Image.fromarray(f.astype("uint8")) for f in frames]

# ---------------- Idefics2 / Mantis helpers ----------------
def sanitize_out_dir_name(model_id: str) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").lower()
    return f"{base}_eval_responses"

def load_mantis(model_id: str, attn: str, torch_dtype, device_map="auto", debug: bool = False):
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(processor, "image_processor"):
            try:
                processor.image_processor.do_image_splitting = False
            except Exception:
                pass

        model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            device_map=device_map,
            attn_implementation=attn,
            torch_dtype=torch_dtype,
        ).eval()
        tokenizer = processor.tokenizer

        # Guard generation config: pad/eos if missing
        if getattr(processor.tokenizer, "pad_token_id", None) is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
        if getattr(model.generation_config, "pad_token_id", None) is None:
            model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
        if getattr(model.generation_config, "eos_token_id", None) is None:
            model.generation_config.eos_token_id = processor.tokenizer.eos_token_id

        return model, tokenizer, processor
    except Exception:
        if debug: traceback.print_exc()
        raise

def build_messages_for_mantis(instr_text: str, num_images: int, system_prompt: Optional[str] = None):
    content: List[Dict[str, Any]] = []
    for _ in range(max(0, num_images)):
        content.append({"type": "image"})
    if instr_text:
        content.append({"type": "text", "text": instr_text})

    msgs: List[Dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]})
    msgs.append({"role": "user", "content": content})
    return msgs

def apply_chat(processor, messages) -> str:
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    if isinstance(prompt, (list, tuple)):
        prompt = processor.tokenizer.decode(prompt, skip_special_tokens=False)
    return prompt

def prepare_inputs_for_item(
    base_dir: Path,
    sample: Dict[str, Any],
    instr_text: str,
    model, tokenizer, processor,
    video_max_frames: int,
) -> Dict[str, Any]:
    imgs_rel = sample.get("images") or sample.get("imgs") or []
    if not imgs_rel:
        for v in sample.values():
            if isinstance(v, list) and v and all(isinstance(x, str) and x.lower().endswith((".png",".jpg",".jpeg",".bmp",".webp")) for x in v):
                imgs_rel = v; break
    video_rel = sample.get("video")

    pil_images: List[Image.Image] = []
    if imgs_rel:
        pil_images = load_images(base_dir, imgs_rel)
    if video_rel:
        vpath = Path(video_rel)
        if not vpath.is_absolute(): vpath = base_dir / video_rel
        if HAVE_DECORD:
            pil_images = sample_video_frames(str(vpath), max_frames=video_max_frames)
        else:
            raise RuntimeError("Video provided but decord not installed. pip install decord")

    messages = build_messages_for_mantis(instr_text=instr_text, num_images=len(pil_images), system_prompt=SYSTEM_PROMPT)

    # Apply chat template
    try:
        prompt = apply_chat(processor, messages)
    except Exception:
        image_tokens = " ".join(["<image>"] * len(pil_images))
        prompt = f"User: {instr_text.strip()} {image_tokens}<end_of_utterance>\nAssistant:"

    # Prefill " {" for decoder-only (enc-dec handled at generate)
    is_encdec = bool(getattr(model.config, "is_encoder_decoder", False))
    if not is_encdec:
        prompt = prompt + " {"

    # Tokenize
    inputs = processor(text=prompt, images=pil_images or None, return_tensors="pt")
    bkey = make_bucket_key(inputs)
    return {"inputs": inputs, "bucket": bkey, "instr_text": instr_text}

# -------- decode helpers --------
def decode_completions(generated: torch.Tensor,
                       batch: Dict[str, torch.Tensor],
                       tokenizer,
                       is_encdec: bool,
                       debug: bool = False) -> List[str]:
    if is_encdec:
        try:
            return tokenizer.batch_decode(generated, skip_special_tokens=True)
        except Exception:
            return [tokenizer.decode(seq, skip_special_tokens=True) for seq in generated]
    else:
        attn = batch["attention_mask"]
        start_lens = attn.sum(dim=1).tolist()
        texts: List[str] = []
        for i, start in enumerate(start_lens):
            seq = generated[i]
            tail = seq[int(start):]
            txt = tokenizer.decode(tail, skip_special_tokens=True)
            if not txt.strip():
                txt_full = tokenizer.decode(seq, skip_special_tokens=True)
                if debug and txt_full.strip() and not txt.strip():
                    print("[debug] empty sliced decode; using full decode")
                txt = txt_full
            texts.append(txt)
        return texts

class StopOnJSONClose(StoppingCriteria):
    def __init__(self, close_id: int, start_pos: List[int]):
        self.close_id = int(close_id)
        self.start_pos = [int(x) for x in start_pos]
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for i in range(input_ids.size(0)):
            if (input_ids[i, self.start_pos[i]:] == self.close_id).any().item():
                return True
        return False

# ----- classification repair -----
def build_repair_messages(instr_text: str, num_images: int) -> List[Dict[str, Any]]:
    content = [{"type": "image"} for _ in range(max(0, num_images))]
    if instr_text:
        content.append({"type": "text", "text": instr_text})
    return [
        {"role": "system", "content": [{"type": "text", "text": REPAIR_SYSTEM}]},
        {"role": "user",   "content": content + [{"type": "text", "text": REPAIR_USER_SUFFIX}]},
    ]

def force_words_ids_for_tools(tokenizer) -> List[List[int]]:
    out = []
    for t in TOOL_ORDER:
        ids = tokenizer(t, add_special_tokens=False).input_ids
        if ids: out.append(ids)
    return out

def extract_tool_from_text(s: str) -> Optional[str]:
    if not s: return None
    s_norm = s.strip().splitlines()[0].strip()
    # exact match first
    for t in TOOL_ORDER:
        if s_norm == t: return t
    # substring / normalized
    for t in TOOL_ORDER:
        if t.lower() in s_norm.lower():
            return t
    return normalize_tool(s_norm)

def repair_classify_one(prep_inputs: Dict[str, Any], instr_text: str,
                        processor, tokenizer, model, device, is_encdec: bool) -> Optional[str]:
    # Count images from pixel_values if present
    num_images = 0
    if "pixel_values" in prep_inputs and isinstance(prep_inputs["pixel_values"], torch.Tensor):
        pv = prep_inputs["pixel_values"]
        num_images = int(pv.shape[1]) if pv.ndim == 5 else 1

    messages = build_repair_messages(instr_text, num_images)
    try:
        cls_prompt = apply_chat(processor, messages)
    except Exception:
        cls_prompt = f"[SYSTEM]\n{REPAIR_SYSTEM}\n[USER]\n{instr_text}\n{REPAIR_USER_SUFFIX}\nAssistant:"

    cls_tok = processor(text=cls_prompt, images=None, return_tensors="pt")
    request = {k: v for k, v in cls_tok.items()}
    if "pixel_values" in prep_inputs:
        request["pixel_values"] = prep_inputs["pixel_values"]
    request = move_to_device(request, device)

    gen_kwargs = dict(
        max_new_tokens=8,
        min_new_tokens=1,
        do_sample=False,
        num_beams=1,
        eos_token_id=None,
        force_words_ids=force_words_ids_for_tools(tokenizer),  # must include a tool string
    )

    with torch.inference_mode():
        out = model.generate(**request, **gen_kwargs)

    txt = tokenizer.decode(out[0], skip_special_tokens=True)
    tool = extract_tool_from_text(txt)
    return tool

# ----- deterministic NLL ranking (final backstop) -----
def build_rank_messages(instr_text: str, num_images: int) -> List[Dict[str, Any]]:
    # Same as repair, but we will compute loss per candidate label
    return build_repair_messages(instr_text, num_images)

def nll_for_label_encdec(enc_inputs: Dict[str, torch.Tensor],
                         label_ids: List[int],
                         model, device, tokenizer) -> float:
    # Append eos to labels for stable seq2seq loss
    eos = tokenizer.eos_token_id
    lab = list(label_ids)
    if eos is not None and (len(lab) == 0 or lab[-1] != eos):
        lab = lab + [eos]
    labels = torch.tensor([lab], device=device)
    with torch.inference_mode():
        out = model(**{k:v for k,v in enc_inputs.items()}, labels=labels)
        loss = float(out.loss.detach().cpu())
    return loss

def nll_for_label_dec(prompt_ids: List[int], label_ids: List[int],
                      model, device, tokenizer) -> float:
    # For decoder-only: compute loss only on label segment
    inp = prompt_ids + label_ids
    labels = [-100]*len(prompt_ids) + label_ids
    eos = tokenizer.eos_token_id
    if eos is not None:
        inp = inp + [eos]
        labels = labels + [eos]
    input_ids = torch.tensor([inp], device=device)
    labels_t = torch.tensor([labels], device=device)
    with torch.inference_mode():
        out = model(input_ids=input_ids, labels=labels_t)
        loss = float(out.loss.detach().cpu())
    return loss

def rank_tools_by_nll(prep_inputs: Dict[str, Any], instr_text: str,
                      processor, tokenizer, model, device, is_encdec: bool) -> str:
    # Rebuild a classification prompt using same images
    num_images = 0
    if "pixel_values" in prep_inputs and isinstance(prep_inputs["pixel_values"], torch.Tensor):
        pv = prep_inputs["pixel_values"]
        num_images = int(pv.shape[1]) if pv.ndim == 5 else 1

    messages = build_rank_messages(instr_text, num_images)
    prompt = apply_chat(processor, messages)
    enc = processor(text=prompt, images=None, return_tensors="pt")
    # Attach images if present
    if "pixel_values" in prep_inputs:
        enc["pixel_values"] = prep_inputs["pixel_values"]
    enc = move_to_device(enc, device)

    # Pre-tokenize prompt ids for decoder-only path
    prompt_ids = None
    if not is_encdec:
        prompt_ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids

    best_tool, best_loss = None, float("inf")
    for t in TOOL_ORDER:
        t_ids = tokenizer(t, add_special_tokens=False).input_ids
        if not t_ids:  # safety
            continue
        try:
            if is_encdec:
                loss = nll_for_label_encdec(enc, t_ids, model, device, tokenizer)
            else:
                loss = nll_for_label_dec(prompt_ids, t_ids, model, device, tokenizer)
        except Exception:
            # If any scoring fails, skip that label
            continue
        if loss < best_loss:
            best_loss, best_tool = loss, t
    return best_tool or "concept"  # absolutely no-null

# ---------------- DDP + IO ----------------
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

def _safe_load_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists(): return []
    try:
        with open(path, "r", encoding="utf-8") as f: data = json.load(f)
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
            if isinstance(rid, str): by_id[rid] = rec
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
    if seconds <= 0 or not (seconds < 10**9): return "00:00:00"
    h = int(seconds // 3600); m = int((seconds % 3600) // 60); s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _read_progress_files(progress_paths: List[Path]) -> Tuple[int, float]:
    total_done = 0; total_rate = 0.0
    for pp in progress_paths:
        if not pp.exists(): continue
        try:
            with open(pp, "r", encoding="utf-8") as f: obj = json.load(f)
            total_done += int(obj.get("done", 0)); total_rate += float(obj.get("ema_rate", 0.0))
        except Exception:
            continue
    return total_done, total_rate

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

# ---------------- main ----------------
def main():
    is_dist, rank, world_size, local_rank = init_dist()

    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".", help="Project root containing generated_data/ and raw_data/")
    ap.add_argument("--model", default="TIGER-Lab/Mantis-8B-Idefics2", help="HF repo or local path")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa","flash_attention_2"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16","fp16","fp32"])
    ap.add_argument("--tasks", default="auto", help="Task IDs, e.g. '1-4' or '1,3'; default=auto")
    ap.add_argument("--instructions", default="1,3,5", help="Instruction indices to evaluate, e.g. '1,3,5' or '2'")
    ap.add_argument("--max_samples", type=int, default=10_000)
    ap.add_argument("--out_dir_name", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--do_sample", action="store_true", help="Use sampling; default beams/greedy")
    ap.add_argument("--video_max_frames", type=int, default=16)
    ap.add_argument("--flush_every", type=int, default=8)
    ap.add_argument("--eta_every", type=float, default=10.0)
    ap.add_argument("--prefetch", type=int, default=4, help="Num CPU workers to pre-tokenize/+image preprocess ahead")
    ap.add_argument("--batch_size", type=int, default=4, help="GPU batch size per uniform-vision bucket")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", args.attn)
    torch.set_num_threads(max(1, os.cpu_count()//max(world_size, 1)//2))

    map_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = map_dtype[args.dtype]

    base_dir = Path(args.base_dir)
    gen_dir  = base_dir / "generated_data"
    out_root = base_dir / (args.out_dir_name or sanitize_out_dir_name(args.model))

    device_map = f"cuda:{local_rank}" if is_dist else "auto"
    print(f"[DDP] is_dist={is_dist} rank={rank} world_size={world_size} local_rank={local_rank}")
    print(f"Loading {args.model} (attn={args.attn}, dtype={args.dtype}) ...")

    model, tokenizer, processor = load_mantis(args.model, args.attn, torch_dtype, device_map=device_map, debug=args.debug)
    print("✓ Mantis-8B-Idefics2 loaded.")

    # ---- tasks & instruction indices
    tasks = parse_tasks_arg(args.tasks, gen_dir)
    if not tasks: raise SystemExit("No tasks found under generated_data/.")

    instr_ids: List[int] = []
    for tok in str(args.instructions).split(","):
        tok = tok.strip()
        if tok:
            k = int(tok)
            if not (1 <= k <= 5): raise SystemExit(f"Instruction index out of range: {k} (must be 1..5)")
            instr_ids.append(k)
    instr_ids = sorted(set(instr_ids))
    if rank == 0:
        print(f"Tasks: {tasks}")
        print(f"Evaluating instruction indices: {instr_ids}")

    # Map task -> file
    task_file_map: Dict[str, Path] = {}
    for p in gen_dir.glob("synthetic_data_task*.json"):
        m = re.search(r"(task\d+)", p.name, flags=re.I)
        if m and m.group(1).title() in tasks:
            task_file_map[m.group(1).title()] = p
    if not task_file_map:
        raise SystemExit("No matching synthetic_data_task*.json files for the requested tasks.")

    # Expected ids (for resume/ETA)
    overall_expected = 0
    per_task_expected: Dict[str, Set[str]] = {}
    for task in tasks:
        path = task_file_map.get(task);
        if not path or not path.exists(): continue
        with open(path, "r", encoding="utf-8") as f: dataset = json.load(f)
        sids: Set[str] = set()
        for sample in dataset[:args.max_samples]:
            base_id = sample.get("id") or "unknown_id"
            for k in instr_ids:
                instr_text = sample.get(f"instruction{k}") or sample.get("instruction") or sample.get("question") or ""
                if isinstance(instr_text, str) and instr_text.strip():
                    sids.add(f"{base_id}_{k}")
        per_task_expected[task] = sids
        overall_expected += len(sids)

    # Already done before start
    overall_done_start = 0
    for t in tasks:
        final = out_root / f"{t}.json"
        shards = [out_root / f"{t}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE","1"))))]
        overall_done_start += _count_done_for_task(per_task_expected.get(t, set()), final, shards)

    if rank == 0:
        print(f"Overall expected items: {overall_expected} | already done: {overall_done_start}")

    run_start_time = time.time()
    overall_done_baseline = overall_done_start

    for task in tasks:
        task_path = task_file_map.get(task)
        if not task_path or not task_path.exists():
            if rank == 0: print(f"⚠️  Missing file for {task}; skipping.")
            continue

        with open(task_path, "r", encoding="utf-8") as f: dataset = json.load(f)
        total = min(len(dataset), args.max_samples)
        if rank == 0: print(f"\n=== {task}: {total} planned (from {task_path.name}) ===")

        out_root.mkdir(parents=True, exist_ok=True)
        final_path = out_root / f"{task}.json"
        shard_paths = [out_root / f"{task}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE","1"))))]
        progress_paths = [out_root / f"{task}.rank{r}.progress.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE","1"))))]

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
            if rank == 0: print(f"✓ {task}: already complete ({expected_total}/{expected_total}). Skipping.")
            continue
        else:
            if rank == 0: print(f"{task}: resuming — {done_start}/{expected_total} done.")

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
        local_done = 0; ema_rate = 0.0; alpha = 0.30; last_eta_print = time.time()

        # ----------- Prefetch pool (CPU) -----------
        executor = ThreadPoolExecutor(max_workers=max(1, args.prefetch))
        futures: List[Future] = []

        def submit_item(sample, instr_text, rid):
            fut = executor.submit(
                prepare_inputs_for_item, base_dir, sample, instr_text, model, tokenizer, processor, args.video_max_frames
            )
            setattr(fut, "rid", rid)
            futures.append(fut)

        # Yield work
        def yield_work():
            for sample in dataset_slice:
                base_id = sample.get("id") or "unknown_id"
                for k in instr_ids:
                    rid = f"{base_id}_{k}"
                    if rid in seen_ids: continue
                    instr_text = sample.get(f"instruction{k}") or sample.get("instruction") or sample.get("question") or ""
                    if not isinstance(instr_text, str) or not instr_text.strip(): continue
                    yield sample, instr_text.strip(), rid

        work_iter = yield_work()
        in_flight = 0
        max_in_flight = max(1, args.prefetch * 2)

        # Prime prefetch queue
        try:
            while in_flight < max_in_flight:
                sample, instr_text, rid = next(work_iter)
                submit_item(sample, instr_text, rid)
                in_flight += 1
        except StopIteration:
            pass

        # Buckets: key -> list of (rid, prep)
        buckets: Dict[Tuple, List[Tuple[str, Dict[str, Any]]]] = {}

        remaining_target = len([1 for _ in expected_ids if _ not in global_seen])
        pbar = tqdm(total=remaining_target, desc=f"{task} [rank {rank}]", disable=(rank != 0))

        device = next(model.parameters()).device
        is_encdec = bool(getattr(model.config, "is_encoder_decoder", False))

        def try_run_batch_for_key(bkey: Tuple, force: bool = False):
            """Run a batch for this bucket if size >= batch_size or force (flush leftovers)."""
            nonlocal cache, seen_ids, local_done, ema_rate
            arr = buckets.get(bkey, [])
            if not arr: return
            if (not force) and len(arr) < args.batch_size:
                return

            # Take up to batch_size
            chunk = arr[:args.batch_size]
            del arr[:args.batch_size]
            if not arr:
                buckets.pop(bkey, None)
            else:
                buckets[bkey] = arr

            rids = [rid for rid, _ in chunk]
            preps = [prep for _, prep in chunk]
            inputs_list = [prep["inputs"] for prep in preps]

            # Collate -> device
            t0 = time.time()
            try:
                batch = collate_mantis(inputs_list, tokenizer)
                batch = move_to_device(batch, device)

                # ---- JSON-forced generation
                with torch.inference_mode():
                    gen_kwargs = dict(
                        max_new_tokens=int(args.max_new_tokens),
                        min_new_tokens=8,
                        eos_token_id=None,
                    )
                    if args.do_sample:
                        gen_kwargs.update(dict(
                            temperature=float(args.temperature),
                            top_p=float(args.top_p),
                            top_k=int(args.top_k),
                            do_sample=True
                        ))
                    else:
                        gen_kwargs.update(dict(num_beams=1))  # greedy = stable

                    if is_encdec:
                        dec_inp = tokenizer("{", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                        dec_inp = dec_inp.repeat(len(rids), 1)
                        gen_kwargs["decoder_input_ids"] = dec_inp

                    if is_encdec:
                        start_pos = [0] * len(rids)
                    else:
                        attn = batch["attention_mask"]
                        start_pos = [int(x) for x in attn.sum(dim=1).tolist()]
                    close_ids = tokenizer("}", add_special_tokens=False).input_ids
                    close_id = close_ids[0] if len(close_ids) == 1 else close_ids[-1]
                    stop_crit = StoppingCriteriaList([StopOnJSONClose(close_id, start_pos)])

                    generated = model.generate(**batch, stopping_criteria=stop_crit, **gen_kwargs)

                texts = decode_completions(generated, batch, tokenizer, is_encdec, debug=args.debug)

            except Exception as e:
                print(f"[warn] batch generate failed for bucket (size={len(inputs_list)}): {e}")
                if args.debug: traceback.print_exc()
                texts = []
                for rid, prep in zip(rids, preps):
                    try:
                        sb = collate_mantis([prep["inputs"]], tokenizer)
                        sb = move_to_device(sb, device)
                        with torch.inference_mode():
                            gen_kwargs = dict(
                                max_new_tokens=int(args.max_new_tokens),
                                min_new_tokens=8,
                                eos_token_id=None,
                                num_beams=1,
                            )
                            if is_encdec:
                                dec_inp = tokenizer("{", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                                gen = model.generate(**sb, decoder_input_ids=dec_inp, **gen_kwargs)
                            else:
                                gen = model.generate(**sb, **gen_kwargs)
                        txt = decode_completions(gen, sb, tokenizer, is_encdec, debug=args.debug)[0]
                        texts.append(txt)
                    except Exception as e2:
                        if args.debug: traceback.print_exc()
                        print(f"[error] single generation failed for {rid}: {e2}")
                        texts.append("")

            # Write results (+ repairs)
            dt = max(time.time() - t0, 1e-6)
            bsz = len(rids)
            for (rid, prep), txt in zip(zip(rids, preps), texts):
                obj = parse_prediction(txt)
                tool, why = obj.get("tool_choice"), obj.get("why")

                # Repair 1: micro classification
                if not tool:
                    try:
                        tool = repair_classify_one(
                            prep_inputs=prep["inputs"],
                            instr_text=prep.get("instr_text",""),
                            processor=processor,
                            tokenizer=tokenizer,
                            model=model,
                            device=device,
                            is_encdec=is_encdec
                        )
                    except Exception:
                        if args.debug: traceback.print_exc()

                # Repair 2 (final backstop): NLL ranking across all tools
                if not tool:
                    try:
                        tool = rank_tools_by_nll(
                            prep_inputs=prep["inputs"],
                            instr_text=prep.get("instr_text",""),
                            processor=processor,
                            tokenizer=tokenizer,
                            model=model,
                            device=device,
                            is_encdec=is_encdec
                        )
                    except Exception:
                        if args.debug: traceback.print_exc()
                        tool = "concept"  # absolute fallback

                # Finalize why
                if tool and (not why or not why.strip()):
                    why = DEFAULT_WHY.get(tool, "Selected based on the task’s described objective and visual context.")

                rec = {"id": rid, "model": args.model, "tool_choice": tool, "why": (why if why else None)}
                cache = _merge_into_list(cache, rec)
                seen_ids.add(rid)
                flush.dirty += 1  # type: ignore

            flush()
            local_done += bsz
            pbar.update(bsz)

            # ETA accounting
            inst_rate = bsz / dt
            ema_rate = inst_rate if ema_rate <= 0 else (alpha * inst_rate + (1 - alpha) * ema_rate)
            _atomic_write_json(progress_path, {"done": int(local_done), "ema_rate": float(ema_rate), "ts": time.time()})

        try:
            while futures:
                done_fut = next(as_completed(futures))
                futures.remove(done_fut)
                rid = getattr(done_fut, "rid", None)
                try:
                    prep = done_fut.result()
                except Exception as e:
                    if rank == 0:
                        print(f"[warn] {rid or '?'}: prefetch failed: {e}")
                        if args.debug: traceback.print_exc()
                    try:
                        sample, instr_text, new_rid = next(work_iter)
                        submit_item(sample, instr_text, new_rid)
                    except StopIteration:
                        pass
                    continue

                # Add to bucket
                bkey = prep["bucket"]
                buckets.setdefault(bkey, []).append((rid, prep))

                # Refill pipeline
                try:
                    sample, instr_text, new_rid = next(work_iter)
                    submit_item(sample, instr_text, new_rid)
                except StopIteration:
                    pass

                # If this bucket is ready, run a batch
                try_run_batch_for_key(bkey, force=False)

                # Rank-0 ETA print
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
                    print(f"[ETA][{task}] {task_done_now}/{expected_total} | rate={prog_rate:.2f} it/s | ETA={task_eta}"
                          + (f" (~{task_finish})" if task_finish else ""))

                    last_eta_print = time.time()

            # Flush any leftovers
            for bkey in list(buckets.keys()):
                while buckets.get(bkey):
                    try_run_batch_for_key(bkey, force=True)

        finally:
            executor.shutdown(wait=False)
            pbar.close()

        flush(force=True)
        barrier()

        if rank == 0:
            rank_paths = [out_root / f"{task}.rank{r}.json" for r in range(max(1, int(os.environ.get("WORLD_SIZE","1"))))]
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
        print(f"\n✅ Done. Results under: {out_root.resolve()}")
        print(f"Total elapsed: {_format_eta(elapsed)}")

if __name__ == "__main__":
    main()
