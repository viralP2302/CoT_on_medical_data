#!/usr/bin/env python3
"""
MedAgent tool-choice evaluator — InternVL2.5-only edition (fixed no-null logic).

Fixes:
- Pass 1 parsing does NOT fallback; forces a strict retry when uncertain.
- Relaxed JSON + regex extraction for tool/why (accepts 'tool', 'label', 'reason', 'rationale', etc.).
- Heuristic runs on reply with guard-echo lines removed (no 'concept' bias).
- Final fallback to 'concept' only after both passes fail.
"""

import argparse, json, os, re, tempfile, time, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np
import torch
from PIL import Image, ImageFile
from tqdm import tqdm

try:
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
except Exception as e:
    raise RuntimeError(
        "torchvision is required for InternVL2.5 preprocessing. "
        "Please `pip install torchvision>=0.15`."
    ) from e

from transformers import AutoModel, AutoTokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ------------ constants ------------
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
    "Registered_Diff": [
        "registered diff","registered difference","aligned difference","registered change",
        "配准差异","配准变化","注册差异"
    ],
    "Non_Registered_Diff": [
        "non registered diff","unregistered diff","misaligned difference","non-registered difference",
        "未配准差异","非配准差异"
    ],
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

Selection Criteria

Evaluate the spatial configuration, temporal sequence, modality type, and semantic objective to determine the appropriate tool.

Rules:
- "tool_choice" MUST be exactly one of:
  Registered_Diff, Non_Registered_Diff, multi_view, object_tracking, concept, patch, crossmodal, referring
- Do NOT output angle-bracket placeholders; replace with actual values.
- Output ONLY a single JSON object, no extra text.
""".strip()

# ------------ tolerant JSON parsing + relaxed extraction ------------

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s

def find_json_objects(text: str) -> List[str]:
    out, depth, start = [], 0, -1
    in_string, escape = False, False
    text = text or ""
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
    cand2 = re.sub(r",\s*([}\]])", r"\1", cand)
    try:
        return json.loads(cand2)
    except Exception:
        pass
    cand3 = re.sub(r"(?<!\\)'", '"', cand2)
    try:
        return json.loads(cand3)
    except Exception:
        return None

def parse_first_valid_json(text: str, required_keys: List[str]) -> Optional[Dict[str, Any]]:
    for cand in find_json_objects(text or ""):
        obj = _json_loads_lenient(cand)
        if isinstance(obj, dict):
            low = {k.lower(): k for k in obj.keys()}
            if all(k in low for k in [rk.lower() for rk in required_keys]):
                return {rk: obj.get(low.get(rk.lower())) for rk in required_keys}
    return None

# relaxed: accept alternate key names (tool/tool_choice/label/class) and (why/reason/rationale/explanation)
_TOOL_KEYS = ["tool_choice", "tool", "label", "class", "decision", "choice"]
_WHY_KEYS  = ["why", "reason", "rationale", "explanation", "because"]

def _parse_relaxed_json(text: str) -> Optional[Tuple[Optional[str], Optional[str]]]:
    for cand in find_json_objects(text or ""):
        obj = _json_loads_lenient(cand)
        if not isinstance(obj, dict):
            continue
        low = {k.lower(): k for k in obj.keys()}
        tool_val = None
        for k in _TOOL_KEYS:
            if k in low:
                tool_val = obj.get(low[k])
                break
        why_val = None
        for k in _WHY_KEYS:
            if k in low:
                why_val = obj.get(low[k])
                break
        if tool_val is not None or why_val is not None:
            return tool_val, why_val
    return None

_TOOL_NAME_SET = {t.lower() for t in ALLOWED_TOOLS}

def _normalize_tool_string(s: Any) -> Optional[str]:
    if s is None: return None
    if not isinstance(s, str): 
        s = str(s)
    key = s.strip().lower()
    key = key.replace("-", "_")
    key = re.sub(r"\s+", "_", key)
    # direct match (handles underscores)
    if key in {t.lower() for t in ALLOWED_TOOLS}:
        # map to canonical casing
        for t in ALLOWED_TOOLS:
            if key == t.lower():
                return t
    # canonical mapping table
    canon = TOOL_CANON.get(key, key)
    for t in ALLOWED_TOOLS:
        if canon == t or canon == t.lower():
            return t
    return None

def _strip_guard_echo(text: str) -> str:
    """Remove lines that look like our JSON guard to avoid heuristic bias."""
    if not text: return text
    lines = []
    for ln in (text.splitlines()):
        lnl = ln.lower()
        if "return only a single json object" in lnl: 
            continue
        if "one of:" in lnl:
            continue
        lines.append(ln)
    return "\n".join(lines)

def _regex_extract_pairs(text: str) -> Tuple[Optional[str], Optional[str]]:
    if not text: return None, None
    # try to extract tool near 'tool' keys
    m_tool = re.search(r'"?(?:tool[_\s]*choice|tool|label|class)"?\s*:\s*"?([A-Za-z _-]+)"?', text, flags=re.I)
    tool_raw = m_tool.group(1).strip() if m_tool else None
    m_why = re.search(r'"?(?:why|reason|rationale|explanation|because)"?\s*:\s*"([^"]+)"', text, flags=re.I)
    why_raw = m_why.group(1).strip() if m_why else None
    return tool_raw, why_raw

def _synonym_scan(text: str) -> Optional[str]:
    if not text: return None
    t = text.lower()
    for tool, syns in TOOL_SYNONYMS.items():
        for s in syns:
            if s.lower() in t:
                return tool
    # also allow exact tool names in free text (handles underscores)
    for tname in ALLOWED_TOOLS:
        if tname.lower() in t:
            return tname
    return None

def heuristic_tool_from_text(text: str) -> Optional[str]:
    if not text: return None
    t = _strip_guard_echo(text).lower()
    # synonyms or exact names
    hit = _synonym_scan(t)
    if hit: return hit
    # regex cues
    patterns = [
        (r"\b(registered|aligned)\b", "Registered_Diff"),
        (r"\b(non[-\s]?registered|unregistered|misaligned|shifted)\b", "Non_Registered_Diff"),
        (r"\b(multi[\s-]?view|different\s*views|view\s*matching)\b", "multi_view"),
        (r"\b(track|tracking|follow|temporal|sequence|frame\s*\d)\b", "object_tracking"),
        (r"\b(texture|pattern|morpholog|appearance)\b", "concept"),
        (r"\b(patch|crop|roi|region of interest|small region|local area)\b", "patch"),
        (r"\b(cross\s*modal|cross[-\s]?modal|modality|ct\s*to\s*mri|mri\s*to\s*ct)\b", "crossmodal"),
        (r"\b(refer|referring|phrase|point to|which area)\b", "referring"),
    ]
    for pat, tool in patterns:
        if re.search(pat, t): return tool
    return None

def _final_fallback() -> Tuple[str, str]:
    tool = "concept"
    return tool, DEFAULT_WHY[tool]

def parse_result_text_to_obj(text: str, allow_fallback: bool = True) -> Dict[str, Optional[str]]:
    # 1) Strict JSON with exact keys
    obj = parse_first_valid_json(text or "", REQUIRED_KEYS)
    if isinstance(obj, dict):
        tnorm = _normalize_tool_string(obj.get("tool_choice"))
        why = obj.get("why")
        if isinstance(why, (list, dict)): why = str(why)
        if tnorm and (why is None or why == ""):
            why = DEFAULT_WHY.get(tnorm)
        if tnorm and why:
            return {"tool_choice": tnorm, "why": why}

    # 2) Relaxed JSON (alternate key names)
    relaxed = _parse_relaxed_json(text or "")
    if relaxed:
        t_raw, why = relaxed
        tnorm = _normalize_tool_string(t_raw)
        if tnorm and (why is None or (isinstance(why, str) and not why.strip())):
            why = DEFAULT_WHY.get(tnorm)
        if tnorm:
            return {"tool_choice": tnorm, "why": (why or DEFAULT_WHY.get(tnorm))}

    # 3) Regex extraction from text
    t_raw, why = _regex_extract_pairs(text or "")
    tnorm = _normalize_tool_string(t_raw)
    if tnorm:
        return {"tool_choice": tnorm, "why": (why or DEFAULT_WHY.get(tnorm))}

    # 4) Heuristic (on guard-scrubbed text only)
    t_heur = heuristic_tool_from_text(text or "")
    if t_heur:
        if allow_fallback:
            return {"tool_choice": t_heur, "why": DEFAULT_WHY.get(t_heur)}
        else:
            return {"tool_choice": t_heur, "why": None}

    # 5) Final fallback
    if allow_fallback:
        t, w = _final_fallback()
        return {"tool_choice": t, "why": w}
    else:
        return {"tool_choice": None, "why": None}

# ------------ image tiling (official-style) ------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
INTERNVL_IMAGE_SIZE = 448
INTERNVL_MAX_TILES  = 12
INTERNVL_USE_THUMBNAIL = True

def build_transform(input_size=INTERNVL_IMAGE_SIZE):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def _find_closest_aspect_ratio(aspect_ratio: float, target_ratios: List[Tuple[int,int]], width: int, height: int, image_size: int) -> Tuple[int,int]:
    best_ratio_diff = float('inf'); best_ratio = (1, 1); area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff: best_ratio_diff, best_ratio = ratio_diff, ratio
        elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image: Image.Image, min_num=1, max_num=INTERNVL_MAX_TILES, image_size=INTERNVL_IMAGE_SIZE, use_thumbnail=INTERNVL_USE_THUMBNAIL) -> List[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / max(1, orig_height)
    target_ratios = sorted({(i, j)
                            for n in range(min_num, max_num + 1)
                            for i in range(1, n + 1)
                            for j in range(1, n + 1)
                            if i * j <= max_num and i * j >= min_num},
                           key=lambda x: x[0] * x[1])
    grid = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width, target_height = image_size * grid[0], image_size * grid[1]
    blocks = grid[0] * grid[1]
    resized_img = image.resize((target_width, target_height))
    processed = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        processed.append(resized_img.crop(box))
    if use_thumbnail and len(processed) != 1:
        processed.append(image.resize((image_size, image_size)))
    return processed

def tiles_to_pixel_values(tiles: List[Image.Image], tx: Optional[T.Compose] = None) -> torch.Tensor:
    tx = tx or build_transform(INTERNVL_IMAGE_SIZE)
    return torch.stack([tx(tile) for tile in tiles])

def prepare_pixel_values_for_images(pil_images: List[Image.Image],
                                    image_size: int = INTERNVL_IMAGE_SIZE,
                                    max_num: int = INTERNVL_MAX_TILES) -> Tuple[torch.Tensor, List[int]]:
    if not pil_images:
        return torch.empty(0, 3, image_size, image_size), []
    tx = build_transform(image_size)
    per_img_tensors, counts = [], []
    for img in pil_images:
        tiles = dynamic_preprocess(img, max_num=max_num, image_size=image_size, use_thumbnail=INTERNVL_USE_THUMBNAIL)
        tens = tiles_to_pixel_values(tiles, tx)
        per_img_tensors.append(tens)
        counts.append(int(tens.shape[0]))
    return torch.cat(per_img_tensors, dim=0), counts

def maybe_insert_image_tokens(instr: str, n_images: int) -> str:
    t = (instr or "").lower()
    if "<image>" in t or "image-1:" in t or "frame1:" in t:
        return instr
    if n_images <= 0:
        return instr
    if n_images == 1:
        return "<image>\n" + instr
    prefix = "".join([f"Image-{i+1}: <image>\n" for i in range(n_images)])
    return prefix + instr

# ------------ loader & chat ------------

def load_internvl_model(model_id: str, torch_dtype="auto", device_map="auto"):
    try:
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=(torch.bfloat16 if torch_dtype == "auto" else torch_dtype),
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
            device_map=device_map
        ).eval()
    except TypeError:
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=(torch.bfloat16 if torch_dtype == "auto" else torch_dtype),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=device_map
        ).eval()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    try:
        model.generation_config.max_length = None
    except Exception:
        pass
    return {"family": "internvl", "model": model, "tokenizer": tok}

_FORBIDDEN_GEN_KEYS = {
    "use_cache", "output_hidden_states", "return_dict",
    "pixel_values", "inputs_embeds", "input_ids", "attention_mask", "generation_config",
    "max_length", "min_length"
}

def _build_gen_dict(model: Any, max_new_tokens: int, temp: float = 0.0) -> dict:
    d = {}
    try:
        gc = getattr(model, "generation_config", None)
        if gc is not None and hasattr(gc, "to_dict"):
            d = gc.to_dict()
        elif gc is not None:
            for k in ("temperature","top_p","top_k","repetition_penalty",
                      "eos_token_id","pad_token_id","num_beams","length_penalty"):
                if hasattr(gc, k):
                    d[k] = getattr(gc, k)
    except Exception:
        pass
    d["do_sample"] = False if temp <= 0 else True
    d["temperature"] = max(0.0, float(temp))
    d["top_p"] = 1.0
    d["max_new_tokens"] = int(max_new_tokens)
    d.setdefault("repetition_penalty", 1.05)
    for k in list(d.keys()):
        if k in _FORBIDDEN_GEN_KEYS or d[k] is None:
            d.pop(k, None)
    return d

_JSON_GUARD = (
    "Return ONLY a single JSON object with keys exactly:\n"
    '{"tool_choice":"<one of: Registered_Diff | Non_Registered_Diff | multi_view | object_tracking | concept | patch | crossmodal | referring>",'
    '"why":"<one concise sentence>"}\n'
    "Begin with '{' and end with '}'. No extra text."
)

def _build_question(instr: str, n_images: int, strict: bool = False) -> str:
    prompt = instr.strip()
    if strict:
        prompt = f"{SYSTEM_PROMPT}\n\nInstruction:\n{instr.strip()}\n\n{_JSON_GUARD}"
    return maybe_insert_image_tokens(prompt, n_images=n_images)

def internvl_chat_once(model, tok, pil_images: List[Image.Image], instr: str, max_new_tokens: int, strict: bool = False) -> str:
    pixel_values, num_patches_list = prepare_pixel_values_for_images(pil_images)
    question = _build_question(instr, n_images=len(pil_images), strict=strict)
    gen_cfg = _build_gen_dict(model, max_new_tokens=max_new_tokens, temp=0.0)

    pv = None
    if pixel_values.numel():
        try:
            p = next(model.parameters())
            pv = pixel_values.to(device=p.device, dtype=p.dtype, non_blocking=True)
        except Exception:
            pv = pixel_values.to(device=getattr(model, 'device', 'cuda' if torch.cuda.is_available() else 'cpu'))

    kwargs_base = dict(
        tokenizer=tok,
        question=question,
        history=None,
        return_history=False,
    )
    if pv is not None:
        kwargs_base["pixel_values"] = pv
    if len(num_patches_list) > 1:
        kwargs_base["num_patches_list"] = num_patches_list

    trials = [
        dict(kwargs_base, generation_config=gen_cfg),
        dict(kwargs_base, gen_config=gen_cfg),
        dict(kwargs_base, max_new_tokens=max_new_tokens),
    ]
    last_err = None
    for call_kwargs in trials:
        try:
            res = model.chat(**call_kwargs)
            if isinstance(res, (tuple, list)) and len(res) >= 1:
                res = res[0]
            if isinstance(res, (list, dict)):
                return json.dumps(res, ensure_ascii=False)
            if isinstance(res, str):
                return res
        except Exception as e:
            last_err = e
            continue
    if last_err:
        print(f"[warn] InternVL chat() attempts failed; last error: {last_err}")
    return ""

def internvl_generate_batch(backend: Dict[str, Any],
                            items: List[Tuple[List[Image.Image], str]],
                            max_new_tokens: int,
                            debug: bool = False) -> List[Dict[str, Any]]:
    model, tok = backend["model"], backend["tokenizer"]
    out: List[Dict[str, Any]] = []
    for (pimgs, instr) in items:
        # Pass 1: parse without fallback to force retry if uncertain
        txt1 = internvl_chat_once(model, tok, pimgs, instr, max_new_tokens, strict=False)
        obj1 = parse_result_text_to_obj(txt1, allow_fallback=False)

        need_retry = (obj1.get("tool_choice") is None) or (obj1.get("why") is None) or (txt1.strip() == "")

        if need_retry:
            txt2 = internvl_chat_once(model, tok, pimgs, instr, max_new_tokens=min(128, max_new_tokens), strict=True)
            obj2 = parse_result_text_to_obj(txt2, allow_fallback=True)
            obj = obj2 if (obj2.get("tool_choice") is not None) else obj1
            if debug:
                print("[debug] pass1:", repr(txt1[:200]))
                print("[debug] pass2:", repr(txt2[:200]))
        else:
            # Pass 1 was confident enough (and not default-filled)
            obj = obj1

        # Ensure never-null at the very end (safety)
        if obj.get("tool_choice") is None or obj.get("why") is None:
            t, w = _final_fallback()
            obj = {"tool_choice": t, "why": w}

        if debug and (not txt1 or "tool_choice" not in (txt1.lower())):
            print("[debug] raw generation (p1):", repr(txt1[:200]))
        out.append({"tool_choice": obj.get("tool_choice"), "why": obj.get("why")})
    return out

# ------------ DDP + IO helpers (unchanged) ------------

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
    h = int(seconds // 3600); m = int((seconds % 3600) // 60); s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _read_progress_files(progress_paths: List[Path]) -> Tuple[int, float]:
    total_done = 0; total_rate = 0.0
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

# ------------ main (unchanged CLI) ------------

def main():
    is_dist, rank, world_size, local_rank = init_dist()

    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".", help="Project root containing generated_data/ and raw_data/")
    ap.add_argument("--model", required=True, help="HF repo or local path of the InternVL2.5 model (trust_remote_code used)")
    ap.add_argument("--dtype", default="auto", choices=["auto","bf16","fp16","fp32"])
    ap.add_argument("--tasks", default="auto", help="Task IDs, e.g. '1-4' or '1,3'; default=auto (scan generated_data)")
    ap.add_argument("--instructions", default="1,3,5", help="Instruction indices to evaluate, e.g. '1,3,5' or '2'")
    ap.add_argument("--max_samples", type=int, default=10_000, help="Cap per task (after file order)")
    ap.add_argument("--out_dir_name", default=None, help="Override output folder name")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4, help="Batch size for generation (outer loop)")
    ap.add_argument("--flush_every", type=int, default=8, help="Write to disk after this many new records")
    ap.add_argument("--debug_batch", action="store_true", help="Print batch shapes and bad outputs")
    ap.add_argument("--eta_every", type=float, default=10.0, help="Seconds between ETA prints (rank 0)")
    args = ap.parse_args()

    if "TRANSFORMERS_ATTENTION_IMPLEMENTATION" not in os.environ:
        os.environ["TRANSFORMERS_ATTENTION_IMPLEMENTATION"] = "sdpa" if torch.cuda.is_available() else "eager"

    base_dir = Path(args.base_dir)
    gen_dir  = base_dir / "generated_data"
    out_root = base_dir / (args.out_dir_name or sanitize_out_dir_name(args.model))

    map_dtype = {"auto":"auto","bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = map_dtype.get(args.dtype, "auto")

    device_map = f"cuda:{local_rank}" if is_dist else "auto"
    print(f"[DDP] is_dist={is_dist} rank={rank} world_size={world_size} local_rank={local_rank}")
    print(f"Loading InternVL2.5 model: {args.model} (dtype={args.dtype}) ...")
    backend = load_internvl_model(args.model, torch_dtype=torch_dtype, device_map=device_map)
    print(f"✓ Backend loaded. family={backend['family']}")

    tasks = parse_tasks_arg(args.tasks, gen_dir)
    if not tasks:
        raise SystemExit("No tasks found under generated_data/.")
    if rank == 0:
        print(f"Tasks: {tasks}")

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

    task_file_map: Dict[str, Path] = {}
    for p in gen_dir.glob("synthetic_data_task*.json"):
        m = re.search(r"(task\d+)", p.name, flags=re.I)
        if not m: continue
        task_name = m.group(1).title()
        if task_name in tasks:
            task_file_map[task_name] = p
    if not task_file_map:
        raise SystemExit("No matching synthetic_data_task*.json files for the requested tasks.")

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

        batch_items: List[Tuple[List[Image.Image], str, str, str]] = []

        def write_progress():
            payload = {"done": int(local_done), "ema_rate": float(ema_rate), "ts": time.time()}
            _atomic_write_json(progress_path, payload)

        def run_batch():
            nonlocal cache, batch_items, local_done, ema_rate
            if not batch_items:
                return
            t0 = time.time()
            gen_inputs = [(imgs, instr) for (imgs, instr, _, _) in batch_items]
            objs = internvl_generate_batch(backend=backend, items=gen_inputs, max_new_tokens=args.max_new_tokens, debug=args.debug_batch)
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
