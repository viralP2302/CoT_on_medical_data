#!/usr/bin/env python3
"""
MedAgent tool-choice evaluator — InternVL2-only (ROCm/NVIDIA)
DDP + per-sample chat + robust resume + ETA.

Attention selection (auto):
  1) flash_attention_2 (if available)
  2) sdpa
  3) eager
"""

import argparse, json, os, re, tempfile, time, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

# Bias toward SDPA if FA2 isn't available (Transformers will honor our per-model setting)
os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", "sdpa")

import torch
from PIL import Image, ImageFile
from tqdm import tqdm
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, GenerationConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True

REQUIRED_KEYS = ["tool_choice", "why"]
ALLOWED_TOOLS = {"Registered_Diff","Non_Registered_Diff","multi_view","object_tracking","concept","patch","crossmodal","referring"}
TOOL_ORDER = ["Registered_Diff","Non_Registered_Diff","multi_view","object_tracking","concept","patch","crossmodal","referring"]
TOOL_CANON = {
    "registered_diff":"Registered_Diff","registered-diff":"Registered_Diff",
    "non_registered_diff":"Non_Registered_Diff","non-registered-diff":"Non_Registered_Diff",
    "multi-view":"multi_view","multi view":"multi_view",
    "object tracking":"object_tracking","cross-modal":"crossmodal","cross modal":"crossmodal",
}
TOOL_SYNONYMS: Dict[str, List[str]] = {
    "Registered_Diff":["registered diff","registered difference","aligned difference","registered change","配准差异","配准变化","注册差异"],
    "Non_Registered_Diff":["non registered diff","unregistered diff","misaligned difference","non-registered difference","未配准差异","非配准差异"],
    "multi_view":["multi view","multi-view","multiview","多视图","多角度"],
    "object_tracking":["object tracking","tracking","track the object","目标跟踪","对象跟踪","跟踪"],
    "concept":["concept","morphology","texture","pattern","概念","形态","纹理","模式"],
    "patch":["patch","region","crop","local patch","局部","小块","补丁","区域"],
    "crossmodal":["crossmodal","cross-modal","cross modal","跨模态","跨域"],
    "referring":["referring","refer expression","referring expression","language referring","指代","指向","指代表达"],
}
DEFAULT_WHY = {
    "Registered_Diff":"Compares spatially aligned image pairs to detect changes.",
    "Non_Registered_Diff":"Handles differences when images are misaligned or acquired from different positions.",
    "multi_view":"Finds corresponding anatomy across different views or projections.",
    "object_tracking":"Tracks the same structure across a temporal sequence.",
    "concept":"Recognizes morphological or textural characteristics.",
    "patch":"Locates a specific local region within a larger image.",
    "crossmodal":"Aligns semantics between different imaging modalities.",
    "referring":"Grounds a text phrase to a specific region in the image.",
}

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s

def find_json_objects(text: str) -> List[str]:
    out, depth, start = [], 0, -1
    in_string, escape = False, False
    for i, ch in enumerate(text or ""):
        if in_string:
            if escape: escape = False
            elif ch == "\\": escape = True
            elif ch == '"':  in_string = False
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
    cand3 = re.sub(r'(?<!\\)\'', '"', cand2)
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
    m_tool = re.search(r'"?t(?:ool)?[_\s-]*choice"?\s*[:=]\s*"?([A-Za-z _-]+)"?', text or "", flags=re.I)
    tool = m_tool.group(1).strip() if m_tool else None
    m_why = re.search(r'"?why"?\s*[:=]\s*"([^"]+)"', text or "", flags=re.I)
    why = m_why.group(1).strip() if m_why else None
    if tool or why:
        return {"tool_choice": tool, "why": why}
    return None

def _first_nonempty(seq):
    for x in seq:
        if isinstance(x, str) and x.strip(): return x
        if isinstance(x, (int, float)): return x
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
    try:
        return str(v).strip() or None
    except Exception:
        return None

def infer_tool_from_text(text: str) -> Optional[str]:
    if not text: return None
    t = text.lower()
    for tool in TOOL_ORDER:
        if tool.lower().replace("_"," ") in t:
            return tool
    for tool, syns in TOOL_SYNONYMS.items():
        for s in syns:
            if s.lower() in t: return tool
    m = re.search(r"\b([1-8])\b", t)
    if m: return TOOL_ORDER[int(m.group(1)) - 1]
    zh_map = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":8}
    for ch, num in zh_map.items():
        if ch in text: return TOOL_ORDER[num-1]
    return None

def normalize_tool(value: Any) -> Optional[str]:
    val = coerce_tool_value(value)
    if isinstance(val, int):
        return TOOL_ORDER[val - 1] if 1 <= val <= 8 else None
    if not isinstance(val, str) or not val: return None
    key = val.lower().replace("-", "_")
    key = re.sub(r"\s+", " ", key)
    canon = TOOL_CANON.get(key, key)
    for t in ALLOWED_TOOLS:
        if canon == t or canon == t.lower(): return t
    return infer_tool_from_text(val)

def _parse_json_loose(text: str) -> Dict[str, Optional[str]]:
    obj = parse_first_valid_json(text or "", REQUIRED_KEYS) or {}
    tool = normalize_tool(obj.get("tool_choice"))
    why = obj.get("why")
    if isinstance(why, (list, dict)): why = coerce_tool_value(why)
    why = (why or "").strip() if isinstance(why, str) else (str(why).strip() if why is not None else None)
    if why == "": why = None
    if tool is None:
        tool = infer_tool_from_text(text)
        if tool and not why:
            why = DEFAULT_WHY.get(tool, "Selected based on the task’s described objective and visual context.")
    return {"tool_choice": tool, "why": why}

# --- InternVL2 image preprocessing ---
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def _build_transform(input_size: int = 448):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def _find_closest_aspect_ratio(aspect_ratio: float, target_ratios, width: int, height: int, image_size: int):
    best_ratio_diff, best_ratio = float('inf'), (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff, best_ratio = ratio_diff, ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def _dynamic_preprocess(image: Image.Image, *, min_num=1, max_num=12, image_size=448, use_thumbnail=True) -> List[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / max(orig_height, 1e-6)
    target_ratios = set((i, j) for n in range(min_num, max_num + 1)
                        for i in range(1, n + 1) for j in range(1, n + 1)
                        if i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width  = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    grid_w, grid_h = (target_width // image_size), (target_height // image_size)
    for i in range(blocks):
        box = ((i % grid_w) * image_size, (i // grid_w) * image_size, ((i % grid_w) + 1) * image_size, ((i // grid_w) + 1) * image_size)
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images

def _images_to_pixel_values(
    pil_images: List[Image.Image],
    *, image_size: int = 448, max_num_tiles_per_image: int = 12,
    device: torch.device, dtype: torch.dtype
) -> Tuple[Optional[torch.Tensor], Optional[List[int]]]:
    if not pil_images:
        return None, None
    transform = _build_transform(image_size)
    all_tiles: List[torch.Tensor] = []
    num_patches_list: List[int] = []
    for img in pil_images:
        tiles = _dynamic_preprocess(img, image_size=image_size, max_num=max_num_tiles_per_image, use_thumbnail=True)
        pv = [transform(tile) for tile in tiles]
        pv = torch.stack(pv)
        num_patches_list.append(pv.shape[0])
        all_tiles.append(pv)
    pixel_values = torch.cat(all_tiles, dim=0).to(dtype).to(device, non_blocking=True)
    return pixel_values, num_patches_list

def _ensure_image_tokens(instr: str, n_images: int) -> str:
    if n_images <= 0: return instr
    if "<image>" in instr: return instr
    if n_images == 1: return f"<image>\n{instr}"
    lines = [f"Image-{i+1}: <image>" for i in range(n_images)]
    return "\n".join(lines + [instr])

# --- Attention selection + loader ---
_SANITIZE_KEYS = {"use_cache","return_dict_in_generate","output_attentions","output_hidden_states","output_scores","max_length"}

def _build_gen_dict(model, max_new_tokens: int, do_sample: bool = False) -> dict:
    d = {}
    try:
        gc = getattr(model, "generation_config", None)
        if gc is not None and hasattr(gc, "to_dict"):
            d = gc.to_dict()
        elif gc is not None:
            for k in ("temperature","top_p","top_k","repetition_penalty","eos_token_id","pad_token_id","num_beams","length_penalty"):
                if hasattr(gc, k): d[k] = getattr(gc, k)
    except Exception:
        pass
    d["do_sample"] = bool(do_sample)
    d["max_new_tokens"] = int(max_new_tokens)
    for k in list(d.keys()):
        if k in _SANITIZE_KEYS or d[k] is None:
            d.pop(k, None)
    return d

def _build_gen_obj(model, max_new_tokens: int, do_sample: bool = False) -> GenerationConfig:
    base = getattr(model, "generation_config", None)
    try:
        if isinstance(base, GenerationConfig):
            data = base.to_dict() if hasattr(base, "to_dict") else dict(vars(base))
            for k in list(data.keys()):
                if k in _SANITIZE_KEYS: data.pop(k, None)
            gc = GenerationConfig(**data)
        else:
            gc = GenerationConfig()
    except Exception:
        gc = GenerationConfig()
    gc.do_sample = bool(do_sample)
    gc.max_new_tokens = int(max_new_tokens)
    try:
        if hasattr(gc, "max_length"):
            try: delattr(gc, "max_length")
            except Exception: gc.max_length = None
    except Exception:
        pass
    return gc

def _set_flash_flags(model, enabled: bool):
    for obj in (getattr(model, "config", None), model):
        if not obj: continue
        for attr in ("use_flash_attn","use_flash_attention","flash_attn"):
            if hasattr(obj, attr):
                try: setattr(obj, attr, bool(enabled))
                except Exception: pass

def _try_set_sdp_kernel_pref(enable_flash=True, enable_mem_efficient=True, enable_math=False):
    try:
        import torch.backends.cuda as sdp
        if hasattr(sdp, "sdp_kernel"):
            sdp.sdp_kernel(enable_flash=enable_flash, enable_mem_efficient=enable_mem_efficient, enable_math=enable_math)
    except Exception:
        pass

def _try_from_pretrained(model_id: str, **kwargs):
    from transformers import AutoModel
    return AutoModel.from_pretrained(model_id, **kwargs).eval()

def load_internvl2(model_id: str, torch_dtype="auto", device_map=None, attn_pref: str = "auto"):
    if torch_dtype == "auto":
        tdtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    elif torch_dtype == "bf16":
        tdtype = torch.bfloat16
    elif torch_dtype == "fp16":
        tdtype = torch.float16
    else:
        tdtype = torch.float32

    if attn_pref not in {"auto","fa2","sdpa","eager"}:
        attn_pref = "auto"

    # Load attempts in order
    order = []
    if attn_pref == "fa2":
        order = ["flash_attention_2","sdpa","eager"]
    elif attn_pref == "sdpa":
        order = ["sdpa","eager"]
    elif attn_pref == "eager":
        order = ["eager"]
    else:  # auto
        order = ["flash_attention_2","sdpa","eager"]

    base_kwargs = dict(trust_remote_code=True, torch_dtype=tdtype, low_cpu_mem_usage=True)
    if device_map is not None:
        base_kwargs["device_map"] = device_map

    last_err = None
    model = None
    used_impl = None

    for impl in order:
        try_kwargs = dict(base_kwargs)
        try_kwargs["attn_implementation"] = impl
        try:
            model = _try_from_pretrained(model_id, **try_kwargs)
            used_impl = impl
            print(f"[load] InternVL2: attn_implementation='{impl}'")
            break
        except TypeError as e:
            if "attn_implementation" in str(e):
                # old model code path without kw
                try_kwargs.pop("attn_implementation", None)
                try:
                    model = _try_from_pretrained(model_id, **try_kwargs)
                    used_impl = impl
                    print(f"[load] InternVL2: loaded (model ignored attn_implementation='{impl}')")
                    break
                except Exception as ee:
                    last_err = ee
            else:
                last_err = e
        except ValueError as e:
            last_err = e
        except Exception as e:
            last_err = e

    if model is None:
        raise RuntimeError(f"Failed to load InternVL2 model: {last_err}")

    # Set model flags and SDPA prefs consistent with chosen impl
    _set_flash_flags(model, enabled=(used_impl == "flash_attention_2"))
    if used_impl == "sdpa":
        _try_set_sdp_kernel_pref(enable_flash=True, enable_mem_efficient=True, enable_math=False)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    return model, tok, used_impl or "unknown"

def _internvl2_chat_one(
    model, tokenizer, pil_images: List[Image.Image], instr: str, *,
    max_new_tokens: int, image_size: int = 448, max_tiles_per_image: int = 12,
) -> str:
    device = next(model.parameters()).device
    dtype  = next(model.parameters()).dtype
    pixel_values, num_patches_list = _images_to_pixel_values(
        pil_images, image_size=image_size, max_num_tiles_per_image=max_tiles_per_image, device=device, dtype=dtype
    )
    if pixel_values is None:
        return ""
    question = _ensure_image_tokens(instr, len(pil_images))
    gen_dict = _build_gen_dict(model, max_new_tokens=max_new_tokens, do_sample=False)
    gen_obj  = _build_gen_obj(model, max_new_tokens=max_new_tokens, do_sample=False)

    trials = []
    if num_patches_list is not None and len(pil_images) > 1:
        trials += [
            lambda: model.chat(tokenizer, pixel_values, question, gen_dict, num_patches_list=num_patches_list),
            lambda: model.chat(tokenizer=tokenizer, pixel_values=pixel_values, question=question, generation_config=gen_dict, num_patches_list=num_patches_list),
            lambda: model.chat(tokenizer, pixel_values, question, None, num_patches_list=num_patches_list),
            lambda: model.chat(tokenizer, pixel_values, question, gen_obj, num_patches_list=num_patches_list),
        ]
    trials += [
        lambda: model.chat(tokenizer, pixel_values, question, gen_dict),
        lambda: model.chat(tokenizer=tokenizer, pixel_values=pixel_values, question=question, generation_config=gen_dict),
        lambda: model.chat(tokenizer, pixel_values, question, None),
        lambda: model.chat(tokenizer, pixel_values, question, gen_obj),
    ]

    last_err = None
    for fn in trials:
        try:
            res = fn()
            if isinstance(res, tuple) and len(res) >= 1: res = res[0]
            if isinstance(res, (list, dict)): return json.dumps(res, ensure_ascii=False)
            if isinstance(res, str): return res
        except Exception as e:
            last_err = e
            continue
    if last_err:
        print(f"[warn] InternVL2 chat() failed; last error: {last_err}")
    return ""

# --- DDP + IO ---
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

def shutdown_dist():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try: torch.distributed.barrier()
        except Exception: pass
        try: torch.distributed.destroy_process_group()
        except Exception: pass

def bcast_object(obj, src=0):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        import torch.distributed as dist
        obj_list = [obj]; dist.broadcast_object_list(obj_list, src=src); return obj_list[0]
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
        tmp.flush(); os.fsync(tmp.fileno()); tmppath = Path(tmp.name)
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
    if seconds <= 0 or not (seconds < 10**9): return "00:00:00"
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

def main():
    is_dist, rank, world_size, local_rank = init_dist()

    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="auto", choices=["auto","bf16","fp16","fp32"])
    ap.add_argument("--tasks", default="auto")
    ap.add_argument("--instructions", default="1,3,5")
    ap.add_argument("--max_samples", type=int, default=10_000)
    ap.add_argument("--out_dir_name", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--flush_every", type=int, default=8)
    ap.add_argument("--debug_batch", action="store_true")
    ap.add_argument("--eta_every", type=float, default=10.0)
    ap.add_argument("--image_size", type=int, default=448)
    ap.add_argument("--max_tiles_per_image", type=int, default=12)
    ap.add_argument("--attn", default="auto", choices=["auto","fa2","sdpa","eager"], help="preferred attention backend")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    gen_dir  = base_dir / "generated_data"
    out_root = base_dir / (args.out_dir_name or sanitize_out_dir_name(args.model))

    device_map = f"cuda:{local_rank}" if is_dist else None
    print(f"[DDP] is_dist={is_dist} rank={rank} world_size={world_size} local_rank={local_rank}")
    print(f"Loading InternVL2 model: {args.model} (dtype={args.dtype}) ...")
    model, tokenizer, used_impl = load_internvl2(args.model, torch_dtype=args.dtype, device_map=device_map, attn_pref=args.attn)
    print(f"✓ Loaded. dtype={next(model.parameters()).dtype} device={next(model.parameters()).device} attn_impl={used_impl}")

    tasks = parse_tasks_arg(args.tasks, gen_dir)
    if not tasks:
        print("No tasks found under generated_data/."); shutdown_dist(); raise SystemExit(1)
    if rank == 0: print(f"Tasks: {tasks}")

    instr_ids: List[int] = []
    for tok in str(args.instructions).split(","):
        tok = tok.strip()
        if not tok: continue
        k = int(tok)
        if not (1 <= k <= 5):
            print(f"Instruction index out of range: {k} (must be 1..5)"); shutdown_dist(); raise SystemExit(1)
        instr_ids.append(k)
    instr_ids = sorted(set(instr_ids))
    if rank == 0: print(f"Evaluating instruction indices: {instr_ids}")

    task_file_map: Dict[str, Path] = {}
    for p in gen_dir.glob("synthetic_data_task*.json"):
        m = re.search(r"(task\d+)", p.name, flags=re.I)
        if not m: continue
        task_name = m.group(1).title()
        if task_name in tasks: task_file_map[task_name] = p
    if not task_file_map:
        print("No matching synthetic_data_task*.json files for the requested tasks."); shutdown_dist(); raise SystemExit(1)

    overall_expected = 0
    per_task_expected: Dict[str, Set[str]] = {}
    for task in tasks:
        task_path = task_file_map.get(task)
        if not task_path or not task_path.exists(): continue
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
            if rank == 0: print(f"✓ {task}: already complete ({expected_total}/{expected_total}). Skipping.")
            continue
        else:
            if rank == 0: print(f"{task}: resuming — {done_start}/{expected_total} already done, {expected_total - done_start} to go.")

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

        batch_items: List[Tuple[List[Image.Image], str, str, str]] = []

        def write_progress():
            payload = {"done": int(local_done), "ema_rate": float(ema_rate), "ts": time.time()}
            _atomic_write_json(progress_path, payload)

        def run_batch():
            nonlocal cache, batch_items, local_done, ema_rate
            if not batch_items: return
            t0 = time.time()
            objs: List[Dict[str, Any]] = []
            for (imgs, instr, _, _) in batch_items:
                text = _internvl2_chat_one(
                    model, tokenizer, imgs, instr,
                    max_new_tokens=args.max_new_tokens,
                    image_size=args.image_size,
                    max_tiles_per_image=args.max_tiles_per_image,
                )
                objs.append(_parse_json_loose(text))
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
            flush(); write_progress(); batch_items = []

        pbar = tqdm(dataset_slice, desc=f"{task} [rank {rank}]", disable=(rank != 0))
        for sample in pbar:
            base_id = sample.get("id") or "unknown_id"
            imgs_rel = sample.get("images") or sample.get("imgs") or []
            if not imgs_rel:
                for v in sample.values():
                    if isinstance(v, list) and v and all(isinstance(x, str) and x.lower().endswith((".png",".jpg",".jpeg",".bmp",".webp")) for x in v):
                        imgs_rel = v; break
            if not imgs_rel: continue

            try:
                pil_images = load_images(base_dir, imgs_rel)
            except Exception as e:
                if rank == 0: print(f"[warn] {base_id}: could not load images: {e}")
                continue

            for k in instr_ids:
                rid = f"{base_id}_{k}"
                if rid in seen_ids: continue
                instr_text = sample.get(f"instruction{k}") or sample.get("instruction") or sample.get("question") or ""
                if not isinstance(instr_text, str) or not instr_text.strip(): continue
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

        run_batch(); flush(force=True); barrier()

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
    shutdown_dist()

if __name__ == "__main__":
    main()
