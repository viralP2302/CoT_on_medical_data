#!/usr/bin/env python3
"""
Fine-tune Qwen3-VL Vision-Language Model for Medical Image Analysis

This script fine-tunes Qwen3-VL or Qwen2.5-VL models on the MedSG-Bench dataset
for medical image analysis tasks. It supports:
- Full fine-tuning and LoRA (Parameter-Efficient Fine-Tuning)
- Distributed Data Parallel (DDP) training across multiple GPUs
- Training and validation with automatic evaluation
- Tool accuracy evaluation on test set
- Resume from checkpoints

The model learns to select appropriate analysis tools (e.g., Registered_Diff,
Non_Registered_Diff, multi_view, etc.) given medical imaging scenarios.

Usage:
    # Single GPU training with LoRA
    python finetune_medsg_qwen_vl.py --model-id Qwen/Qwen3-VL-3B-Instruct --lora

    # Multi-GPU training
    torchrun --nproc_per_node=4 finetune_medsg_qwen_vl.py --model-id Qwen/Qwen3-VL-3B-Instruct --lora

    # Evaluation only
    python finetune_medsg_qwen_vl.py --eval-only --load-path results/qwen_vl_medsg_trainval/best

Requirements:
    - PyTorch with CUDA support
    - transformers, peft, datasets packages
    - MedSG-Bench dataset downloaded (see download_dataset.py)
"""

from __future__ import annotations
import argparse, json, logging, math, os, random, re, time, tempfile, datetime, traceback, multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------- env hygiene / ROCm-friendly ----------
os.environ.setdefault("TRANSFORMERS_ATTENTION_IMPLEMENTATION", "sdpa")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# avoid fragile GPU collectives during eval/teardown on ROCm
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("NCCL_SHM_DISABLE", "1")
os.environ.setdefault("RCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import torch
import torch.distributed as dist
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import (
    AutoConfig, AutoProcessor, AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration,
    get_cosine_schedule_with_warmup, StoppingCriteria, StoppingCriteriaList
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

SYSTEM_PROMPT_TRAIN = "You are MedAgent. Given medical imaging instructions, respond with concise clinical reasoning that justifies the appropriate analytic approach."
SYSTEM_PROMPT_EVAL = (
    "MedAgent – Image Analysis Tool Classifier\n\n"
    "You are MedAgent. Given a medical imaging scenario, select the most appropriate analysis tool.\n\n"
    "Tools:\n"
    "1. Registered_Diff - Analyze change patterns in spatially aligned image pairs\n"
    "2. Non_Registered_Diff - Detect variations when images show positional displacement\n"
    "3. multi_view - Identify corresponding anatomy across imaging perspectives\n"
    "4. object_tracking - Monitor structures through sequential observations\n"
    "5. concept - Recognize morphological or textural characteristics\n"
    "6. patch - Locate specific segments within broader image contexts\n"
    "7. crossmodal - Align semantic information between imaging techniques\n"
    "8. referring - Associate linguistic descriptions with visual regions\n\n"
    "Output JSON only:\n"
    "{\"tool_choice\":\"<one_of_above>\",\"why\":\"<brief justification>\"}"
)

ALLOWED_TOOLS = {"Registered_Diff","Non_Registered_Diff","multi_view","object_tracking","concept","patch","crossmodal","referring"}
TOOL_ORDER = ["Registered_Diff","Non_Registered_Diff","multi_view","object_tracking","concept","patch","crossmodal","referring"]
TOOL_CANON = {
    "registered_diff":"Registered_Diff","registered-diff":"Registered_Diff","registered diff":"Registered_Diff",
    "non_registered_diff":"Non_Registered_Diff","non-registered-diff":"Non_Registered_Diff","non registered diff":"Non_Registered_Diff",
    "multi_view":"multi_view","multi-view":"multi_view","multi view":"multi_view",
    "object_tracking":"object_tracking","object tracking":"object_tracking",
    "crossmodal":"crossmodal","cross-modal":"crossmodal","cross modal":"crossmodal",
    "referring":"referring",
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
    "Registered_Diff":"Compares spatially aligned image pairs to detect changes.",
    "Non_Registered_Diff":"Handles differences when images are misaligned or acquired from different positions.",
    "multi_view":"Finds corresponding anatomy across different views.",
    "object_tracking":"Tracks the same structure across a sequence.",
    "concept":"Recognizes morphological or textural characteristics.",
    "patch":"Locates a specific local region.",
    "crossmodal":"Aligns semantics between different modalities.",
    "referring":"Grounds a text phrase to a visual region.",
}

# -------------------- DDP helpers --------------------
def dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()

def init_distributed(backend: Optional[str] = None) -> Tuple[int,int,int]:
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    rank = int(os.environ.get("RANK","0"))
    local_rank = int(os.environ.get("LOCAL_RANK","0"))
    world_size = int(os.environ.get("WORLD_SIZE","1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist_initialized() and world_size > 1:
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world_size

def barrier():
    if dist_initialized():
        dist.barrier()

def cleanup_distributed():
    if dist_initialized():
        try: dist.destroy_process_group()
        except Exception: pass

def setup_logging(rank: int):
    logging.basicConfig(level=(logging.INFO if rank==0 else logging.ERROR), format=f"[%(asctime)s] [rk{rank}] %(levelname)s: %(message)s")

def set_seed(seed: int, rank: int=0):
    s=seed+rank; random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# -------------------- Time/ETA helpers --------------------
def _format_eta(seconds: float) -> str:
    if seconds is None or not (seconds >= 0) or seconds > 10**9:
        return "00:00:00"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# -------------------- Data --------------------
@dataclass
class Record:
    """
    Data record for a single training/evaluation example.
    
    Attributes:
        id: Unique identifier for the example
        task: Task type (e.g., "Registered_Diff", "multi_view")
        images: List of image file paths (typically 2 images)
        instructions: List of instruction text variations
        reasoning: Model-generated reasoning for tool selection
    """
    id: str; task: str; images: List[Path]; instructions: List[str]; reasoning: str

def _resolve_img(root: Path, p: str) -> Path:
    cp = Path(p); return cp if cp.is_absolute() else (root / cp)

def _read_json_list(path: Path) -> List[dict]:
    try:
        with path.open("r", encoding="utf-8") as f: data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def _parse_batch_spec(spec: str) -> List[int]:
    out: List[int] = []
    for part in re.split(r"[,\s]+", str(spec).strip()):
        if not part: continue
        if "-" in part:
            a,b = map(int, part.split("-",1))
            out.extend(range(a, b+1) if a<=b else range(a, b-1, -1))
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out))

def _collect_jsons_for_batches(data_root: Path, batches: Sequence[int], tasks: Sequence[int]) -> List[Path]:
    paths: List[Path] = []
    for b in sorted(batches):
        bdir = data_root / f"batch{b}"
        for t in sorted(tasks):
            p = bdir / f"synthetic_data_task{t}.json"
            if p.exists(): paths.append(p)
    return paths

def _collect_jsons_flat(data_root: Path, tasks: Sequence[int]) -> List[Path]:
    paths: List[Path] = []
    for t in sorted(tasks):
        p = data_root / f"synthetic_data_task{t}.json"
        if p.exists(): paths.append(p)
    return paths

class MedSGBatchDataset(Dataset):
    """
    PyTorch Dataset for MedSG-Bench training data.
    
    Loads JSON files containing medical imaging examples with paired images,
    instructions, and reasoning. Supports per-task capping for quick evaluation.
    
    Args:
        data_paths: List of JSON file paths to load
        image_root: Root directory for resolving image paths
        instruction_keys: List of instruction field names to extract (e.g., ["instruction1", "instruction3"])
        max_samples: Maximum total samples to load (None = all)
        strict_images: If True, skip examples with missing images
        per_task_max: Maximum samples per task (None = no limit)
    
    The dataset expects JSON files with structure:
        {
            "id": "example_id",
            "task": "Registered_Diff",
            "images": ["path/to/image1.png", "path/to/image2.png"],
            "instruction1": "Compare these images...",
            "instruction3": "Analyze the differences...",
            "reasoning": "This task requires..."
        }
    """
    def __init__(self, data_paths: Sequence[Path], image_root: Path, instruction_keys: Sequence[str],
                 max_samples: Optional[int]=None, strict_images: bool=True, per_task_max: Optional[int]=None):
        self.image_root=image_root; self.instruction_keys=list(instruction_keys)
        self.max_samples=max_samples; self.strict_images=strict_images
        self.per_task_max=per_task_max
        self._records: List[Record]=[]
        self._load_files(list(data_paths))
    def _load_files(self, data_paths: List[Path]) -> None:
        kept=0
        per_task_counts: Dict[str,int] = {}
        for p in data_paths:
            # try to infer task group from filename (e.g., task1..task8)
            file_task = None
            m = re.search(r"(task\d+)", p.name, flags=re.I)
            if m: file_task = m.group(1).lower()
            for it in _read_json_list(p):
                rid = str(it.get("id","" )).strip()
                if not rid: continue
                reasoning = str(it.get("reasoning","" )).strip()
                if not reasoning: continue
                instrs=[]
                for k in self.instruction_keys:
                    v=str(it.get(k,"" )).strip()
                    if not v: instrs=[]; break
                    instrs.append(v)
                if not instrs: continue
                imgs = it.get("images",[])
                if not (isinstance(imgs,list) and len(imgs)>=2): continue
                ip=[_resolve_img(self.image_root,str(imgs[0])), _resolve_img(self.image_root,str(imgs[1]))]
                if self.strict_images and (not ip[0].exists() or not ip[1].exists()): continue
                # determine logical task key for per-task capping
                tkey = file_task or str(it.get("task","" )).strip().lower() or "unknown"
                if self.per_task_max is not None:
                    c = per_task_counts.get(tkey, 0)
                    if c >= self.per_task_max:
                        continue
                    per_task_counts[tkey] = c + 1
                self._records.append(Record(rid, str(it.get("task","")), ip, instrs, reasoning)); kept+=1
                if self.max_samples is not None and kept>=self.max_samples:
                    return
    def __len__(self)->int: return len(self._records)
    def __getitem__(self, idx:int)->Record: return self._records[idx]

# -------------------- Utils --------------------
def _ceil_to_multiple(x:int,m:int)->int: return ((x+m-1)//m)*m

def qwen_pad_multiple_28(img: Image.Image)->Image.Image:
    w,h=img.size; tw=_ceil_to_multiple(max(w,28),28); th=_ceil_to_multiple(max(h,28),28)
    if (tw,th)==(w,h): return img
    from PIL import ImageOps
    l=(tw-w)//2; t=(th-h)//2; r=tw-w-l; b=th-h-t
    return ImageOps.expand(img, border=(l,t,r,b), fill=0)

def get_dtype(args)->torch.dtype:
    if args.bf16 and torch.cuda.is_available(): return torch.bfloat16
    if args.fp16 and torch.cuda.is_available(): return torch.float16
    return torch.float32

def _load_processor(src: Path|str):
    try: return AutoProcessor.from_pretrained(src, trust_remote_code=True)
    except Exception: return None

def _load_qwen_cls(model_source: str):
    cfg = AutoConfig.from_pretrained(model_source, trust_remote_code=True); mt=getattr(cfg,"model_type",None)
    if mt=="qwen2_5_vl": return Qwen2_5_VLForConditionalGeneration
    if mt=="qwen3_vl": return Qwen3VLForConditionalGeneration
    raise ValueError(f"Unsupported model_type '{mt}' for: {model_source}")

def _load_model(model_src: str, dtype: torch.dtype):
    cls=_load_qwen_cls(model_src)
    return cls.from_pretrained(model_src, torch_dtype=(dtype if dtype!=torch.float32 else torch.float32), low_cpu_mem_usage=True, trust_remote_code=True)

def _load_model_with_optional_adapters(base_src: str, load_path: Optional[Path], dtype: torch.dtype):
    if load_path and load_path.exists():
        adapter_cfg = load_path / "adapter_config.json"
        if adapter_cfg.exists():
            base=_load_model(base_src,dtype)
            from peft import PeftModel
            model=PeftModel.from_pretrained(base,str(load_path))
            return model, f"{base_src}+adapters@{str(load_path)}", True
        model=_load_model(str(load_path),dtype); return model, str(load_path), False
    return _load_model(base_src,dtype), base_src, False

# -------------------- Train messages + pickle-safe collator --------------------
def build_messages_train(rec: Record) -> Tuple[List[dict], List[Image.Image]]:
    imgs=[]
    for p in rec.images:
        with Image.open(p) as im: imgs.append(im.convert("RGB"))
    instr_lines=[f"{k+1}. {txt}" for k,txt in enumerate(rec.instructions)]
    user_text=f"Task: {rec.task}\nInstructions:\n" + "\n".join(instr_lines)
    msgs_full=[{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT_TRAIN}]},
               {"role":"user","content":[{"type":"image","image":imgs[0]},{"type":"image","image":imgs[1]},{"type":"text","text":user_text}]},
               {"role":"assistant","content":[{"type":"text","text":rec.reasoning.strip()}]}]
    msgs_prompt=[{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT_TRAIN}]},
                 {"role":"user","content":[{"type":"image","image":imgs[0]},{"type":"image","image":imgs[1]},{"type":"text","text":user_text}]}]
    return [msgs_full,msgs_prompt], imgs

class TrainCollator:
    def __init__(self, processor, pad_token_id: int, qwen_safe: bool):
        self.processor = processor
        self.pad_token_id = pad_token_id
        self.qwen_safe = qwen_safe
    def __call__(self, batch: List[Record]) -> Dict[str, torch.Tensor]:
        full_texts, prompt_texts, images_nested = [], [], []
        for rec in batch:
            (msgs_full,msgs_prompt), imgs = build_messages_train(rec)
            if self.qwen_safe: imgs=[qwen_pad_multiple_28(im) for im in imgs]
            images_nested.append(imgs)
            full_texts.append(self.processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False))
            prompt_texts.append(self.processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True))
        full_inputs=self.processor(text=full_texts, images=images_nested, padding=True, return_tensors="pt")
        prompt_inputs=self.processor(text=prompt_texts, images=images_nested, padding=True, return_tensors="pt")
        input_ids=full_inputs["input_ids"]; labels=input_ids.clone()
        labels[labels==self.pad_token_id]=-100
        if "attention_mask" in prompt_inputs:
            prompt_lens=prompt_inputs["attention_mask"].sum(-1).tolist()
        else:
            prompt_lens=[int(prompt_inputs["input_ids"].shape[1])]*prompt_inputs["input_ids"].shape[0]
        for i,pl in enumerate(prompt_lens): labels[i,:pl]=-100
        full_inputs["labels"]=labels
        return full_inputs

def _make_loader(dataset: Optional[Dataset], processor, tokenizer, qwen_safe: bool,
                 batch_size: int, num_workers: int, world_size: int, rank: int,
                 seed: int, shuffle: bool) -> Optional[DataLoader]:
    if dataset is None: return None
    pad_id = (tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None
              else getattr(tokenizer, "eos_token_id", None))
    if pad_id is None:
        raise RuntimeError("Tokenizer must have pad_token_id or eos_token_id")
    collate_fn = TrainCollator(processor, pad_id, qwen_safe)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=shuffle, drop_last=False, seed=seed) if dist_initialized() else None
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=(sampler is None and shuffle),
                      sampler=sampler,
                      num_workers=num_workers,
                      pin_memory=True,
                      collate_fn=collate_fn,
                      drop_last=False,
                      persistent_workers=False)

# -------------------- Loss eval --------------------
@torch.no_grad()
def evaluate_lm_loss(model, dataloader, device, dtype, world_size: int) -> float:
    if dataloader is None or len(dataloader)==0: return float("nan")
    was_training=model.training; model.eval()
    autocast=((device.type=="cuda") and (dtype in {torch.float16, torch.bfloat16}))
    loss_sum=torch.zeros(1,device=device); count_sum=torch.zeros(1,device=device)
    for batch in dataloader:
        batch={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        with torch.amp.autocast(device_type=("cuda" if device.type=="cuda" else "cpu"), dtype=(dtype if autocast else None), enabled=autocast):
            outputs=model(**batch); loss=outputs.loss
        bsz=batch["input_ids"].size(0); loss_sum+=loss.detach()*bsz; count_sum+=bsz
    if dist_initialized():
        dist.all_reduce(loss_sum,op=dist.ReduceOp.SUM); dist.all_reduce(count_sum,op=dist.ReduceOp.SUM)
    if was_training: model.train()
    return (loss_sum/torch.clamp_min(count_sum,1)).item()

# -------------------- JSON parsing / generation helpers --------------------
REQUIRED_KEYS = ["tool_choice","why"]

def _strip_code_fences(s: str)->str:
    s=s.strip()
    if s.startswith("```"):
        s=re.sub(r"^```(?:json|JSON|javascript|js|py|python)?\s*","",s); s=re.sub(r"\s*```$","",s)
    return s

def _find_json_objects(text: str)->List[str]:
    out=[]; depth=0; start=-1; in_string=False; esc=False
    for i,ch in enumerate(text):
        if in_string:
            if esc: esc=False
            elif ch=="\\": esc=True
            elif ch=='"': in_string=False
        else:
            if ch=='"': in_string=True
            elif ch=="{":
                if depth==0: start=i
                depth+=1
            elif ch=="}":
                if depth>0:
                    depth-=1
                    if depth==0 and start!=-1:
                        out.append(text[start:i+1]); start=-1
    return out

def _json_loads_lenient(cand: str)->Optional[dict]:
    c=_strip_code_fences(cand).strip()
    try: return json.loads(c)
    except Exception: pass
    c2=re.sub(r",\s*([}\]])",r"\1",c)
    try: return json.loads(c2)
    except Exception: pass
    c3=re.sub(r"(?<!\\)'","\"",c2)
    try: return json.loads(c3)
    except Exception: return None

def parse_first_valid_json(text: str, required: List[str])->Optional[Dict[str,Any]]:
    for cand in _find_json_objects(text):
        obj=_json_loads_lenient(cand)
        if isinstance(obj,dict):
            low={k.lower():k for k in obj.keys()}
            if all(k in low for k in [r.lower() for r in required]):
                return {r: obj.get(low[r.lower()]) for r in required}
    tool=None; m=re.search(r'"?t(?:ool)?[_\s-]*choice"?\s*[:=]\s*"?([A-Za-z _-]+)"?', text, flags=re.I)
    if m: tool=m.group(1).strip()
    m2=re.search(r'"?why"?\s*[:=]\s*"([^"]+)"', text, flags=re.I)
    why=m2.group(1).strip() if m2 else None
    if tool or why: return {"tool_choice": tool, "why": why}
    return None

def _first_nonempty(seq):
    for x in seq:
        if isinstance(x,str) and x.strip(): return x
        if isinstance(x,(int,float)): return x
        if isinstance(x,dict):
            for k in ("tool","tool_choice","name","value"):
                if k in x and x[k]: return x[k]
    return None

def coerce_tool_value(v: Any):
    if v is None: return None
    if isinstance(v,(int,float)): return int(v)
    if isinstance(v,str): s=v.strip(); return s if s else None
    if isinstance(v,list): return coerce_tool_value(_first_nonempty(v))
    if isinstance(v,dict): return coerce_tool_value(_first_nonempty([v]))
    try: return str(v).strip() or None
    except Exception: return None

def infer_tool_from_text(text: str)->Optional[str]:
    if not text: return None
    t=text.lower()
    for tool in TOOL_ORDER:
        nm=tool.lower().replace("_"," ")
        if nm in t: return tool
    for tool,syns in TOOL_SYNONYMS.items():
        for s in syns:
            if s.lower() in t: return tool
    m=re.search(r"\b([1-8])\b",t)
    if m: return TOOL_ORDER[int(m.group(1))-1]
    zh={"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8}
    for ch,num in zh.items():
        if ch in text: return TOOL_ORDER[num-1]
    return None

def normalize_tool(v: Any)->Optional[str]:
    val=coerce_tool_value(v)
    if isinstance(val,int): return TOOL_ORDER[val-1] if 1<=val<=8 else None
    if not isinstance(val,str) or not val: return None
    key=val.strip().lower().replace("-","_")
    key=re.sub(r"\s+"," ",key)
    canon=TOOL_CANON.get(key, key).replace(" ","_")
    for t in ALLOWED_TOOLS:
        if canon==t or canon==t.lower(): return t
    return infer_tool_from_text(val)

class _Decoder:
    def __init__(self, tok, processor): self.tok=tok; self.processor=processor
    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids,torch.Tensor): ids=ids.tolist()
        if self.tok is not None and hasattr(self.tok,"decode"):
            return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)
        if hasattr(self.processor,"decode"):
            return self.processor.decode(ids, skip_special_tokens=skip_special_tokens)
        if hasattr(self.processor,"batch_decode"):
            return self.processor.batch_decode([ids], skip_special_tokens=skip_special_tokens)[0]
        raise RuntimeError("No decoder")

class JsonWithKeysStopping(StoppingCriteria):
    def __init__(self, decoder:_Decoder, prompt_lens: List[int], required_keys: List[str]):
        super().__init__(); self.decoder=decoder; self.prompt_lens=prompt_lens; self.req=[k.lower() for k in required_keys]; self.done=[False]*len(prompt_lens)
    def _has(self,text:str)->bool:
        obj=parse_first_valid_json(text, REQUIRED_KEYS)
        if not obj: return False
        tool=normalize_tool(obj.get("tool_choice")); why=obj.get("why")
        if isinstance(why,(list,dict)): why=coerce_tool_value(why)
        return (tool is not None) and (isinstance(why,str) and why.strip()!="")
    def __call__(self, input_ids, scores, **kwargs):
        all_done=True; bsz=input_ids.shape[0]
        for i in range(bsz):
            if self.done[i]: continue
            gen_ids=input_ids[i, self.prompt_lens[i]:]
            if gen_ids.numel()==0: all_done=False; continue
            text=self.decoder.decode(gen_ids, skip_special_tokens=True)
            if self._has(text): self.done[i]=True
            else: all_done=False
        return all_done

def _ensure_tok_and_pad(processor, model):
    tok=getattr(processor,"tokenizer",None) or getattr(processor,"text_tokenizer",None)
    if tok is None:
        try:
            from transformers import AutoTokenizer
            name=getattr(getattr(model,"config",None),"_name_or_path",None) or getattr(model,"name_or_path",None)
            tok=AutoTokenizer.from_pretrained(name or "", trust_remote_code=True, use_fast=False)
        except Exception: tok=None
    pad_id=None
    for src in (tok, getattr(model,"generation_config",None), getattr(model,"config",None)):
        if src is None: continue
        pid=getattr(src,"pad_token_id",None)
        if pid is not None: pad_id=pid; break
    if pad_id is None:
        for src in (tok, getattr(model,"generation_config",None), getattr(model,"config",None)):
            if src is None: continue
            eid=getattr(src,"eos_token_id",None)
            if eid is not None: pad_id=eid; break
    return tok, pad_id

@torch.no_grad()
def qwen_generate_batch(model, processor, items: List[Tuple[List[Image.Image], str]], max_new_tokens: int, qwen_safe: bool=False) -> List[Dict[str, Any]]:
    batch_msgs=[]; images_nested=[]
    for (imgs, instr) in items:
        if qwen_safe: imgs=[qwen_pad_multiple_28(im) for im in imgs]
        user=[{"type":"image","image":imgs[0]},{"type":"image","image":imgs[1]},{"type":"text","text":instr}]
        batch_msgs.append([{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT_EVAL}]},
                           {"role":"user","content":user}])
        images_nested.append(imgs)
    try: texts=processor.apply_chat_template(batch_msgs, add_generation_prompt=True, tokenize=False)
    except Exception: texts=[f"<|system|>\n{SYSTEM_PROMPT_EVAL}\n<|end|>\n<|user|>\n{instr}\n<|end|>\n<|assistant|>\n" for _,instr in items]
    texts=[t+"{" for t in texts]
    enc=processor(text=texts, images=[imgs for imgs,_ in items], return_tensors="pt", padding=True)
    device=next(model.parameters()).device
    enc={k:(v.to(device) if hasattr(v,"to") else v) for k,v in enc.items()}
    tok, pad_id=_ensure_tok_and_pad(processor, model)
    input_ids=enc["input_ids"]
    if "attention_mask" in enc: prompt_lens=enc["attention_mask"].sum(-1).tolist()
    else: prompt_lens=[input_ids.shape[1]]*input_ids.shape[0]
    stopper=StoppingCriteriaList([JsonWithKeysStopping(_Decoder(tok,processor), prompt_lens, REQUIRED_KEYS)])
    out=model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=None,
                       pad_token_id=pad_id, stopping_criteria=stopper, use_cache=True, repetition_penalty=1.05)
    res=[]
    for i, (_imgs, instr) in enumerate(items):
        gen_ids=out[i, prompt_lens[i]:]
        txt=tok.decode(gen_ids.tolist(), skip_special_tokens=False) if tok else ""
        obj=parse_first_valid_json(txt, REQUIRED_KEYS) or {}
        tool=normalize_tool(obj.get("tool_choice"))
        why=obj.get("why")
        if isinstance(why,(list,dict)): why=coerce_tool_value(why)
        why=(why or "").strip() if isinstance(why,str) else (str(why).strip() if why is not None else None)
        if not tool: tool=infer_tool_from_text(txt) or infer_tool_from_text(instr)
        if (why is None or why=="") and tool: why=DEFAULT_WHY.get(tool, "Selected based on task objective and image context.")
        res.append({"tool_choice": tool, "why": why})
    return res

# -------------------- Tool accuracy (DDP-aware) with ETA --------------------
def _safe_load_list(path: Path)->List[Dict[str,Any]]:
    if not path.exists(): return []
    try:
        with open(path,"r",encoding="utf-8") as f: d=json.load(f)
        return d if isinstance(d,list) else []
    except Exception: return []

def _atomic_write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=str(path.parent), encoding="utf-8") as tmp:
        json.dump(payload,tmp,ensure_ascii=False,indent=2); tmp.flush(); os.fsync(tmp.fileno()); tmpp=Path(tmp.name)
    os.replace(tmpp, path)

def _merge_files(final_path: Path, shards: List[Path]):
    by_id={}
    for rp in [p for p in shards if p.exists()]:
        for rec in _safe_load_list(rp):
            rid=rec.get("id")
            if isinstance(rid,str): by_id[rid]=rec
    if final_path.exists():
        for rec in _safe_load_list(final_path):
            rid=rec.get("id")
            if isinstance(rid,str): by_id[rid]=rec
    _atomic_write_json(final_path, list(by_id.values()))
    for rp in shards:
        try:
            if rp.exists(): rp.unlink()
        except Exception: pass

def _canon_tool(s: str)->str:
    k=(s or "").strip().lower().replace("-","_").replace(" ","_")
    return TOOL_CANON.get(k,k).replace(" ","_")

def _task_name_from_path(p: Path)->str:
    m=re.search(r"(task\d+)", p.name, flags=re.I)
    return (m.group(1).title() if m else p.stem.title())

def _load_images(base_dir: Path, rels: List[str])->List[Image.Image]:
    imgs=[]
    for rel in rels:
        p=Path(rel)
        if not p.is_absolute(): p=base_dir/rel
        with Image.open(p) as im: imgs.append(im.convert("RGB").copy())
    return imgs

# NEW: read progress files (for cross-rank ETA aggregation)
def _read_progress_files(progress_paths: List[Path]) -> Tuple[int, float]:
    total_done = 0
    total_rate = 0.0
    for pp in progress_paths:
        if not pp.exists():
            continue
        try:
            with open(pp, "r", encoding="utf-8") as f:
                obj = json.load(f)
            total_done += int(obj.get("done", 0))
            total_rate += float(obj.get("ema_rate", 0.0))
        except Exception:
            continue
    return total_done, total_rate


def eval_tool_accuracy_qwen(model, processor, test_root: Path, image_root: Path, tasks: List[int],
                            instr_indices: List[int], out_dir: Path, batch_size: int, max_new_tokens: int,
                            qwen_safe_images: bool, rank: int, world_size: int, log_prefix: str, wandb_run=None,
                            eta_every: float = 10.0, max_samples_per_task: Optional[int] = None):
    device=next(model.parameters()).device
    model.eval()
    task_files=[]
    for t in tasks:
        p=test_root/f"synthetic_data_task{t}.json"
        if p.exists(): task_files.append(p)
    if not task_files:
        if rank==0: logging.warning("No test files for tasks %s", tasks)
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)

    all_task_acc={}
    for tf in task_files:
        task_name=_task_name_from_path(tf)
        with open(tf,"r",encoding="utf-8") as f: data=json.load(f)
        items=[]
        selected = 0
        for ex in data:
            if max_samples_per_task is not None and selected >= max_samples_per_task:
                break
            base_id=ex.get("id") or ""
            imgs=ex.get("images") or ex.get("imgs") or []
            if not base_id or not imgs: continue
            itxts=[]
            for k in instr_indices:
                itxt=ex.get(f"instruction{k}") or ex.get("instruction") or ex.get("question") or ""
                if isinstance(itxt,str) and itxt.strip():
                    itxts.append(itxt.strip())
            if not itxts:
                continue
            # push all selected instruction variants for this base example
            for itxt in itxts:
                items.append((base_id, None, imgs, itxt, ex.get("task","")))
            selected += 1
        total_expected=len(items)
        if rank==0 and max_samples_per_task is not None:
            logging.info("[%s] quick-eval cap: %d base examples → %d eval prompts (|instr|=%d)",
                         task_name, min(max_samples_per_task, len(data)), total_expected, len(instr_indices))
        # shard by rank
        items_rank=items[rank::world_size] if world_size>1 else items
        pred_path_rank=out_dir/f"{task_name}.rank{rank}.json"
        cache=_safe_load_list(pred_path_rank); seen=set(r.get("id") for r in cache if isinstance(r.get("id"),str))
        progress_path = out_dir / f"{task_name}.rank{rank}.progress.json"
        # reset progress file
        try:
            if progress_path.exists(): progress_path.unlink()
        except Exception:
            pass

        def write_progress(done:int, ema_rate:float):
            payload = {"done": int(done), "ema_rate": float(ema_rate), "ts": time.time()}
            _atomic_write_json(progress_path, payload)

        batch=[]; done=0; ema_rate=0.0; alpha=0.30; last_eta_print=time.time()
        for base_id,_,imgs_rel,instr,_ in items_rank:
            rid=f"{base_id}_{abs(hash(instr))%10**6}"  # unique per base+instr
            if rid in seen: continue
            try:
                pil=_load_images(image_root, imgs_rel)
            except Exception as e:
                if rank==0: logging.warning("[%s] skip %s: %s", task_name, rid, e); continue
            batch.append((pil, instr, rid))
            if len(batch)>=batch_size:
                t0=time.time()
                gen_inputs=[(imgs, instr) for (imgs,instr,_) in batch]
                objs=qwen_generate_batch(model, processor, gen_inputs, max_new_tokens, qwen_safe=qwen_safe_images)
                for (_,_,rid),obj in zip(batch,objs):
                    cache.append({"id":rid,"model":getattr(model,"name_or_path",None) or "model","tool_choice":obj.get("tool_choice"),"why":obj.get("why")})
                _atomic_write_json(pred_path_rank, cache); seen.update([rid for *_,rid in batch]); done+=len(batch); batch=[]
                dt=max(time.time()-t0, 1e-6)
                inst_rate = (len(gen_inputs)/dt)
                ema_rate = inst_rate if ema_rate<=0 else (alpha*inst_rate + (1.0-alpha)*ema_rate)
                write_progress(done, ema_rate)

                # Rank-0 ETA aggregation across progress files
                if rank==0 and (time.time()-last_eta_print) >= eta_every:
                    shard_paths=[out_dir/f"{task_name}.rank{r}.progress.json" for r in range(max(1,world_size))]
                    prog_done, prog_rate = _read_progress_files(shard_paths)
                    remaining = max(total_expected - prog_done, 0)
                    eta_sec = (remaining / prog_rate) if prog_rate > 1e-6 else float("inf")
                    finish = (datetime.datetime.fromtimestamp(time.time()+eta_sec).strftime("%Y-%m-%d %H:%M:%S") if math.isfinite(eta_sec) else "--")
                    logging.info("[ETA][%s] %d/%d | rate=%.2f it/s | ETA=%s (~%s)", task_name, prog_done, total_expected, prog_rate, _format_eta(eta_sec if math.isfinite(eta_sec) else 0), finish)
                    last_eta_print=time.time()

        if batch:
            t0=time.time()
            gen_inputs=[(imgs, instr) for (imgs,instr,_) in batch]
            objs=qwen_generate_batch(model, processor, gen_inputs, max_new_tokens, qwen_safe=qwen_safe_images)
            for (_,_,rid),obj in zip(batch,objs):
                cache.append({"id":rid,"model":getattr(model,"name_or_path",None) or "model","tool_choice":obj.get("tool_choice"),"why":obj.get("why")})
            _atomic_write_json(pred_path_rank, cache); seen.update([rid for *_,rid in batch]); done+=len(batch)
            dt=max(time.time()-t0, 1e-6)
            inst_rate = (len(gen_inputs)/dt)
            ema_rate = inst_rate if ema_rate<=0 else (alpha*inst_rate + (1.0-alpha)*ema_rate)
            write_progress(done, ema_rate)

        if rank==0: logging.info("[%s] rank%d wrote %d preds", task_name, rank, done)
        barrier()

        if rank==0:
            shard_paths=[out_dir/f"{task_name}.rank{r}.json" for r in range(max(1,world_size))]
            final_path=out_dir/f"{task_name}.json"
            _merge_files(final_path, shard_paths)
            # clean progress files
            prog_paths=[out_dir/f"{task_name}.rank{r}.progress.json" for r in range(max(1,world_size))]
            for pp in prog_paths:
                try:
                    if pp.exists(): pp.unlink()
                except Exception:
                    pass

            preds=_safe_load_list(final_path)
            gt={}
            # Build GT from file (each ex belongs to this task file)
            for ex in data:
                bid=ex.get("id") or ""
                tool=_canon_tool(ex.get("task") or "")
                for k in instr_indices:
                    # we used hash(instr) in rid; for accuracy, accept any instr variant by ignoring suffix
                    # so we match by prefix "bid_" when checking later.
                    gt_key_prefix=f"{bid}_"
                    gt[gt_key_prefix]=tool
            correct=0; total=0
            for rec in preds:
                rid=rec.get("id"); pred=rec.get("tool_choice")
                if not rid or not pred: continue
                # match by prefix (base id)
                base_prefix = rid.split("_", 1)[0] + "_"
                g=gt.get(base_prefix)
                if not g: continue
                p=_canon_tool(pred)
                total+=1; correct+= (1 if p==g else 0)
            acc=(correct/total) if total else 0.0
            all_task_acc[task_name]=acc
            logging.info("[%s] tool-accuracy: %.4f  (%d/%d)", task_name, acc, correct, total)
            if wandb_run is not None:
                try:
                    import wandb; wandb.log({f"{log_prefix}/acc_{task_name}": float(acc)}, step=0)
                except Exception: pass
        barrier()
    if rank==0:
        cols=sorted(all_task_acc.keys(), key=lambda s: (len(s),s))
        avg=sum(all_task_acc[c] for c in cols)/len(cols) if cols else 0.0
        model_name=getattr(model,"name_or_path",None) or "model"
        csv_path=out_dir/"tool_accuracy.csv"
        if not csv_path.exists():
            with open(csv_path,"w",encoding="utf-8") as f:
                f.write(",".join(["model"]+cols+["avg"]) + "\n")
        with open(csv_path,"a",encoding="utf-8") as f:
            f.write(",".join([model_name]+[f"{all_task_acc[c]:.6f}" for c in cols]+[f"{avg:.6f}"]) + "\n")
        with open(out_dir/"tool_accuracy.json","w",encoding="utf-8") as f:
            json.dump({"model":model_name,"per_task":all_task_acc,"avg":avg,"ts":datetime.datetime.now().isoformat()}, f, indent=2)
        logging.info("[SUMMARY] avg tool-accuracy: %.4f", avg)
        if wandb_run is not None:
            try:
                import wandb
                wandb.log({**{f"{log_prefix}/acc_{k}": float(v) for k,v in all_task_acc.items()},
                           f"{log_prefix}/acc_avg": float(avg)}, step=0)
            except Exception: pass
    barrier()
    return all_task_acc

# -------------------- CLI --------------------
def parse_args(argv: Iterable[str]|None=None)->argparse.Namespace:
    p=argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-3B-Instruct")
    p.add_argument("--model-path", type=Path, default=None)

    p.add_argument("--data-root", type=Path, default=Path("generated_data_train"))
    p.add_argument("--train-batches", type=str, default="1-8")
    p.add_argument("--val-batches", type=str, default="9-10")
    p.add_argument("--tasks", type=str, default="1-8")

    p.add_argument("--test-root", type=Path, default=Path("generated_data_test"))
    p.add_argument("--test-image-root", type=Path, default=Path("."))
    p.add_argument("--image-root", type=Path, default=Path("MedSG-Train"))
    p.add_argument("--instruction-keys", nargs="+", default=["instruction1","instruction3","instruction5"])
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--strict-images", action="store_true")
    p.add_argument("--no-train-shuffle", action="store_true")

    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-target", nargs="+", default=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    p.add_argument("--merge-adapter", action="store_true")

    p.add_argument("--output-dir", type=Path, default=Path("results/qwen_vl_medsg_trainval"))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--bf16", action="store_true"); p.add_argument("--fp16", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)  # default 0 to avoid pickle issues
    p.add_argument("--clip-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=10)

    p.add_argument("--eval-steps", type=int, default=0)
    p.add_argument("--save-best", action="store_true")
    p.add_argument("--save-every", type=int, default=20)

    # eval-only control
    p.add_argument("--eval-only", action="store_true", help="Evaluate base then --load-path on TEST.")
    p.add_argument("--load-path", type=Path, default=None)
    p.add_argument("--eval-ddp", choices=["none","gloo","nccl"], default="none", help="DDP backend for eval_only; 'none' runs single-process.")
    p.add_argument("--eval-num-workers", type=int, default=0)

    # Tool-accuracy eval (Qwen only)
    p.add_argument("--eval-instr-indices", type=str, default="1,3,5")
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--qwen-safe-images", action="store_true")

    p.add_argument("--find-unused-parameters", action="store_true")
    p.add_argument("--no-bnb", action="store-true") if False else p.add_argument("--no-bnb", action="store_true")
    p.add_argument("--ddp-static-graph", action="store_true")

    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-entity", default="sathiiii")
    p.add_argument("--wandb-project", default="Med-Route")
    p.add_argument("--run-name", default=None)

    # NEW: ETA frequency for training logs and eval generation
    p.add_argument("--eta-every", type=float, default=10.0, help="Seconds between ETA prints (rank 0)")

    # NEW: quick final test evaluation cap (per task)
    p.add_argument("--test-max-samples-per-task", type=int, default=None,
                   help="If set, cap the number of base examples loaded per task for *test* loss and tool-accuracy.")
    return p.parse_args(argv)

# -------------------- Main --------------------
def main(argv: Iterable[str]|None=None)->int:
    args=parse_args(argv)

    # decide eval-only distribution policy
    env_rank = int(os.environ.get("RANK","0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK","0"))
    env_world = int(os.environ.get("WORLD_SIZE","1"))

    if args.eval_only and args.eval_ddp=="none":
        # single-process eval; if launched with torchrun, only rank0 proceeds
        if env_world>1 and env_rank!=0:
            print(f"[rk{env_rank}] eval_only + --eval-ddp none → exiting early (rank!=0).")
            return 0
        rank, local_rank, world_size = 0, 0, 1
    else:
        # training or eval_ddp in {gloo,nccl}
        rank, local_rank, world_size = init_distributed(backend=(args.eval_ddp if args.eval_only else None))

    setup_logging(rank); set_seed(args.seed, rank)

    wandb_run=None
    if rank==0 and args.wandb:
        try:
            import wandb
            wandb_run=wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=args.run_name,
                                 config={"model_id":args.model_id,"tasks":args.tasks,"eval_only":args.eval_only,"eval_ddp":args.eval_ddp})
        except Exception as e:
            logging.error("W&B init failed: %s", e)

    device=torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    dtype=get_dtype(args)
    if rank==0: logging.info("world_size=%d local_rank=%d device=%s dtype=%s", world_size, local_rank, device, dtype)

    tasks=_parse_batch_spec(args.tasks)
    instr_indices=sorted({int(x.strip()) for x in str(args.eval_instr_indices).split(",") if x.strip()})

    # -------- EVAL-ONLY --------
    if args.eval_only:
        try:
            if not args.test_root.exists():
                if rank==0: logging.error("Test root not found: %s", args.test_root)
                if dist_initialized(): cleanup_distributed()
                return 1
            base_src = str(args.model_path) if args.model_path else args.model_id
            eval_paths=_collect_jsons_flat(args.test_root, tasks)
            if len(eval_paths)==0:
                if rank==0: logging.error("No test JSON files in %s for tasks %s", args.test_root, tasks)
                if dist_initialized(): cleanup_distributed()
                return 1

            base_processor=_load_processor(base_src)
            if base_processor is None:
                if rank==0: logging.error("Failed to load processor from base source: %s", base_src)
                if dist_initialized(): cleanup_distributed()
                return 1
            tokenizer: AutoTokenizer = base_processor.tokenizer  # type: ignore
            if getattr(tokenizer,"pad_token",None) is None and getattr(tokenizer,"eos_token",None) is not None:
                tokenizer.pad_token = tokenizer.eos_token

            eval_dataset=MedSGBatchDataset(eval_paths, args.test_image_root, ["instruction1","instruction3","instruction5"],
                                           args.max_val_samples, args.strict_images, per_task_max=args.test_max_samples_per_task)
            base_loader=_make_loader(eval_dataset, base_processor, tokenizer, args.qwen_safe_images,
                                     batch_size=args.batch_size, num_workers=args.eval_num_workers,
                                     world_size=world_size, rank=rank, seed=args.seed, shuffle=False)

            base_model=_load_model(base_src,dtype); base_model.config.use_cache=False; base_model.to(device)
            base_loss=evaluate_lm_loss(base_model, base_loader, device, dtype, world_size)
            if rank==0:
                ppl=math.exp(base_loss) if base_loss<20 else float("inf")
                logging.info("TEST (base) | Loss %.4f | PPL %.2f", base_loss, ppl)
                if wandb_run is not None:
                    try:
                        import wandb; wandb.log({"test_base/loss":float(base_loss),"test_base/ppl":float(ppl)}, step=0)
                    except Exception: pass

            out_dir_base = args.output_dir/"eval_only_base_tool"
            if rank==0: out_dir_base.mkdir(parents=True, exist_ok=True)
            barrier()
            eval_tool_accuracy_qwen(model=base_model, processor=base_processor, test_root=args.test_root, image_root=args.test_image_root,
                                    tasks=tasks, instr_indices=instr_indices, out_dir=out_dir_base,
                                    batch_size=args.eval_batch_size, max_new_tokens=args.eval_max_new_tokens,
                                    qwen_safe_images=args.qwen_safe_images, rank=rank, world_size=world_size,
                                    log_prefix="test_base", wandb_run=wandb_run, eta_every=args.eta_every,
                                    max_samples_per_task=args.test_max_samples_per_task)
            del base_model; torch.cuda.empty_cache(); barrier()

            if args.load_path and args.load_path.exists():
                tuned_processor=_load_processor(str(args.load_path)) or base_processor
                tok2: AutoTokenizer = tuned_processor.tokenizer  # type: ignore
                if getattr(tok2,"pad_token",None) is None and getattr(tok2,"eos_token",None) is not None:
                    tok2.pad_token = tok2.eos_token
                tuned_loader=_make_loader(eval_dataset, tuned_processor, tok2, args.qwen_safe_images,
                                          batch_size=args.batch_size, num_workers=args.eval_num_workers,
                                          world_size=world_size, rank=rank, seed=args.seed, shuffle=False)
                tuned_model, tuned_src, _ = _load_model_with_optional_adapters(base_src, args.load_path, dtype)
                tuned_model.config.use_cache=False; tuned_model.to(device)
                tuned_loss=evaluate_lm_loss(tuned_model, tuned_loader, device, dtype, world_size)
                if rank==0:
                    ppl=math.exp(tuned_loss) if tuned_loss<20 else float("inf")
                    logging.info("TEST (tuned: %s) | Loss %.4f | PPL %.2f", tuned_src, tuned_loss, ppl)
                    if wandb_run is not None:
                        try:
                            import wandb; wandb.log({"test_tuned/loss":float(tuned_loss),"test_tuned/ppl":float(ppl)}, step=0)
                        except Exception: pass
                out_dir_tuned = args.output_dir/"eval_only_tuned_tool"
                if rank==0: out_dir_tuned.mkdir(parents=True, exist_ok=True)
                barrier()
                eval_tool_accuracy_qwen(model=tuned_model, processor=tuned_processor, test_root=args.test_root, image_root=args.test_image_root,
                                        tasks=tasks, instr_indices=instr_indices, out_dir=out_dir_tuned,
                                        batch_size=args.eval_batch_size, max_new_tokens=args.eval_max_new_tokens,
                                        qwen_safe_images=args.qwen_safe_images, rank=rank, world_size=world_size,
                                        log_prefix="test_tuned", wandb_run=wandb_run, eta_every=args.eta_every,
                                        max_samples_per_task=args.test_max_samples_per_task)
                del tuned_model; torch.cuda.empty_cache(); barrier()
            else:
                if rank==0: logging.info("No --load-path provided → skipping tuned eval.")

            if wandb_run is not None:
                try:
                    import wandb; wandb.finish()
                except Exception: pass
            if dist_initialized(): cleanup_distributed()
            return 0
        except Exception as e:
            logging.exception("[EVAL_ONLY] rank%d crashed with: %s", rank, e)
            try: barrier()
            except Exception: pass
            if dist_initialized(): cleanup_distributed()
            return 1

    # -------------------- TRAINING --------------------
    from torch.nn.parallel import DistributedDataParallel as DDP
    base_src=str(args.model_path) if args.model_path else args.model_id
    processor=_load_processor(base_src)
    if processor is None:
        logging.error("Failed to load processor from base source: %s", base_src)
        if dist_initialized(): cleanup_distributed(); 
        return 1
    tokenizer: AutoTokenizer = processor.tokenizer  # type: ignore
    if getattr(tokenizer,"pad_token",None) is None and getattr(tokenizer,"eos_token",None) is not None:
        tokenizer.pad_token=tokenizer.eos_token

    model=_load_model(base_src,dtype); model.config.use_cache=False; model.to(device)

    using_lora=bool(args.lora)
    if using_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except Exception as e:
            if rank==0: logging.error("PEFT not installed: %s", e)
            if dist_initialized(): cleanup_distributed()
            return 1
        for p in model.parameters(): p.requires_grad=False
        lcfg=LoraConfig(r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,target_modules=args.lora_target,bias="none",task_type=TaskType.CAUSAL_LM)
        model=get_peft_model(model,lcfg)
        if rank==0:
            try: model.print_trainable_parameters()
            except Exception: pass

    try: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    except TypeError: model.gradient_checkpointing_enable()
    try: model.enable_input_require_grads()
    except Exception: pass

    auto_find_unused = args.find_unused_parameters or using_lora
    if world_size>1:
        if rank==0 and using_lora and not args.find_unused_parameters: logging.info("LoRA → DDP find_unused_parameters=True")
        model=DDP(model, device_ids=[local_rank] if device.type=="cuda" else None,
                  output_device=local_rank if device.type=="cuda" else None,
                  find_unused_parameters=auto_find_unused, gradient_as_bucket_view=True)
        try:
            if using_lora or args.ddp_static_graph:
                model._set_static_graph()
                if rank==0: logging.info("DDP static-graph enabled.")
        except Exception:
            if rank==0: logging.info("DDP _set_static_graph not available.")

    if not args.data_root.exists():
        if rank==0: logging.error("Data root missing: %s", args.data_root)
        if dist_initialized(): cleanup_distributed()
        return 1
    train_batches=_parse_batch_spec(args.train_batches); val_batches=_parse_batch_spec(args.val_batches) if args.val_batches.strip() else []
    tasks=_parse_batch_spec(args.tasks)
    train_paths=_collect_jsons_for_batches(args.data_root, train_batches, tasks)
    if len(train_paths)==0:
        if rank==0: logging.error("No train JSON files found.")
        if dist_initialized(): cleanup_distributed()
        return 1
    val_paths=_collect_jsons_for_batches(args.data_root, val_batches, tasks) if val_batches else []
    have_val=len(val_paths)>0

    train_dataset=MedSGBatchDataset(train_paths, args.image_root, ["instruction1","instruction3","instruction5"], args.max_train_samples, args.strict_images)
    val_dataset=MedSGBatchDataset(val_paths, args.image_root, ["instruction1","instruction3","instruction5"], args.max_val_samples, args.strict_images) if have_val else None

    train_loader=_make_loader(train_dataset, processor, tokenizer, args.qwen_safe_images,
                              batch_size=args.batch_size, num_workers=args.num_workers,
                              world_size=world_size, rank=rank, seed=args.seed, shuffle=not args.no_train_shuffle)
    val_loader=_make_loader(val_dataset, processor, tokenizer, args.qwen_safe_images,
                            batch_size=args.batch_size, num_workers=0 if val_dataset else 0,
                            world_size=world_size, rank=rank, seed=args.seed, shuffle=False) if val_dataset else None

    if len(train_loader)==0:
        if rank==0: logging.error("Empty train dataloader.")
        if dist_initialized(): cleanup_distributed()
        return 1

    # Compute steps/epoch and auto-schedule eval/checkpoint frequency if not provided
    steps_per_epoch=math.ceil(len(train_loader)/max(1,args.gradient_accumulation))
    total_steps=steps_per_epoch*args.epochs
    if args.max_steps and args.max_steps<total_steps: total_steps=args.max_steps

    if args.eval_steps <= 0:
        # ~5 evals per epoch by default
        args.eval_steps = max(1, steps_per_epoch // 5)
    if args.save_every <= 0:
        # ~2 checkpoints per epoch by default
        args.save_every = max(1, steps_per_epoch // 2)

    if rank==0:
        eff_bsz = args.batch_size * max(1,world_size) * max(1,args.gradient_accumulation)
        logging.info("Planned optimizer steps per rank: %d (steps/epoch=%d, total=%d)", total_steps, steps_per_epoch, total_steps)
        logging.info("Auto-schedule: eval_every=%d steps (~%.1f×/epoch), save_every=%d steps (~%.1f×/epoch)",
                     args.eval_steps, (steps_per_epoch/max(1,args.eval_steps)), args.save_every, (steps_per_epoch/max(1,args.save_every)))
        logging.info("Effective batch per optimizer step: %d (batch=%d × world=%d × grad_accum=%d)",
                     eff_bsz, args.batch_size, max(1,world_size), max(1,args.gradient_accumulation))

    def trainable_params(m): return [p for p in m.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable_params(model), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9,0.999))
    scheduler=get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=max(1,total_steps))
    if rank==0: args.output_dir.mkdir(parents=True, exist_ok=True)

    autocast=((device.type=="cuda") and (dtype in {torch.float16, torch.bfloat16}))
    global_step=0; best_val=float("inf")
    optimizer.zero_grad(set_to_none=True)

    # NEW: ETA tracking for training
    step_ema = 0.0
    t_last_step = time.time()
    ema_alpha = 0.30

    def _log_train(now_step, loss_val, epoch_idx):
        nonlocal step_ema, t_last_step
        lr=scheduler.get_last_lr()[0]
        # update ema on demand (assume exactly one optimizer step since last call)
        now = time.time()
        dt = max(now - t_last_step, 1e-6)
        inst_rate = 1.0 / dt
        step_ema = inst_rate if step_ema<=0 else (ema_alpha*inst_rate + (1.0-ema_alpha)*step_ema)
        t_last_step = now
        remaining = max(total_steps - now_step, 0)
        eta_sec = (remaining / step_ema) if step_ema > 1e-6 else float("inf")
        finish = (datetime.datetime.fromtimestamp(now+eta_sec).strftime("%Y-%m-%d %H:%M:%S") if math.isfinite(eta_sec) else "--")
        if rank==0:
            logging.info("Epoch %d | Step %d/%d | TrainLoss %.4f | LR %.2e | ETA %s (~%s) | rate=%.2f step/s",
                         epoch_idx+1, now_step, total_steps, loss_val, lr, _format_eta(eta_sec if math.isfinite(eta_sec) else 0), finish, step_ema)
            if wandb_run is not None:
                try:
                    import wandb
                    wandb.log({"train/loss":float(loss_val),"train/lr":float(lr),"train/step":int(now_step),"train/epoch":int(epoch_idx+1),
                               "train/eta_sec": float(eta_sec if math.isfinite(eta_sec) else 0.0), "train/step_rate": float(step_ema)}, step=now_step)
                except Exception: pass

    def _save_ckpt(tag:str):
        if rank!=0: return
        save_dir=args.output_dir/tag; save_dir.mkdir(parents=True, exist_ok=True)
        saver=model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        try: saver.save_pretrained(save_dir); processor.save_pretrained(save_dir); logging.info("Checkpoint saved: %s", save_dir)
        except Exception as e: logging.error("Checkpoint save failed (%s): %s", str(save_dir), e)

    for epoch in range(args.epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        if global_step>=total_steps: break
        (model.module if isinstance(model,torch.nn.parallel.DistributedDataParallel) else model).train()
        for bidx,batch in enumerate(train_loader):
            if global_step>=total_steps: break
            batch={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
            with torch.amp.autocast(device_type=("cuda" if device.type=="cuda" else "cpu"), dtype=(dtype if autocast else None), enabled=autocast):
                outputs=model(**batch); loss=outputs.loss
            loss_det=loss.detach()
            if dist_initialized(): 
                dist.all_reduce(loss_det, op=dist.ReduceOp.AVG)
            (loss/args.gradient_accumulation).backward()
            do_step=((bidx+1)%args.gradient_accumulation==0) or ((bidx+1)==len(train_loader))
            if do_step:
                if args.clip_grad_norm and args.clip_grad_norm>0: torch.nn.utils.clip_grad_norm_(trainable_params(model), args.clip_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); global_step+=1
                if rank==0 and (global_step % args.log_interval==0 or global_step==1): _log_train(global_step, float(loss_det), epoch)
                if args.save_every>0 and (global_step%args.save_every==0): _save_ckpt(f"ckpt_step{global_step}")
                if args.eval_steps>0 and val_loader is not None and (global_step%args.eval_steps==0):
                    vloss=evaluate_lm_loss(model, val_loader, device, dtype, world_size)
                    if rank==0:
                        ppl=math.exp(vloss) if vloss<20 else float("inf")
                        logging.info("   ↳ ValLoss %.4f | PPL %.2f", vloss, ppl)
                        if wandb_run is not None:
                            try:
                                import wandb; wandb.log({"val/loss":float(vloss),"val/ppl":float(ppl),"train/step":int(global_step),"train/epoch":int(epoch+1)}, step=global_step)
                            except Exception: pass
                    if args.save_best and rank==0 and vloss<best_val: best_val=vloss; _save_ckpt("best")

        if args.eval_steps==0 and val_loader is not None:
            vloss=evaluate_lm_loss(model, val_loader, device, dtype, world_size)
            if rank==0:
                ppl=math.exp(vloss) if vloss<20 else float("inf")
                logging.info("Epoch %d done | ValLoss %.4f | PPL %.2f", epoch+1, vloss, ppl)
                if wandb_run is not None:
                    try:
                        import wandb; wandb.log({"val/loss":float(vloss),"val/ppl":float(ppl),"train/step":int(global_step),"train/epoch":int(epoch+1)}, step=global_step)
                    except Exception: pass
            if args.save_best and rank==0 and vloss<best_val: best_val=vloss; _save_ckpt("best")

    barrier()

    # -------------------- Post-training TEST eval --------------------
    try:
        if args.test_root.exists():
            test_paths=_collect_jsons_flat(args.test_root, tasks)
            if len(test_paths)>0:
                # quick-eval: cap per task if requested
                test_dataset=MedSGBatchDataset(test_paths, args.test_image_root, ["instruction1","instruction3","instruction5"],
                                               args.max_val_samples, args.strict_images, per_task_max=args.test_max_samples_per_task)
                test_loader=_make_loader(test_dataset, processor, tokenizer, args.qwen_safe_images,
                                         batch_size=args.batch_size, num_workers=0,
                                         world_size=world_size, rank=rank, seed=args.seed, shuffle=False)
                test_loss=evaluate_lm_loss(model, test_loader, device, dtype, world_size)
                if rank==0:
                    ppl=math.exp(test_loss) if test_loss<20 else float("inf")
                    logging.info("TEST (final model) | Loss %.4f | PPL %.2f%s", test_loss, ppl,
                                 (" | per-task cap="+str(args.test_max_samples_per_task) if args.test_max_samples_per_task else ""))
                    try:
                        (args.output_dir/"test_metrics.json").write_text(json.dumps({"loss":float(test_loss),"ppl":float(ppl),
                                                                                   "per_task_cap":args.test_max_samples_per_task}, indent=2))
                    except Exception as e: logging.error("write test_metrics.json: %s", e)
                out_dir=args.output_dir/"tool_eval_final"
                if rank==0: out_dir.mkdir(parents=True, exist_ok=True)
                barrier()
                eval_tool_accuracy_qwen(model=(model.module if isinstance(model,torch.nn.parallel.DistributedDataParallel) else model),
                                        processor=processor, test_root=args.test_root, image_root=args.test_image_root,
                                        tasks=tasks, instr_indices=instr_indices, out_dir=out_dir,
                                        batch_size=args.eval_batch_size, max_new_tokens=args.eval_max_new_tokens,
                                        qwen_safe_images=args.qwen_safe_images, rank=rank, world_size=world_size,
                                        log_prefix="test_final", wandb_run=wandb_run, eta_every=args.eta_every,
                                        max_samples_per_task=args.test_max_samples_per_task)
        else:
            if rank==0: logging.warning("Test root %s not found — skipping test eval.", args.test_root)
    except Exception as e:
        logging.exception("Post-training test evaluation failed: %s", e)

    # -------------------- Save --------------------
    if rank==0:
        logging.info("Saving to %s", args.output_dir)
        to_save=model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        if 'using_lora' in locals() and using_lora and args.merge_adapter:
            try:
                merged=to_save.merge_and_unload(); merged.save_pretrained(args.output_dir/"merged")
                processor.save_pretrained(args.output_dir/"merged")
                logging.info("Merged full model saved to %s", args.output_dir/"merged")
            except Exception as e: logging.error("merge_and_unload failed: %s", e)
        to_save.save_pretrained(args.output_dir); processor.save_pretrained(args.output_dir)
        torch.save({"world_size":int(os.environ.get("WORLD_SIZE","1")),"epochs":args.epochs,"dtype":str(dtype),
                    "grad_accum":args.gradient_accumulation,"batch_size_per_rank":args.batch_size,"lr":args.learning_rate,
                    "instruction_keys":args.instruction_keys,"seed":args.seed,
                    "data_root":str(args.data_root),"train_batches":_parse_batch_spec(args.train_batches),
                    "val_batches":_parse_batch_spec(args.val_batches) if args.val_batches.strip() else [],
                    "tasks":_parse_batch_spec(args.tasks),"model_src_used":(str(args.model_path) if args.model_path else args.model_id)},
                  args.output_dir/"trainer_state.pt")
        if wandb_run is not None:
            try:
                import wandb; wandb.finish()
            except Exception: pass

    if dist_initialized(): cleanup_distributed()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
