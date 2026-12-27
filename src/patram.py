"""Patram 1.5 client with a disk cache.

The cache is the backbone of the whole project:

* during development it makes repeated eval runs instant;
* at submission time it is committed, so `eval.py --from-cache` reproduces every
  table with **no GPU and no model access at all**. The rules say
  non-reproducible results score zero, and the judges' environment is not ours.

Cache key = sha1(model_id | prompt | image bytes | max_new_tokens | n_images).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

from PIL import Image

MODEL_ID = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")
CACHE_DIR = Path(os.environ.get("PRAMAAN_CACHE", "cache"))


def _img_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def cache_key(prompt: str, images: list[Image.Image], max_new_tokens: int) -> str:
    h = hashlib.sha1()
    h.update(MODEL_ID.encode())
    h.update(b"\x00")
    h.update(prompt.encode())
    h.update(b"\x00")
    h.update(str(max_new_tokens).encode())
    for im in images:
        h.update(hashlib.sha1(_img_bytes(im)).digest())
    return h.hexdigest()


class Cache:
    """One JSON file per call. Plain files so judges can inspect them."""

    def __init__(self, path: Path = CACHE_DIR):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        f = self.path / f"{key}.json"
        if f.exists():
            with self._lock:
                self.hits += 1
            return json.loads(f.read_text(encoding="utf-8"))["answer"]
        with self._lock:
            self.misses += 1
        return None

    def put(self, key: str, prompt: str, answer: str, meta: dict | None = None) -> None:
        payload = {"prompt": prompt, "answer": answer, "meta": meta or {}}
        (self.path / f"{key}.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses,
                "entries": len(list(self.path.glob("*.json")))}


class CacheMiss(RuntimeError):
    """Raised in --from-cache mode when a needed call was never recorded."""


def describe_gpus() -> list[dict]:
    """What are we actually running on? Drives dtype and quantisation choices."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        cap = torch.cuda.get_device_capability(i)
        out.append({
            "index": i, "name": p.name,
            "total_gib": round(p.total_memory / 1024 ** 3, 1),
            "capability": f"{cap[0]}.{cap[1]}",
            "bf16": cap[0] >= 8,          # Ampere+ only; Kaggle's T4 is 7.5
        })
    return out


def recommend_load() -> dict:
    """Pick dtype and quantisation for the hardware we are on.

    Patram is 7.8B: ~14.5 GiB of BF16 weights, plus ~0.5 MiB of KV cache per
    token (no GQA). A 16 GB card therefore cannot hold the unquantised model
    and any useful cache, so we quantise rather than fail at the first page.
    """
    gpus = describe_gpus()
    if not gpus:
        return {"mode": "cpu", "dtype": "float32", "why": "no CUDA device found"}
    smallest = min(g["total_gib"] for g in gpus)
    total = sum(g["total_gib"] for g in gpus)
    bf16_ok = all(g["bf16"] for g in gpus)
    dtype = "bfloat16" if bf16_ok else "float16"

    if smallest >= 34:
        return {"mode": "full", "dtype": dtype,
                "why": f"{smallest} GiB fits BF16 weights plus a long-context cache"}
    if smallest >= 22:
        return {"mode": "full", "dtype": dtype,
                "why": f"{smallest} GiB fits weights + a short-context cache"}
    if smallest >= 14:
        return {"mode": "4bit", "dtype": dtype,
                "why": (f"{smallest} GiB cannot hold 14.5 GiB of weights and a KV "
                        f"cache; 4-bit brings weights to ~4.5 GiB"
                        + ("" if bf16_ok else "; this GPU has no BF16, using FP16"))}
    if total >= 24 and len(gpus) > 1:
        return {"mode": "shard", "dtype": dtype,
                "why": f"sharding across {len(gpus)} GPUs ({total} GiB total)"}
    return {"mode": "4bit", "dtype": dtype, "why": "small GPU; 4-bit is the only fit"}


def _gpu_budget(headroom_gib: float = 1.5) -> dict:
    """Per-GPU memory ceiling for accelerate, leaving room for activations."""
    return {g["index"]: f"{max(1, int(g['total_gib'] - headroom_gib))}GiB"
            for g in describe_gpus()}


def _ensure_no_split_modules(token: str | None) -> list[str] | None:
    """Let `device_map="auto"` work on a remote-code model that forgot to
    declare `_no_split_modules`.

    accelerate refuses to shard unless the class names the blocks that must
    stay on one device ("... does not support device_map='auto'"). Patram ships
    its modelling code in the repo, so we fetch the class and, if the attribute
    is missing, fill it with the transformer-block classes found in its module.
    A block split across two GPUs would break the residual stream, so this is
    about correctness, not just convenience.
    """
    import inspect
    import sys

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    try:
        cls = get_class_from_dynamic_module(
            "modeling_patram15.Patram15ForConditionalGeneration", MODEL_ID, token=token
        )
    except Exception as e:                       # noqa: BLE001 - diagnostic only
        print(f"[patram] could not introspect the remote class ({type(e).__name__}); "
              f"letting transformers try on its own")
        return None

    existing = getattr(cls, "_no_split_modules", None)
    if existing:
        return list(existing)

    mod = sys.modules.get(cls.__module__)
    names = []
    if mod is not None:
        import torch.nn as nn
        for name, obj in vars(mod).items():
            if (inspect.isclass(obj) and issubclass(obj, nn.Module)
                    and any(k in name for k in ("DecoderLayer", "EncoderLayer",
                                                "Block", "Layer"))
                    and "Norm" not in name and "Embed" not in name):
                names.append(name)
    if not names:
        print("[patram] no transformer-block classes found; sharding may fail")
        return None
    cls._no_split_modules = names
    print(f"[patram] declared _no_split_modules = {names}")
    return names


class Patram:
    """Lazy-loading wrapper. In from_cache mode the model is never touched."""

    def __init__(self, from_cache: bool = False, cache_dir: Path = CACHE_DIR,
                 dtype: str = "auto", load_in_8bit: bool = False,
                 load_in_4bit: bool = False, mode: str = "auto"):
        self.from_cache = from_cache
        self.cache = Cache(cache_dir)
        self.dtype = dtype
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        self.mode = mode
        self._model = None
        self._processor = None
        self.n_calls = 0
        self.gen_seconds = 0.0

    # ------------------------------------------------------------------ loading
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        token = os.environ.get("HF_TOKEN")
        rec = recommend_load()
        mode = self.mode if self.mode != "auto" else rec["mode"]
        if self.load_in_4bit:
            mode = "4bit"
        elif self.load_in_8bit:
            mode = "8bit"
        dtype_name = self.dtype if self.dtype != "auto" else rec["dtype"]

        for g in describe_gpus():
            print(f"[patram] gpu{g['index']}: {g['name']} {g['total_gib']} GiB "
                  f"(sm{g['capability']}, bf16={'yes' if g['bf16'] else 'NO'})")
        print(f"[patram] plan: {mode} / {dtype_name} — {rec['why']}")

        if mode in ("shard", "4bit", "8bit"):
            _ensure_no_split_modules(token)

        self._processor = AutoProcessor.from_pretrained(
            MODEL_ID, trust_remote_code=True, token=token
        )

        kw: dict = {"trust_remote_code": True, "token": token,
                    "torch_dtype": getattr(torch, dtype_name)}
        if mode in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            if mode == "4bit":
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=getattr(torch, dtype_name),
                    bnb_4bit_use_double_quant=True,
                )
            else:
                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            kw["device_map"] = "auto"
        elif mode == "shard":
            kw["device_map"] = "auto"
            # Pin the budget to real VRAM. Without this, accelerate silently
            # offloads the overflow to CPU (or disk) and inference crawls.
            kw["max_memory"] = _gpu_budget()
        elif mode == "cpu":
            kw["device_map"] = "cpu"
        else:
            kw["device_map"] = "cuda:0" if torch.cuda.is_available() else "cpu"

        try:
            self._model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kw).eval()
        except Exception as e:
            # Quantising custom remote code sometimes fails; sharding is the fallback.
            if mode in ("4bit", "8bit"):
                print(f"[patram] {mode} load failed ({type(e).__name__}: {e}).\n"
                      f"[patram] retrying sharded across all GPUs in {dtype_name} ...")
                kw.pop("quantization_config", None)
                kw["device_map"] = "auto"
                kw["max_memory"] = _gpu_budget()
                self._model = AutoModelForImageTextToText.from_pretrained(
                    MODEL_ID, **kw).eval()
            else:
                raise

        dm = getattr(self._model, "hf_device_map", None)
        if dm:
            where: dict = {}
            for dev in dm.values():
                where[str(dev)] = where.get(str(dev), 0) + 1
            print(f"[patram] shards: {where}")
            if any(d in ("cpu", "disk") for d in where):
                print("[patram] WARNING: part of the model is on CPU/disk — "
                      "inference will be very slow. Try --mode 4bit instead.")
        print("[patram] ready")

    # ------------------------------------------------------------- dtype fixes
    # Integer tensors that must STAY integer; everything else that is floating
    # point gets matched to the model's compute dtype.
    _INT_KEYS = {"input_ids", "attention_mask", "token_type_ids", "position_ids",
                 "labels", "image_input_idx", "image_token_indices"}

    def _compute_dtype(self):
        import torch
        # with bitsandbytes the params are uint8/int8; the compute dtype is what
        # we actually need to feed activations in as.
        qc = getattr(getattr(self._model, "config", None), "quantization_config", None)
        cd = getattr(qc, "bnb_4bit_compute_dtype", None)
        if isinstance(cd, torch.dtype):
            return cd
        for p in self._model.parameters():
            if p.is_floating_point():
                return p.dtype
        return torch.float16

    def _coerce_dtypes(self, inputs):
        """Stop uint8 tensors reaching LayerNorm.

        Symptom this prevents:
            NotImplementedError: "LayerNormKernelImpl" not implemented for 'Byte'

        Two causes, both handled: the image processor handing back raw uint8
        pixels (rescale + normalise them ourselves, using the processor's own
        mean/std), or a float dtype mismatch between activations and weights.
        """
        import torch
        target = self._compute_dtype()
        ip = getattr(self._processor, "image_processor", None)

        for k in list(inputs.keys()):
            v = inputs[k]
            if not torch.is_tensor(v) or k in self._INT_KEYS:
                continue

            if v.dtype == torch.uint8:
                x = v.to(torch.float32)
                if x.numel() and float(x.max()) > 1.5:      # raw 0-255 pixels
                    x = x / 255.0
                    mean = getattr(ip, "image_mean", None)
                    std = getattr(ip, "image_std", None)
                    if mean and std and x.ndim >= 3 and x.shape[-3] == len(mean):
                        shape = [1] * x.ndim
                        shape[-3] = len(mean)
                        x = (x - torch.tensor(mean).view(shape)) / \
                            torch.tensor(std).view(shape)
                        note = "rescaled /255 and normalised"
                    else:
                        note = "rescaled /255 (could not match mean/std layout)"
                else:
                    note = "cast from uint8"
                if not getattr(self, "_warned_uint8", False):
                    print(f"[patram] {k}: uint8 from the processor — {note}. "
                          f"Run diagnose_inputs.py if outputs look wrong.")
                    self._warned_uint8 = True
                inputs[k] = x.to(target)

            elif v.is_floating_point() and v.dtype != target:
                inputs[k] = v.to(target)

        return inputs

    def _input_device(self):
        """Where inputs must land. On a sharded model `model.device` can point
        at the wrong shard; the input embedding is the authoritative answer."""
        try:
            return self._model.get_input_embeddings().weight.device
        except Exception:                        # noqa: BLE001
            return self._model.device

    # ------------------------------------------------------------------ asking
    def ask(self, prompt: str, images: list[Image.Image] | None = None,
            max_new_tokens: int = 1024) -> str:
        """One question about one or more page images. Greedy, as the model card advises."""
        images = images or []
        key = cache_key(prompt, images, max_new_tokens)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if self.from_cache:
            raise CacheMiss(
                f"no cached answer for key {key[:12]} (prompt: {prompt[:60]!r}). "
                "Run once with a GPU to populate the cache."
            )

        import torch
        self._ensure_loaded()
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self._processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        kwargs = {"images": images} if images else {}
        inputs = self._processor(text=text, return_tensors="pt", **kwargs)
        inputs = self._coerce_dtypes(inputs)
        inputs = inputs.to(self._input_device())
        n_in = inputs["input_ids"].shape[1]

        t0 = time.time()
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        dt = time.time() - t0

        answer = self._processor.post_process_image_text_to_text(
            out[:, n_in:]
        )[0].strip()

        self.n_calls += 1
        self.gen_seconds += dt
        self.cache.put(key, prompt, answer,
                       {"input_tokens": int(n_in),
                        "output_tokens": int(out.shape[1] - n_in),
                        "seconds": round(dt, 2)})
        return answer

    def report(self) -> str:
        s = self.cache.stats()
        line = f"[patram] cache hits={s['hits']} misses={s['misses']} entries={s['entries']}"
        if self.n_calls:
            line += (f" | {self.n_calls} live calls, "
                     f"{self.gen_seconds / self.n_calls:.1f}s mean")
        return line


# --------------------------------------------------------------------- helpers

def count_page_tokens(image: Image.Image, prompt: str = "give me ocr for this page") -> int:
    """Day-0 measurement: how many tokens does one page actually cost?

    Patram has no GQA (32 kv heads == 32 attention heads), so KV cache is
    0.5 MiB per token. This number sets the whole VRAM budget.
    """
    import os as _os
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        MODEL_ID, trust_remote_code=True, token=_os.environ.get("HF_TOKEN")
    )
    text = proc.tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True,
    )
    n = proc(text=text, images=[image], return_tensors="pt")["input_ids"].shape[1]
    print(f"tokens for one page: {n}  ->  KV cache {n * 0.5 / 1024:.2f} GiB/page at BF16")
    return int(n)
