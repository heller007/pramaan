"""Find out exactly which tensor is arriving as Byte (uint8).

    python diagnose_inputs.py              # processor only, no model, ~1 min
    python diagnose_inputs.py --with-model # also loads the model (slow)

`NotImplementedError: "LayerNormKernelImpl" not implemented for 'Byte'` means a
uint8 tensor reached a LayerNorm. This prints the dtype of everything the
processor hands the model, so you can see which one it is instead of guessing.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path,
                    default=Path("data/corpus/images/1000_clean.png"))
    ap.add_argument("--with-model", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    from src.patram import MODEL_ID, describe_gpus, recommend_load

    print("MODEL_ID:", MODEL_ID)
    print("torch:", torch.__version__)
    for g in describe_gpus():
        print(f"  gpu{g['index']}: {g['name']} {g['total_gib']} GiB "
              f"sm{g['capability']} bf16={g['bf16']}")
    print("plan:", recommend_load())

    if not a.image.exists():
        print(f"\nno image at {a.image}; run:  python -m src.corpus --n 8 --out data/corpus")
        return 2
    img = Image.open(a.image).convert("RGB")
    print(f"\nimage: {a.image}  {img.size}  mode={img.mode}")

    token = os.environ.get("HF_TOKEN")
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)

    ip = getattr(proc, "image_processor", None)
    if ip is not None:
        print("\nimage_processor:", type(ip).__name__)
        for attr in ("do_rescale", "rescale_factor", "do_normalize",
                     "image_mean", "image_std", "max_crops", "size"):
            if hasattr(ip, attr):
                print(f"  {attr} = {getattr(ip, attr)}")

    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "give me ocr for this page"}]}]
    text = proc.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=text, images=[img], return_tensors="pt")

    print("\n" + "=" * 72)
    print("WHAT THE PROCESSOR RETURNS")
    print("=" * 72)
    culprits = []
    for k, v in inputs.items():
        if torch.is_tensor(v):
            rng = ""
            if v.numel():
                try:
                    rng = f"  min={v.min().item():.4g} max={v.max().item():.4g}"
                except Exception:
                    rng = ""
            flag = ""
            if v.dtype == torch.uint8:
                flag = "   <<<< BYTE - this is the problem"
                culprits.append(k)
            print(f"  {k:22s} {str(v.dtype):16s} {tuple(v.shape)}{rng}{flag}")
        else:
            print(f"  {k:22s} {type(v).__name__}")

    n_tok = inputs["input_ids"].shape[1]
    print(f"\ntokens for this page: {n_tok}  "
          f"-> KV cache {n_tok * 0.5 / 1024:.2f} GiB at BF16 (no GQA)")

    if culprits:
        print(f"\nuint8 tensors: {culprits}")
        if "pixel_values" in culprits:
            print("  pixel_values is raw uint8 - the processor did not rescale/normalise.")
            print("  src/patram.py now rescales and normalises these itself; if the")
            print("  numbers still look wrong, pass do_rescale=True, do_normalize=True.")
    else:
        print("\nNo uint8 tensor from the processor. The Byte tensor is therefore")
        print("coming from inside the model - almost certainly bitsandbytes packing")
        print("4-bit weights as uint8 in a module the custom code touches directly.")
        print("Fix: skip quantisation entirely ->  python eval.py --run --mode shard")

    if a.with_model:
        from src.patram import Patram
        m = Patram()
        m._ensure_loaded()
        print("\n" + "=" * 72)
        print("MODEL PARAMETER DTYPES (first of each kind)")
        print("=" * 72)
        seen = {}
        for name, p in m._model.named_parameters():
            key = str(p.dtype)
            if key not in seen:
                seen[key] = name
        for dt, name in seen.items():
            print(f"  {dt:16s} e.g. {name}")
        print("\ntrying one generate ...")
        print(m.ask("What is the total payable amount?", [img])[:300])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
