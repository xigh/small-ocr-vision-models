#!/usr/bin/env python3
"""Où part le temps d'une page : tour de vision seule, préremplissage (1 jeton), puis 64 jetons. Une page, MPS ou CPU.

Usage : python prof.py <modèle> <page> <côté long en px, 0 = image d'origine> [mps|cpu] [jetons décodés, défaut 64]
"""
import sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from ocr_banc import MODELES, consigne

key, pid, side = sys.argv[1], sys.argv[2], int(sys.argv[3])
dev = sys.argv[4] if len(sys.argv) > 4 else "mps"
dt = torch.bfloat16 if dev == "mps" else torch.float32
repo, rev, _, _ = MODELES[key]
proc = AutoProcessor.from_pretrained(repo, revision=rev)
model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=dt).to(dev).eval()
img = Image.open(f"corpus/pages/{pid}.jpg").convert("RGB")
if side:
    s = side / max(img.size)
    img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.LANCZOS)
p = consigne(key, "editeur")
content = [{"type": "image", "image": img}] + ([{"type": "text", "text": p}] if p else [])
inp = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
                               return_dict=True, return_tensors="pt").to(dev)
inp["pixel_values"] = inp["pixel_values"].to(dt)


def sync():
    if dev == "mps":
        torch.mps.synchronize()


def chrono(f):
    sync(); t = time.time(); f(); sync(); return time.time() - t


N = int(sys.argv[5]) if len(sys.argv) > 5 else 64
print(f"{key} {dev} image {img.size} -> {inp['input_ids'].shape[1]} jetons d'entrée", flush=True)
with torch.inference_mode():
    tv = chrono(lambda: model.model.get_image_features(pixel_values=inp["pixel_values"], image_grid_thw=inp.get("image_grid_thw")))
    print(f"  vision {tv:.1f} s", flush=True)
    t1 = chrono(lambda: model.generate(**inp, max_new_tokens=1, do_sample=False, use_cache=True))
    print(f"  préremplissage (vision comprise) {t1:.1f} s", flush=True)
    tn = chrono(lambda: model.generate(**inp, max_new_tokens=N + 1, do_sample=False, min_new_tokens=N + 1, use_cache=True))
    print(f"  décodage {(tn - t1) / N * 1000:.0f} ms/jeton (sur {N} jetons)", flush=True)
