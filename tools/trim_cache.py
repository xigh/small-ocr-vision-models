#!/usr/bin/env python3
"""Trims the Hugging Face API responses of the 25 November 2026 OCR survey to the entries gen_ocr.py can keep.
trim_cache.py <source cache dir> <destination cache dir>
An entry is kept when it is one of the two Gemma 4 references, or when its pipeline tag produces text and its name or
tags speak of OCR or documents, and it declares a safetensors parameter count. gen_ocr.py drops every other entry, so
the generated page is the same with the full or the trimmed files. Every file is written (the page counts them)."""
import glob, json, os, re, sys

src, dst = sys.argv[1], sys.argv[2]
OCRN = re.compile(r"ocr|docling|pars|nougat|dolphin|chandra|surya|reader|kosmos-2\.5|mineru|got-|pdf|markdown|doc", re.I)
PIPES = {"image-text-to-text", "image-to-text", "any-to-any", ""}
REFS = {"google/gemma-4-E2B-it", "google/gemma-4-E4B-it"}

def keep(m):
    pipe = m.get("pipeline_tag") or (m.get("cardData") or {}).get("pipeline_tag") or ""
    name = m["id"].split("/")[-1]
    ok = m["id"] in REFS or (pipe in PIPES and (OCRN.search(name) or "ocr" in (m.get("tags") or [])))
    return bool(ok and (m.get("safetensors") or {}).get("total"))

os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    json.dump([m for m in json.load(open(f)) if keep(m)], open(os.path.join(dst, os.path.basename(f)), "w"), ensure_ascii=False)
