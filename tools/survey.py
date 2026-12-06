#!/usr/bin/env python3
"""OCR survey on Hugging Face, 25 November 2026. The API is used here for SEARCHING only: each query is kept in
data/cache/<name>.json (replayable offline). A 403 or 429 is logged as a limit, never as "nothing found".
Each run appends one line per query to data/releve.log (the log of the 25 November run is in French)."""
import json, os, sys, time, urllib.parse, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
EXP = ["safetensors", "cardData", "config", "tags", "downloads", "likes", "createdAt", "pipeline_tag", "library_name", "lastModified"]
Q = {  # name -> parameters
  "search-ocr": {"search": "ocr"},
  "search-ocr-trending": {"search": "ocr", "sort": "trendingScore"},
  "filter-ocr": {"filter": "ocr"},
  "filter-document": {"filter": "document"},
  "itt-ocr": {"search": "ocr", "pipeline_tag": "image-text-to-text"},
  "itt-doc": {"search": "doc", "pipeline_tag": "image-text-to-text"},
  "itt-pdf": {"search": "pdf", "pipeline_tag": "image-text-to-text"},
  "itt-parse": {"search": "pars", "pipeline_tag": "image-text-to-text"},
  "itt-markdown": {"search": "markdown", "pipeline_tag": "image-text-to-text"},
  "itt-trending": {"pipeline_tag": "image-text-to-text", "sort": "trendingScore"},
  "itt-downloads": {"pipeline_tag": "image-text-to-text"},
}
for n in ["PaddleOCR-VL", "LightOnOCR", "olmOCR", "dots.ocr", "dots.mocr", "granite-docling", "SmolDocling", "MinerU", "Nanonets-OCR",
          "DeepSeek-OCR", "chandra", "GOT-OCR", "HunyuanOCR", "Dolphin", "MonkeyOCR", "Infinity-Parser", "Florence-2", "Kosmos-2.5",
          "nougat", "olmocr", "points-reader", "typhoon-ocr", "RolmOCR", "docling", "gemma-4-E2B", "gemma-4-E4B", "Qianfan-OCR",
          "GLM-OCR", "PP-DocBee", "Logics-Parsing", "MonkeyDoc", "docstrange", "allenai/olmOCR-2"]:
    Q["name-" + n.replace("/", "_")] = {"search": n}
log = open(os.path.join(DATA, "releve.log"), "a")
def get(name, p):
    path = os.path.join(DATA, "cache", name + ".json")
    if os.path.exists(path):
        return json.load(open(path)), "cache"
    q = dict(p); q.setdefault("sort", "downloads"); q.setdefault("limit", "1000")
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(q) + "".join("&expand[]=" + e for e in EXP)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ocr-survey/1"}), timeout=60) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        msg = f"{time.strftime('%F %T')} {name} HTTP {e.code} LIMIT (not a result) {url}"
        print(msg); log.write(msg + "\n"); return None, f"HTTP {e.code}"
    json.dump(d, open(path, "w"))
    time.sleep(0.5)
    return d, "network"
for name, p in Q.items():
    d, src = get(name, p)
    msg = f"{time.strftime('%F %T')} {name} {src} {len(d) if d is not None else '-'} models {json.dumps(p, ensure_ascii=False)}"
    print(msg); log.write(msg + "\n")
