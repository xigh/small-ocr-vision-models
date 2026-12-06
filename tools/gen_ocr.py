#!/usr/bin/env python3
"""Builds the document OCR catalog from the Hugging Face survey of 25 November 2026 (data/cache/*.json, replayable
offline) and the model cards read through partial clones (data/model-cards.json): the Markdown tables (CATALOG.md,
and catalog/*.md for the other repositories) and the sortable page docs/index.html.

python3 tools/gen_ocr.py

Same rules as the chat model, embedding and reranker catalogs of the 23 November survey (open source, main publishers,
quantized versions, total stored size of 4B or less, 5.0B for the models announced as 4B), with columns of its own for
OCR. Offline, Python 3 standard library only."""
import glob, html, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
SURVEY = "25 November 2026"
LIMIT_B = 4.0   # largest total stored size kept, in billions
MARGIN_B = 5.0  # largest total kept for a model announced as 4B
RULE = "total size of 4B or less (5.0B for the models announced as 4B)"
FOUR = re.compile(r"(?:^|[-_.])4(?:\.0)?B(?![a-z0-9])", re.I)  # a plain 4B, not A4B (active) nor E4B (effective)
# Exception decided on 6 December 2026: above the 5.0B limit but kept, the reference model of our benchmarks.
# Every other model above the limit is left out, Gemma 4 E4B (8.0B in total) included.
EXCEPTIONS = {"google/gemma-4-E2B-it"}
EXCEPTION_NOTE = ("Gemma 4 E2B is kept as an exception: 5.12B parameters in total, above the 5.0B limit, but 2.3B effective. "
                  "It is the reference model of our benchmarks. Gemma 4 E4B (8.0B in total) is left out.")

OPEN = {"apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "bsd-3-clause-clear", "gpl", "gpl-2.0", "gpl-3.0",
        "lgpl", "lgpl-2.1", "lgpl-3.0", "agpl-3.0", "mpl-2.0", "afl-3.0", "ms-pl", "eupl-1.2", "isc", "unlicense",
        "cc0-1.0", "pddl", "cc-by-4.0", "cc-by-3.0", "cc-by-sa-3.0", "cc-by-sa-4.0", "openmdw-1.0", "openmdw-1.1",
        "cdla-permissive-2.0", "odc-by", "wtfpl", "artistic-2.0", "bsl-1.0", "zlib"}
QUANT = re.compile(r"gguf|awq|gptq|int4|int8|fp8|nvfp4|bnb|4bit|8bit|mlx|onnx|exl2|-ct$|w4a16|w8a8|quant", re.I)
JUNK = re.compile(r"test|tiny-random|random|dummy|debug|eagle|dflash|dspark|captcha", re.I)

# Original publishers of the OCR models found by the survey.
PUB = {"google", "PaddlePaddle", "lightonai", "allenai", "dots-studio", "rednote-hilab", "ibm-granite", "docling-project",
       "opendatalab", "nanonets", "deepseek-ai", "datalab-to", "zai-org", "tencent", "baidu", "nvidia", "openbmb",
       "xiaomi-research", "ATH-MaaS", "infly", "zenosai", "echo840", "stepfun-ai", "microsoft", "ByteDance",
       "typhoon-ai", "facebook", "reducto", "Logics-MLLM", "numind", "mistralai", "HuggingFaceTB", "naver-clova-ix"}
OCRN = re.compile(r"ocr|docling|pars|nougat|dolphin|chandra|surya|reader|kosmos-2\.5|mineru|got-|pdf|markdown|doc", re.I)
PIPES = {"image-text-to-text", "image-to-text", "any-to-any", ""}
REFS = {"google/gemma-4-E2B-it"}

# ---------------------------------------------------------------- Herbert
# Architectures the public Herbert code recognizes, checked on 6 December 2026 in github.com/xigh/herbert-jit-q4, branch
# multi-modeles at 86410a8 (3 December 2026; `main` is still 0.1.0, 64024f2), in src/core/config.rs, src/engine/vision.rs,
# vision_qwen.rs, vision_lfm3.rs, and in github.com/xigh/herbert-rs at 44c9a83 (crates/core/src/config.rs, crates/vision).
# What the branch added since 0.1.0 changes no image model here: Qwen3-VL-Embedding is read as text only, and llama,
# apertus and nemotron are text models. It adds the causal image mask of Gemma 4 E2B/E4B and the 1120-token budget (038dd72).
HERBERT_CHECKED = "6 December 2026"
HERBERT_VISION = {"gemma4", "gemma4_unified", "qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe", "lfm3_vl", "mistral3"}
HERBERT_TEXT = {"qwen2", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "smollm3", "gemma4", "gemma4_text",
                "ministral3", "mistral", "granite", "granitemoe", "granitemoehybrid", "lfm2", "lfm2_moe", "lfm3"}
# Image models whose decoder belongs to a text family Herbert reads (Qwen2, Qwen3, Qwen3.5), while no public loader
# accepts their `model_type`: the vision tower, the connector and the packaging would have to be ported.
TEXT_DECODER = {"qwen2_vl": "Qwen2", "qwen2_5_vl": "Qwen2", "mineru2_qwen": "Qwen2", "lighton_ocr": "Qwen3",
                "minicpm_ocr": "Qwen3.5"}
# Models of our OCR benchmark (25 and 26 November 2026, 103 pages, transformers bf16 on the GPU of an Apple Silicon Mac).
OURS = {
    "google/gemma-4-E2B-it": "normalized CER median 0.08%, mean 0.71% at 1120 image tokens (transformers bf16, MPS, 5.4 s/page on average); 1.9% / 4.8% at 280 tokens; Herbert Q4 on CPU, 25 Nov 2026: mean 70.8% at 280 tokens without the causal image mask, 0.94% at 1120 tokens with it (development build; the fix is public in the branch multi-modeles, 038dd72, not in main)",
    "ibm-granite/granite-docling-258M": "CER 1.42% mean / 0.40% median (docling prompt; one page loops); table 1.4%, two columns 0.7%, handwriting 0; R@1 66 (75 with rerank); 2.6 s/page GPU, 11.7 s/page CPU f32 (transformers)",
    "lightonai/LightOnOCR-3-0.8B": "CER 0.008% mean / 0 median, hard pages without error; R@1 64 (75 with rerank); 7.5 s/page GPU (3796 image tokens)",
    "xiaomi-research/Xiaomi-OCR-0": "CER 0.018% mean / 0 median (literal prompt; 0.047% with the publisher's); R@1 64 (78 with rerank); 8.0 s/page GPU",
    "ATH-MaaS/OvisOCR3": "CER 0.010% mean / 0 median, hard pages without error; R@1 66 (77 with rerank); 7.6 s/page GPU",
    "PaddlePaddle/PaddleOCR-VL-1.6": "CER 0.097% mean / 0 median (full page, without the layout detector); R@1 66 (76 with rerank); 1.9 s/page GPU",
    "lightonai/LightOnOCR-2-1B": "CER 0.005% mean / 0 median, hard pages without error; R@1 64 (75 with rerank); 3.8 s/page GPU",
}
MEASURED = set(OURS)

# Repositories whose `model_type` matches a recognized one while their content differs.
HER_OVERRIDE = {i: (None, "unclear: mistral3 packaging around a Qwen3 decoder, not checked in Herbert")
                for i in ("lightonai/LightOnOCR-2-1B", "lightonai/LightOnOCR-3-1B")}

def herbert(mid, mt):
    if mid in HER_OVERRIDE:
        return HER_OVERRIDE[mid]
    if mt in HERBERT_VISION:
        return 2, "recognized"
    if mt in HERBERT_TEXT:
        return 1, "text part only"
    if mt in TEXT_DECODER:
        return 0, f"no ({TEXT_DECODER[mt]} decoder family)"
    return (0, "no") if mt else (None, "unknown")

# Architecture read in config.json (partial clone, 25 November 2026): more precise than the card when both exist.
ARCH = {
    "ibm-granite/granite-docling-258M": "Idefics3: SigLIP2 base patch16-512 (768×12) + llama decoder 576×30 (Granite 165M)",
    "docling-project/SmolDocling-256M-preview": "Idefics3: SigLIP base (768) + llama decoder 576×30 (SmolLM2 135M)",
    "lightonai/LightOnOCR-2-1B": "Pixtral ViT 1024×24 (patch 14) + Qwen3 decoder 1024×28",
    "lightonai/LightOnOCR-3-1B": "Pixtral ViT 1024×24 (patch 14) + Qwen3 decoder 1024×28",
    "lightonai/LightOnOCR-3-0.8B": "Qwen3.5-0.8B: qwen3_5 vision 768×12 (patch 16) + Qwen3.5 decoder 1024×24",
    "xiaomi-research/Xiaomi-OCR-0": "Qwen3.5-0.8B: qwen3_5 vision 768×12 (patch 16) + Qwen3.5 decoder 1024×24",
    "ATH-MaaS/OvisOCR3": "Qwen3.5-0.8B: qwen3_5 vision 768×12 (patch 16) + Qwen3.5 decoder 1024×24",
    "datalab-to/surya-ocr-2.5": "Qwen3.5: qwen3_5 vision 768×12 (patch 16) + Qwen3.5 decoder 1024×24",
    "PaddlePaddle/PaddleOCR-VL-1.6": "NaViT (SigLIP-like 1152×27, patch 14) + ERNIE-4.5-0.3B (1024×18); remote code",
    "zai-org/GLM-OCR": "CogViT glm_ocr 1024×24 (patch 14) + GLM decoder 1536×16",
    "tencent/HunyuanOCR": "ViT hunyuan_vl 1152×27 (patch 16) + Hunyuan decoder 1024×24",
    "opendatalab/MinerU2.5-Pro-2605-1.2B": "Qwen2-VL: ViT 896×32 (patch 14) + Qwen2 decoder 896×24 (0.5B)",
    "opendatalab/MinerU2.5-2509-1.2B": "Qwen2-VL: ViT (patch 14) + Qwen2 decoder 0.5B",
    "openbmb/MiniCPM-OCR-1.0": "SigLIP 1152×27 (patch 14) + Qwen3.5 decoder 1024×24",
    "zenosai/MonkeyOCRv2-B-Parsing": "MonkeyOCR ViT 1024×12 (patch 14) + decoder 1024×28; remote code",
    "nvidia/Nemotron-3.5-Parse": "C-RADIOv4 + mBART decoder 1024×10; remote code",
}
EXTRA_NOTE = {
    "datalab-to/surya-ocr-2.5": "Modified OpenRAIL-M license: commercial use forbidden above 5 M$ of revenue or funding (LICENSE file).",
    "datalab-to/chandra-ocr-2": "Datalab OpenRAIL-M license (same family as Surya: commercial restriction to check).",
    "zai-org/GLM-OCR": "Prompts per element (\"Text Recognition:\"); the full page goes through the SDK and PP-DocLayoutV3.",
    "PaddlePaddle/PaddleOCR-VL-1.6": "transformers does the OCR per element; the card recommends the Paddle pipeline for the full page.",
    "openbmb/MiniCPM-OCR-Jev": "Not an OCR model: a judge (binary classification head on Qwen3.5-2B), per the card.",
    "google/gemma-4-E2B-it": "Nanonets leaderboard (user, unknown protocol): olmOCR-Bench 38.2. Reference of this catalog: our OCR measurements start from this chat model (QAT q4_0 version).",
}
# Effective size of the Gemma 4 E2B reference, from their model card (read on 25 November 2026).
CARD_SIZE = {"google/gemma-4-E2B-it": (2300, "effective", "model card (read 25 Nov 2026): 2.3B effective")}

def lic_of(m):
    l = (m.get("cardData") or {}).get("license")
    if isinstance(l, list):
        l = l[0] if len(l) == 1 else ",".join(l)
    if not l:
        for t in m.get("tags") or []:
            if t.startswith("license:"):
                return t[8:]
    return l or ""

def active(mid, m, p, mt):
    if mid in CARD_SIZE:
        return CARD_SIZE[mid]
    cf = m.get("config") or {}
    n, k = cf.get("num_experts"), cf.get("num_experts_per_tok")
    if (isinstance(k, int) and k > 0 and (n is None or n > 1)) or "moe" in (mt or ""):
        return None, "active", "unknown (mixture of experts, active size not published in the survey data)"
    if mt:
        return p, "dense", "config.json: no experts"
    return None, "", "unknown (no config.json in the survey data)"

cards, frsrc = {}, ""
for c in json.load(open(os.path.join(DATA, "model-cards.json"), encoding="utf-8")):
    if c.get("id") == "_benchpdf2md":
        frsrc = c.get("src") or ""
    else:
        cards[c["id"]] = c

# An id can appear in several query results; only some copies carry `config`: merge them.
files = sorted(glob.glob(f"{DATA}/cache/*.json"))
models = {}
for f in files:
    for m in json.load(open(f)):
        cur = models.setdefault(m["id"], {})
        for key, val in m.items():
            if val and not cur.get(key):
                cur[key] = val

rows = []
for mid, m in models.items():
    tags = m.get("tags") or []
    pipe = m.get("pipeline_tag") or (m.get("cardData") or {}).get("pipeline_tag") or ""
    name = mid.split("/")[-1]
    if mid not in REFS:
        if pipe not in PIPES or not (OCRN.search(name) or "ocr" in tags) or (pipe == "" and mid not in cards):
            continue
        if re.search(r"gemma", name, re.I):
            continue  # community copies of Gemma 4 named "-ocr" are fine-tunes: only the official reference stays
    total = (m.get("safetensors") or {}).get("total") or 0
    if not total:
        continue  # total unknown: not listed
    mg, over = "", ""
    if total > LIMIT_B * 1e9:
        b0 = (m.get("cardData") or {}).get("base_model")
        b0 = (b0[0] if b0 else "") if isinstance(b0, list) else (b0 or "")
        ann = "name" if FOUR.search(name) else ("base model" if b0 and FOUR.search(b0.split("/")[-1]) else "")
        if total <= MARGIN_B * 1e9 and ann:
            mg = f"announced 4B ({ann}), kept up to 5.0B total"
        elif mid in EXCEPTIONS:
            over = "above the 5.0B limit, kept as an exception: reference model of our benchmarks"
        else:
            continue
    cd = m.get("cardData") or {}
    lic = lic_of(m)
    b = cd.get("base_model")
    b = (b[0] if b else "") if isinstance(b, list) else (b or "")
    lang = cd.get("language")
    lang = ", ".join(lang) if isinstance(lang, list) else (lang or "")
    a = mid.split("/")[0]
    c = cards.get(mid, {})
    p = round(total / 1e6)
    mt = (m.get("config") or {}).get("model_type") or ""
    act, ak, asrc = active(mid, m, p, mt)
    h, hl = herbert(mid, mt)
    r = {"id": mid, "a": a, "p": p, "act": act, "ak": ak, "asrc": asrc, "d": (m.get("createdAt") or "")[:10],
         "dl": m.get("downloads") or 0, "lic": lic, "open": all(x.strip().lower() in OPEN for x in lic.split(",")) if lic else False,
         "mt": mt, "base": b,
         # At an original publisher, only the name says "quantized": the base_model:quantized: tag is also set on
         # complete models (SmolDocling-256M-preview has it).
         "q": bool(QUANT.search(mid) or (a not in PUB and any(t.startswith("base_model:quantized:") for t in tags))),
         # Original publisher, a name about OCR or documents (not a general VLM tagged "ocr"), not a PP-OCR detector
         # or line recognizer.
         "pub": a in PUB and not JUNK.search(mid) and bool(OCRN.search(name) or mid in REFS) and not re.search(r"PP-OCR|_det|_rec", name),
         "ref": mid in REFS, "cur": bool(c),
         "arch": ARCH.get(mid) or c.get("architecture") or "", "out": c.get("output") or "", "note": c.get("note") or "",
         "omni": c.get("omnidoc") or "", "olmo": c.get("olmocr") or "", "frb": c.get("fr_bench") or "",
         "src": c.get("src_scores") or "", "frsrc": frsrc, "h": h, "ms": mid in MEASURED,
         "ours": OURS.get(mid, ""), "mg": mg, "over": over}
    r["hl"] = (hl + ", measured" if h else ("measured, " + hl if hl.startswith("unclear") else "measured, not in public Herbert")) if r["ms"] else hl
    if c:
        r["fr"], r["langs"] = c.get("french") or "not announced", c.get("langs") or ""
    else:
        r["fr"] = "yes" if re.search(r"(^|, )fr(,|$)", lang) else ("multilingual" if "multilingual" in lang else "")
        r["langs"] = lang
    if mid in EXTRA_NOTE:
        r["note"] = (r["note"] + " " if r["note"] else "") + EXTRA_NOTE[mid]
    if JUNK.search(mid) or mid == "openbmb/MiniCPM-OCR-Jev":
        r["pub"] = False
    for k, pre in (("omni", r"OmniDocBench[- ]?"), ("olmo", r"olmOCR[- ]?Bench[- ]?")):
        r[k] = re.sub(r"^\s*" + pre, "", r[k], flags=re.I).strip()
    rows.append(r)

REFS_TEXT = [
    "**Gemma 4 E2B** (QAT q4_0 version), 103 pages of a French collective agreement (Syntec) rendered at 200 DPI and degraded like a scan, Markdown transcription prompt, greedy decoding: normalized CER **median 0.08%, mean 0.71%** at 1120 image tokens (transformers bf16 on MPS, 5.4 s/page on average, no page looping); median 1.9%, mean 4.8% at 280 tokens (one loop). Hard pages at 1120: table 1.8%, two columns 27.6%, pseudo-handwriting 0.5%. Indexed afterwards, the OCR text comes close to the native text (R@1 64 compared to 66 on 100 questions; 77 compared to 76 after rerank).",
    "**In Herbert on 25 November 2026** (Q4, fixed budget of 280 image tokens): mean CER 70.8%, median 56.2%, compared to 4.8% and 1.9% for transformers at the same budget. The cause was neither the Q4 weights nor the image input but the attention mask of the image tokens: that build made them bidirectional on the sliding-window layers, where transformers keeps them causal for E2B and E4B. A build with the causal mask, measured the same evening on an x86-64 CPU, read the pages at a mean CER of 4.1% (280 tokens) and 0.94% (1120 tokens); that fix is public in the branch `multi-modeles` of herbert-jit-q4 (commit `038dd72`, head `86410a8`), not in `main` (`64024f2`), and the pages weren't measured again with the public branch.",
    "**Gemma 4 E4B** (8.0B in total, left out of the catalog by the size rule): not measured by us. Published by Google: OmniDocBench 1.5, edit distance 0.181 at 1120 tokens (E2B 0.290; lower is better).",
    "**Six small OCR models** measured on the same pages (column \"Our measurements\"): the five from 0.85 to 1.01B read under 0.1% CER, median zero, tables and two columns included; Granite-Docling-258M at 1.4%. Retrieval recall is within the noise of the native text for all of them.",
    "The times are on the GPU of an Apple Silicon Mac (MPS), not on the CPU of an 8 GB machine.",
]

# ---------------------------------------------------------------- Markdown
def fmt_m(p):
    return "unknown" if p is None else (f"{p / 1000:.2f}B" if p >= 1000 else f"{p}M")

def fmt_n(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else (f"{round(n / 1e3)}k" if n >= 1e3 else str(n))

def cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ") if s not in (None, "") else "-"

def scores(r):
    s = []
    if r["omni"]:
        s.append(f"OmniDocBench {r['omni']}")
    if r["olmo"]:
        s.append(f"olmOCR-Bench {r['olmo']}")
    if r["frb"]:
        s.append(f"French benchmark {r['frb']}")
    return "; ".join(s)

def md_table(rs, full):
    head = ["Model", "Total", "Effective / active", "Source of the active size", "Architecture", "Herbert"] + (
        ["French", "Output", "Published scores", "Our measurements", "Notes"] if full else []) + ["License", "Downloads (30 d)", "Created"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rs:
        kind = {"active": " (MoE)", "effective": " (effective)", "dense": " (dense)"}.get(r["ak"], "")
        cells = [f"[{r['id']}](https://huggingface.co/{r['id']})" + (" (reference)" if r["ref"] else ""),
                 fmt_m(r["p"]) + (f" ({r['over']})" if r["over"] else (" (4B margin)" if r["mg"] else "")),
                 fmt_m(r["act"]) + (kind if r["act"] is not None else ""), r["asrc"], r["arch"] or r["mt"], r["hl"]] + (
            [r["fr"], r["out"], scores(r), r["ours"], r["note"]] if full else []) + [
            r["lic"] + (" (open)" if r["open"] else ""), fmt_n(r["dl"]), r["d"]]
        out.append("| " + " | ".join(cell(c) for c in cells) + " |")
    return "\n".join(out)

def key(r):
    return (not r["ref"], r["act"] if r["act"] is not None else r["p"], r["p"], r["id"].lower())

main = sorted([r for r in rows if r["ref"] or (r["pub"] and not r["q"])], key=key)
rest = sorted([r for r in rows if not (r["ref"] or (r["pub"] and not r["q"]))], key=key)
md = ["# Document OCR models: catalog", "",
      f"Generated by `tools/gen_ocr.py` from the Hugging Face survey of {SURVEY} (`data/`). Columns, sources and rules: [README](README.md). "
      "Sortable and filterable version: [`docs/index.html`](docs/index.html).", "",
      f"{len(rows)} models in all, {RULE}: rule in the [README](README.md#which-models). This page lists the {len(main)} models from their original publisher, without quantized "
      f"versions, the Gemma 4 E2B reference first. The {len(rest)} others (copies, fine-tunes and quantized versions from other accounts) are in "
      "[`catalog/`](catalog/) and in the HTML page.", "",
      "> [!NOTE]", "> " + EXCEPTION_NOTE, "",
      f"Herbert column checked on {HERBERT_CHECKED} in the public Herbert code (herbert-jit-q4, branch `multi-modeles` at `86410a8`; README: [Herbert support](README.md#herbert-support)).", "",
      "## References and our measurements", ""] + [f"- {t}" for t in REFS_TEXT] + ["", "## Models", "", md_table(main, True), ""]
open(os.path.join(ROOT, "CATALOG.md"), "w", encoding="utf-8").write("\n".join(md))

os.makedirs(os.path.join(ROOT, "catalog"), exist_ok=True)
for f in glob.glob(os.path.join(ROOT, "catalog", "*.md")):
    os.remove(f)
index = ["# Document OCR models: other repositories", "",
         f"Copies, fine-tunes and quantized versions from other accounts, and quantized versions from the publishers, from the survey of {SURVEY}. "
         "Split by total size so that each page stays readable on github.com. The main table is [CATALOG.md](../CATALOG.md); "
         "the [HTML page](../docs/index.html) sorts and filters everything.", ""]
for lo, hi, slug in [(0, 1500, "under-1.5B"), (1500, 10**9, "1.5B-to-")]:
    part = [r for r in rest if lo <= r["p"] < hi]
    if not part:
        continue
    if slug.endswith("-to-"):
        slug += "4B" if max(r["p"] for r in part) <= LIMIT_B * 1000 else "5B"
    index.append(f"- [{slug.replace('-', ' ')}]({slug}.md): {len(part)} models"
                 + (" (above 4B, only the models announced as 4B, up to 5.0B)" if slug.endswith("-to-5B") else ""))
    open(os.path.join(ROOT, "catalog", f"{slug}.md"), "w", encoding="utf-8").write("\n".join([
        f"# Document OCR models: other repositories, {slug.replace('-', ' ')}", "",
        f"Generated by `tools/gen_ocr.py`, survey of {SURVEY}. Columns: [README](../README.md).", "", md_table(part, False), ""]))
open(os.path.join(ROOT, "catalog", "README.md"), "w", encoding="utf-8").write("\n".join(index) + "\n")

# ---------------------------------------------------------------- HTML
def md_inline(t):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(t, quote=False))

for r in rows:
    r["sz"] = r["act"] if r["act"] is not None else r["p"]
tpl = open(os.path.join(HERE, "template-ocr.html"), encoding="utf-8").read()
page = (tpl.replace("__RULE__", html.escape(RULE)).replace("__EXCEPTION__", " " + html.escape(EXCEPTION_NOTE)).replace("__DATE__", SURVEY).replace("__CHECKED__", HERBERT_CHECKED).replace("__N__", str(len(rows)))
        .replace("__NQ__", str(len(files))).replace("__REFS__", "<ul>" + "".join(f"<li>{md_inline(t)}</li>" for t in REFS_TEXT) + "</ul>")
        .replace("__DATA__", json.dumps(rows, ensure_ascii=False, separators=(",", ":"))))
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8").write(page)
print(f"ocr: {len(rows)} rows, {len(main)} in CATALOG.md, {len(rest)} in catalog/, {sum(r['cur'] for r in rows)} cards read, "
      f"active unknown: {sum(r['act'] is None for r in rows)} ({sum(r['act'] is None for r in main)} in the main table)")
from collections import Counter
print("  sources:", Counter(r["asrc"] for r in rows).most_common())
print("  Herbert:", Counter(r["hl"] for r in main).most_common())
print("  max total kept:", max(r["p"] for r in rows), "| above 4.0B without margin or exception:", [r["id"] for r in rows if r["p"] > 4000 and not (r["mg"] or r["over"])])
print("  4B margin:", [(r["id"], r["p"], r in main) for r in rows if r["mg"]])
print("  above 5.0B, kept as exceptions:", [(r["id"], r["p"], "measured" if r["ms"] else "named") for r in rows if r["over"]])
