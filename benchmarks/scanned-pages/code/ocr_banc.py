#!/usr/bin/env python3
"""Banc des petits OCR (transformers, une page par appel, décodage glouton), calqué sur ocr.py.

Usage : python ocr_banc.py <modèle> <editeur|litteral> <corpus/> <liste pages> <sortie.jsonl> [--device mps|cpu] [--threads N] [--max-new N]
Modèles : voir MODELES. Révisions du 25 novembre 2026 (PETITS-OCR.md).
use_cache=True forcé : la config de LightOnOCR-3 porte use_cache false (reste d entraînement), sans cache chaque jeton recalcule la page.
Chaque ligne : {page, modele, consigne, n_img_tokens, n_in, n_out, s, tronque, mem_mps, rss, raw, text}
  raw  : sortie décodée SANS retirer les jetons spéciaux (les DocTags et l'OTSL en sont parfois) ;
  text : raw converti en texte par convert.to_text (même conversion pour tous), c'est lui qui est mesuré et embarqué.
Reprend là où il s'est arrêté. Écrit une ligne « RESUME » sur stdout à la fin.
"""
import json, os, resource, sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import to_text  # noqa: E402

LITTERAL = ("Transcribe all the text of this scanned page exactly as it is written, in reading order, "
            "including the headers, footers, titles, lists and tables. Do not translate, correct, summarize "
            "or add anything. Output only the transcribed text.")

XIAOMI = ("Extract all information from the main body of the document image and represent it in markdown format, "
          "ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be "
          "represented using LATEX format, and the parsing should be organized according to the reading order.")

# clé : (dépôt, révision, consigne de l'éditeur (None = image seule ; "fichier:" = fichier du dépôt), format de sortie)
MODELES = {
    "granite-docling": ("ibm-granite/granite-docling-258M", "982fe3b40f2fa73c365bdb1bcacf6c81b7184bfe",
                        "Convert this page to docling.", "doctags"),
    "lightonocr3": ("lightonai/LightOnOCR-3-0.8B", "36d8636925327c671bd8e479c517a004f7566bd9", None, "md"),
    "xiaomi-ocr0": ("xiaomi-research/Xiaomi-OCR-0", "bbd8cf8d21f256b3644b44cb860f3a7cecb93c30", XIAOMI, "md"),
    "ovisocr3": ("ATH-MaaS/OvisOCR3", "5b252386ba615bd464a5a26597560eaba87dae5c", "fichier:prompts/plain_ocr.txt", "md"),
    "paddleocr-vl": ("PaddlePaddle/PaddleOCR-VL-1.6", "132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd", "OCR:", "md"),
    "lightonocr2": ("lightonai/LightOnOCR-2-1B", "be7c41313c30e940fe5571de59e5fabc779e00c8", None, "md"),
    "glm-ocr": ("zai-org/GLM-OCR", "2e85a62840ccac27daa451df36c736c4636b8628", "Text Recognition:", "md"),
}


# Classes imposées par la fiche quand l'Auto* se trompe : pour LightOnOCR-2, AutoModelForImageTextToText charge
# Mistral3ForConditionalGeneration, dont les noms de poids de vision ne correspondent pas (tour laissée aléatoire).
CLASSES = {"lightonocr2": ("LightOnOcrForConditionalGeneration", "LightOnOcrProcessor")}


def consigne(key, mode):
    repo, rev, p, _ = MODELES[key]
    if mode == "litteral":
        return LITTERAL
    if p and p.startswith("fichier:"):
        return open(hf_hub_download(repo, p[8:], revision=rev)).read().strip()
    return p


def main():
    a = sys.argv[1:]
    opt = {}
    for k in ("--device", "--threads", "--max-new", "--dtype"):
        if k in a:
            i = a.index(k)
            opt[k] = a[i + 1]
            del a[i:i + 2]
    key, mode, cdir, plist, out = a
    repo, rev, _, fmt = MODELES[key]
    dev = opt.get("--device", "mps")
    if "--threads" in opt:
        torch.set_num_threads(int(opt["--threads"]))
    max_new = int(opt.get("--max-new", 2500))
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[opt.get("--dtype", "bf16" if dev == "mps" else "f32")]
    prompt = consigne(key, mode)
    pages = [l.strip() for l in open(plist) if l.strip()]
    done = {json.loads(l)["page"] for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    import transformers
    mcls, pcls = CLASSES.get(key, ("AutoModelForImageTextToText", "AutoProcessor"))
    proc = getattr(transformers, pcls).from_pretrained(repo, revision=rev)
    model = getattr(transformers, mcls).from_pretrained(repo, revision=rev, dtype=dtype).to(dev).eval()
    npar = sum(p.numel() for p in model.parameters())
    print(f"{key} ({repo}@{rev[:7]}, {type(model).__name__}, {npar / 1e6:.0f} M param.) chargé en {time.time() - t0:.1f} s "
          f"sur {dev} en {dtype}, threads {torch.get_num_threads()}, consigne {mode} : {prompt!r}, {len(pages)} pages, {len(done)} déjà faites",
          flush=True)
    tok = proc.tokenizer
    img_tok_id = getattr(proc, "image_token_id", None)
    if img_tok_id is None and hasattr(proc, "image_token"):
        img_tok_id = tok.convert_tokens_to_ids(proc.image_token)
    stats = []
    with open(out, "a") as fo:
        for pid in pages:
            if pid in done:
                continue
            img = Image.open(f"{cdir}/pages/{pid}.jpg").convert("RGB")
            content = [{"type": "image", "image": img}]
            if prompt:
                content.append({"type": "text", "text": prompt})
            msgs = [{"role": "user", "content": content}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(dev)
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(dtype)
            n_img = int((inp["input_ids"] == img_tok_id).sum()) if img_tok_id is not None else -1
            n_in = inp["input_ids"].shape[1]
            if dev == "mps":
                torch.mps.synchronize()
            t = time.time()
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, use_cache=True)
            if dev == "mps":
                torch.mps.synchronize()
            s = time.time() - t
            new = gen[0, n_in:]
            raw = tok.decode(new, skip_special_tokens=False)
            text = to_text(raw, fmt, img)
            mem = torch.mps.driver_allocated_memory() if dev == "mps" else 0
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # octets sur macOS
            rec = {"page": pid, "modele": key, "consigne": mode, "budget": key, "n_img_tokens": n_img, "n_in": n_in,
                   "n_out": int(new.shape[0]), "s": round(s, 2), "tronque": int(new.shape[0]) >= max_new,
                   "mem_mps": mem, "rss": rss, "device": dev, "dtype": str(dtype), "threads": torch.get_num_threads(), "raw": raw, "text": text}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            stats.append(rec)
            print(f"{pid}\timg {n_img}\tin {n_in}\tout {rec['n_out']}\t{s:.1f} s\tmps {mem / 2**30:.2f} Gio\t"
                  f"{'TRONQUÉ' if rec['tronque'] else ''}", flush=True)
    if stats:
        print(f"RESUME {key} {mode} {dev} : {len(stats)} pages, s/page moy {sum(r['s'] for r in stats) / len(stats):.2f}, "
              f"mps max {max(r['mem_mps'] for r in stats) / 2**30:.2f} Gio, rss max {max(r['rss'] for r in stats) / 2**30:.2f} Gio, "
              f"tronquées {sum(r['tronque'] for r in stats)}, total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
