#!/usr/bin/env python3
"""OCR des pages par Gemma 4 E2B (transformers, MPS, bf16), une page par appel, décodage glouton.

Usage : python ocr.py <dossier modèle> <corpus/> <liste de pages (une par ligne)> <budget jetons image> <sortie.jsonl>
Reprend là où il s'est arrêté (pages déjà dans la sortie sautées).
Chaque ligne : {page, budget, n_img_tokens, n_in, n_out, s, tronque, text}
"""
import json, os, sys, time
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = ("Transcris fidèlement tout le texte de cette page scannée, en Markdown, dans l'ordre de lecture. "
          "Conserve les titres, les paragraphes, les listes et les tableaux (en tableau Markdown). "
          "Recopie le texte exactement tel qu'il est écrit : ne corrige rien, ne résume rien, n'ajoute aucun commentaire.")
MAX_NEW = 2500


def main():
    mdir, cdir, plist, budget, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    pages = [l.strip() for l in open(plist) if l.strip()]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["page"] for l in open(out)}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(mdir)
    proc.image_processor.max_soft_tokens = budget
    model = AutoModelForImageTextToText.from_pretrained(mdir, dtype=torch.bfloat16).to(dev).eval()
    print(f"chargé en {time.time() - t0:.1f} s sur {dev}, budget {budget}, {len(pages)} pages, {len(done)} déjà faites", flush=True)
    img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token) if hasattr(proc, "image_token") else None
    with open(out, "a") as fo:
        for pid in pages:
            if pid in done:
                continue
            img = Image.open(f"{cdir}/pages/{pid}.jpg").convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", images_kwargs={"max_soft_tokens": budget}).to(dev)
            n_img = int((inp["input_ids"] == img_tok).sum()) if img_tok is not None else -1
            n_in = inp["input_ids"].shape[1]
            if dev == "mps":
                torch.mps.synchronize()
            t = time.time()
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
            if dev == "mps":
                torch.mps.synchronize()
            s = time.time() - t
            new = gen[0, n_in:]
            text = proc.decode(new, skip_special_tokens=True)
            rec = {"page": pid, "budget": budget, "n_img_tokens": n_img, "n_in": n_in, "n_out": int(new.shape[0]),
                   "s": round(s, 2), "tronque": int(new.shape[0]) >= MAX_NEW, "text": text}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"{pid}\tbudget {budget}\timg {n_img}\tin {n_in}\tout {rec['n_out']}\t{s:.1f} s\t{'TRONQUÉ' if rec['tronque'] else ''}", flush=True)
    print(f"fin en {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
