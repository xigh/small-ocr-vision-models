#!/usr/bin/env python3
"""Embeddings EmbeddingGemma 2 (sentence-transformers, float32) des questions et des pages.

Usage :
  python embed.py questions <questions.json> <sortie.npy>
  python embed.py texte <manifeste.json> <champ|fichier ocr.jsonl> <sortie.npz>     (texte natif « ref » ou transcription OCR)
  python embed.py image <manifeste.json> <corpus/> <budget> <sortie.npz>
  python embed.py controle <corpus/>      (MPS contre CPU : 3 textes, 1 image)
Préfixes (fiche du modèle) : requête « task: search result | query: », document « title: none | text: », image sans préfixe.
"""
import json, re, sys, time
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

REPO, REV = "google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e"
QP, DP = "task: search result | query: ", "title: none | text: "


def load(dev):
    return SentenceTransformer(REPO, revision=REV, device=dev, model_kwargs={"dtype": torch.float32})


def set_budget(m, budget):
    p = m[0].processor
    p.image_processor.max_soft_tokens = budget
    return p


def strip_md(t):
    return t


def enc_images(m, paths, budget):
    set_budget(m, budget)
    out, ntok = [], []
    p = m[0].processor
    for path in paths:
        img = Image.open(path).convert("RGB")
        # contrôle : nombre de jetons image réellement produits
        feats = p(text=[p.image_token], images=[[img]], return_tensors="pt", images_kwargs={"max_soft_tokens": budget})
        ntok.append(int((feats["input_ids"] == p.image_token_id).sum()))
        out.append(m.encode({"image": img}, normalize_embeddings=True, convert_to_numpy=True))
    return np.stack(out), ntok


def main():
    mode = sys.argv[1]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if mode == "controle":
        cdir = sys.argv[2]
        texts = ["Quel est le préavis en période d'essai ?", DP + "Article 14 : période d'essai, préavis réciproque.", DP + "Prime de vacances égale à 10 %."]
        img = f"{cdir}/pages/article-31-p1.jpg"
        res = {}
        for d in ("cpu", dev):
            m = load(d)
            t = m.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            i, n = enc_images(m, [img], 1120)
            res[d] = (t, i, n)
            del m
        t0, i0, n0 = res["cpu"]
        t1, i1, n1 = res[dev]
        print("cos texte cpu/mps :", [round(float(a @ b), 6) for a, b in zip(t0, t1)])
        print("cos image cpu/mps :", round(float(i0[0] @ i1[0]), 6), "jetons image", n0, n1)
        print("cos(question, image page 31) :", round(float(t1[0] @ i1[0]), 4), "cos(question, texte 14) :", round(float(t1[0] @ t1[1]), 4))
        return
    m = load(dev)
    t0 = time.time()
    if mode == "questions":
        qs = json.load(open(sys.argv[2]))
        e = m.encode([QP + q["q"] for q in qs], normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
        np.save(sys.argv[3], e)
        print(f"{len(qs)} questions en {time.time() - t0:.1f} s")
    elif mode == "texte":
        man = json.load(open(sys.argv[2]))
        src = sys.argv[3]
        if src == "ref":
            texts = {x["page"]: x["ref"] for x in man}
        else:
            texts = {json.loads(l)["page"]: json.loads(l)["text"] for l in open(src)}
        pages = [x["page"] for x in man if x["page"] in texts]
        e = m.encode([DP + texts[p] for p in pages], normalize_embeddings=True, convert_to_numpy=True, batch_size=8)
        np.savez(sys.argv[4], emb=e, pages=np.array(pages))
        print(f"{len(pages)} pages ({src}) en {time.time() - t0:.1f} s")
    elif mode == "image":
        man = json.load(open(sys.argv[2]))
        cdir, budget = sys.argv[3], int(sys.argv[4])
        pages = [x["page"] for x in man]
        e, ntok = enc_images(m, [f"{cdir}/pages/{p}.jpg" for p in pages], budget)
        np.savez(sys.argv[5], emb=e, pages=np.array(pages), ntok=np.array(ntok))
        dt = time.time() - t0
        print(f"{len(pages)} images budget {budget} en {dt:.1f} s ({dt / len(pages):.2f} s/page), jetons image min {min(ntok)} max {max(ntok)}")


if __name__ == "__main__":
    main()
