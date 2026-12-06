#!/usr/bin/env python3
"""Mesure R@1, R@3, R@6, MRR (dense pur, cosinus) par bras, sur deux jeux :
  - « 40 » : les 19 articles visés par les 20 questions de questions-20.json + 21 distracteurs (graine 20261125) ;
  - « 90 » : tous les articles (90), les 100 questions de syntec-questions.json.
Unité indexée : la page ; score d'un article = max sur ses pages (rendu normal seulement).
Pages dures : pour chaque question visant l'article 29, 75 ou 31, le rendu normal de l'article est remplacé par sa page dure.
Option --rerank <fichier.json> : scores du reranker (voir rerank.py), appliqués aux 8 premiers articles.

Usage : python evalue.py <manifeste.json> <emb/> <data/> [--rerank-dir rr/] > resultats.txt
"""
import json, os, random, sys
import numpy as np

SEED = 20261125
HARD = {"article-29.docx": "dur-tableau-article-29", "article-75.docx": "dur-deux-colonnes-article-75",
        "article-31.docx": "dur-manuscrite-article-31"}


def load(path):
    z = np.load(path)
    return {p: e for p, e in zip(z["pages"], z["emb"])}


def rank_docs(qe, emb, docs_pages):
    """docs_pages : {doc: [pages]} -> liste des docs triés par score max décroissant, et les scores."""
    sc = {d: max(float(qe @ emb[p]) for p in ps) for d, ps in docs_pages.items()}
    return sorted(sc, key=lambda d: -sc[d]), sc


def metrics(ranks):
    n = len(ranks)
    return {"R@1": 100 * sum(r <= 1 for r in ranks) / n, "R@3": 100 * sum(r <= 3 for r in ranks) / n,
            "R@6": 100 * sum(r <= 6 for r in ranks) / n, "MRR": sum(1 / r for r in ranks) / n, "n": n}


def main():
    man = json.load(open(sys.argv[1]))
    ed, dd = sys.argv[2], sys.argv[3]
    rrdir = sys.argv[sys.argv.index("--rerank-dir") + 1] if "--rerank-dir" in sys.argv else None
    normal = {}
    for x in man:
        if x["kind"] == "normal":
            normal.setdefault(x["doc"], []).append(x["page"])
    q20_p = f"{dd}/questions-20.json"  # jeu de 20 questions non publié : facultatif
    q20 = json.load(open(q20_p)) if os.path.exists(q20_p) else []
    q100 = json.load(open(f"{dd}/syntec-questions.json"))
    gold20 = sorted({q["gold"] for q in q20})
    rest = sorted(d for d in normal if d not in gold20)
    distr = sorted(random.Random(SEED).sample(rest, 40 - len(gold20)))
    sub40 = gold20 + distr
    json.dump({"cibles": gold20, "distracteurs": distr}, open(f"{dd}/sous-ensemble-40.json", "w"), indent=1)
    qe_t = {k: np.load(f"{ed}/q{k}.npy") for k in ("20", "100") if os.path.exists(f"{ed}/q{k}.npy")}
    qe_h = {k: np.load(f"{ed}/h-q{k}.npy") for k in ("20", "100") if os.path.exists(f"{ed}/h-q{k}.npy")}
    arms = [("référence (texte natif)", "ref.npz"), ("B : OCR E2B 1120 + texte", "ocr-1120.npz"), ("B : OCR E2B 280 + texte", "ocr-280.npz"),
            ("A : image 280 jetons", "img-280.npz"), ("A : image 560 jetons", "img-560.npz"),
            ("A : image 1120 jetons", "img-1120.npz"),
            ("herbert référence (texte natif)", "h-ref.npz"), ("herbert B : OCR E2B 280 + texte", "h-ocr.npz"),
            ("herbert A : image 280", "h-img.npz"),
            ("mixte : OCR herbert, emb. transformers", "ocr-h.npz")]
    out = {}
    for name, f in arms:
        try:
            emb = load(f"{ed}/{f}")
        except FileNotFoundError:
            continue
        if rrdir and not os.path.exists(f"{rrdir}/{f.replace('.npz', '')}-100.json"):
            continue  # pas de texte à reclasser (bras image)
        qe = qe_h if f.startswith("h-") else qe_t  # questions embarquées par le même moteur que les pages
        for setname, docs, qs, qk in (("40 articles / 20 questions", sub40, q20, "20"), ("90 articles / 100 questions", list(normal), q100, "100")):
            if not qs:
                continue
            dp = {d: normal[d] for d in docs}
            ranks, per_q = [], []
            for i, q in enumerate(qs):
                order, sc = rank_docs(qe[qk][i], emb, dp)
                r = order.index(q["gold"]) + 1
                if rrdir:
                    rr = json.load(open(f"{rrdir}/{f.replace('.npz', '')}-{qk}.json"))[str(i)]
                    top = order[:8]
                    top = sorted(top, key=lambda d: -max(rr[p] for p in dp[d]))
                    order = top + order[8:]
                    r = order.index(q["gold"]) + 1
                ranks.append(r)
                per_q.append({"q": i, "gold": q["gold"], "rang": r, "top3": order[:3]})
            m = metrics(ranks)
            out[(name, setname)] = (m, per_q)
            print(f"{setname:28s} | {name:26s} | R@1 {m['R@1']:5.1f} R@3 {m['R@3']:5.1f} R@6 {m['R@6']:5.1f} MRR {m['MRR']:.3f} (n={m['n']})")
        # pages dures : remplacer le rendu normal par la page dure, sur les 90 articles
        hard_rows = []
        for doc, hp in HARD.items():
            if hp not in emb:
                continue
            for qk, qs in (("20", q20), ("100", q100)):
                for i, q in enumerate(qs):
                    if q["gold"] != doc:
                        continue
                    docs = list(normal) if qk == "100" else sub40
                    dp = {d: (normal[d] if d != doc else [hp]) for d in docs}
                    dpn = {d: normal[d] for d in docs}
                    rh = rank_docs(qe[qk][i], emb, dp)[0].index(doc) + 1
                    rn = rank_docs(qe[qk][i], emb, dpn)[0].index(doc) + 1
                    hard_rows.append((hp, qk, i, rn, rh))
        for hp, qk, i, rn, rh in hard_rows:
            print(f"   page dure {hp:30s} q{qk}#{i:<3d} rang rendu normal {rn:2d} -> page dure {rh:2d}")
    json.dump({f"{a} || {s}": {"metrics": m, "par_question": pq} for (a, s), (m, pq) in out.items()},
              open(f"{ed}/resultats{'-rerank' if rrdir else ''}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
