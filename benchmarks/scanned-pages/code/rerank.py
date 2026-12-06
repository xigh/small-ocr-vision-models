#!/usr/bin/env python3
"""Scores bge-reranker-v2-m3 (herbert-jit /v1/rerank, Q4) des pages des 8 premiers articles du dense, par bras texte.

Usage : python rerank.py <url> <manifeste.json> <emb/> <data/> <bras.npz> <textes: ref|ocr.jsonl> <rr/>
Écrit rr/<bras>-20.json et rr/<bras>-100.json : {indice question: {page: score}}.
Les 8 premiers articles viennent du même classement dense que evalue.py (max des pages normales ; 40 ou 90 articles).
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herbert import post  # noqa: E402


def main():
    url, man_p, ed, dd, arm, src, rrd = sys.argv[1:8]
    man = json.load(open(man_p))
    texts = {x["page"]: x["ref"] for x in man} if src == "ref" else {json.loads(l)["page"]: json.loads(l)["text"] for l in open(src)}
    normal = {}
    for x in man:
        if x["kind"] == "normal":
            normal.setdefault(x["doc"], []).append(x["page"])
    z = np.load(f"{ed}/{arm}")
    emb = {p: e for p, e in zip(z["pages"], z["emb"])}
    has20 = os.path.exists(f"{dd}/questions-20.json")  # jeu de 20 questions non publié : facultatif
    sub = json.load(open(f"{dd}/sous-ensemble-40.json")) if has20 else {"cibles": [], "distracteurs": []}
    sub40 = sub["cibles"] + sub["distracteurs"]
    os.makedirs(rrd, exist_ok=True)
    t0, calls = time.time(), 0
    for qk, qf, docs in (("20", "questions-20.json", sub40), ("100", "syntec-questions.json", list(normal))):
        if qk == "20" and not has20:
            continue
        qs, qe = json.load(open(f"{dd}/{qf}")), np.load(f"{ed}/{'h-' if arm.startswith('h-') else ''}q{qk}.npy")
        res = {}
        for i, q in enumerate(qs):
            sc = {d: max(float(qe[i] @ emb[p]) for p in normal[d]) for d in docs}
            top = sorted(sc, key=lambda d: -sc[d])[:8]
            pages = [p for d in top for p in normal[d]]
            r = post(url + "/v1/rerank", {"query": q["q"], "documents": [texts[p] for p in pages], "model": "rr"})
            calls += 1
            res[str(i)] = {pages[x["index"]]: x["relevance_score"] for x in r["results"]}
        json.dump(res, open(f"{rrd}/{arm.replace('.npz', '')}-{qk}.json", "w"), indent=0)
    print(f"{arm} : {calls} appels rerank en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
