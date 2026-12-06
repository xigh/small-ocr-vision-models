#!/usr/bin/env python3
"""R@1, R@3, R@6, MRR (dense, cosinus EmbeddingGemma 2) avec et sans reranker, par bras, sur les jeux de evalue.py.

Mêmes règles que evalue.py (dont il importe les fonctions, sans réécrire ses fichiers) : unité = page, score d'un
article = max de ses pages normales, reranker bge-reranker-v2-m3 sur les 8 premiers articles.
Usage : python eval_banc.py <manifeste.json> <emb/> <data/> <rr/> <sortie.json> <bras> [<bras> ...]   (bras = nom de emb/<bras>.npz)
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from evalue import load, rank_docs, metrics  # noqa: E402


def main():
    man_p, ed, dd, rrd, outp, *arms = sys.argv[1:]
    man = json.load(open(man_p))
    normal = {}
    for x in man:
        if x["kind"] == "normal":
            normal.setdefault(x["doc"], []).append(x["page"])
    has20 = os.path.exists(f"{dd}/questions-20.json")  # jeu de 20 questions non publié : facultatif
    sub = json.load(open(f"{dd}/sous-ensemble-40.json")) if has20 else {"cibles": [], "distracteurs": []}
    sub40 = sub["cibles"] + sub["distracteurs"]
    q = {"100": json.load(open(f"{dd}/syntec-questions.json"))}
    qe = {"100": np.load(f"{ed}/q100.npy")}
    if has20:
        q["20"], qe["20"] = json.load(open(f"{dd}/questions-20.json")), np.load(f"{ed}/q20.npy")
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for arm in arms:
        emb = load(f"{ed}/{arm}.npz")
        res[arm] = {}
        for qk, docs in [(k, d) for k, d in (("20", sub40), ("100", list(normal))) if k in q]:
            dp = {d: normal[d] for d in docs}
            rrf = f"{rrd}/{arm}-{qk}.json"
            rr = json.load(open(rrf)) if os.path.exists(rrf) else None
            ranks, ranks_rr = [], []
            for i, qq in enumerate(q[qk]):
                order, _ = rank_docs(qe[qk][i], emb, dp)
                ranks.append(order.index(qq["gold"]) + 1)
                if rr:
                    s = rr[str(i)]
                    o2 = sorted(order[:8], key=lambda d: -max(s[p] for p in dp[d])) + order[8:]
                    ranks_rr.append(o2.index(qq["gold"]) + 1)
            res[arm][qk] = {"dense": metrics(ranks), "rerank": metrics(ranks_rr) if rr else None}
            m, mr = res[arm][qk]["dense"], res[arm][qk]["rerank"]
            print(f"{arm:28s} {qk:>3s} q | dense R@1 {m['R@1']:5.1f} R@3 {m['R@3']:5.1f} R@6 {m['R@6']:5.1f} MRR {m['MRR']:.3f}"
                  + (f" | rerank R@1 {mr['R@1']:5.1f} R@3 {mr['R@3']:5.1f} MRR {mr['MRR']:.3f}" if mr else ""))
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
