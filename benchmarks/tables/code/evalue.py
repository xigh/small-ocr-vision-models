#!/usr/bin/env python3
"""R@1, R@3, MRR par bras (dense, et rerank s'il existe) ; écrit le classement des documents par question.

Usage : evalue.py <corpus/> <q.npy> <bras.npz> [rerank.json] <sortie-classement.json>
Score d'un document = maximum de ses unités (dense) ; après rerank, les 8 premiers documents du dense sont reclassés par le maximum
des scores du reranker sur leurs unités, les suivants gardent l'ordre dense.
"""
import json, sys
import numpy as np


def ranks(cd, qnpy, npz, rr=None):
    qs, qe, z = json.load(open(f"{cd}/questions.json")), np.load(qnpy), np.load(npz)
    out = {}
    for i, q in enumerate(qs):
        s = z["emb"] @ qe[i]
        best = {}
        for d, v in zip(z["docs"], s):
            best[str(d)] = max(best.get(str(d), -9), float(v))
        order = sorted(best, key=lambda d: -best[d])
        if rr is not None:
            u2d = {str(u): str(d) for u, d in zip(z["units"], z["docs"])}
            sc = {}
            for u, v in rr[q["id"]].items():
                d = u2d.get(u) or u.rsplit("-", 1)[0]
                sc[d] = max(sc.get(d, -1e9), v)
            top = sorted(order[:8], key=lambda d: -sc.get(d, -1e9))
            order = top + order[8:]
        out[q["id"]] = order
    return qs, out


def metrics(qs, order, sub=None):
    r1 = r3 = mrr = n = 0
    for q in qs:
        if sub and not sub(q):
            continue
        rk = order[q["id"]].index(q["doc"]) + 1
        n += 1
        r1 += rk == 1; r3 += rk <= 3; mrr += 1 / rk
    return n, r1, r3, mrr / max(n, 1)


if __name__ == "__main__":
    cd, qnpy, npz = sys.argv[1:4]
    rr = json.load(open(sys.argv[4])) if len(sys.argv) > 5 else None
    qs, order = ranks(cd, qnpy, npz, rr)
    json.dump(order, open(sys.argv[-1], "w"))
    n, r1, r3, m = metrics(qs, order)
    print(f"{npz}{' + rerank' if rr else ''} : n {n} R@1 {r1}/{n} R@3 {r3}/{n} MRR {m:.3f}")
