#!/usr/bin/env python3
"""Synthèse locale : recherche (R@1, R@3, MRR) par bras, fidélité de l'OCR, réponses de bout en bout, temps par tableau.

Usage : .venv/bin/python analyse.py <corpus/> <emb/> <out/> > resultats.txt
"""
import json, re, statistics, sys, unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evalue import metrics, ranks  # noqa: E402


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").replace(" ", " ").replace("\xa0", " ").replace("**", "")
    return re.sub(r"\s+", " ", s).strip().strip(".").strip().lower()


NUM = re.compile(r"-?\d{1,3}(?: \d{3})+(?:,\d+)?|-?\d+(?:[.,]\d+)?")


def val(t):
    return float(t.replace(" ", "").replace(",", "."))


def juste(rep, q):
    r = norm(rep)
    if q["type"] == "nombre":
        ns = NUM.findall(r)
        return len(ns) == 1 and abs(val(ns[0]) - val(NUM.findall(norm(q["attendu"]))[0])) < 1e-6
    a = norm(q["attendu"])
    return a in r and len(r) <= len(a) + 20


def main():
    cd, ed, od = sys.argv[1:4]
    man = json.load(open(f"{cd}/manifeste.json"))
    tabs = {t["tid"]: t for t in man["tables"]}
    qs = json.load(open(f"{cd}/questions.json"))
    img_q = lambda q: tabs[q["tid"]].get("image")
    print("## Recherche (n = questions ; doc attendu)")
    res = {}
    for a, rr in (("ref", None), ("ref", "rr"), ("image", None), ("ocr", None), ("ocr", "rr")):
        try:
            r = json.load(open(f"{ed}/rr-{a}.json")) if rr else None
            _, order = ranks(cd, f"{ed}/h-q.npy", f"{ed}/h-{a}.npz", r)
        except FileNotFoundError:
            continue
        name = a + (" + rerank" if rr else "")
        res[name] = order
        for lab, sub in (("toutes", None), ("tableaux-images", img_q), ("tableaux natifs", lambda q: not img_q(q))):
            n, r1, r3, m = metrics(qs, order, sub)
            print(f"{name:16s} {lab:16s} n {n:2d}  R@1 {r1:2d}/{n} ({100 * r1 / n:.0f} %)  R@3 {r3:2d}/{n} ({100 * r3 / n:.0f} %)  MRR {m:.3f}")
    # rangs par question (pour le rapport et la page)
    json.dump({k: {q["id"]: v[q["id"]].index(q["doc"]) + 1 for q in qs} for k, v in res.items()}, open(f"{od}/rangs.json", "w"), indent=0)
    print("\n## Rang par conteneur (bras ocr dense / image), questions sur tableaux-images")
    by = defaultdict(list)
    for q in qs:
        if img_q(q):
            by[tabs[q["tid"]]["container"]].append(q)
    for c, l in by.items():
        line = f"{c:5s} n {len(l):2d}"
        for k in ("ref", "image", "ocr", "ocr + rerank"):
            if k in res:
                line += f"  {k} R@1 {sum(res[k][q['id']][0] == q['doc'] for q in l)}"
        print(line)
    print("\n## Fidélité de l'OCR")
    fid = json.load(open(f"{od}/fidelite-e2b-1120.json"))
    agg = defaultdict(Counter)
    for tid, f in fid.items():
        for tag in ["tous"] + sorted(set(f["tags"])):
            agg[tag].update(f["score"])
            agg[tag]["n_tab"] += 1
            agg[tag]["tronques"] += f["tronque"]
    for tag, c in sorted(agg.items(), key=lambda x: -x[1]["n_tab"]):
        print(f"{tag:14s} tableaux {c['n_tab']:2d}  cellules {c['justes']}/{c['cellules']} ({c['justes'] / c['cellules']:.3f})  lignes perdues "
              f"{c['lignes_perdues']}/{c['lignes']}  colonnes perdues {c['colonnes_perdues']}  inventées {c['lignes_inventees']}  nombres faux "
              f"{c['nombres_faux']}/{c['nombres']} (sép. {c['n:séparateur']}, subst. {c['n:chiffre substitué']}, perdu/ajouté "
              f"{c['n:chiffre perdu ou ajouté']}, vide {c['n:vide']}, habillage {c['n:habillage']}, décalage {c['n:décalage de colonne']}, lettre {c['n:lettre altérée']})  textes faux {c['textes_faux']}  tronqués {c['tronques']}")
    print("\n## Pires tableaux (cellules justes)")
    for tid, f in sorted(fid.items(), key=lambda x: x[1]["score"].get("justes", 0) / x[1]["score"]["cellules"])[:8]:
        s = f["score"]
        print(f"{tid:18s} {s.get('justes', 0)}/{s['cellules']}  {','.join(f['tags'])}  ex. {f['erreurs'][:3]}")
    print("\n## Temps par tableau (OCR E2B 1120, CPU)")
    recs = [json.loads(l) for l in open(f"{od}/ocr-e2b-1120.jsonl")]
    ss = [r["s"] for r in recs]
    print(f"images {len(recs)}  s/image moyenne {statistics.mean(ss):.1f} médiane {statistics.median(ss):.1f} min {min(ss):.1f} max {max(ss):.1f}  "
          f"jetons sortis médiane {statistics.median(r['n_out'] for r in recs)}  entrée médiane {statistics.median(r['n_in'] for r in recs)}")
    tm = [r["timings"] for r in recs if r.get("timings")]
    if tm:
        print("timings serveur (premier) :", tm[0])
    print("\n## Réponses de bout en bout (E2B, valeur exacte)")
    for v in ("dense", "rr", "oracle", "ref-oracle"):
        try:
            fn = f"{od}/rep-ref-oracle.jsonl" if v == "ref-oracle" else f"{od}/rep-ocr-{v}.jsonl"
            rs = {json.loads(l)["id"]: json.loads(l) for l in open(fn)}
        except FileNotFoundError:
            continue
        ok = [q for q in qs if q["id"] in rs and juste(rs[q["id"]]["reponse"], q)]
        oki = [q for q in ok if img_q(q)]
        ni = sum(1 for q in qs if img_q(q) and q["id"] in rs)
        print(f"{v:7s} justes {len(ok)}/{len(rs)}  (tableaux-images {len(oki)}/{ni})  s/question médiane "
              f"{statistics.median(r['s'] for r in rs.values()):.1f}  entrée médiane {statistics.median(r['n_in'] for r in rs.values())}")
        json.dump({q["id"]: juste(rs[q["id"]]["reponse"], q) for q in qs if q["id"] in rs}, open(f"{od}/juste-{v}.json", "w"))


if __name__ == "__main__":
    main()
