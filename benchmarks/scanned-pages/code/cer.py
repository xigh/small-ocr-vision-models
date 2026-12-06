#!/usr/bin/env python3
"""CER des transcriptions contre le texte natif de la page.

Usage : python cer.py <manifeste.json> <ocr.jsonl> [<ocr.jsonl> ...]
CER brut : distance de Levenshtein (caractères) / longueur de la référence, textes tels quels.
CER normalisé : balisage Markdown retiré (#, *, _, `, |, lignes ---, puces), NFKC, apostrophes et guillemets
unifiés, espaces insécables -> espace, espaces multiples et sauts de ligne -> une espace.
Écrit <ocr>.cer.json (par page) et affiche un résumé par fichier et par type de page.
"""
import json, re, sys, unicodedata
from statistics import mean, median
from rapidfuzz.distance import Levenshtein


def norm(t):
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("’", "'").replace("‘", "'").replace(" ", " ").replace(" ", " ")
    t = t.replace("“", '"').replace("”", '"').replace("«", '"').replace("»", '"')
    lines = []
    for l in t.split("\n"):
        if re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*", l):
            continue  # séparateur de tableau Markdown
        if re.fullmatch(r"\s*[-*_]{3,}\s*", l):
            continue
        l = re.sub(r"^\s*#{1,6}\s*", "", l)
        l = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "", l) if not re.match(r"^\s*\d+[.)]\s*\d", l) else l
        l = l.replace("**", "").replace("__", "").replace("`", "")
        l = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", l)
        l = l.replace("|", " ")
        lines.append(l)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def cer(ref, hyp):
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def main():
    man = {x["page"]: x for x in json.load(open(sys.argv[1]))}
    for f in sys.argv[2:]:
        rows = []
        for l in open(f):
            r = json.loads(l)
            ref = man[r["page"]]["ref"]
            rows.append({"page": r["page"], "kind": man[r["page"]]["kind"], "budget": r["budget"], "s": r["s"],
                         "n_out": r["n_out"], "tronque": r["tronque"],
                         "cer_brut": round(cer(ref, r["text"]), 4), "cer_norm": round(cer(norm(ref), norm(r["text"])), 4),
                         "len_ref": len(norm(ref)), "len_hyp": len(norm(r["text"]))})
        json.dump(rows, open(f.replace(".jsonl", ".cer.json"), "w"), ensure_ascii=False, indent=1)
        print(f"== {f} : {len(rows)} pages, tronquées {sum(r['tronque'] for r in rows)}")
        groups = {}
        for r in rows:
            groups.setdefault(r["kind"], []).append(r)
        groups["TOUTES"] = rows
        for k, g in groups.items():
            print(f"  {k:14s} n={len(g):3d}  CER norm moy {mean(r['cer_norm'] for r in g):.4f} méd {median(r['cer_norm'] for r in g):.4f} "
                  f"max {max(r['cer_norm'] for r in g):.4f} | brut moy {mean(r['cer_brut'] for r in g):.4f} | "
                  f"s/page moy {mean(r['s'] for r in g):.2f} méd {median(r['s'] for r in g):.2f}")


if __name__ == "__main__":
    main()
