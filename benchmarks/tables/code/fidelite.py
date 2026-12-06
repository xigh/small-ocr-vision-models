#!/usr/bin/env python3
"""Fidélité de l'OCR sur les tableaux, cellule par cellule, contre la vérité CSV.

Usage : fidelite.py <corpus/> <ocr.jsonl> <sortie.json>
Règles :
- Le tableau Markdown de la transcription est lu ligne à ligne (lignes « | … | ») ; les lignes avant le séparateur « |---| » sont l'en-tête.
  Les deux images d'un GIF animé sont concaténées.
- Lignes : chaque ligne de la vérité est appariée à une ligne OCR par sa clé (1re colonne ; 1re et 2e pour les tableaux à cellules
  fusionnées verticalement), égalité normalisée d'abord, sinon ressemblance ≥ 0,8. Une ligne sans partenaire est « perdue ».
- Colonnes : même nombre de cases → par position ; moins de cases → calage à droite (cas typique : la case fusionnée omise) ;
  plus de cases → calage à gauche. « Colonnes perdues » = colonnes de la vérité moins le nombre de cases de la ligne OCR la plus fréquente.
- Une cellule est juste si le texte normalisé est égal, ou si c'est le même nombre (valeur égale après lecture française).
  Une case de la colonne fusionnée verticalement peut aussi être vide (le modèle n'écrit l'étiquette qu'une fois).
- Erreur sur un nombre (ligne trouvée, valeur fausse) : « séparateur » (mêmes chiffres, autre valeur : virgule déplacée…),
  « chiffre substitué » (autant de chiffres, au moins un différent), « chiffre perdu ou ajouté », « vide » ; à part, « habillage » (bonne valeur avec un libellé collé) et « décalage de colonne »
  (valeur d'une autre case de la même ligne).
"""
import csv, difflib, json, re, sys, unicodedata
from collections import Counter


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").replace(" ", " ").replace("\xa0", " ")
    s = re.sub(r"[*_`]", "", s).replace("<br>", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def num(s):
    t = norm(s).replace("€", "").replace("%", "").replace(" ", "").replace("−", "-")
    if not re.fullmatch(r"[-+]?\d+([.,]\d+)?", t):
        return None
    return float(t.replace(",", "."))


def digits(s):
    return re.sub(r"\D", "", s or "")


def parse(md):
    head, body, sep = [], [], False
    for l in md.splitlines():
        l = l.strip()
        if not l.startswith("|"):
            if body and l:  # un second tableau (GIF) : on continue d'accumuler les lignes, on ignore le texte entre deux
                sep = False
            continue
        cells = [c.strip() for c in l.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c) and any(cells):
            sep = True
            continue
        (body if sep else head).append(cells)
    return head, body


def score(truth_hdr, truth, ocr_text, rowspan_col):
    head, body = parse(ocr_text)
    ncol = len(truth_hdr)
    keyc = [0, 1] if rowspan_col is not None else [0]
    key = lambda r: " ".join(norm(r[c]) for c in keyc if c < len(r))
    if rowspan_col is not None:  # « | Senior | | 63,29 | » : l'étiquette fusionnée omise, le public glissé en 1re case
        body = [[""] + [r[0]] + r[2:] if len(r) == ncol and len(r) > 1 and not norm(r[1]) and norm(r[0]) else r for r in body]
    used, res = set(), Counter()
    errs = []
    lens = Counter(len(r) for r in body)
    common = lens.most_common(1)[0][0] if lens else 0
    res["colonnes_perdues"] = max(0, ncol - common)
    for i, tr in enumerate(truth):
        tk = key(tr)
        best, bs = None, 0
        for j, orow in enumerate(body):
            if j in used:
                continue
            if rowspan_col is not None:  # fusion verticale : clé = 2e colonne, la 1re doit être égale ou vide
                o0, o1 = (norm(orow[0]) if orow else ""), (norm(orow[1]) if len(orow) > 1 else "")
                if len(orow) < ncol:
                    o0, o1 = "", o0
                if o0 and o0 != norm(tr[0]):
                    continue
                sc = 1.0 if o1 == norm(tr[1]) else difflib.SequenceMatcher(None, o1, norm(tr[1])).ratio() * .95
            else:
                ok = key(orow)
                sc = 1.0 if ok == tk else difflib.SequenceMatcher(None, ok, tk).ratio()
            if sc > bs:
                best, bs = j, sc
        res["cellules"] += ncol
        if best is None or bs < .8:
            res["lignes_perdues"] += 1
            errs.append({"ligne": tr[0], "type": "ligne perdue"})
            continue
        used.add(best)
        orow = body[best]
        off = ncol - len(orow) if len(orow) < ncol else 0
        for c in range(ncol):
            oc = c - off
            o = orow[oc] if 0 <= oc < len(orow) else ""
            t = tr[c]
            cont = rowspan_col is not None and c == rowspan_col  # case fusionnée : vide accepté (valeur non répétée)
            if norm(o) == norm(t) or (num(t) is not None and num(o) is not None and abs(num(t) - num(o)) < 1e-9) or (cont and not norm(o)):
                res["justes"] += 1
                continue
            if digits(t):
                res["nombres_faux"] += 1
                dt, do = digits(t), digits(o)
                bare = re.sub(r"[^\d\s,.\-%€]", "", o)
                if not do:
                    k = "vide"
                elif num(bare) is not None and num(t) is not None and abs(num(bare) - num(t)) < 1e-9:
                    k = "habillage"  # bonne valeur, avec un libellé collé (« HT 126,16 ») : pas une altération de chiffre
                elif any(norm(o) == norm(x) for x in tr if x != t):
                    k = "décalage de colonne"  # la valeur lue est celle d'une autre case de la même ligne
                elif dt == do and num(t) is None:
                    k = "lettre altérée"  # code alphanumérique (référence DD-744 lue DO-744) : chiffres intacts
                elif dt == do:
                    k = "séparateur"
                elif len(dt) == len(do):
                    k = "chiffre substitué"
                else:
                    k = "chiffre perdu ou ajouté"
                res["n:" + k] += 1
                errs.append({"ligne": tr[0], "col": truth_hdr[c], "attendu": t, "lu": o, "type": k})
            else:
                res["textes_faux"] += 1
                errs.append({"ligne": tr[0], "col": truth_hdr[c], "attendu": t, "lu": o, "type": "texte"})
    res["nombres"] = sum(1 for r in truth for c in r if digits(c))
    res["lignes_inventees"] = max(0, len(body) - len(used))
    res["lignes"] = len(truth)
    return dict(res), errs


def main():
    cd, ocrf, out = sys.argv[1:4]
    man = json.load(open(f"{cd}/manifeste.json"))
    tabs = {t["tid"]: t for t in man["tables"] if t.get("image")}
    by = {}
    recs = [json.loads(l) for l in open(ocrf)]
    for r in sorted(recs, key=lambda r: r["unit"]):
        by.setdefault(r["tid"], []).append(r)
    res = {}
    tot = Counter()
    for tid, rs in by.items():
        rows = list(csv.reader(open(f"{cd}/verite/{tid}.csv")))
        sc, errs = score(rows[0], rows[1:], "\n\n".join(r["text"] for r in rs), tabs[tid].get("rowspan_col"))
        res[tid] = {"score": sc, "erreurs": errs, "tags": tabs[tid]["tags"], "tronque": any(r["tronque"] for r in rs),
                    "s": sum(r["s"] for r in rs), "n_out": sum(r["n_out"] for r in rs), "n_in": sum(r["n_in"] for r in rs)}
        tot.update(sc)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    c = tot
    print(f"{ocrf} : {len(res)} tableaux, cellules justes {c['justes']}/{c['cellules']} ({c['justes'] / max(c['cellules'], 1):.3f}), "
          f"lignes perdues {c['lignes_perdues']}/{c['lignes']}, colonnes perdues {c['colonnes_perdues']}, lignes inventées {c['lignes_inventees']}, "
          f"nombres faux {c['nombres_faux']}/{c['nombres']} (séparateur {c['n:séparateur']}, substitué {c['n:chiffre substitué']}, "
          f"perdu/ajouté {c['n:chiffre perdu ou ajouté']}, vide {c['n:vide']}, habillage {c['n:habillage']}, décalage {c['n:décalage de colonne']}), "
          f"textes faux {c['textes_faux']}")


if __name__ == "__main__":
    main()
