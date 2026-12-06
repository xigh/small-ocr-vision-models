#!/usr/bin/env python3
"""Fabrique le corpus fictif du banc « tableaux en images » (graine fixe).

Usage : .venv/bin/python gen.py <dossier de sortie>   (ex. corpus/)
Sortie :
  docs/<id>.<ext>          documents tels qu'un outil d'indexation les verrait (pptx, xlsx, docx, pdf, png, jpg, heic, webp, gif, md, txt)
  verite/<tid>.csv         vérité de chaque tableau (cellules fusionnées : valeur répétée)
  verite/<tid>.md          le même tableau en Markdown natif (titre et note compris : exactement ce qui est imprimé)
  propres/<tid>.png        rendu propre du tableau (avant dégradation)
  manifeste.json           documents, tableaux, unités (images à lire), étiquettes
  questions.json           questions, document attendu, valeur exacte attendue
Toutes les valeurs attendues se calculent depuis les données ; unicité vérifiée à la fin.
"""
import csv, io, json, math, os, random, subprocess, sys, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 20261125
R = random.Random(SEED)
F = "/System/Library/Fonts/Supplemental/"
FONTS = {"arial": ("Arial.ttf", "Arial Bold.ttf"), "times": ("Times New Roman.ttf", "Times New Roman Bold.ttf"),
         "georgia": ("Georgia.ttf", "Georgia Bold.ttf"), "tahoma": ("Tahoma.ttf", "Tahoma Bold.ttf"),
         "courier": ("Courier New.ttf", "Courier New Bold.ttf"), "narrow": ("Arial Narrow.ttf", "Arial Narrow Bold.ttf")}


def fr(x, dec=2):
    """Nombre au format français : 1 234,50 (espace fine insécable remplacée par espace simple)."""
    s = f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")
    return s


# ---------------------------------------------------------------- données
ENT = ["Arvel", "Brenac", "Cassini Froid", "Dolmen Énergie", "Estuaire Santé", "Fonderie Gaudin", "Granit Hôtels", "Hélio Transports",
       "Iroise Mutuelle", "Jasmin Cosmétiques", "Kerlann Agro", "Lumen Optique", "Mistral Logistique", "Noria Eaux", "Orpin Éditions",
       "Pélican Formation", "Quartz Informatique", "Rivoli Assurances", "Sorgue Textile", "Tanit Pharma", "Ubac Montagne", "Vauban Sécurité",
       "Wissant Nautique", "Yonne Céréales", "Zénith Audio", "Albâtre Immobilier", "Bocage Laitier", "Corail Voyages", "Draille Bio",
       "Écluse Fluvial", "Fjord Chauffage", "Gabarre Vins", "Halage Cycles", "Ivoire Dentaire", "Jade Télécom", "Kaolin Céramique",
       "Lagune Piscines", "Marelle Jouets", "Nacre Bijoux", "Opale Médias", "Pavois Marine", "Quille Bowling", "Ressac Surf", "Sablière Matériaux", "Tilleul Crèches", "Ursa Robotique", "Vigie Alarmes", "Saule Paysages", "Bruyère Miel", "Carillon Musique"]
PRENOMS = ["Amandine", "Bastien", "Chloé", "Damien", "Élodie", "Florian", "Gaëlle", "Hugo", "Inès", "Julien", "Karima", "Loïc",
           "Manon", "Nicolas", "Océane", "Pierre", "Quentin", "Rachida", "Sylvain", "Thomas", "Ulysse", "Valérie", "Wassim", "Yasmine"]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def t_tarif(ent, merged=False):
    offres = R.sample(["Essentiel", "Pro", "Premium", "Équipe", "Entreprise", "Découverte", "Start", "Expert", "Illimité"], 4)
    ans = [2024, 2025, 2026]
    base = {o: R.uniform(9, 180) for o in offres}
    rows = []
    for o in offres:
        r = [o]
        for i, a in enumerate(ans):
            ht = round(base[o] * (1 + 0.035 * i + R.uniform(-.01, .02)), 2)
            r += [fr(ht), fr(round(ht * 1.2, 2))]
        rows.append(r)
    header = ["Offre"] + [f"{a} {k}" for a in ans for k in ("HT", "TTC")]
    groups = [("", 1)] + [(str(a), 2) for a in ans] if merged else None
    sub = ["Offre"] + ["HT", "TTC"] * 3 if merged else None
    qs = []
    o = R.choice(offres); ai = R.randrange(3)
    qs.append((f"Quel est le prix TTC mensuel de l'offre {o} en {ans[ai]} chez {ent} ?", rows[offres.index(o)][2 + 2 * ai], "nombre", "cellule"))
    o2 = R.choice([x for x in offres if x != o])
    qs.append((f"Combien coûte l'offre {o2} de {ent} hors taxes en {ans[0]} ?", rows[offres.index(o2)][1], "nombre", "cellule"))
    return dict(kind="tarif", title=f"{ent} — grille tarifaire des abonnements (€ par mois)", header=header, groups=groups, sub=sub, rows=rows,
                note="Prix TTC avec TVA à 20 %.", qs=qs, key=offres)


def t_planning(ent, merged=False):
    start = R.choice([3, 10, 13, 17])
    gens = R.sample(PRENOMS, 6)
    rows = []
    for d in range(7):
        rows.append([f"{JOURS[d]} {start + d}", R.choice(gens), R.choice(gens), R.choice(gens)])
    header = ["Jour", "Matin (8 h – 13 h)", "Après-midi (13 h – 19 h)", "Astreinte de nuit"]
    qs = []
    d = R.randrange(7)
    qs.append((f"Qui est d'astreinte de nuit le {rows[d][0]} au service technique de {ent} ?", rows[d][3], "nom", "cellule"))
    d2 = R.choice([x for x in range(7) if x != d])
    qs.append((f"Qui assure la permanence du matin le {rows[d2][0]} chez {ent} ?", rows[d2][1], "nom", "cellule"))
    return dict(kind="planning", title=f"{ent} — planning des permanences du service technique, semaine du {start} novembre 2026",
                header=header, rows=rows, note="Échanges de créneaux à signaler au responsable.", qs=qs, key=[r[0] for r in rows])


def t_budget(ent, merged=False):
    postes = R.sample(["Salaires", "Loyers", "Énergie", "Informatique", "Déplacements", "Formation", "Marketing", "Sous-traitance",
                       "Fournitures", "Assurances", "Maintenance", "Communication"], 6)
    rows, vals = [], {}
    for p in postes:
        v = [R.randrange(8, 240) * 500 for _ in range(4)]
        vals[p] = v
        rows.append([p] + [fr(x, 0) for x in v] + [fr(sum(v), 0)])
    header = ["Poste", "T1", "T2", "T3", "T4", "Total"]
    qs = []
    q = R.randrange(4)
    col = [vals[p][q] for p in postes]
    if col.count(max(col)) == 1:
        qs.append((f"Quel poste a le plus gros budget au T{q + 1} 2026 chez {ent} ?", postes[col.index(max(col))], "libelle", "calcul"))
    p = R.choice(postes)
    qs.append((f"Quel est le budget total annuel 2026 du poste {p} chez {ent} ?", fr(sum(vals[p]), 0), "nombre", "cellule"))
    return dict(kind="budget", title=f"{ent} — budget prévisionnel 2026 par poste et par trimestre (€)", header=header, rows=rows,
                note=None, qs=qs, key=postes)


def t_resultats(ent, merged=False):
    sites = R.sample(["Brest", "Caen", "Dijon", "Lille", "Metz", "Nantes", "Nîmes", "Pau", "Reims", "Rouen", "Tours", "Valence"], 6)
    rows, cas = [], {}
    for s in sites:
        ca = round(R.uniform(80, 900), 1)
        cas[s] = ca
        rows.append([s, fr(ca, 1), fr(R.uniform(-12, 18), 1) + " %", str(R.randrange(8, 95)), fr(R.uniform(2, 9.5), 1)])
    header = ["Agence", "CA 2025 (k€)", "Évolution", "Effectif", "Satisfaction /10"]
    qs = []
    s = R.choice(sites)
    qs.append((f"Quelle est l'évolution du chiffre d'affaires de l'agence de {s} de {ent} en 2025 ?", rows[sites.index(s)][2], "nombre", "cellule"))
    s2 = R.choice([x for x in sites if x != s])
    qs.append((f"Combien de salariés compte l'agence de {s2} de {ent} ?", rows[sites.index(s2)][3], "nombre", "cellule"))
    if R.random() < .5:
        a, b = R.sample(sites, 2)
        d = round(cas[a] - cas[b], 1)
        qs.append((f"De combien le CA 2025 de l'agence de {a} dépasse-t-il celui de {b} chez {ent} (en k€) ?", fr(d, 1), "nombre", "calcul"))
    return dict(kind="resultats", title=f"{ent} — résultats 2025 par agence", header=header, rows=rows, note=None, qs=qs, key=sites)


def t_dense(ent, merged=False, n=None):
    n = n or R.randrange(22, 31)
    fam = ["Vis", "Joint", "Filtre", "Courroie", "Roulement", "Capteur", "Fusible", "Raccord", "Tuyau", "Collier"]
    rows, seen = [], set()
    while len(rows) < n:
        ref = f"{R.choice('ABCDEFGHKMPRT')}{R.choice('ABCDEFGHKMPRT')}-{R.randrange(100, 999)}"
        if ref in seen:
            continue
        seen.add(ref)
        f = R.choice(fam)
        rows.append([ref, f"{f} {R.choice(['M6', 'M8', 'Ø 12', 'Ø 20', 'type B', 'type C', 'long', 'court', 'inox', 'renforcé'])}",
                     str(R.randrange(0, 480)), fr(R.uniform(0.4, 260), 2), R.choice(["Lyon", "Lens", "Agen", "Albi"])])
    header = ["Référence", "Désignation", "Stock", "Prix unitaire HT (€)", "Entrepôt"]
    qs = []
    i = R.randrange(n // 2, n)  # ligne de la seconde moitié : piège pour une lecture tronquée
    qs.append((f"Quel est le prix unitaire HT de la pièce {rows[i][0]} au catalogue de {ent} ?", rows[i][3], "nombre", "cellule"))
    j = R.randrange(0, n)
    qs.append((f"Combien de pièces {rows[j][0]} reste-t-il en stock chez {ent} ?", rows[j][2], "nombre", "cellule"))
    return dict(kind="dense", title=f"{ent} — état du stock des pièces détachées au 1er novembre 2026", header=header, rows=rows,
                note=None, qs=qs, key=[r[0] for r in rows])


def t_fusion_lignes(ent, merged=True):
    """Tableau à cellules fusionnées verticalement (catégorie sur plusieurs lignes) et en-tête groupé."""
    cats = R.sample(["Hébergement", "Restauration", "Transport", "Activités", "Location"], 3)
    rows = []
    for c in cats:
        for it in R.sample(["Adulte", "Enfant", "Senior", "Groupe", "Étudiant"], 3):
            b, h = R.uniform(12, 140), None
            h = b * R.uniform(1.15, 1.6)
            rows.append([c, it, fr(b, 2), fr(h, 2)])
    header = ["Prestation", "Public", "Basse saison", "Haute saison"]
    qs = []
    i = R.randrange(len(rows))
    qs.append((f"Quel est le tarif {rows[i][0].lower()} en haute saison pour le public {rows[i][1].lower()} chez {ent} ?", rows[i][3], "nombre", "cellule"))
    return dict(kind="fusion", title=f"{ent} — tarifs 2026 des prestations par public (€)", header=header, rows=rows, rowspan_col=0,
                groups=[("", 2), ("Tarif par personne", 2)], sub=["Prestation", "Public", "Basse saison", "Haute saison"],
                note=None, qs=qs, key=[(r[0], r[1]) for r in rows])


# ---------------------------------------------------------------- rendu
def text_w(d, t, f):
    return d.textlength(t, font=f)


def render(spec, font="arial", size=26, borders="full", zebra=False):
    fn, fb = FONTS[font]
    f, b = ImageFont.truetype(F + fn, size), ImageFont.truetype(F + fb, size)
    ft = ImageFont.truetype(F + fb, int(size * 1.25))
    fs = ImageFont.truetype(F + fn, int(size * .85))
    pad, rh = int(size * .55), int(size * 1.75)
    dummy = ImageDraw.Draw(Image.new("L", (10, 10)))
    rows = spec["rows"]
    hdr = spec.get("sub") or spec["header"]
    ncol = len(hdr)
    W = [max([text_w(dummy, hdr[c], b)] + [text_w(dummy, r[c], f) for r in rows]) + 2 * pad for c in range(ncol)]
    groups = spec.get("groups")
    nh = 2 if groups else 1
    tw = int(sum(W))
    mx, my = int(size * 2), int(size * 1.6)
    title_h = int(size * 2.6)
    note_h = int(size * 2) if spec.get("note") else 0
    tlen = text_w(dummy, spec["title"], ft)
    width = int(max(tw, tlen) + 2 * mx)
    height = int(my + title_h + rh * (nh + len(rows)) + note_h + my)
    im = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(im)
    d.text((mx, my), spec["title"], font=ft, fill=0)
    x0, y0 = mx, my + title_h
    xs = [x0]
    for w in W:
        xs.append(xs[-1] + w)
    lw = max(1, size // 14)
    # en-tête
    if groups:
        c = 0
        for lab, span in groups:
            if lab:
                xa, xb = xs[c], xs[c + span]
                d.text(((xa + xb) / 2 - text_w(d, lab, b) / 2, y0 + pad * .6), lab, font=b, fill=0)
                if borders != "none":
                    d.line([(xa, y0 + rh), (xb, y0 + rh)], fill=0, width=lw)
            c += span
    yh = y0 + rh * (nh - 1)
    for c in range(ncol):
        lab = hdr[c]
        if groups and spec["groups"][0][0] == "" and c < spec["groups"][0][1]:
            yy = y0 + rh / 2  # libellé centré sur les deux lignes d'en-tête (cellule fusionnée verticalement)
        else:
            yy = yh
        d.text((xs[c] + pad, yy + pad * .6), lab, font=b, fill=0)
    yb = y0 + rh * nh
    if borders == "none":
        d.line([(x0, yb - 2), (xs[-1], yb - 2)], fill=60, width=lw)
    # corps
    rc = spec.get("rowspan_col")
    for i, r in enumerate(rows):
        y = yb + rh * i
        if zebra and i % 2:
            d.rectangle([x0, y, xs[-1], y + rh], fill=232)
        for c in range(ncol):
            if rc is not None and c == rc:
                if i > 0 and rows[i - 1][c] == r[c]:
                    continue
                n = 1
                while i + n < len(rows) and rows[i + n][c] == r[c]:
                    n += 1
                d.rectangle([xs[c] + 1, y + 1, xs[c + 1] - 1, y + rh * n - 1], fill=255)
                d.text((xs[c] + pad, y + rh * n / 2 - size * .55), r[c], font=f, fill=0)
                continue
            t = r[c]
            num = c > 0 and any(ch.isdigit() for ch in t) and not t[0].isalpha()
            tx = xs[c + 1] - pad - text_w(d, t, f) if num else xs[c] + pad
            d.text((tx, y + pad * .6), t, font=f, fill=0)
    yend = yb + rh * len(rows)
    if borders == "full":
        d.rectangle([x0, y0, xs[-1], yend], outline=0, width=lw)
        for c in range(1, ncol):
            ytop = y0 if not (groups and spec["groups"][0][0] == "" and c < spec["groups"][0][1]) else y0
            if groups and c not in _group_edges(groups) and True:
                d.line([(xs[c], y0 + rh), (xs[c], yend)], fill=0, width=lw)
            else:
                d.line([(xs[c], ytop), (xs[c], yend)], fill=0, width=lw)
        d.line([(x0, yb), (xs[-1], yb)], fill=0, width=lw * 2)
        for i in range(1, len(rows)):
            y = yb + rh * i
            if rc is not None and rows[i - 1][rc] == rows[i][rc]:
                d.line([(xs[rc + 1], y), (xs[-1], y)], fill=0, width=lw)
            else:
                d.line([(x0, y), (xs[-1], y)], fill=0, width=lw)
        if groups and spec["groups"][0][0] == "":
            d.line([(xs[spec["groups"][0][1]], y0 + rh), (xs[-1], y0 + rh)], fill=0, width=lw)
    elif borders == "h":
        d.line([(x0, y0), (xs[-1], y0)], fill=0, width=lw)
        d.line([(x0, yb), (xs[-1], yb)], fill=0, width=lw)
        d.line([(x0, yend), (xs[-1], yend)], fill=0, width=lw)
    if spec.get("note"):
        d.text((x0, yend + size * .6), spec["note"], font=fs, fill=40)
    return im


def _group_edges(groups):
    e, c = set(), 0
    for _, s in groups:
        e.add(c)
        c += s
    e.add(c)
    return e


def to_md(spec):
    h = spec["header"]
    out = [f"# {spec['title']}", "", "| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    out += ["| " + " | ".join(r) + " |" for r in spec["rows"]]
    if spec.get("note"):
        out += ["", spec["note"]]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- dégradations
def scan(im, rot=.8, blur=.6, noise=7, q=80, rng=None, uneven=True):
    rng = rng or R
    a = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = a.shape
    if uneven:
        yy, xx = np.mgrid[0:h, 0:w]
        a = a - (10 * (xx / w) + 8 * (yy / h))
    g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    g = g.rotate(rng.uniform(-rot, rot), resample=Image.BICUBIC, expand=True, fillcolor=245)
    g = g.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(g, dtype=np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, noise, (g.height, g.width))
    g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    g.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())), buf.getvalue()


def bad_scan(im):
    w, h = im.size
    small = im.resize((int(w * .62), int(h * .62)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    return scan(small, rot=3.2, blur=1.5, noise=22, q=38)


def _coeffs(src, dst):
    m = []
    for (x, y), (X, Y) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -X * x, -X * y])
        m.append([0, 0, 0, x, y, 1, -Y * x, -Y * y])
    A, B = np.array(m, dtype=float), np.array([c for p in src for c in p], dtype=float)
    return np.linalg.solve(A, B).tolist()


def photo(im):
    """Feuille posée sur un bureau, photographiée de biais : perspective, éclairage inégal, teinte chaude, léger flou."""
    p = im.convert("RGB")
    w, h = p.size
    W, H = int(w * 1.35), int(h * 1.45)
    bg = Image.new("RGB", (W, H), (96, 74, 52))
    a = np.asarray(bg, dtype=np.float32) + np.random.default_rng(7).normal(0, 6, (H, W, 3))
    bg = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(W * .16, H * .12), (W * .90, H * .06), (W * .95, H * .90), (W * .06, H * .80)]
    warped = p.transform((W, H), Image.PERSPECTIVE, _coeffs(src, dst), Image.BICUBIC, fillcolor=(0, 0, 0))
    mask = Image.new("L", (w, h), 255).transform((W, H), Image.PERSPECTIVE, _coeffs(src, dst), Image.BICUBIC, fillcolor=0)
    bg.paste(warped, (0, 0), mask)
    a = np.asarray(bg, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    light = 1.0 - .28 * (xx / W) - .12 * (yy / H)
    a = a * light[..., None] * np.array([1.0, .96, .88])
    g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.9))
    buf = io.BytesIO()
    g.save(buf, "JPEG", quality=85)
    return Image.open(io.BytesIO(buf.getvalue())), buf.getvalue()


def a4_page(im):
    pg = Image.new("L", (1654, 2339), 255)
    t = im.convert("L")
    if t.width > 1454:
        t = t.resize((1454, int(t.height * 1454 / t.width)), Image.LANCZOS)
    pg.paste(t, (100, 160))
    return pg


# ---------------------------------------------------------------- conteneurs
GENERIC = "Document transmis pour information. Voir le tableau ci-dessous."


def png_bytes(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def write_docx(path, img_bytes):
    import docx
    from docx.shared import Cm
    d = docx.Document()
    d.add_paragraph(GENERIC)
    d.add_picture(io.BytesIO(img_bytes), width=Cm(16))
    d.save(path)


def write_pptx(path, img_bytes, native=None):
    from pptx import Presentation
    from pptx.util import Cm, Pt
    pr = Presentation()
    pr.slide_width, pr.slide_height = Cm(33.867), Cm(19.05)
    s = pr.slides.add_slide(pr.slide_layouts[6])
    im = Image.open(io.BytesIO(img_bytes))
    w = Cm(30); hh = int(w * im.height / im.width)
    if hh > Cm(17.5):
        hh = Cm(17.5); w = int(hh * im.width / im.height)
    s.shapes.add_picture(io.BytesIO(img_bytes), Cm(1.5), Cm(0.8), width=w, height=hh)
    if native:
        s2 = pr.slides.add_slide(pr.slide_layouts[5])
        s2.shapes.title.text = native["title"]
        rows, h = native["rows"], native["header"]
        tb = s2.shapes.add_table(len(rows) + 1, len(h), Cm(1.5), Cm(4.5), Cm(30), Cm(1) * (len(rows) + 1)).table
        for c, t in enumerate(h):
            tb.cell(0, c).text = t
        for i, r in enumerate(rows):
            for c, t in enumerate(r):
                tb.cell(i + 1, c).text = t
                tb.cell(i + 1, c).text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    pr.save(path)


def write_xlsx(path, img_bytes, native=None):
    import openpyxl
    from openpyxl.drawing.image import Image as XImg
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Annexe"
    ws["A1"] = GENERIC
    xi = XImg(io.BytesIO(img_bytes))
    sc = min(1.0, 1100 / xi.width)
    xi.width, xi.height = int(xi.width * sc), int(xi.height * sc)
    ws.add_image(xi, "A3")
    if native:
        w2 = wb.create_sheet("Données")
        w2.append([native["title"]])
        w2.append(native["header"])
        for r in native["rows"]:
            w2.append([_cellval(x) for x in r])
    wb.save(path)


def _cellval(t):
    s = t.replace(" ", "").replace(",", ".")
    try:
        return int(s) if s.lstrip("-").isdigit() else float(s)
    except ValueError:
        return t


def write_pdf(path, page_img):
    page_img.convert("L").save(path, "PDF", resolution=200.0)


# ---------------------------------------------------------------- distracteurs
def distracteurs(specs):
    out = []
    for s in specs:
        ent = s["title"].split(" — ")[0]
        k, rows = s["kind"], s["rows"]
        jit = lambda v: v * R.uniform(.93, 1.07)
        if k == "tarif":
            o = rows[0][0]
            txt = (f"Note commerciale {ent}, projet de grille 2027 (non validé). Le comité propose de relever l'offre {o} à "
                   f"{fr(jit(float(rows[0][5].replace(' ', '').replace(',', '.'))) * 1.04)} € HT par mois et d'aligner l'offre {rows[1][0]} "
                   f"sur {fr(jit(float(rows[1][5].replace(' ', '').replace(',', '.'))) * 1.05)} € HT. Les tarifs TTC suivront la TVA à 20 %. "
                   f"Aucune modification n'est prévue pour 2026 en cours d'année.")
        elif k == "planning":
            p = R.sample(PRENOMS, 3)
            txt = (f"Compte rendu de la réunion d'équipe du service technique de {ent}. Pour la semaine suivante, {p[0]} prendra "
                   f"l'astreinte de nuit du lundi au mercredi et {p[1]} celle du jeudi au dimanche. {p[2]} demande à échanger sa "
                   f"permanence du matin. Les créneaux d'après-midi restent inchangés.")
        elif k == "budget":
            p = rows[0][0]
            txt = (f"Arbitrages budgétaires {ent} pour 2027. Le poste {p} passerait de {fr(jit(float(rows[0][5].replace(' ', ''))), 0)} € à "
                   f"{fr(jit(float(rows[0][5].replace(' ', ''))) , 0)} € sur l'année ; le poste {rows[1][0]} est gelé. "
                   f"Le troisième trimestre 2027 concentrerait {fr(jit(150000), 0)} € de dépenses d'investissement.")
        elif k == "resultats":
            txt = (f"Lettre aux actionnaires de {ent} : l'exercice 2024 avait vu l'agence de {rows[0][0]} réaliser "
                   f"{fr(jit(float(rows[0][1].replace(' ', '').replace(',', '.'))), 1)} k€ de chiffre d'affaires, et celle de "
                   f"{rows[1][0]} {fr(jit(float(rows[1][1].replace(' ', '').replace(',', '.'))), 1)} k€. La satisfaction moyenne était de "
                   f"{fr(R.uniform(5, 9), 1)} sur 10.")
        elif k == "dense":
            r = rows[1]
            txt = (f"Procédure d'inventaire de {ent}. Le comptage du 1er octobre 2026 donnait {R.randrange(0, 480)} pièces {r[0]} "
                   f"et un prix d'achat de {fr(jit(float(r[3].replace(' ', '').replace(',', '.'))))} € HT avant renégociation. "
                   f"Les écarts supérieurs à 5 % doivent être justifiés par l'entrepôt de {r[4]}.")
        else:
            txt = (f"Conditions générales de vente {ent} pour la saison 2025 : les tarifs de {rows[0][0].lower()} étaient de "
                   f"{fr(jit(float(rows[0][2].replace(' ', '').replace(',', '.'))))} € en basse saison. Les groupes bénéficiaient d'une "
                   f"remise de {R.randrange(5, 15)} %.")
        out.append((ent, txt))
    return out


# ---------------------------------------------------------------- plan
def main():
    od = sys.argv[1]
    for sd in ("docs", "verite", "propres", "unites"):
        os.makedirs(f"{od}/{sd}", exist_ok=True)
    ents = ENT[:]
    R.shuffle(ents)
    builders = [t_tarif, t_planning, t_budget, t_resultats, t_dense, t_fusion_lignes]
    # (constructeur, fusion, police, taille, bordures, zèbre, conteneur, dégradation)
    plan = []
    conts = ["pptx", "xlsx", "docx", "pdf", "png", "jpg", "heic", "webp", "gif"]
    # 42 tableaux-images : 8 pptx, 8 xlsx, 8 docx, 8 pdf, 10 images seules (2 par format)
    cont_seq = ["pptx"] * 8 + ["xlsx"] * 8 + ["docx"] * 8 + ["pdf"] * 8 + ["png", "png", "jpg", "jpg", "heic", "heic", "webp", "webp", "gif", "gif"]
    styles = [("arial", 26, "full", False), ("times", 26, "full", False), ("arial", 24, "none", False), ("georgia", 24, "h", True),
              ("tahoma", 15, "full", False), ("narrow", 14, "h", False), ("courier", 22, "full", False)]
    for i, cont in enumerate(cont_seq):
        b = builders[i % 6]
        merged = (b is t_tarif and i % 18 == 0) or b is t_fusion_lignes
        st = styles[(i * 3 + i // 6) % len(styles)]
        if b is t_dense and st[1] > 20:
            st = (st[0], 18, st[2], st[3])
        deg = {"pdf": "scan", "jpg": "scan", "heic": "photo"}.get(cont, "aucune")
        if cont in ("jpg", "heic") and st[1] < 20:
            st = (st[0], 20, st[2], st[3])
        plan.append([b, merged, st, cont, deg])
    # dégradations voulues : deux scans de mauvaise qualité (un PDF, un JPEG) et une photo de biais (JPEG) en plus de la photo HEIC
    pdfs = [k for k, p in enumerate(plan) if p[3] == "pdf"]
    jpgs = [k for k, p in enumerate(plan) if p[3] == "jpg"]
    plan[pdfs[1]][4] = "mauvais"
    plan[jpgs[0]][4] = "mauvais"
    plan[jpgs[1]][4] = "photo"
    heics = [k for k, p in enumerate(plan) if p[3] == "heic"]
    plan[heics[1]][4] = "aucune"  # un HEIC propre (capture), un HEIC photo
    gifs = [k for k, p in enumerate(plan) if p[3] == "gif"]
    plan[gifs[0]][0] = t_dense  # GIF animé : tableau dense en deux images
    natives_pptx = [k for k, p in enumerate(plan) if p[3] == "pptx"][:3]
    natives_xlsx = [k for k, p in enumerate(plan) if p[3] == "xlsx"][:3]

    man = {"docs": [], "tables": []}
    questions, specs = [], []
    ei = 0

    def new_spec(b, merged):
        nonlocal ei
        s = b(ents[ei], merged)
        ei += 1
        return s

    for k, (b, merged, st, cont, deg) in enumerate(plan):
        spec = new_spec(b, merged)
        did = f"d{k + 1:02d}-{spec['kind']}"
        tid = did
        spec["tid"] = tid
        specs.append(spec)
        clean = render(spec, *st)
        clean.save(f"{od}/propres/{tid}.png")
        tags = [spec["kind"]] + (["fusion"] if spec.get("groups") or spec.get("rowspan_col") is not None else []) + \
               (["sans-bordures"] if st[2] == "none" else []) + (["lignes-seules"] if st[2] == "h" else []) + \
               (["petite-police"] if st[1] <= 15 else []) + (["dense"] if len(spec["rows"]) >= 20 else []) + \
               ([deg] if deg != "aucune" else []) + [st[0]]
        if deg == "scan":
            img, jb = scan(a4_page(clean) if cont == "pdf" else clean)
        elif deg == "mauvais":
            img, jb = bad_scan(a4_page(clean) if cont == "pdf" else clean)
        elif deg == "photo":
            img, jb = photo(clean)
        else:
            img, jb = clean, None
        if cont == "pdf" and deg == "aucune":
            img = a4_page(clean)
        ib = jb if jb else png_bytes(img)
        native = None
        if k in natives_pptx + natives_xlsx:
            native = new_spec([t_tarif, t_budget, t_resultats][len([x for x in natives_pptx + natives_xlsx if x < k]) % 3], False)
            native["tid"] = did + "-natif"
            specs.append(native)
        path = f"{od}/docs/{did}.{cont}"
        frames = 1
        if cont == "docx":
            write_docx(path, ib)
        elif cont == "pptx":
            write_pptx(path, ib, native)
        elif cont == "xlsx":
            write_xlsx(path, ib, native)
        elif cont == "pdf":
            write_pdf(path, img)
        elif cont == "png":
            img.save(path, "PNG")
        elif cont == "jpg":
            open(path, "wb").write(jb or (lambda b: (img.convert("RGB").save(b, "JPEG", quality=88), b.getvalue())[1])(io.BytesIO()))
        elif cont == "webp":
            img.convert("RGB").save(path, "WEBP", quality=85)
        elif cont == "heic":
            tmp = f"{od}/unites/_tmp-{did}.png"
            img.convert("RGB").save(tmp)
            subprocess.run(["sips", "-s", "format", "heic", "-s", "formatOptions", "80", tmp, "--out", path], check=True, capture_output=True)
            os.remove(tmp)
        elif cont == "gif":
            if spec["kind"] == "dense":  # GIF animé : deux images, chacune la moitié des lignes
                h = len(spec["rows"]) // 2
                parts = [dict(spec, rows=spec["rows"][:h], title=spec["title"] + " (1/2)"), dict(spec, rows=spec["rows"][h:], title=spec["title"] + " (2/2)")]
                ims = [render(p, *st).convert("L") for p in parts]
                W, H = max(i.width for i in ims), max(i.height for i in ims)
                fr_ = []
                for i2 in ims:
                    c = Image.new("L", (W, H), 255); c.paste(i2, (0, 0)); fr_.append(c.convert("P"))
                fr_[0].save(path, save_all=True, append_images=fr_[1:], duration=2500, loop=0)
                frames = 2
                spec["gif_parts"] = [p["title"] for p in parts]
                spec["gif_split"] = h
            else:
                img.convert("P").save(path, "GIF")
        md = to_md(spec)
        if frames == 2:  # ce qui est imprimé : deux titres, deux moitiés
            md = to_md(parts[0]) + "\n" + to_md(parts[1])
        open(f"{od}/verite/{tid}.md", "w").write(md)
        with open(f"{od}/verite/{tid}.csv", "w", newline="") as fo:
            w = csv.writer(fo); w.writerow(spec["header"]); w.writerows(spec["rows"])
        man["tables"].append({"tid": tid, "doc": did, "kind": spec["kind"], "tags": tags, "style": list(st), "container": cont, "degradation": deg,
                              "n_rows": len(spec["rows"]), "n_cols": len(spec["header"]), "image": True, "frames": frames,
                              "rowspan_col": spec.get("rowspan_col"), "gif_split": spec.get("gif_split")})
        doc = {"doc": did, "file": f"docs/{did}.{cont}", "container": cont, "tables": [tid], "distracteur": False}
        if native:
            open(f"{od}/verite/{native['tid']}.md", "w").write(to_md(native))
            with open(f"{od}/verite/{native['tid']}.csv", "w", newline="") as fo:
                w = csv.writer(fo); w.writerow(native["header"]); w.writerows(native["rows"])
            man["tables"].append({"tid": native["tid"], "doc": did, "kind": native["kind"], "tags": [native["kind"], "natif"], "container": cont,
                                  "image": False, "n_rows": len(native["rows"]), "n_cols": len(native["header"])})
            doc["tables"].append(native["tid"])
        man["docs"].append(doc)
        for s in [spec] + ([native] if native else []):
            for q, a, typ, cat in s["qs"]:
                questions.append({"q": q, "doc": did, "tid": s["tid"], "attendu": a, "type": typ, "categorie": cat})
    # distracteurs : un par tableau-image pour 26 d'entre eux, en docx, md et txt
    dis = distracteurs([s for s in specs if not s["tid"].endswith("natif")])
    R.shuffle(dis)
    for j, (ent, txt) in enumerate(dis[:26]):
        did = f"x{j + 1:02d}-texte"
        ext = ["docx", "md", "txt"][j % 3]
        path = f"{od}/docs/{did}.{ext}"
        if ext == "docx":
            import docx
            d = docx.Document(); d.add_paragraph(txt); d.save(path)
        else:
            open(path, "w").write(txt + "\n")
        open(f"{od}/verite/{did}.md", "w").write(txt + "\n")
        man["docs"].append({"doc": did, "file": f"docs/{did}.{ext}", "container": ext, "tables": [], "distracteur": True, "texte": txt})
    # contrôle d'unicité : la valeur attendue n'apparaît pas dans un distracteur qui nomme la même entité
    for q in questions:
        ent = [e for e in ENT if e in q["q"]]
        for d in man["docs"]:
            if d["distracteur"] and ent and ent[0] in d["texte"] and q["type"] == "nombre" and (" " + q["attendu"] + " ") in (" " + d["texte"].replace(".", " ").replace(",  ", " ") + " "):
                print("AMBIGU", q["q"], d["doc"])
    # questions : on garde au plus 2 par tableau-image, total visé 40 à 60
    keep, per = [], {}
    for q in questions:
        per[q["tid"]] = per.get(q["tid"], 0) + 1
        lim = 1 if q["tid"].endswith("natif") else (2 if per[q["tid"]] <= 1 or q["categorie"] == "calcul" or len(keep) < 0 else 1)
        if per[q["tid"]] <= lim:
            keep.append(q)
    for i, q in enumerate(keep):
        q["id"] = f"q{i + 1:02d}"
    json.dump(man, open(f"{od}/manifeste.json", "w"), ensure_ascii=False, indent=1)
    json.dump(keep, open(f"{od}/questions.json", "w"), ensure_ascii=False, indent=1)
    print(f"{len(man['docs'])} documents ({sum(1 for d in man['docs'] if not d['distracteur'])} à tableaux, "
          f"{sum(1 for d in man['docs'] if d['distracteur'])} distracteurs), {len(man['tables'])} tableaux, {len(keep)} questions")


if __name__ == "__main__":
    main()
