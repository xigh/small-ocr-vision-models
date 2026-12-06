#!/usr/bin/env python3
"""Rend les articles Syntec en fausses pages scannées (A4, 200 DPI, gris, JPEG).

Usage : python rendu.py <syntec-corpus.json> <dossier de sortie>
Sortie : pages/<id>.jpg, pages-propres/<id>.png, manifeste.json
  manifeste : [{"page": id, "doc": "article-N.docx", "kind": "normal|tableau|deux-colonnes|manuscrite",
                "ref": texte natif de la page (ce qui est imprimé, dans l'ordre de lecture), "rot": degrés, "blur": rayon}]
Graine fixe : 2026_11_25.
"""
import json, math, os, random, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np

W, H = 1654, 2339          # A4 à 200 DPI
MARGIN = 190               # ~2,4 cm
FONTS = "/System/Library/Fonts/Supplemental/"
SERIF = FONTS + "Times New Roman.ttf"
SERIF_B = FONTS + "Times New Roman Bold.ttf"
HAND = FONTS + "Bradley Hand Bold.ttf"
SEED = 20261125


def font(path, size):
    return ImageFont.truetype(path, size)


def wrap(draw, text, f, width):
    """Coupe un paragraphe en lignes de largeur <= width (mots entiers)."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def paginate_flow(title, paras, body_size=34, title_size=44):
    """Mise en page simple d'un article : titre gras puis paragraphes. Rend une liste de
    (image propre, texte de référence de la page)."""
    ft, fb = font(SERIF_B, title_size), font(SERIF, body_size)
    lh = int(body_size * 1.32)
    pages, img, d, y, ref = [], None, None, 0, []

    def new_page():
        nonlocal img, d, y, ref
        if img is not None:
            pages.append((img, "\n".join(ref)))
        img = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(img)
        y, ref = MARGIN, []

    new_page()
    for line in wrap(d, title, ft, W - 2 * MARGIN):
        d.text((MARGIN, y), line, font=ft, fill=0)
        y += int(title_size * 1.3)
    ref.append(title)
    y += lh // 2
    for p in paras:
        if not p.strip():
            y += lh // 2
            continue
        lines = wrap(d, p, fb, W - 2 * MARGIN)
        buf = []
        for line in lines:
            if y + lh > H - MARGIN:
                if buf:
                    ref.append(" ".join(buf))
                    buf = []
                new_page()
            d.text((MARGIN, y), line, font=fb, fill=0)
            buf.append(line)
            y += lh
        if buf:
            ref.append(" ".join(buf))
        y += lh // 3
    pages.append((img, "\n".join(ref)))
    return pages


def two_columns(title, paras, body_size=28, title_size=40):
    """Une page en deux colonnes ; ordre de lecture : colonne gauche puis droite."""
    ft, fb = font(SERIF_B, title_size), font(SERIF, body_size)
    lh = int(body_size * 1.28)
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    y = MARGIN - 40
    for line in wrap(d, title, ft, W - 2 * MARGIN):
        d.text((MARGIN, y), line, font=ft, fill=0)
        y += int(title_size * 1.3)
    y0 = y + lh // 2
    gutter = 60
    cw = (W - 2 * MARGIN + 80 - gutter) // 2
    x0 = MARGIN - 40
    cols = [x0, x0 + cw + gutter]
    col, y = 0, y0
    ref_cols = [[], []]
    for p in paras:
        if not p.strip():
            continue
        buf = []
        for line in wrap(d, p, fb, cw):
            if y + lh > H - MARGIN + 60:
                if buf:
                    ref_cols[col].append(" ".join(buf))
                    buf = []
                col += 1
                y = y0
                if col > 1:
                    raise SystemExit("deux colonnes : article trop long pour une page")
            d.text((cols[col], y), line, font=fb, fill=0)
            buf.append(line)
            y += lh
        if buf:
            ref_cols[col].append(" ".join(buf))
        y += lh // 3
    d.line([(W // 2 + 10, y0), (W // 2 + 10, H - MARGIN + 40)], fill=120, width=2)
    return img, "\n".join([title] + ref_cols[0] + ref_cols[1])


def table_page(title, before, rows_a, between, rows_b, after, body_size=30, title_size=42):
    """Article 29 mis en page avec deux tableaux (événement | durée)."""
    ft, fb, fbb = font(SERIF_B, title_size), font(SERIF, body_size), font(SERIF_B, body_size)
    lh = int(body_size * 1.3)
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    ref = [title]
    y = MARGIN - 60
    d.text((MARGIN, y), title, font=ft, fill=0)
    y += int(title_size * 1.6)

    def para(p):
        nonlocal y
        lines = wrap(d, p, fb, W - 2 * MARGIN)
        for line in lines:
            d.text((MARGIN, y), line, font=fb, fill=0)
            y += lh
        y += lh // 3
        ref.append(" ".join(lines))

    def table(header, rows):
        nonlocal y
        c0 = int((W - 2 * MARGIN) * 0.68)
        x0, x1, x2 = MARGIN, MARGIN + c0, W - MARGIN
        allrows = [header] + rows
        top = y
        for i, (a, b) in enumerate(allrows):
            fa = fbb if i == 0 else fb
            la = wrap(d, a, fa, c0 - 24)
            lb = wrap(d, b, fa, x2 - x1 - 24)
            n = max(len(la), len(lb))
            hgt = n * lh + 16
            for k, l in enumerate(la):
                d.text((x0 + 12, y + 8 + k * lh), l, font=fa, fill=0)
            for k, l in enumerate(lb):
                d.text((x1 + 12, y + 8 + k * lh), l, font=fa, fill=0)
            d.line([(x0, y), (x2, y)], fill=0, width=2)
            y += hgt
            ref.append(" ".join(la) + " | " + " ".join(lb))
        d.line([(x0, y), (x2, y)], fill=0, width=2)
        for x in (x0, x1, x2):
            d.line([(x, top), (x, y)], fill=0, width=2)
        y += lh

    for p in before:
        para(p)
    table(("Événement", "Absence accordée"), rows_a)
    for p in between:
        para(p)
    table(("Événement", "Absence accordée (chargé d'enquête)"), rows_b)
    for p in after:
        para(p)
    if y > H - 80:
        raise SystemExit(f"tableau : déborde ({y})")
    return img, "\n".join(ref)


def handwritten(title, paras, size=46, rng=None):
    """Note pseudo-manuscrite : police cursive Bradley Hand, encre bleue-grise, papier ligné,
    gigue par mot (taille, ligne de base, inclinaison). Ce n'est PAS une vraie écriture."""
    fh = [font(HAND, s) for s in range(size - 4, size + 5)]
    lh = int(size * 1.55)
    img = Image.new("L", (W, H), 250)
    d = ImageDraw.Draw(img)
    for yy in range(MARGIN, H - 120, lh):
        d.line([(80, yy + int(size * 1.1)), (W - 80, yy + int(size * 1.1))], fill=205, width=2)
    y, ref = MARGIN, []
    for p in [title] + paras:
        words = p.split()
        x = MARGIN + rng.randint(-10, 30)
        line_words = []
        for w in words:
            f = fh[rng.randint(0, len(fh) - 1)]
            wl = d.textlength(w + " ", font=f)
            if x + wl > W - MARGIN + 40:
                ref.append(" ".join(line_words))
                line_words = []
                y += lh
                x = MARGIN + rng.randint(-15, 25)
            # chaque mot sur sa propre vignette, légèrement tourné
            tile = Image.new("L", (int(wl) + 40, size * 2 + 20), 0)
            td = ImageDraw.Draw(tile)
            td.text((20, 10), w, font=f, fill=255)
            tile = tile.rotate(rng.uniform(-3.5, 3.5), resample=Image.BICUBIC, expand=False)
            ink = rng.randint(35, 80)
            img.paste(Image.new("L", tile.size, ink), (int(x) - 20, y + rng.randint(-5, 5) - 10), tile)
            line_words.append(w)
            x += wl + rng.randint(-4, 8)
        ref.append(" ".join(line_words))
        y += int(lh * 1.25)
        if y > H - 150:
            raise SystemExit("manuscrite : déborde")
    return img, "\n".join(ref)


def degrade(img, rng, nrng):
    """Simule un scan : rotation légère, flou, bruit, fond inégal, taches, JPEG q=72."""
    rot = rng.uniform(-1.4, 1.4)
    blur = rng.uniform(0.6, 1.1)
    im = img.rotate(rot, resample=Image.BICUBIC, fillcolor=255, expand=False)
    im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im).astype(np.float32)
    # fond : léger dégradé + vignettage
    yy, xx = np.mgrid[0:H, 0:W]
    a = a * (0.93 + 0.05 * (xx / W)) - 6 * ((yy / H - 0.5) ** 2 + (xx / W - 0.5) ** 2)
    a += nrng.normal(0, 9, a.shape)
    # taches de poussière
    for _ in range(rng.randint(20, 60)):
        cy, cx, r = rng.randint(0, H - 1), rng.randint(0, W - 1), rng.randint(1, 3)
        a[max(0, cy - r):cy + r, max(0, cx - r):cx + r] -= rng.randint(60, 160)
    a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a, "L"), rot, blur


def paras_of(content):
    return [p.strip() for p in content.split("\n")]


def main():
    corpus = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out + "/pages", exist_ok=True)
    os.makedirs(out + "/pages-propres", exist_ok=True)
    rng, nrng = random.Random(SEED), np.random.default_rng(SEED)
    manifest = []

    def emit(pid, doc, kind, img, ref):
        img.save(f"{out}/pages-propres/{pid}.png")
        sc, rot, blur = degrade(img, rng, nrng)
        sc.save(f"{out}/pages/{pid}.jpg", quality=72, dpi=(200, 200))
        manifest.append({"page": pid, "doc": doc, "kind": kind, "ref": ref, "rot": round(rot, 3), "blur": round(blur, 3)})

    for doc in sorted(corpus, key=lambda k: (not k.startswith("article-"), int(k.split("-")[1].split(".")[0]) if k.startswith("article-") else 0, k)):
        title, content = corpus[doc]["title"].replace("\xa0", " "), corpus[doc]["content"]
        stem = doc.rsplit(".", 1)[0][:40]
        for i, (img, ref) in enumerate(paginate_flow(title, paras_of(content))):
            emit(f"{stem}-p{i + 1}", doc, "normal", img, ref)

    # pages dures : rendus alternatifs d'articles visés par les questions
    c29 = corpus["article-29.docx"]
    P = [p for p in paras_of(c29["content"]) if p]
    ev_a = [l.rstrip(" ;.").split(" : ") for l in P if l.startswith(("se marier", "assister")) and "possibilité" not in l]
    ev_b = [l.rstrip(" ;.").split(" : ") for l in P if l.startswith(("se marier", "assister")) and "possibilité" in l]
    ev_b = [(a, b.replace("possibilité de ne pas exécuter les travaux proposés pendant ", "")) for a, b in ev_b]
    i_a = P.index("se marier : 4 jours ouvrés ;")
    i_ce = P.index("CE :")
    after_a = [p for p in P[i_a + len(ev_a):i_ce]]
    between = [P[i_ce], P[i_ce + 1]]
    after_b = P[i_ce + 2 + len(ev_b):]
    img, ref = table_page(c29["title"].replace("\xa0", " "), P[:i_a], [tuple(x) for x in ev_a], after_a + between, ev_b, after_b, body_size=27)
    emit("dur-tableau-article-29", "article-29.docx", "tableau", img, ref)

    c75 = corpus["article-75.docx"]
    img, ref = two_columns(c75["title"].replace("\xa0", " "), paras_of(c75["content"]))
    emit("dur-deux-colonnes-article-75", "article-75.docx", "deux-colonnes", img, ref)

    c31 = corpus["article-31.docx"]
    img, ref = handwritten(c31["title"].replace("\xa0", " "), [p for p in paras_of(c31["content"]) if p], rng=rng)
    emit("dur-manuscrite-article-31", "article-31.docx", "manuscrite", img, ref)

    json.dump(manifest, open(out + "/manifeste.json", "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(len(manifest), "pages", Counter(m["kind"] for m in manifest), "articles sur 2 pages ou plus :",
          sorted({m["doc"] for m in manifest if m["page"].endswith("-p2")}))


if __name__ == "__main__":
    main()
