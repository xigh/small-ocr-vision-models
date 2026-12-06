#!/usr/bin/env python3
"""Sort de chaque document les unités à indexer : images incluses (à lire par OCR ou à embarquer) et texte natif.

Usage : .venv/bin/python extract.py corpus/
Sortie : corpus/unites/<doc>-iN.png (images décodées, en PNG sans perte), corpus/unites.json :
  [{doc, unit, kind: image|texte, path|text, source: format d'origine, frame}]
Le texte natif (tableaux PowerPoint, feuilles Excel, distracteurs) est la vérité Markdown du tableau ou le texte du distracteur :
c'est ce qu'un extracteur de documents rend pour ces contenus, le banc ne le réextrait pas.
La phrase générique des docx/xlsx (« Document transmis pour information… ») n'est pas indexée : identique partout, elle ne départage rien.
"""
import io, json, os, subprocess, sys, zipfile
from PIL import Image, ImageSequence
from pypdf import PdfReader

GENERIC = "Document transmis pour information. Voir le tableau ci-dessous."


def main():
    cd = sys.argv[1]
    man = json.load(open(f"{cd}/manifeste.json"))
    units = []
    for d in man["docs"]:
        did, path, c = d["doc"], f"{cd}/{d['file']}", d["container"]
        if d["distracteur"]:
            units.append({"doc": did, "unit": f"{did}-t", "kind": "texte", "text": d["texte"], "source": c})
            continue
        imgs = []
        if c in ("docx", "pptx", "xlsx"):
            z = zipfile.ZipFile(path)
            for n in sorted(z.namelist()):
                if "/media/" in n:
                    imgs.append((Image.open(io.BytesIO(z.read(n))), n.rsplit(".", 1)[-1], 0))
        elif c == "pdf":
            for p in PdfReader(path).pages:
                for im in p.images:
                    imgs.append((Image.open(io.BytesIO(im.data)), "pdf-" + im.name.rsplit(".", 1)[-1], 0))
        elif c == "heic":
            tmp = f"{cd}/unites/_{did}.png"
            subprocess.run(["sips", "-s", "format", "png", path, "--out", tmp], check=True, capture_output=True)
            imgs.append((Image.open(tmp), "heic", 0))
        elif c == "gif":
            g = Image.open(path)
            for k, fr in enumerate(ImageSequence.Iterator(g)):
                imgs.append((fr.convert("RGB"), "gif", k))
        else:
            imgs.append((Image.open(path), c, 0))
        for k, (im, src, frame) in enumerate(imgs):
            up = f"{cd}/unites/{did}-i{k + 1}.png"
            im.convert("RGB").save(up)
            if os.path.exists(f"{cd}/unites/_{did}.png"):
                os.remove(f"{cd}/unites/_{did}.png")
            units.append({"doc": did, "unit": f"{did}-i{k + 1}", "kind": "image", "path": f"unites/{did}-i{k + 1}.png", "source": src,
                          "frame": frame, "w": im.width, "h": im.height, "tid": d["tables"][0]})
        for t in d["tables"][1:]:  # tableau natif (pptx, xlsx)
            units.append({"doc": did, "unit": f"{did}-n", "kind": "texte", "text": open(f"{cd}/verite/{t}.md").read(), "source": c + "-natif", "tid": t})
    json.dump(units, open(f"{cd}/unites.json", "w"), ensure_ascii=False, indent=1)
    im_ = [u for u in units if u["kind"] == "image"]
    print(f"{len(units)} unités, dont {len(im_)} images ; tailles max {max(u['w'] for u in im_)}×{max(u['h'] for u in im_)}")


if __name__ == "__main__":
    main()
