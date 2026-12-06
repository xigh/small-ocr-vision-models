#!/usr/bin/env python3
"""Conversion d'une sortie d'OCR en texte, la même pour tous les modèles, avant CER, embedding et reranker.

- jetons de fin et de chat (<|im_end|>, <|endoftext|>, <end_of_utterance>, </s>…) et blocs <think> retirés ;
- clôtures de code (```markdown) retirées ;
- DocTags (Granite-Docling) : docling_core (DocTagsDocument -> DoclingDocument -> Markdown), repli sur un retrait des balises ;
- HTML : <br> et fins de bloc -> saut de ligne, fins de cellule -> espace, balises retirées, entités décodées ;
- OTSL (<fcel>, <ecel>, <nl>…) : cellules -> espace, <nl> -> saut de ligne ;
- <loc_N> et balises restantes de la forme <mot> ou </mot> retirées.
Le Markdown restant est ensuite normalisé par cer.py (norm), comme pour Gemma 4 E2B.

CLI : python convert.py <entrée.jsonl> <sortie.jsonl>   (recalcule « text » depuis « raw », ou depuis « text » s'il n'y a pas de raw)
"""
import html, json, re, sys

FIN = re.compile(r"<\|[^<>|]{1,40}\|>|<end_of_utterance>|</s>|<s>|<pad>|<eos>|<bos>|<turn\|?>|<\|?turn>|\[EOS\]")
THINK = re.compile(r"<think>.*?</think>", re.S)
OTSL_CELL = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|corn)>")
BLOC = re.compile(r"</(p|div|h[1-6]|li|tr|table|ul|ol|caption|title|section|header|footer|blockquote)>|<br\s*/?>", re.I)
CELL = re.compile(r"</t[dh]>", re.I)
TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9_:-]*(\s[^<>]*)?/?>")
LOC = re.compile(r"<loc_\d+>")


def doctags_md(raw, img):
    try:
        from docling_core.types.doc.document import DocTagsDocument, DoclingDocument
        d = DocTagsDocument.from_doctags_and_image_pairs([raw], [img] if img is not None else None)
        doc = DoclingDocument.load_from_doctags(d, document_name="page")
        return doc.export_to_markdown()
    except Exception as e:  # noqa: BLE001
        print(f"  docling_core en échec ({type(e).__name__}: {e}), repli sur le retrait des balises", file=sys.stderr)
        return None


def to_text(raw, fmt="md", img=None):
    t = FIN.sub("", raw)
    t = THINK.sub("", t).replace("<think>", "").replace("</think>", "")
    if fmt == "doctags" and "<doctag>" in t:  # une consigne hors docling rend du texte, pas des DocTags
        md = doctags_md(t, img)
        if md is not None:
            t = md
    t = re.sub(r"^\s*```[A-Za-z]*\s*$", "", t, flags=re.M)
    t = LOC.sub("", t)
    t = t.replace("<nl>", "\n")
    t = OTSL_CELL.sub(" ", t)
    t = BLOC.sub("\n", t)
    t = CELL.sub(" ", t)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = TAG.sub("", t)
    t = html.unescape(t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(dst, "w") as fo:
        for l in open(src):
            r = json.loads(l)
            fmt = "doctags" if r.get("modele") == "granite-docling" else "md"
            r["text"] = to_text(r.get("raw", r["text"]), fmt)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
