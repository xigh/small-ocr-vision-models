#!/usr/bin/env python3
"""Download the Syntec retrieval set (French collective agreement, 90 articles, 100 questions) from Hugging Face.

The set is lyon-nlp/mteb-fr-retrieval-syntec-s2p (Ciancone et al. 2024, "Extending the Massive Text Embedding
Benchmark to French", arXiv:2405.20468, prepared by Wikit AI). It declares no license, so this repository does not
redistribute its text: this script fetches it from the public datasets-server API (standard library only).

Usage: python fetch_syntec.py [output folder]   (default: syntec)
Writes, in the formats rendu.py, evalue.py and eval_banc.py read:
  syntec-corpus.json     {"article-N.docx": {"title": ..., "content": ...}}
  syntec-questions.json  [{"q": question, "gold": "article-N.docx"}]   (dataset order)
The ".docx" suffix only keeps the identifiers used in the results files of this benchmark.
"""
import json, sys, urllib.parse, urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
DATASET = "lyon-nlp/mteb-fr-retrieval-syntec-s2p"


def rows(config):
    offset = 0
    while True:
        url = API + "?" + urllib.parse.urlencode(
            {"dataset": DATASET, "config": config, "split": "test", "offset": offset, "length": 100})
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        for item in page["rows"]:
            yield item["row"]
        offset += len(page["rows"])
        if not page["rows"] or offset >= page["num_rows_total"]:
            return


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "syntec")
    out.mkdir(parents=True, exist_ok=True)
    corpus = {f"{d['id']}.docx": {"title": d["title"], "content": d["content"]} for d in rows("documents")}
    questions = [{"q": q["Question"], "gold": q["Article"] + ".docx"} for q in rows("queries")]
    (out / "syntec-corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "syntec-questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(corpus)} articles and {len(questions)} questions in {out}/")


main()
