#!/usr/bin/env python3
"""Résumé du banc : CER (moyenne, médiane, pages dures), tronquées, s/page, mémoire, par fichier out/<modèle>-<consigne>.jsonl.

Usage : python resume.py <manifeste.json> <sortie.json> <fichier.jsonl> [...]
Le CER est celui de cer.py (même normalisation que pour Gemma 4 E2B), calculé sur « text ».
"""
import json, os, sys
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cer import cer, norm  # noqa: E402

HARD = {"tableau": "dur-tableau-article-29", "deux-colonnes": "dur-deux-colonnes-article-75", "manuscrite": "dur-manuscrite-article-31"}


def main():
    man = {x["page"]: x for x in json.load(open(sys.argv[1]))}
    res = {}
    for f in sys.argv[3:]:
        rows = [json.loads(l) for l in open(f)]
        c = {r["page"]: cer(norm(man[r["page"]]["ref"]), norm(r["text"])) for r in rows}
        s = [r["s"] for r in rows]
        name = os.path.basename(f).replace(".jsonl", "")
        res[name] = {"pages": len(rows), "cer_moy": mean(c.values()), "cer_med": median(c.values()), "cer_max": max(c.values()),
                     "dures": {k: c.get(p) for k, p in HARD.items()}, "tronquees": sum(r["tronque"] for r in rows),
                     "s_moy": mean(s), "s_med": median(s), "mps_max": max(r.get("mem_mps", 0) for r in rows),
                     "rss_max": max(r.get("rss", 0) for r in rows), "n_img": max(r.get("n_img_tokens", -1) for r in rows),
                     "device": rows[0].get("device", "mps"), "dtype": rows[0].get("dtype", "bf16")}
        d = res[name]
        print(f"{name:32s} n={d['pages']:3d} CER moy {d['cer_moy'] * 100:6.2f} % méd {d['cer_med'] * 100:5.2f} % | "
              + " ".join(f"{k} {'-' if v is None else f'{v * 100:.1f}'}" for k, v in d["dures"].items())
              + f" | tronq {d['tronquees']} | {d['s_moy']:.2f} s/p (méd {d['s_med']:.2f}) | mps {d['mps_max'] / 2**30:.2f} Gio rss {d['rss_max'] / 2**30:.2f} Gio")
    json.dump(res, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
