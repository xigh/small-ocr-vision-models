#!/usr/bin/env python3
"""Client du banc « tableaux en images » pour herbert-jit-llama-serve (numpy seul).

  bench.py ocr <url> <corpus/> <liste d'unités|all> <sortie.jsonl> [budget]
  bench.py sonde <url> <corpus/> <sortie.jsonl>          formats bruts (png, jpeg, webp, gif, heic) envoyés tels quels
  bench.py emb <url> <corpus/> <bras: ref|ocr:<f.jsonl>|image> <sortie.npz>   (+ questions → <corpus>/../emb/h-q.npy)
  bench.py questions <url> <corpus/> <sortie.npy>
  bench.py rerank <url> <corpus/> <bras.npz> <textes: ref|ocr:<f.jsonl>> <q.npy> <sortie.json>
  bench.py repond <url> <corpus/> <ocr.jsonl> <classement.json|oracle> <sortie.jsonl> [k]
"""
import base64, json, os, sys, time, urllib.request
import numpy as np

QP, DP = "task: search result | query: ", "title: none | text: "
PROMPT = ("Transcris fidèlement le contenu de cette image en Markdown. Recopie le titre, puis le tableau sous forme de tableau Markdown, "
          "avec exactement les mêmes lignes et les mêmes colonnes, puis la note éventuelle sous le tableau. Recopie chaque valeur exactement "
          "telle qu'elle est écrite (chiffres, virgules, espaces, unités) : ne corrige rien, ne résume rien, n'ajoute aucun commentaire. "
          "Quand une cellule est fusionnée sur plusieurs lignes ou colonnes, répète sa valeur dans chaque case qu'elle couvre.")
ANSWER = ("Réponds à la question à partir des documents ci-dessous. Donne uniquement la valeur demandée, telle qu'elle figure dans le "
          "document, sans phrase et sans rien ajouter. Si l'information n'y est pas, réponds « inconnu ».")
MAX_OCR = 3000
MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif", "heic": "image/heic"}


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def durl(path, ext=None):
    ext = ext or path.rsplit(".", 1)[-1].lower()
    return f"data:{MIME[ext]};base64," + base64.b64encode(open(path, "rb").read()).decode()


def embed(url, inputs):
    r = post(url + "/v1/embeddings", {"input": inputs, "model": "eg2"})
    e = np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def units(cd):
    return json.load(open(f"{cd}/unites.json"))


def texts_for(cd, arm):
    """Unités texte d'un bras : {unit: (doc, texte)}. ref = Markdown natif ; ocr = transcription des images + texte natif."""
    us, out = units(cd), {}
    ocr = {}
    if arm.startswith("ocr:"):
        ocr = {json.loads(l)["unit"]: json.loads(l)["text"] for l in open(arm[4:])}
    seen = set()
    for u in us:
        if u["kind"] == "texte":
            out[u["unit"]] = (u["doc"], u["text"])
        elif arm == "ref":
            if u["tid"] not in seen:  # une unité par tableau (les deux images d'un GIF n'en font qu'une)
                seen.add(u["tid"])
                out[u["unit"]] = (u["doc"], open(f"{cd}/verite/{u['tid']}.md").read())
        else:
            out[u["unit"]] = (u["doc"], ocr.get(u["unit"], ""))
    return out


def chat(url, content, max_tokens, extra=None):
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens, "stream": False}
    body.update(extra or {})
    t = time.time()
    r = post(url + "/v1/chat/completions", body)
    return r, time.time() - t


def main():
    mode, url, cd = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
    t0 = time.time()
    if mode == "ocr":
        sel, out = sys.argv[4], sys.argv[5]
        budget = int(sys.argv[6]) if len(sys.argv) > 6 else 1120
        us = [u for u in units(cd) if u["kind"] == "image"]
        if sel != "all":
            keep = [l.strip() for l in open(sel) if l.strip()]
            us = [u for u in us if u["unit"] in keep]
        done = {json.loads(l)["unit"] for l in open(out)} if os.path.exists(out) else set()
        with open(out, "a") as fo:
            for u in us:
                if u["unit"] in done:
                    continue
                r, s = chat(url, [{"type": "image_url", "image_url": {"url": durl(f"{cd}/{u['path']}")}}, {"type": "text", "text": PROMPT}],
                            MAX_OCR, {"image_max_tokens": budget})
                ch, us_ = r["choices"][0], r.get("usage", {})
                rec = {"unit": u["unit"], "doc": u["doc"], "tid": u["tid"], "budget": budget, "n_in": us_.get("prompt_tokens", -1),
                       "n_out": us_.get("completion_tokens", -1), "s": round(s, 2), "tronque": ch.get("finish_reason") == "length",
                       "text": ch["message"].get("content") or "", "timings": r.get("timings")}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                print(f"{u['unit']}\tin {rec['n_in']}\tout {rec['n_out']}\t{s:.1f} s\t{'TRONQUÉ' if rec['tronque'] else ''}", flush=True)
    elif mode == "sonde":
        out = sys.argv[4]
        with open(out, "w") as fo:
            for ext in ("png", "jpg", "webp", "gif", "heic"):
                f = [x for x in sorted(os.listdir(f"{cd}/docs")) if x.endswith("." + ext)][0]
                try:
                    r, s = chat(url, [{"type": "image_url", "image_url": {"url": durl(f"{cd}/docs/{f}")}},
                                      {"type": "text", "text": "Quel est le titre de ce tableau ? Réponds en une ligne."}], 60)
                    res = {"format": ext, "fichier": f, "ok": True, "s": round(s, 1), "reponse": r["choices"][0]["message"].get("content")}
                except urllib.error.HTTPError as e:
                    res = {"format": ext, "fichier": f, "ok": False, "http": e.code, "erreur": e.read().decode(errors="replace")[:400]}
                except Exception as e:  # noqa: BLE001
                    res = {"format": ext, "fichier": f, "ok": False, "erreur": repr(e)[:400]}
                fo.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(json.dumps(res, ensure_ascii=False), flush=True)
    elif mode == "questions":
        qs = json.load(open(f"{cd}/questions.json"))
        e = np.concatenate([embed(url, [QP + q["q"] for q in qs[i:i + 16]]) for i in range(0, len(qs), 16)])
        np.save(sys.argv[4], e)
        print(f"{len(qs)} questions en {time.time() - t0:.1f} s")
    elif mode == "emb":
        arm, out = sys.argv[4], sys.argv[5]
        es, ids, docs = [], [], []
        if arm == "image":
            for u in units(cd):
                if u["kind"] == "image":
                    es.append(embed(url, [[{"type": "image_url", "image_url": {"url": durl(f"{cd}/{u['path']}")}}]])[0])
                else:
                    es.append(embed(url, [DP + u["text"]])[0])
                ids.append(u["unit"]); docs.append(u["doc"])
        else:
            tx = texts_for(cd, arm)
            for k, (d, t) in tx.items():
                es.append(embed(url, [DP + t])[0]); ids.append(k); docs.append(d)
        np.savez(out, emb=np.stack(es), units=np.array(ids), docs=np.array(docs))
        print(f"{arm} : {len(ids)} unités en {time.time() - t0:.1f} s")
    elif mode == "rerank":
        arm_npz, src, qnpy, out = sys.argv[4:8]
        z = np.load(arm_npz)
        qs, qe = json.load(open(f"{cd}/questions.json")), np.load(qnpy)
        tx = texts_for(cd, src)
        res = {}
        for i, q in enumerate(qs):
            s = z["emb"] @ qe[i]
            best = {}
            for d, v in zip(z["docs"], s):
                best[str(d)] = max(best.get(str(d), -9), float(v))
            top = sorted(best, key=lambda d: -best[d])[:8]
            us_ = [k for k, (d, _) in tx.items() if d in top]
            r = post(url + "/v1/rerank", {"query": q["q"], "documents": [tx[k][1] for k in us_], "model": "rr"})
            res[q["id"]] = {us_[x["index"]]: x["relevance_score"] for x in r["results"]}
        json.dump(res, open(out, "w"), indent=0)
        print(f"rerank {src} : {len(qs)} appels en {time.time() - t0:.1f} s")
    elif mode == "repond":
        ocrf, cls, out = sys.argv[4], sys.argv[5], sys.argv[6]
        k = int(sys.argv[7]) if len(sys.argv) > 7 else 3
        qs = json.load(open(f"{cd}/questions.json"))
        tx = texts_for(cd, "ref" if ocrf == "ref" else "ocr:" + ocrf)
        bydoc = {}
        for _, (d, t) in tx.items():
            bydoc.setdefault(d, []).append(t)
        ranks = json.load(open(cls)) if cls != "oracle" else None
        done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
        with open(out, "a") as fo:
            for q in qs:
                if q["id"] in done:
                    continue
                docs = [q["doc"]] if ranks is None else ranks[q["id"]][:k]
                ctx = "\n\n".join(f"Document {j + 1} :\n" + "\n\n".join(bydoc[d]) for j, d in enumerate(docs))
                r, s = chat(url, [{"type": "text", "text": f"{ANSWER}\n\n{ctx}\n\nQuestion : {q['q']}\nRéponse :"}], 60)
                u = r.get("usage", {})
                rec = {"id": q["id"], "docs": docs, "reponse": r["choices"][0]["message"].get("content") or "", "s": round(s, 2),
                       "n_in": u.get("prompt_tokens", -1), "n_out": u.get("completion_tokens", -1)}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                print(f"{q['id']}\tin {rec['n_in']}\t{s:.1f} s\t{rec['reponse'][:60]!r}\tattendu {q['attendu']!r}", flush=True)


if __name__ == "__main__":
    main()
