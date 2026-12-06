#!/usr/bin/env python3
"""Client des serveurs herbert-jit-llama-serve (Herbert, API compatible OpenAI) : OCR par Gemma 4 E2B, embeddings EmbeddingGemma 2.

Usage :
  python herbert.py ocr <url> <corpus/> <liste pages> <sortie.jsonl>
  python herbert.py questions <url> <questions.json> <sortie.npy>
  python herbert.py texte <url> <manifeste.json> <ref|ocr.jsonl> <sortie.npz>
  python herbert.py image <url> <manifeste.json> <corpus/> <sortie.npz>
Mêmes consigne, préfixes et formats de sortie que ocr.py et embed.py. Décodage : temperature 0, max_tokens 2500.
"""
import base64, json, os, sys, time, urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocr import PROMPT, MAX_NEW  # noqa: E402

QP, DP = "task: search result | query: ", "title: none | text: "


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def data_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def embed(url, inputs):
    r = post(url + "/v1/embeddings", {"input": inputs, "model": "eg2"})
    e = np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], dtype=np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    mode, url = sys.argv[1], sys.argv[2].rstrip("/")
    t0 = time.time()
    if mode == "ocr":
        cdir, plist, out = sys.argv[3], sys.argv[4], sys.argv[5]
        pages = [l.strip() for l in open(plist) if l.strip()]
        done = {json.loads(l)["page"] for l in open(out)} if os.path.exists(out) else set()
        with open(out, "a") as fo:
            for pid in pages:
                if pid in done:
                    continue
                body = {"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url(f"{cdir}/pages/{pid}.jpg")}},
                    {"type": "text", "text": PROMPT}]}],
                    "temperature": 0, "max_tokens": MAX_NEW, "stream": False}
                t = time.time()
                r = post(url + "/v1/chat/completions", body)
                s = time.time() - t
                ch = r["choices"][0]
                u = r.get("usage", {})
                rec = {"page": pid, "budget": "herbert", "n_img_tokens": -1, "n_in": u.get("prompt_tokens", -1),
                       "n_out": u.get("completion_tokens", -1), "s": round(s, 2), "tronque": ch.get("finish_reason") == "length",
                       "text": ch["message"].get("content") or "", "timings": r.get("timings")}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                print(f"{pid}\tin {rec['n_in']}\tout {rec['n_out']}\t{s:.1f} s\t{'TRONQUÉ' if rec['tronque'] else ''}", flush=True)
    elif mode == "questions":
        qs = json.load(open(sys.argv[3]))
        e = np.concatenate([embed(url, [QP + q["q"] for q in qs[i:i + 16]]) for i in range(0, len(qs), 16)])
        np.save(sys.argv[4], e)
        print(f"{len(qs)} questions en {time.time() - t0:.1f} s")
    elif mode == "texte":
        man = json.load(open(sys.argv[3]))
        src = sys.argv[4]
        texts = {x["page"]: x["ref"] for x in man} if src == "ref" else {json.loads(l)["page"]: json.loads(l)["text"] for l in open(src)}
        pages = [x["page"] for x in man if x["page"] in texts]
        e = np.concatenate([embed(url, [DP + texts[p] for p in pages[i:i + 8]]) for i in range(0, len(pages), 8)])
        np.savez(sys.argv[5], emb=e, pages=np.array(pages))
        print(f"{len(pages)} pages ({src}) en {time.time() - t0:.1f} s")
    elif mode == "image":
        man = json.load(open(sys.argv[3]))
        cdir = sys.argv[4]
        pages = [x["page"] for x in man]
        es = []
        for p in pages:
            es.append(embed(url, [[{"type": "image_url", "image_url": {"url": data_url(f"{cdir}/pages/{p}.jpg")}}]])[0])
        np.savez(sys.argv[5], emb=np.stack(es), pages=np.array(pages))
        dt = time.time() - t0
        print(f"{len(pages)} images en {dt:.1f} s ({dt / len(pages):.2f} s/page)")


if __name__ == "__main__":
    main()
