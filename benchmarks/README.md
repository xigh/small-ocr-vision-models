# Benchmarks

Two benchmarks run on the OCR models of this catalog, with their code, their raw results and their method. They were run from 25 to 26 November 2026 for the series "RAG sur petites machines" (RAG on small machines) of [philippe-anel.fr](https://philippe-anel.fr) and for [Herbert](https://github.com/xigh/herbert-jit-q4). Nothing was measured again for this repository: the files are the outputs of those runs.

The scripts are the ones that ran, with their French comments and identifiers. The em dashes in the tables benchmark are part of the measured corpus (table titles printed by `gen.py`, hence also in `corpus/verite/`, `unites.json` and the transcriptions) and are left as they are. The scripts were only cleaned of local paths and machine names (in the raw results, one heading of `tables/results/resultats.txt` had a machine name, replaced by "CPU"), and three of them were made to run without a question set that is not published (see "What is not here").

## Benchmarks

| Benchmark | Folder | What it measures |
| --- | --- | --- |
| Scanned pages | [`scanned-pages/`](scanned-pages/) | 103 pages of a French collective agreement (Syntec), rendered and degraded like a scan, read by Gemma 4 E2B and six small OCR models: character error rate (CER) compared to the native text, then retrieval recall (R@1, R@3, MRR) on 100 questions when the OCR text is indexed instead of the native text, with and without a reranker. |
| Tables in images | [`tables/`](tables/) | 68 fictitious documents, 42 of them with a table stored as an image (pptx, xlsx, docx, scanned PDF, png, jpg, heic, webp, gif), 48 questions: Gemma 4 E2B in Herbert on the CPU reads the tables, then cell fidelity, retrieval recall with and without reranker, and exact answers. Compared to indexing the image itself with EmbeddingGemma 2. |

## Machines

| Where | Machine | Software |
| --- | --- | --- |
| Scanned pages, all transformers rows | Mac Apple Silicon M3 Ultra (28 cores), GPU via MPS | Python 3, torch 2.14.1, transformers 5.24.1 (bf16 for OCR), sentence-transformers 6.3.0 (float32 for EmbeddingGemma 2), docling-core for Granite-Docling's DocTags |
| Scanned pages, CPU point of two OCR models | the same Mac, CPU only, 20 threads | transformers 5.24.1, float32 |
| Scanned pages, Herbert rows "before" and reranker | the same Mac, CPU only (AArch64 NEON) | Herbert JIT, Q4 weights, development build of 25 November 2026 |
| Scanned pages, Herbert rows "after", and all of the tables benchmark | Linux server, AMD Ryzen 9 9900X (AVX-512, 24 threads), CPU only | Herbert JIT, Q4 weights, development build with the causal image mask of Gemma 4 E2B (see below) |

The Herbert builds used were development builds. The public code checked for the catalog is herbert-jit-q4, branch `multi-modeles`, commit `86410a8` of 3 December 2026: it serves EmbeddingGemma 2 and bge-reranker-v2-m3 on `/v1/embeddings` and `/v1/rerank`, and it has the causal image mask of Gemma 4 E2B and E4B and the image budget of 70 to 1120 tokens (`--image-tokens` on the server, `image_max_tokens` in the request), both added in commit `038dd72`. The branch `main` is still the release 0.1.0, commit `64024f2` of 15 November 2026, which has neither (fixed budget of 280 image tokens). The Gemma 4 E2B OCR rows measured in Herbert after the fix, and the whole tables benchmark, can be replayed with the branch `multi-modeles` (`git clone -b multi-modeles https://github.com/xigh/herbert-jit-q4`, or `git checkout 86410a8`); they weren't run again with it, and the public branch isn't the build that was measured, so the figures may differ. The Herbert README also says that the code added after 0.1.0 was compiled for x86-64, not run there: only a Mac Studio M3 Ultra ran it.

## Method

### Scanned pages

**Corpus.** The 90 articles and 100 questions of the Syntec retrieval set, `lyon-nlp/mteb-fr-retrieval-syntec-s2p` on Hugging Face (Ciancone et al. 2024, arXiv:2405.20468). The set declares no license, so neither its text nor the rendered pages are in this repository: `code/fetch_syntec.py` downloads it (the text it writes was checked equal, article by article and question by question, to the copy used in the runs).

**How the pages were made** (`code/rendu.py`, seed 20261125). Each article is typeset on A4 pages of 1654 × 2339 px (200 DPI), grayscale, Times New Roman 34 px with a bold 44 px title, 1 to 3 pages per article, 100 pages in all. Each page is then degraded like a scan: rotation up to ±1.4°, Gaussian blur of radius 0.6 to 1.1, uneven background, Gaussian noise of σ 9, 20 to 60 specks, JPEG at quality 72. Three hard pages replace the normal rendering of three articles targeted by questions: article 29 as two bordered tables, article 75 on one page in two columns (28 px), article 31 as a "pseudo-handwritten" note (Bradley Hand font, per-word jitter of size, baseline and slant, gray ink, ruled paper). The native text of each page (what is printed, in reading order) is stored as `ref` in `manifeste.json`. The script reads the fonts from `/System/Library/Fonts/Supplemental/`, so it runs on macOS; with other fonts or another JPEG encoder the pages are not identical to the measured ones. The 103 JPEG pages weigh 60 MB, which is why the script is here instead of the images.

**OCR.** One page per call, greedy decoding, `max_new_tokens` 2500, `use_cache=True` forced (see the trap below), the original 1654 × 2339 image given to each model's own processor. A page that reaches 2500 tokens is counted as truncated: this is the loop detector.

- Gemma 4 E2B (`google/gemma-4-E2B-it-qat-q4_0-unquantized`, run in bf16): `code/ocr.py`, image budget of 1120 or 280 soft tokens, thinking off, French prompt asking for a faithful Markdown transcription in reading order, without correction, summary or comment (the exact text is in `ocr.py`).
- The six small models: `code/ocr_banc.py`, which pins the Hugging Face revision of each model. Each model was run with two prompts on all 103 pages: the publisher's prompt (Granite-Docling: `Convert this page to docling.`; LightOnOCR-2 and -3: image only; Xiaomi-OCR-0: its markdown extraction prompt; OvisOCR3: `prompts/plain_ocr.txt` from its repository; PaddleOCR-VL: `OCR:`), and one literal prompt, the same for all ("Transcribe all the text of this scanned page exactly as it is written, in reading order, including the headers, footers, titles, lists and tables. Do not translate, correct, summarize or add anything. Output only the transcribed text."). The prompt kept for each model is the one with the lower mean CER.
- `code/convert.py` turns each output (Markdown, HTML, DocTags, OTSL) into plain text, the same way for every model. For Gemma 4 E2B it changes no character.

**CER** (`code/cer.py`): Levenshtein distance in characters divided by the length of the reference. It is given raw and normalized; the tables use the normalized CER (Markdown markup removed, NFKC, apostrophes, quotes and non-breaking spaces unified, whitespace collapsed).

**Retrieval.** The OCR text of each page is embedded by EmbeddingGemma 2 (`google/embeddinggemma-2`, revision `f9972ac`, sentence-transformers, float32, prefixes of its model card: `task: search result | query: ` and `title: none | text: `), `code/embed.py`. The unit indexed is the page; the score of an article is the maximum over its pages. 90 articles, 100 questions, dense cosine only. "+ rerank" means that bge-reranker-v2-m3 (Herbert, Q4) reorders the top 8 articles (`code/rerank.py`). Metrics by `code/evalue.py` (Gemma 4 E2B arms) and `code/eval_banc.py` (small models): R@1, R@3, R@6 and MRR.

**Time and memory.** Seconds per page as measured by the script around `generate`, on the MPS GPU. Memory: maximum over the run of `torch.mps.driver_allocated_memory()` and of the process `ru_maxrss`. Image tokens: what each processor produces for a 1654 × 2339 page.

**Herbert.** `code/herbert.py` sends the same prompt and the same pages to a Herbert server (`/v1/chat/completions`, temperature 0, `max_tokens` 2500), and the same embeddings requests.

### Tables in images

**Corpus** (`code/gen.py`, seed 20261125, in [`tables/corpus/`](tables/corpus/)). Six kinds of fictitious tables: price grid (offer, year, excl. and incl. VAT), on-call schedule, budget by quarter, results by branch, dense spare parts stock (22 to 30 rows), prices with vertically merged cells. Styles vary: full borders, horizontal rules only, no borders, zebra rows, small font (14 and 15 px), six fonts. The 42 tables are split between pptx (8), xlsx (8), docx (8), scanned PDF without a text layer (8) and standalone images (10: 2 each of png, jpg, heic, webp, gif). Degradations: light scan for the 8 PDF and one JPEG, two poor scans, two photos taken at an angle (a computed perspective), an animated GIF that splits a dense table over two frames. In 3 pptx a slide adds a native PowerPoint table, in 3 xlsx a second sheet adds native cells. 26 distractors (docx, md, txt) speak of the same companies with neighbouring numbers. The company and person names are invented. Expected values are computed from the data and their uniqueness is checked by the script. The truth of each table is in `corpus/verite/` as CSV and as Markdown (exactly what is printed, title and note included, a merged cell repeated). `gen.py` and `code/extract.py` use the macOS fonts and `sips` (HEIC encoding and decoding).

**Units** (`code/extract.py`). Every embedded image (`*/media/*` of docx, pptx, xlsx, the page image of a PDF, each frame of a GIF, the HEIC decoded to PNG) becomes one unit; the score of a document is the maximum of its units. Native text is the same in every arm. The extracted PNG units (31 MB) are not in the repository: `extract.py` rebuilds them from `corpus/docs/`.

**Arms** (`code/bench.py`). One Herbert server at a time, Q4 weights.
- Reference: the table as native Markdown.
- (A) the image embedded by EmbeddingGemma 2 at 280 image tokens (the only budget Herbert offers for this model).
- (B) Gemma 4 E2B OCR at 1120 image tokens (`--image-tokens 1120` and `image_max_tokens` 1120, 1172 to 1232 input tokens per image), greedy, `max_tokens` 3000, French prompt asking for the title, then the table as a Markdown table with exactly the same rows and columns, then the note, each value copied exactly, merged cells repeated. The OCR text is then embedded by EmbeddingGemma 2 (`--ctx 2048`).
- bge-reranker-v2-m3 (`--ctx 4096`) reorders the top 8 documents of the text arms.

**End-to-end answers.** Gemma 4 E2B (`--ctx 8192`) gets the OCR passages of the top 3 documents and the question, and must give only the value asked or "inconnu". A numeric answer is right when it holds a single number equal to the expected one (French reading); a text answer when it holds the expected text without exceeding it by more than 20 characters. Two controls: the expected document alone as OCR, and the expected document alone as native Markdown.

**Cell fidelity** (`code/fidelite.py`). The `| … |` rows of the transcription are paired with the rows of the truth by key (first column, or second for a vertical merge), not by position, so a lost row doesn't shift the next ones. A cell is right when its normalized text equals the truth or gives the same number. The script was checked on the truth itself: 1991 right cells out of 1991. `code/analyse.py` writes the summary `results/resultats.txt`.

### How to run them again

Scanned pages (Python 3 with torch, transformers 5.24.1, sentence-transformers, numpy, Pillow, huggingface_hub, docling-core):

```sh
cd benchmarks/scanned-pages
python code/fetch_syntec.py work                       # Syntec text and questions
python code/rendu.py work/syntec-corpus.json corpus    # 103 pages, macOS fonts
# Gemma 4 E2B, transformers (model folder downloaded beforehand)
python code/ocr.py <gemma-4-E2B-it-qat-q4_0-unquantized> corpus page-lists/toutes-pages.txt 1120 out/e2b-1120.jsonl
# a small model, one prompt (editeur = publisher's, litteral = literal)
python code/ocr_banc.py lightonocr3 editeur corpus page-lists/toutes-pages.txt out/lightonocr3-editeur.jsonl
python code/cer.py corpus/manifeste.json out/lightonocr3-editeur.jsonl
python code/resume.py corpus/manifeste.json out/resume.json out/*.jsonl
# retrieval: embeddings, reranker (any server with /v1/rerank, e.g. public herbert-jit-llama-serve), metrics
python code/embed.py questions work/syntec-questions.json emb/q100.npy
python code/embed.py texte corpus/manifeste.json out/lightonocr3-editeur.jsonl emb/lightonocr3-editeur.npz
python code/rerank.py http://127.0.0.1:<port> corpus/manifeste.json emb work lightonocr3-editeur.npz out/lightonocr3-editeur.jsonl rr
python code/eval_banc.py corpus/manifeste.json emb work rr emb/resultats-banc.json lightonocr3-editeur
```

`code/prof.py` splits one page into vision, prefill and ms per token. `page-lists/diag-8.txt` is the 8-page list of the CPU point and of the Herbert diagnostics, `page-lists/pilote.txt` the 3 pages of the budget pilot.

Tables (Python 3 with numpy, Pillow, python-pptx, python-docx and openpyxl, on macOS for the fonts and `sips`):

```sh
cd benchmarks/tables
python code/gen.py corpus-new/          # only to rebuild the corpus; the measured one is in corpus/
python code/extract.py corpus/          # corpus/unites/*.png and unites.json
# start an OpenAI-compatible server for each model in turn, then:
python code/bench.py ocr http://127.0.0.1:<port> corpus all out/ocr-e2b-1120.jsonl 1120
python code/bench.py questions http://127.0.0.1:<port> corpus emb/h-q.npy
python code/bench.py emb http://127.0.0.1:<port> corpus ref emb/h-ref.npz          # also ocr:out/ocr-e2b-1120.jsonl and image
python code/evalue.py corpus emb/h-q.npy emb/h-ref.npz emb/cls-ref.json
python code/bench.py rerank http://127.0.0.1:<port> corpus emb/h-ocr.npz ocr:out/ocr-e2b-1120.jsonl emb/h-q.npy emb/rr-ocr.json
python code/bench.py repond http://127.0.0.1:<port> corpus out/ocr-e2b-1120.jsonl emb/cls-ocr.json out/rep-ocr-dense.jsonl 3
python code/fidelite.py corpus out/ocr-e2b-1120.jsonl out/fidelite-e2b-1120.json
python code/analyse.py corpus emb out > out/resultats.txt
```

The OCR step needs a server that reads Gemma 4 E2B images with the causal mask and accepts `image_max_tokens` 1120: the branch `multi-modeles` of herbert-jit-q4 (`86410a8`) does, `main` (`64024f2`) doesn't (see Machines). The embedding and reranking steps run with either.

## Results

All raw files are in `scanned-pages/results/` and `tables/results/`. Rates are in %, MRR between 0 and 1. Summary tables are in the main [README](../README.md#tests).

### Scanned pages, `scanned-pages/results/`

- `small-ocr/<model>-<prompt>.cer.json`: per page (103 entries), page kind (normal, tableau, deux-colonnes, manuscrite), seconds, output tokens, truncation flag, raw and normalized CER, lengths. Both prompts of every model. `granite-docling-litteral-partiel` stops at 36 pages (the run was stopped: empty outputs and 4 loops). `granite-docling-cpu` is the 8-page CPU point (float32). `essai-*` are two trial runs on 3 pages. `e2b-1120` and `e2b-280` are Gemma 4 E2B passed again through `convert.py` (same figures as the first run).
- `small-ocr/granite-docling-without-kv-cache/`: the first Granite-Docling runs, without the KV cache: publisher's prompt (19.8 s per page, mean CER 0.86%), literal prompt and CPU point.
- `small-ocr/resume.json`: per run, mean, median and max CER, hard pages, truncated pages, s/page, MPS memory and RSS (bytes), image tokens.
- `small-ocr/resultats-banc.json`: retrieval per model. The key "100" is the Syntec set (90 articles, 100 questions); the key "20" is a second set of 20 questions over 40 articles that is not published (see below).
- `gemma-e2b/`: the first Gemma 4 E2B run, which also compares OCR to embedding the page image. `ocr-1120`, `ocr-280` (transformers), `ocr-herbert` (Herbert Q4 at 280, before the fix), `diag-*` (8 pages: Herbert bf16, Herbert Q4, Herbert with pre-resized RGB input, transformers 280 and 1120), `pilote-*` (3 pages at 280, 560, 1120 tokens). `resultats.txt` and `resultats-rerank.txt` hold every retrieval arm, the hard-page ranks per question and the image arms (A) at 280, 560 and 1120 tokens; the `.json` files hold the ranks per question.

The Herbert rows after the fix (CER and recall on 103 pages, Linux server) are summarized in the main README; their per-page files are not in this repository.

### Tables, `tables/results/`

- `resultats.txt`: every figure (recall per arm, per container, cell fidelity by style, font and kind, worst tables, time per image, end-to-end answers).
- `fidelite-e2b-1120.json`: the detail per cell.
- `ocr-e2b-1120.jsonl`: the 43 transcriptions with timings; `ocr-pilote.jsonl`: the pilot (4 images, read again identically in the campaign).
- `cls-*.json`, `rr-*.json`: rankings per question, dense and reranked; `rangs.json`: the ranks per question and arm.
- `rep-*.jsonl`, `juste-*.json`: end-to-end answers and their scoring (dense top 3, reranked top 3, expected document as OCR, expected document as native Markdown).
- `selection-page.json`: the 11 questions picked for an illustrated page of examples (the page itself is not here).

## What is not here

- The Syntec text, the rendered pages and the OCR transcriptions of the scanned pages: the dataset declares no license. Run `fetch_syntec.py` and `rendu.py`.
- A second question set of 20 plain-language questions over 40 articles, written for an earlier test and not published. `evalue.py`, `eval_banc.py` and `rerank.py` skip it when `questions-20.json` is missing; its results stay in the raw files under the key "20".
- The launch scripts (server start, CPU lock, ports, local paths): the commands above replace them.
- The extracted PNG units of the tables benchmark (31 MB), rebuilt by `extract.py`.
- Two parts of the original reports that concern a product's document pipeline and not the models.
