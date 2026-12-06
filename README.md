# Document OCR models on Hugging Face

> [!NOTE]
> Gemma 4 E2B is kept as an exception: 5.12B parameters in total, above the 5.0B limit, but 2.3B effective. It is the reference model of our benchmarks. Gemma 4 E4B (8.0B in total) is left out.

These catalogs go with [Herbert](https://github.com/xigh/herbert-jit-q4), the inference engine written by Philippe Anel, and with his web site [philippe-anel.fr](https://philippe-anel.fr), where the article series "RAG sur petites machines" (RAG on small machines) uses them. This one lists the document OCR models (scanned page to text) under 10 billion parameters published on Hugging Face, to choose how a RAG pipeline that runs on a machine with 8 GB of RAM and no GPU turns scanned documents into text before indexing them.

## What is here

| File | Content |
| --- | --- |
| [`CATALOG.md`](CATALOG.md) | Our measurements, then the main table: the 71 models from their original publisher, without quantized versions, the two Gemma 4 references first. Readable directly on github.com. |
| [`catalog/`](catalog/) | The 1,311 other repositories (copies, fine-tunes and quantized versions), split by size so that each file stays readable on github.com. |
| [`docs/index.html`](docs/index.html) | All 1,382 models in one page that sorts and filters. |
| `data/` | The Hugging Face survey of 25 November 2026 (`cache/`, `releve.log`) and the model cards read by hand (`model-cards.json`). |
| `tools/` | The generator, which writes the Markdown and the HTML from `data/`, and the survey script. |

### Why an HTML page next to the Markdown

The Markdown is the catalog: it reads on github.com without anything else. The HTML page adds what a Markdown table can't do: sort by any column with a click on its header, combine filters (main publishers, quantized versions, model card read, French announced, recognized by Herbert, measured by us, open source, size) and search by name, publisher, architecture, license or output format. GitHub shows the source of an HTML file, not the page: download it and open it in a browser, it needs no server and no network.

### GitHub Pages

This repository is private, and GitHub Pages isn't enabled on it. GitHub serves Pages from a private repository only on paid plans; the day the repository becomes public, Pages can serve the page as it is: Settings, Pages, deploy from the branch `main` and the folder `/docs`. The page is `docs/index.html`, self-contained, so nothing has to move.

## Why

Many documents a RAG pipeline has to index are scans or PDFs without a text layer. On a small machine the OCR model runs once per page at indexing time, on the CPU, and has to fit in memory next to everything else. The catalog compares the small specialised OCR models with the general chat model Gemma 4 E2B, which can also read images and serves as the reference row at the top of the table.

## Which models

- Models that produce text (`image-text-to-text`, `image-to-text`, `any-to-any`) whose name or tags speak of OCR or documents, plus the reference `google/gemma-4-E2B-it`. Community copies of Gemma 4 named "-ocr" are fine-tunes and are dropped.
- A safetensors parameter count, vision tower included. A GGUF-only repository doesn't appear. Layout detectors and PP-OCR line recognizers (Paddle format) don't either.

The size rule (decision of 6 December 2026) is on the **total** size, the parameters stored in the repository, vision tower included, which is what has to fit in memory:

- a model is in when its total is **4.0B or less**;
- a model announced as 4B is in up to **5.0B** in total. "Announced as 4B" means a plain `4B` in the name (not `A4B` nor `E4B`), or, in the model card, a base model whose name says `4B`;
- every other model above 4.0B is out, mixtures of experts included, whatever their active size;
- a model whose total is unknown is out. The survey gives the total of every repository with safetensors weights, and a repository without them isn't listed.

Model of the main table in by the 4B margin: lightonai/LightOnOCR-3-4B (4.54B). 46 more are in [`catalog/1.5B-to-5B.md`](catalog/1.5B-to-5B.md). They are marked "4B margin" in the Total column. Compared to the former limit of 10B, 277 repositories are left out.

Exception: Gemma 4 E2B (5.12B total, 2.3B effective) is kept because it is the reference model of our benchmarks. See the note at the top. `google/gemma-4-E2B-it` is marked in the Total column. Gemma 4 E4B (`google/gemma-4-E4B-it`, 8.0B in total, 4.5B effective) is out like every other model above 5.0B; it is still cited as a point of comparison in the references of [`CATALOG.md`](CATALOG.md).

## Columns

- **Total**: the parameters stored in the repository, from its safetensors metadata, vision tower included. This is what has to fit in memory. Rule: a total of 4.0B or less, or 5.0B or less for a model announced as 4B (see "Which models"). "4B margin" marks a model in between 4.0B and 5.0B by that margin; "above the 5.0B limit, kept as an exception" marks Gemma 4 E2B, the one exception (see the note at the top).
- **Effective / active**: the parameters used to compute one token. For a dense model, the same as the total. For Gemma 4 E2B, the effective size of its model card (2.3B, read on 25 November 2026), without the per-layer embedding tables. For a mixture of experts (DeepSeek-OCR and its derivatives, for example), the active size isn't in the survey data: "unknown". The value is never estimated.
- **Source of the active size**: `config.json: no experts` (dense), `model card`, or `unknown` (a mixture of experts, or a repository without configuration in the survey data). The survey data carries `model_type` and the expert counts of `config.json`, not the layer sizes, so an active size is never computed from it.
- **Architecture**: read in `config.json` through a partial clone for 16 models, in the model card for the others that have one, or the `model_type` of the survey data.
- **Herbert**: see below.
- **French**, **Output**, **Published scores**, **Notes**: from the model card, for the 34 models whose card was read (`data/model-cards.json`), 31 of which are under the size rule. Scores are OmniDocBench and olmOCR-Bench as published by the publisher (versions and metrics differ from one card to another), and the French benchmark benchpdf2md (arXiv 2602.11960) for the models named in its table.
- **Our measurements**: 103 pages of a French collective agreement (Syntec), rendered at 200 DPI and degraded like a scan, Markdown transcription prompt, greedy decoding, normalized character error rate (CER), then retrieval recall (R@1) on 100 questions over the OCR text compared to the native text. Measured with transformers in bf16 on the GPU of an Apple Silicon Mac (MPS), on 25 and 26 November 2026, for Gemma 4 E2B and six small OCR models. These times aren't CPU times.
- **License**, with "(open)" for an open source license (see Filters). **Downloads** over 30 days and **creation date**, from the API.

210 rows out of 1,382 have an unknown effective or active size, 4 of them in the main table.

## Herbert support

The Herbert column says whether the public Herbert code recognizes the architecture of the model when it loads it, and whether we measured the model ourselves:

- **recognized**: the `model_type` is one the loader accepts with its vision tower: Gemma 4, Qwen3.5 and Qwen3.5 MoE, Qwen3-VL and Qwen3-VL MoE, LFM3-VL, Mistral 3 (Pixtral).
- **text part only**: Herbert loads the text model, not the vision tower.
- **no (Qwen2 decoder family)**, **no (Qwen3.5 decoder family)**: no public loader accepts the `model_type` (Qwen2-VL, Qwen2.5-VL, MinerU, MiniCPM-OCR), though the decoder belongs to a family Herbert reads; the vision tower, the connector and the packaging would have to be ported.
- **unclear**: LightOnOCR-2-1B and LightOnOCR-3-1B declare `mistral3`, which herbert-rs loads, but package a Qwen3 decoder with a Pixtral tower; whether the loader accepts them wasn't checked.
- **measured**: the model is in our OCR benchmark above, run with transformers: Gemma 4 E2B, LightOnOCR-3-0.8B, LightOnOCR-2-1B, OvisOCR3, Xiaomi-OCR-0, PaddleOCR-VL-1.6 and Granite-Docling-258M. "measured, not in public Herbert" marks a model whose architecture Herbert doesn't load.
- **no**: the architecture isn't in the public code. **unknown**: no `model_type` in the survey data.

Checked on 6 December 2026 in the public repositories: [herbert-jit-q4](https://github.com/xigh/herbert-jit-q4), branch [`multi-modeles`](https://github.com/xigh/herbert-jit-q4/tree/multi-modeles) at commit `86410a8` of 3 December 2026 (`src/core/config.rs`, `src/engine/vision.rs`, `vision_qwen.rs`, `vision_lfm3.rs`; the branch `main` is still the release 0.1.0, commit `64024f2` of 15 November 2026) and [herbert-rs](https://github.com/xigh/herbert-rs) at `44c9a83` (`crates/core/src/config.rs`, `crates/vision`). The four `*-bench` repositories hold benchmarks and no model loader. Recognized means the loader accepts the architecture, not that OCR was validated on this model. For Gemma 4 E2B, see [Tests](#tests): on 25 November 2026, at 280 image tokens, a Herbert build without the causal image mask read the pages with a mean CER of 70.8%, compared to 4.8% for transformers at the same budget; a build with the causal mask read them at 4.1% (280 tokens) and 0.94% (1120 tokens). That fix is now public: the causal image mask of Gemma 4 E2B and E4B and the image budget up to 1120 tokens (`--image-tokens`, `image_max_tokens`) are in the branch `multi-modeles` (commit `038dd72`), not in `main` (`64024f2`). The pages weren't measured again with the public branch. What the branch added since 0.1.0 changes no status of this catalog: Qwen3-VL-Embedding is read as text only, and the new text architectures (`llama`, `apertus`, `nemotron`) aren't image models.

## Known gaps

- The survey is a snapshot of 25 November 2026, made by searches: a model published later, or whose name and tags say nothing of OCR or documents, isn't here.
- The model card was read for 34 models only (31 of them in the catalog); for the others, languages, output and scores are empty, which means "not read", not "none".
- A repository without safetensors doesn't appear.

## How the survey was made

The public Hugging Face API was used on 25 November 2026 for searching only. The queries are listed in `tools/survey.py`: `search=ocr` by downloads and by trending score, the `ocr` and `document` tags, `image-text-to-text` crossed with "ocr", "doc", "pdf", "pars" and "markdown", and the names of known families (PaddleOCR-VL, LightOnOCR, olmOCR, dots.ocr, Granite-Docling, SmolDocling, MinerU, Nanonets-OCR, DeepSeek-OCR, Chandra, GOT-OCR, HunyuanOCR, Dolphin, MonkeyOCR, GLM-OCR, Qianfan-OCR and others). The 43 responses are kept in `data/cache/` (the names "olmOCR" and "olmocr" share one file on the case-insensitive disk where the survey ran). No query was refused: `data/releve.log`, the raw log of the run, holds no 403 and no 429. An id found by several queries is merged: one copy can carry `config` when another doesn't.

For 34 models, the model card (README) was then read through a partial clone. Architecture, languages, output format and published scores come from it, as written, and are stored in English in `data/model-cards.json`.

## Filters of the HTML page

- Main publishers only (on by default): the original publisher of the model (Google, PaddlePaddle, LightOn, Allen AI, IBM, Docling, OpenDataLab, DeepSeek, Datalab, Z.ai, Tencent, Baidu, NVIDIA, OpenBMB, Xiaomi, Nanonets and others). Unticking it shows copies, fine-tunes and third party quantizations.
- Without quantized versions (on by default): also hides the GPTQ, AWQ, FP8 and MLX versions from the publishers themselves.
- Model card read only, French announced, recognized by Herbert, measured in our benchmarks.
- Open source only: licenses approved by the OSI, public domain, and open licenses without use restrictions (CC BY, CC BY-SA, OpenMDW, CDLA permissive, ODC-BY). OpenRAIL, "other", NC and missing licenses are excluded. This is the license declared on Hugging Face, not a legal reading.
- Effective or active size (the total when the active size is unknown), and free text search.

The two Gemma 4 reference rows always stay at the top.

## Regenerating

```sh
sh tools/regenerate.sh
```

This runs `python3 tools/gen_ocr.py`, which rebuilds `CATALOG.md`, `catalog/*.md` and `docs/index.html` from `data/`, offline, with Python 3 and its standard library only. The page template is `tools/template-ocr.html`. Our measurements, the architecture details read in `config.json` files and the Herbert rules are written in the generator itself.

`tools/survey.py` is the survey script and the record of its queries; regenerating doesn't need it. It reads `data/cache/` first and only goes to the network for a query whose file is missing, and it appends one line per query to `data/releve.log` on every run. On a case-sensitive file system the "olmocr" query has no cached file and would be fetched again. Deleting the cache and running it makes a new survey with today's data.

The files in `data/cache/` are trimmed copies of the API responses: only the entries that can reach the catalog (a reference, or a text-producing pipeline with an OCR or document name or tag, and a safetensors parameter count) remain, since `gen_ocr.py` drops every other entry. `tools/trim_cache.py` did the trimming. All 43 files are kept.

## Tests

This repository goes with the series "RAG sur petites machines" (RAG on small machines) of [philippe-anel.fr](https://philippe-anel.fr) and with [Herbert](https://github.com/xigh/herbert-jit-q4). Two benchmarks were run on 25 and 26 November 2026; their code, their raw results and the full method are in [`benchmarks/`](benchmarks/README.md).

### What was tested

- **Character error rate (CER)** of the OCR compared to the native text: 103 scanned pages of a French collective agreement, read by Gemma 4 E2B and by six small OCR models (Granite-Docling-258M, LightOnOCR-3-0.8B, Xiaomi-OCR-0, OvisOCR3, PaddleOCR-VL-1.6, LightOnOCR-2-1B).
- **The effect on retrieval**: the OCR text is indexed instead of the native text, then R@1, R@3 and MRR on 100 questions, without and with a reranker (bge-reranker-v2-m3 on the top 8).
- **The fidelity of table cells**: 42 tables stored as images in 68 fictitious documents, read by Gemma 4 E2B in Herbert on the CPU; right cells, lost and invented rows, altered numbers, then retrieval and exact answers on 48 questions. Both benchmarks also compare OCR then text to embedding the image itself with EmbeddingGemma 2.

### Why

A RAG pipeline on a small machine has to index documents that are scans, or that hold their tables as pictures. The OCR model runs once per page at indexing time and has to fit next to the embedding model, the reranker and the chat model. The question is whether a small OCR model, or the chat model already loaded (Gemma 4 E2B reads images), turns those pages into text good enough that retrieval doesn't notice, and how much text it gets wrong on the way.

### How

- **Scanned pages.** The 90 articles of the public Syntec retrieval set (`lyon-nlp/mteb-fr-retrieval-syntec-s2p`) are typeset on A4 pages at 200 DPI and degraded like a scan (rotation, blur, uneven background, noise, specks, JPEG at quality 72), plus three hard pages: a table, two columns, a pseudo-handwritten note. 103 pages in all. One page per call, greedy decoding, `max_new_tokens` 2500 (a page that reaches it counts as a loop), the full 1654 × 2339 image given to each model's processor, transformers 5.24.1 in bf16 on the GPU of an Apple Silicon M3 Ultra Mac (MPS).
- **Prompts.** Gemma 4 E2B: a French prompt asking for a faithful Markdown transcription in reading order, at 1120 image tokens (and 280 to place the default). Each small model was run twice on all pages, with its publisher's prompt (Granite-Docling: `Convert this page to docling.`; LightOnOCR: image only; Xiaomi-OCR-0: its own markdown prompt; OvisOCR3: `plain_ocr.txt` of its repository; PaddleOCR-VL: `OCR:`) and with one literal prompt shared by all; the table keeps the prompt with the lower mean CER. Outputs are converted to plain text the same way for every model.
- **CER** is the Levenshtein distance in characters over the reference length, normalized (Markdown removed, NFKC, quotes, apostrophes and spaces unified). **Retrieval**: EmbeddingGemma 2 (float32) on the OCR text, page as unit, article score as the maximum of its pages.
- **Tables.** The OCR is Gemma 4 E2B in Herbert (Q4 weights, CPU only, Linux server with an AMD Ryzen 9 9900X), at 1120 image tokens, greedy, `max_tokens` 3000, with a prompt that asks for the table as a Markdown table with the same rows and columns and each value copied exactly. Cells are paired with the truth by row key, not by position.

### Results

**Scanned pages: CER and retrieval** (103 pages; 100 questions over 90 articles; transformers bf16 on MPS, 25 and 26 November 2026).

| Model | Total size | Prompt kept | CER mean / median | Table / two columns / handwriting | R@1 / R@3 / MRR | + rerank: R@1 / R@3 / MRR | s/page, GPU (mean / median) | Image tokens | MPS / RSS memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native text (reference) | | | | | 66 / 89 / 0.780 | 76 / 88 / 0.833 | | | |
| Gemma 4 E2B, 1120 image tokens | 5.1B (2.3B effective) | ours | 0.71% / 0.08% | 1.8 / 27.6 / 0.5% | 64 / 89 / 0.767 | 77 / 91 / 0.850 | 5.40 / 4.45 | 1092 | not recorded |
| Gemma 4 E2B, 280 image tokens | same | ours | 4.8% / 1.9% | 19.6 / 170 (loop) / 0.2% | 64 / 87 / 0.762 | not measured | 4.83 / 3.70 | 266 | not recorded |
| Granite-Docling-258M | 0.26B | publisher (DocTags) | 1.42% / 0.40% | 1.4 / 0.7 / 0.0% | 66 / 85 / 0.771 | 75 / 88 / 0.829 | 2.64 / 2.06 | 832 | 1.4 / 1.0 GiB |
| LightOnOCR-3-0.8B | 0.85B | publisher (image only) | 0.008% / 0 | 0 / 0 / 0 | 64 / 87 / 0.768 | 75 / 89 / 0.835 | 7.51 / 6.94 | 3796 | 3.3 / 1.1 GiB |
| Xiaomi-OCR-0 | 0.87B | literal | 0.018% / 0 | 0.04 / 0 / 0.5% | 64 / 88 / 0.769 | 78 / 91 / 0.859 | 7.97 / 7.28 | 3796 | 3.3 / 1.1 GiB |
| OvisOCR3 | 0.85B | publisher (`plain_ocr.txt`) | 0.010% / 0 | 0 / 0 / 0 | 66 / 88 / 0.779 | 77 / 90 / 0.850 | 7.55 / 7.02 | 3796 | 3.3 / 2.5 GiB |
| PaddleOCR-VL-1.6 | 0.96B | publisher (`OCR:`) | 0.097% / 0 | 0.04 / 0.03 / 0 | 66 / 88 / 0.779 | 76 / 91 / 0.844 | 1.93 / 1.64 | 1260 | 3.0 / 2.5 GiB |
| LightOnOCR-2-1B | 1.01B | publisher (image only) | 0.005% / 0 | 0 / 0 / 0 | 64 / 87 / 0.768 | 75 / 89 / 0.834 | 3.80 / 3.16 | 2145 | 4.0 / 0.8 GiB |

Every OCR arm is within 2 points of the native text in R@1, dense or reranked: on 100 questions, retrieval doesn't separate these models; the CER and the cost do. Embedding the page image directly with EmbeddingGemma 2 instead of its OCR text gave R@1 51, 56 and 57 at 280, 560 and 1120 image tokens, and a reranker that reads only text can't reorder it.

**Gemma 4 E2B reading images in Herbert** (same 103 pages, Q4 weights, CPU only).

| Herbert build | Machine | Image tokens | CER mean / median | Table / two columns / handwriting | R@1 / R@3 / MRR | + rerank R@1 | s/page |
| --- | --- | --- | --- | --- | --- | --- | --- |
| before the causal image mask | Apple Silicon M3 Ultra, CPU | 280 | 70.8% / 56.2% (68 pages above 50%) | 62.1 / 66.8 / 50.4% | 56 / 71 / 0.663 | 61 | 4.19 |
| with the causal image mask | AMD Ryzen 9 9900X, CPU | 280 | 4.1% / 2.2% | 24.3 / 39.7 / 0.5% | 62 / 85 / 0.752 | 76 | 9.16 |
| with the causal image mask | AMD Ryzen 9 9900X, CPU | 1120 | 0.94% / 0.33% | 3.7 / 27.3 / 0.5% | 61 / 89 / 0.754 | 76 | 12.3 |

Before the fix, Herbert gave Gemma 4 E2B's image tokens a bidirectional mask on its sliding-window layers, where transformers keeps them causal for E2B and E4B; with the causal mask, Herbert reads at 0.94% mean CER at 1120 tokens, compared to 0.71% for transformers and 0.005% to 1.42% for the six small OCR models. The native text on that server gives R@1 65 (78 with rerank). The fix and the `--image-tokens` option are public since 3 December 2026, in the branch `multi-modeles` of herbert-jit-q4 (commit `038dd72`, head `86410a8`), not in `main` (0.1.0, `64024f2`); the builds measured were development builds, and the pages weren't measured again with the public branch. The six small OCR models were not run in Herbert.

**Tables in images: retrieval** (48 questions, 68 documents; Herbert Q4, AMD Ryzen 9 9900X CPU, 25 and 26 November 2026).

| Arm | R@1 | R@3 | MRR | + rerank: R@1 / R@3 / MRR | R@1 on the 42 image tables | Exact answer of Gemma 4 E2B, top 3 documents |
| --- | --- | --- | --- | --- | --- | --- |
| table as native Markdown (reference) | 42/48 (88%) | 48/48 | 0.938 | 40/48 / 48/48 / 0.917 | 36/42 | 42/48 with the expected document alone |
| (A) image embedded by EmbeddingGemma 2, 280 tokens | 28/48 (58%) | 46/48 | 0.773 | not possible (text-only reranker) | 22/42 | |
| (B) Gemma 4 E2B OCR at 1120 tokens, then text | 44/48 (92%) | 48/48 | 0.958 | 40/48 / 48/48 / 0.917 | 38/42 | 35/48 dense, 32/48 reranked, 36/48 with the expected document alone |

On the 8 scanned PDF, (A) puts the right document first once, (B) 8 times out of 8.

**Tables in images: cell fidelity of Gemma 4 E2B in Herbert** (42 tables, 43 images).

| Measure | Value |
| --- | --- |
| right cells (value, row and column) | 1916/1991 (96.2%) |
| lost rows / invented rows / lost columns | 2 of 401 / 3 / 0 |
| wrong numbers, all causes | 49/1333 (3.7%) |
| of which a digit really altered ("96,60" read "96,80") | 4/1333 (0.3%), plus one letter ("DD-744" read "DO-744") |
| of which a moved decimal comma or separator | 0 |
| of which a column shift (one table, small scanned font) | 20 |
| of which the right value stuck to a label, "HT 126,16" (one table, merged header) | 24 |
| transcriptions stopped at the token limit | 0 |
| time per image, CPU | mean 14.4 s, median 12.9 s, 9.0 to 33.8 s; prefill about 3.2 s for 1172 tokens (364 tokens/s), decoding 29 tokens/s |

### Limits

- The six small OCR models were measured with transformers on the GPU of an Apple Silicon Mac, not on a CPU and not in Herbert. Their times say how heavy the image is for each processor (832 to 3796 image tokens per page), not what a page costs on a small machine. On the CPU with transformers (float32, 20 threads), Granite-Docling took 11.7 s per page on 8 pages; LightOnOCR-3-0.8B didn't finish one page in 17 minutes, because transformers recomputes the whole sequence at each token on that path.
- Gemma 4 E2B was also measured in Herbert on the CPU, for the scanned pages and for the tables, with development builds; the tables benchmark wasn't run with transformers.
- The scans are made from a clean text in one font: the five best small models saturate (median CER zero), and real scans would be needed to separate them. The pseudo-handwritten note is a cursive font, not handwriting. On the literal prompt, Granite-Docling was only run on 36 pages.
- The tables are fictitious and rendered by PIL: clean, aligned, one page each; the photos are a computed perspective. 48 questions is a small sample: one question is 2 points of R@1, and every question names the company. 100 questions on the scanned pages don't separate the OCR models either.
- One run per configuration, greedy decoding. With the KV cache on, Granite-Docling loops on one page that it read without the cache (mean CER 1.42% with the cache, 0.86% without): the numerical path alone can tip a page into a loop.

## Benchmarks

The benchmarks run on these models, with their code, raw results and method, are in [`benchmarks/`](benchmarks/README.md).
