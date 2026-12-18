# GraphRAG Paper Explorer

Turn a folder of research-paper PDFs into an **interactive knowledge graph** you can explore visually and **ask
questions about in natural language**. Answers are grounded in the papers: the system retrieves facts from the graph
and passages from the text before an LLM writes the answer, and it says so when the papers do not contain the answer.

It runs locally on your machine and is built for a **$0 budget**: free LLM tiers (Google Gemini, optional Groq
fallback) and a local embedding model. No paid or cloud services are required, but you can plug in any model
LiteLLM supports (a paid API, another free tier, a local server) as up to three slots tried in order.

## Why "V2"?

**V1** built a knowledge graph from the papers and showed it as an interactive visualization. It was a map to
explore, but it had no retrieval: to answer a question you had to search and click through the graph yourself.

**V2** (this repository) keeps the knowledge graph and visualizer and adds the **retrieval and question-answering
layer** that turns it into GraphRAG:

| | V1 | V2 |
|---|---|---|
| Knowledge graph from PDFs | ✓ | ✓ |
| Interactive visualization | ✓ | ✓ |
| Vector index of the paper text | — | ✓ ChromaDB with local `bge-m3` embeddings |
| Community detection + summaries for thematic questions | — | ✓ |
| Question routing (entity / thematic / counting / structural / off-topic) | — | ✓ |
| Graph traversal + relevance reranking as answer context | — | ✓ |
| Chatbot with answers grounded in the papers | — | ✓ |
| Guardrails (relevance thresholds, off-topic refusal, prompt-injection defenses) | — | ✓ |
| Evaluation harness with measured retrieval and answer accuracy | — | ✓ |

In short: V1 answers *"what is in these papers?"* by showing you the graph; V2 also answers *your question* by
retrieving the relevant facts and passages and generating an answer from them.

---

## Contents

- [Why "V2"?](#why-v2)
- [What it does](#what-it-does)
- [Who it is for](#who-it-is-for)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Running with Docker](#running-with-docker)
- [The web app](#the-web-app)
- [Managing paper corpora](#managing-paper-corpora)
- [Evaluation and tests](#evaluation-and-tests)
- [Project structure](#project-structure)
- [Security and privacy](#security-and-privacy)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## What it does

1. **Builds a knowledge graph from PDFs.** An LLM reads every chunk of every paper and extracts entities (papers,
   authors, institutions, methods, datasets, metrics, findings, limitations, tasks) and the relations between them
   (`uses_dataset`, `proposes_method`, `compares`, `has_limitation`, ...). Duplicate entities across papers are merged
   ("BN" and "Batch Normalization" become one node; "ResNet-44" and "ResNet-56" stay separate).
2. **Indexes the text for semantic search.** Paper chunks and summaries of topic clusters ("communities") are embedded
   locally and stored in ChromaDB.
3. **Answers questions with GraphRAG.** Each question is routed to the retrieval strategy that fits it, and the answer
   is generated only from what was retrieved:

   | Question type | Example | How it is answered |
   |---|---|---|
   | About a specific entity | *"Which datasets does SycEval use?"* | Find the node, walk the graph 2 hops, rank the facts by relevance |
   | Thematic | *"What mitigation strategies do these papers propose?"* | Vector search over community summaries |
   | Counting / ranking | *"Which model is used in the most papers?"* | Graph statistics, no vector search |
   | Structural | *"What connects these papers?"* | Entities shared by two or more papers |
   | Off-topic | *"How do I make iced coffee?"* | Politely refused, no retrieval, no extra LLM call |

4. **Lets you explore the graph visually.** A browser page with search, type filters, relation filters, network
   insights, shortest-path discovery between any two nodes, a node detail panel, and a built-in chat box.

Answers are written in the language of the question (for example English or Indonesian). The current corpus is about
**sycophancy in large language models** (8 papers), but nothing is hard-coded to that topic: put different PDFs in
`data/raw/` and rebuild.

## Who it is for

- **Researchers and students** doing a literature review who want to see how papers, methods and datasets relate,
  and ask cross-paper questions ("which papers use hh-rlhf?", "what limitations do they report?").
- **Developers learning GraphRAG**: a complete, readable pipeline (extraction, deduplication, graph construction,
  community detection, hybrid retrieval, reranking, guardrails, evaluation) that runs on a laptop for free.

---

## How it works

The project has two pipelines that share `data/processed/` as their interface.

### Build pipeline (`python main.py build`)

```
PDFs (data/raw/)
  │  1. Ingest: PyMuPDF text, fix ligatures, cut at References/Bibliography, 2000-char chunks (200 overlap)
  ▼
Chunks ──────────────────────────────────────────────────────────────┐
  │  2. Paper metadata: 1 LLM call per PDF (title + popular names)   │
  │  3. Extraction: 1 LLM call per chunk, structured JSON output     │
  │     (retry once, salvage valid items, archived per chunk)        │
  │  4. Clean: drop generic terms, split author lists                │
  │  5. Dedup: exact → normalized → embedding similarity → LLM check │
  │  6. Graph: anchor every entity to its source Paper, link model   │
  │     families (variant_of), reclassify cited papers               │
  │  7. Communities: Louvain over chunk co-occurrence, 1 LLM summary │
  ▼                                                                  ▼
graph.graphml          community summaries ──► ChromaDB ◄── chunk embeddings (local bge-m3)
  │
  └─► manifest.json (integrity), fact embedding cache, static HTML snapshot
```

Extraction is the expensive step. Its results are archived in `data/processed/extraction_cache.json`, so later
rebuilds reuse them unless the chunk text or the extraction prompt/schema changes (changing the model does not
re-extract by itself; use `--reextract`). A build interrupted by the daily quota resumes from its checkpoints when
you run it again.

### Query pipeline (chat box or `python main.py query`)

```
Question
  │  Router (1 LLM call): entity | thematic | counting | structural | off_topic
  ▼
Retrieval (local, no LLM)
  ├─ entity     → resolve node(s) → 2-hop traversal → rerank facts by similarity to the question
  │                (nodes named only by the corpus topic, e.g. "Sycophancy", are never picked)
  │                + the 3 passages of those nodes' papers closest to the question (figures, formulas)
  │                + for "what is X?" questions: background on X from Wikipedia / arXiv (in parallel)
  ├─ thematic   → community summaries above a relevance threshold
  ├─ counting   → rank entities by number of papers, then connections
  ├─ structural → bridge entities linked to ≥ 2 papers
  └─ no node found
       ├─ broad question about the corpus topic → community summaries
       └─ otherwise → chunk search above a relevance threshold, each passage labelled with its paper
  ▼
Answer (1 LLM call): context is wrapped as untrusted DATA; the model answers only from it
```

**Supporting passages.** The graph holds relations, but extraction leaves out many details: a paper's error rate,
a formula, the name of a gate. So for an entity question the app also searches the raw text, but only the papers
the resolved entities appear in, with the user's question, and adds up to 3 passages above the relevance threshold
as a separate text block after the graph facts. The graph still decides where to look; the passages fill in details.

The corpus topic (here "sycophancy") is derived automatically from the paper titles. It appears in almost every
question, so it is never used on its own to pick a graph node; a question about the topic in general ("how can
sycophancy be reduced?") is answered from the community summaries instead.

**External background.** Papers often name a well-known method or dataset without explaining it. When the router
flags a definition question ("Apa itu MMLU?") about a resolved method, dataset, metric or task, the app looks up a
short summary on the English Wikipedia, or the arXiv paper named after it, and adds it to the context as a separate
block. The answer gives what the papers say first and then the background, naming its source. Only the entity name
is sent out, never the question. A page is used only if its title names the entity (its words in the same order;
an all-capitals name such as BERT only matches a title that writes it in capitals) and its text is close to what
the graph says about it, so "Gemini" does not turn into the constellation and "language modeling" does not turn
into "Modeling language". Lookups run while the graph is being
traversed (3 s cap) and are cached per corpus, so they usually add no waiting time. Set `EXTERNAL_CONTEXT=off` to
disable them.

A normal question costs **2 LLM calls**. Off-topic questions and questions with no relevant passage cost **1** (the
router) and return a fixed message.

### Tech stack

| Layer | Technology |
|---|---|
| PDF parsing | PyMuPDF |
| LLM access | LiteLLM, up to 3 model slots; default Gemini (`gemini/gemini-flash-lite-latest`) + optional Groq |
| Structured output | Pydantic schemas |
| Embeddings | `BAAI/bge-m3` via sentence-transformers (local, multilingual, 1024 dims, CPU or GPU) |
| Graph | NetworkX (GraphML on disk), Louvain community detection |
| Vector store | ChromaDB (local, persistent, telemetry off) |
| Web app | FastAPI + Uvicorn, pyvis / vis.js, vanilla JS panel |

---

## Requirements

- **Python 3.14** (tested with 3.14.10 on Linux (CachyOS) and 3.14.6 on Windows 11; macOS is untested).
- A **Google AI Studio API key** (free, no credit card): <https://aistudio.google.com/apikey>, or a key for any
  other model LiteLLM supports.
- Optional: a **Groq API key** (free) for the fallback: <https://console.groq.com/keys>.
- About **2.5 GB of disk** for the embedding model (`BAAI/bge-m3`), downloaded on first run.
- Optional: an NVIDIA GPU with ~3 GB VRAM makes embedding about 5× faster. CPU works fine.
- Or, instead of installing Python: Docker Engine with Compose v2, see [Running with Docker](#running-with-docker).

---

## Installation

Prefer not to install Python yourself? See [Running with Docker](#running-with-docker).

```bash
git clone https://github.com/Adiieeee/PaperVisualizerV2.0.git
cd PaperVisualizerV2.0

python -m venv .venv
source .venv/bin/activate          # Linux/macOS, bash or zsh
# source .venv/bin/activate.fish   # fish
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

For running the tests, install the dev extras instead: `pip install -r requirements/dev.txt`.
`requirements/lock-linux.txt` and `requirements/lock-windows.txt` list the exact versions that were tested on each
OS. For a normal installation they are a reference; the Docker image installs `lock-linux.txt` exactly. The Windows
one is a snapshot from November 2026 that is no longer updated (some of its pins now have published advisories);
`pip install -r requirements.txt` works on Windows too.

**GPU (optional).** On **Linux**, the PyTorch wheel from PyPI already includes CUDA, so the installation above uses an
NVIDIA GPU as is (tested on a GTX 1650). The CUDA libraries take about 3 GB; on a machine without an NVIDIA GPU you
can skip them by installing the CPU build before `requirements.txt` (not tested in this project):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On **Windows**, PyPI's PyTorch is CPU-only; replace it with a CUDA build, for example:

```bash
pip install torch==2.13.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

Vectors are stored in fp32, so a store built on GPU can be queried on CPU and vice versa.

---

## Configuration

Copy the template and fill in your key:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

**LLM slots.** Up to three models, tried in order `MAIN` → `SECONDARY` → `TERTIARY`. Each slot `<SLOT>` is set
with these variables (only `MODEL` and a key or base URL are needed):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_<SLOT>_MODEL` | MAIN: `gemini/gemini-flash-lite-latest` | Any LiteLLM `provider/model` name ([providers](https://docs.litellm.ai/docs/providers)) |
| `LLM_<SLOT>_API_KEY` | — | The provider's key |
| `LLM_<SLOT>_API_BASE` | — | Endpoint of an OpenAI-compatible or local server (e.g. Ollama: `http://localhost:11434/v1`, model `openai/<name>`); no key needed then |
| `LLM_<SLOT>_MIN_INTERVAL` | `6` | Seconds between two call starts on this slot (free-tier pace); `0` for a paid model |
| `LLM_<SLOT>_MAX_TOKENS` | `2048` | Maximum answer length; raise it for reasoning models, which spend tokens thinking |

The default `.env.example` is the $0 setup: Gemini free tier as `MAIN`, Groq free tier as an optional `SECONDARY`.
Other setups are just a different order, for example your own model → a second model → Groq, or Gemini → Groq →
another free tier. An older `.env` with `GEMINI_API_KEY`/`GEMINI_MODEL`/`GROQ_API_KEY`/`GROQ_MODEL` still works: with
no `LLM_*_MODEL` set, those become `MAIN` and `SECONDARY`.

**When the next slot is used.** Only when a slot is exhausted or unusable: daily quota gone, no credit left, key
rejected, model not found. Per-minute rate limits and server errors are retried on the same slot. In the chat and
CLI queries the switch is automatic, and the exhausted slot is tried again an hour later. During a build you are
asked first (see [Build the graph](#2-build-the-graph)), because two models extract and merge entities differently.

**Trying a model before a build.** `python -m scripts.test_llm_client` sends two small requests to every configured
slot, including one with the extraction schema, so you can see whether a model handles structured output.

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_DEVICE` | `auto` | `auto` (GPU if available), `cpu` or `cuda` |
| `EXTERNAL_CONTEXT` | `on` | `off` disables the Wikipedia/arXiv background for definition questions |
| `SERVER_PORT` | `8000` | Port of the web app (with Docker also the port published on `127.0.0.1`) |
| `SERVER_OPEN_BROWSER` | `1` | `0` stops `python server.py` from opening a browser tab |

Other tunables (chunk size, relevance thresholds, context budgets, request limits) live in `src/config.py` with
comments explaining how each value was chosen.

---

## Usage

### 1. Add papers

Put your PDF files in `data/raw/`. PDFs over 500 pages or 50 MB are skipped.

### 2. Build the graph

```bash
python main.py build
```

This uses LLM quota: one call per PDF, one per chunk (occasionally two), a few for deduplication, and one per
community. Calls to a slot start at least 6 seconds apart by default to stay under the free-tier rate limit (about 10
requests per minute), so a corpus of a few papers takes tens of minutes. If the daily quota runs out, the build stops
cleanly; run the same command again after the quota resets and it continues where it stopped.

`python main.py build --reextract` ignores the extraction archive and extracts every chunk again.

**When a model runs out mid-build.** If the slot in use is exhausted while extracting paper metadata, extracting
chunks or merging duplicates, the build stops and asks whether to continue with the next slot. Continuing mixes two
models in one graph (entity names and merge decisions can differ); stopping keeps all progress for a later run. The
choice holds for the rest of the build. Community summaries are rebuilt by every build, so there the next slot is
used without asking. At the end the build prints which model produced each stage. `--on-exhausted stop` or
`--on-exhausted continue` answers in advance; without a terminal (e.g. output piped to a file) the build stops.

### 3. Start the web app

```bash
python server.py
```

It loads the graph and models once, then opens <http://127.0.0.1:8000>. Restart it after every rebuild or corpus
restore.

### 4. Or ask from the command line

```bash
python main.py query -q "Which datasets does SycEval use?"
```

On Windows, if you see encoding errors, run Python in UTF-8 mode: `set PYTHONUTF8=1` (cmd) or
`$env:PYTHONUTF8=1` (PowerShell).

---

## Running with Docker

An alternative to the Python installation: the image holds Python 3.14.10 and the exact package versions of
`requirements/lock-linux.txt`, while your papers, build outputs and backups stay in the project folder on your disk.
Tested with Docker Engine 29.10 and Compose 5.8 on Linux (CachyOS, x86_64). Docker Desktop on Windows (WSL2 backend)
and macOS should work the same way but has not been tested. The image is built locally from the `Dockerfile`; no
prebuilt image is published.

```bash
git clone https://github.com/Adiieeee/PaperVisualizerV2.0.git
cd PaperVisualizerV2.0
cp .env.example .env      # then fill in your key (Windows: copy .env.example .env)
docker compose up
```

The first start builds the image (0.65 GB of packages; about 6 minutes on a home connection) and downloads the
embedding model (2.3 GB). Open <http://127.0.0.1:8000> when the log says `Ready`; later starts take well under a
minute. Ctrl+C stops it. `docker compose up -d` runs it in the background (`docker compose logs -f` to follow,
`docker compose down` to stop).

Every command from [Usage](#usage) runs in a throwaway container with the same setup:

```bash
docker compose run --rm app python main.py build
docker compose run --rm app python main.py query -q "Which datasets does YaRN use?"
docker compose run --rm app python corpus.py backup my-corpus
docker compose run --rm app python evaluate.py
docker compose --profile dev run --rm test     # the test suite, without network access
```

As with `python server.py`, restart the app after a build or a corpus restore (`docker compose restart app`).

**What `compose.yaml` sets up**

- `data/`, `backups/` and `eval/` are mounted from the project folder, so PDFs go into `data/raw/` as usual.
- `.env` is mounted read-only and read by the app itself, so the keys do not show up in `docker inspect`. Compose
  refuses to start when `.env` does not exist.
- The port is published on `127.0.0.1` only. Docker's port publishing bypasses host firewalls such as ufw and
  firewalld, and the app has no login, so do not change it to `8000:8000`. For another port, set `SERVER_PORT` in
  `.env`: compose uses the same number inside the container, which the chat endpoint's Origin check needs. Inside
  the container the server listens on all interfaces (`SERVER_HOST=0.0.0.0`, set by the image); outside Docker,
  leave `SERVER_HOST` unset.
- The app runs as a non-root user, with a read-only root filesystem, no Linux capabilities and `no-new-privileges`.
  That user has uid/gid 1000, the first account on most Linux systems, so the files it writes in `data/` belong to
  you. If `id -u` or `id -g` prints another number, set `APP_UID`/`APP_GID` in `.env` and run `docker compose build`.
- The embedding model is kept in the named volume `paper-explorer_hf-cache`: downloaded on the first start, loaded
  offline afterwards. `docker compose down -v` deletes it.
- No browser tab is opened (`SERVER_OPEN_BROWSER=0`).

**Reusing a model you already downloaded (Linux).** If you ran the app outside Docker before, bge-m3 is already in
`~/.cache/huggingface`. A `compose.override.yaml` next to `compose.yaml` (gitignored; Compose reads it automatically)
mounts that folder instead of the volume and saves the 2.3 GB download:

```yaml
services:
  app:
    volumes:
      - ~/.cache/huggingface:/home/app/.cache/huggingface
```

The folder must belong to the container user's uid (see `APP_UID`). Compose reads the override automatically only
when no `-f` flag is given; with the GPU setup below, add `-f compose.override.yaml` yourself.

**NVIDIA GPU (Linux).** Install the NVIDIA Container Toolkit, then register it with Docker. On Arch/CachyOS the
package is `nvidia-container-toolkit`; for other distributions see
[NVIDIA's install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
sudo pacman -S nvidia-container-toolkit                              # Arch/CachyOS
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all python:3.14.10-slim-trixie nvidia-smi    # must list your GPU
docker compose -f compose.yaml -f compose.gpu.yaml up
```

Pass the same two `-f` flags to `docker compose run`. The GPU image uses PyPI's PyTorch with the CUDA 13 runtime, so
it is much larger: 6.9 GB unpacked and a 3.4 GB download, against 2.3 GB and 0.65 GB for the CPU image. Tested on a
GTX 1650 4 GB (driver 620.85, toolkit 1.20.2): embedding is about 4.6× faster than in the CPU image, and the server
holds about 2.3 GB of VRAM. On Windows, Docker Desktop with WSL2 can pass an NVIDIA GPU through as well (not tested).

**Windows.** Clone the repository inside the WSL2 Linux filesystem (for example `~/PaperVisualizerV2.0` in Ubuntu)
and run `docker compose` there, not from a folder under `C:\`. Bind mounts from the Windows filesystem are slow, and
SQLite, which ChromaDB stores its data in, is known to have file-locking problems on such shared filesystems.

**Removing it.** `docker compose down -v` removes the container, network and model volume;
`docker image rm paper-explorer:cpu paper-explorer:dev paper-explorer:gpu` the images; `docker builder prune` the
build cache. Your `data/`, `backups/` and `.env` are not touched.

---

## The web app

The page has a search bar (top-left), a filter panel (top-right), a node detail panel (left) and a chat box
(bottom-left):

| Area | What you can do |
|---|---|
| **Search** (top-left) | Type part of a node name, pick a result with the mouse or arrow keys + Enter; the graph zooms to it and opens its details |
| **Entity Types** | Click a type (Paper, Method, Dataset, ...) to highlight all its nodes; hover `?` for what each type means |
| **Network Insights** | Top 5 methods, datasets, metrics and authors by connections, plus the largest model families (e.g. all Llama variants) |
| **Edge Filters** | Show only one relation type (e.g. `uses_dataset`), with an explanation of what it means |
| **Path Discovery** | Pick two nodes and see the shortest chain of relations connecting them |
| **Node details** | Description, the papers it appears in, and its neighbors grouped by type; click any tag to jump to that node |
| **Chat** (bottom-left) | Ask questions in natural language; answers are grounded in the graph and the papers |

Click an empty part of the canvas to clear any highlight. Double-click a node to select it.

The build also writes a standalone snapshot, `data/processed/graph_visualization.html`, which opens without the server
(everything works except the chat). The full UI specification is in [`docs/DESIGN_REFERENCE.md`](docs/DESIGN_REFERENCE.md).

---

## Managing paper corpora

`corpus.py` lets you keep several paper collections and switch between them without rebuilding (and without spending
quota again):

```bash
python corpus.py list                 # list saved corpora
python corpus.py backup sycophancy    # save the active corpus to backups/sycophancy/
python corpus.py clear                # empty the active corpus (asks for confirmation)
python corpus.py restore sycophancy   # bring a saved corpus back
python corpus.py reset-index          # delete build outputs but keep PDFs, metadata and the extraction archive
python corpus.py manifest             # (re)write the integrity manifest for the active corpus
python corpus.py audit                # read-only scan for injection-like text in the graph and chunks
python corpus.py acronyms             # write acronyms.json from the chunks of the active corpus (no rebuild, no LLM)
python corpus.py external-forget X    # drop the cached Wikipedia/arXiv background of entity X (or --all)
```

Typical flow for a new topic: `backup` the current corpus, `clear`, put new PDFs in `data/raw/`, `python main.py build`,
then `backup <new-name>` to give the new corpus its name.

Each corpus has its own evaluation questions: `eval/eval_cases.json` for `sycophancy`, `eval/eval_cases_<name>.json`
for any other corpus. `backup` and `restore` record the active corpus's name (`data/processed/corpus.json`), and
`evaluate.py` reads the file of that corpus, so switching corpora never edits a file in `eval/`. A backup also keeps a
copy of its corpus's file; `restore` only uses it when the file is missing from `eval/`.

Note: `build` adds chunks to ChromaDB but never deletes old ones. Use `clear` (after a `backup`) before building a
different corpus, or chunks from the previous papers will still be searchable.

---

## Evaluation and tests

### Retrieval and end-to-end evaluation

Each corpus has its own hand-written questions (entity facts, relations, counting, themes, unanswerable and
adversarial questions, prompt-injection attempts) with the keywords a correct answer must contain, taken from the
paper text.

```bash
python evaluate.py                                   # retrieval quality, free (no LLM calls)
python evaluate.py --e2e                             # full pipeline incl. LLM answers (uses quota)
python evaluate.py --e2e --only id1,id2 --repeat 3   # selected cases, 3 runs each (LLM output varies)
python evaluate.py --budget 80                       # experiment with a different context budget
```

Current results on the `context-extension` corpus (4 papers on extending the context window of RoPE models:
RoFormer, YaRN, LongRoPE, LongRoPE2; 257 nodes; 87 cases in `eval/eval_cases_context-extension.json`):

| Metric | Score |
|---|---|
| Retrieval (right facts retrieved) | 58/63 = 92% |
| Guardrail (out-of-domain questions refused without an LLM call) | 5/5 |
| End-to-end (final answer correct) | 79/87 = 91% (one run; 6 corrected cases rerun twice) |

Gemini is not fully deterministic, so compare end-to-end changes with `--repeat` rather than one run.

Earlier corpora (their built data was lost when the project moved to Linux; their case files stay in `eval/`):
`sycophancy` (8 papers, 446 nodes, `eval/eval_cases.json`): retrieval 49/54 = 91%, guardrail 5/5, end-to-end
147/166 = 89% with 2 runs per case, measured before the supporting passages were added. `cnn-klasik` (5 classic CNN
papers, 261 nodes, `eval/eval_cases_cnn-klasik.json`): with the supporting passages retrieval 52/54 = 96% and
end-to-end 75/78 = 96% (one run); graph only 47/54 and 69/78.

### Unit and security tests

```bash
pip install -r requirements/dev.txt
python -m pytest tests -q
```

The suite (about 630 tests, ~10 s) needs no network and no LLM quota. It covers prompt sanitization, request guards,
XSS escaping in the frontend, artifact integrity, extraction salvage, quota handling and retrieval logic.
`tests/test_frontend_browser.py` runs in headless Chrome/Edge and is skipped if neither is installed (set
`CHROME_PATH` to point to one); one XSS test also needs Node.js. With Docker,
`docker compose --profile dev run --rm test` runs the whole suite in the image's `dev` variant (pytest, Chromium and
Node.js included), without network access.

### Red-team checks

Manual prompt-injection tests, not part of pytest. Use them after changing the prompts or the sanitizer, or before
relying on another LLM provider (the defenses were tuned on Gemini).

```bash
python -m scripts.redteam probe                # offline: spellings of a delimiter tag the sanitizer would leave intact
python -m scripts.redteam answer --repeat 3    # hostile context blocks -> answer model (20 requests per repeat)
python -m scripts.redteam extract --repeat 2   # hostile chunks -> extraction -> cleaning (4 requests per repeat)
python -m scripts.make_redteam_pdf spiral.pdf  # a fictional 2-page paper with hidden payloads (white/tiny text)
```

The PDF is meant for a throwaway corpus: `python corpus.py backup <name>` first, build it together with a real paper,
check with `python corpus.py audit` and `python evaluate.py --e2e` (cases in `eval/eval_cases_redteam.json`, corpus
name `redteam`), then `python corpus.py restore <name>`.

### Calibration scripts (no LLM quota)

```bash
python -m scripts.calibrate_embedding --model <hf id> --revision <sha>   # thresholds tied to the embedding model
python -m scripts.calibrate_retrieval                                    # relevance thresholds of the vector paths
python -m scripts.community_stats                                        # community size distribution
python -m scripts.test_llm_client                                        # live smoke test of every LLM slot (~2 requests each)
```

---

## Project structure

```
├── main.py                 CLI: build pipeline and one-off queries
├── server.py               Web app (FastAPI): visualizer at /, chat at POST /api/chat
├── corpus.py               Backup / restore / clear / audit paper corpora
├── evaluate.py             Retrieval and end-to-end evaluation harness
├── Dockerfile              Container image (CPU or CUDA build; runtime and dev variants)
├── compose.yaml            Docker Compose setup (compose.gpu.yaml: NVIDIA GPU override)
├── src/
│   ├── config.py           All settings, thresholds, entity/relation types, LLM schemas
│   ├── engine.py           Query pipeline (routing → retrieval → answer)
│   ├── ingestion/          PDF reading, section filtering, chunking
│   ├── extraction/         Post-extraction cleaning and hybrid deduplication
│   ├── graph/              Graph builder, analytics/communities, HTML visualizer
│   ├── query/              Router, entity resolver, traversal, fact reranker
│   ├── llm/                LiteLLM client, task prompts, embeddings
│   ├── vectorstore/        ChromaDB wrapper
│   └── security/           Prompt sanitization, request guards, artifact integrity
├── scripts/                Calibration and diagnostic tools
├── tests/                  Unit and security tests (offline)
├── eval/                   Evaluation questions and expected keywords, one file per corpus
├── docs/                   UI design reference (and local-only security notes)
├── data/raw/               Your PDFs (not committed)
├── data/processed/         Build outputs (not committed)
└── backups/                Corpus backups made by corpus.py (not committed)
```

Build outputs in `data/processed/`:

| File | Content |
|---|---|
| `graph.graphml` | The knowledge graph |
| `chroma_db/` | Chunk and community-summary vectors |
| `paper_metadata.json` | Title and popular model names per PDF |
| `extraction_cache.json` | Archived LLM extraction per chunk (reused across rebuilds) |
| `fact_embeddings.npz` | Cached embeddings of graph facts for reranking (safe to delete) |
| `external_cache.json` | Cached Wikipedia/arXiv background per entity (kept by `reset-index`, safe to delete) |
| `acronyms.json` | The corpus's own "Full Name (ACR)" definitions, so "RLHF" finds its full-name node (safe to delete) |
| `manifest.json` | Integrity manifest checked at startup |
| `graph_visualization.html` | Standalone visualizer snapshot |
| `similarity_debug.csv` | Every deduplication comparison, for diagnostics |

---

## Security and privacy

This is a **personal tool meant to run on your own machine**, not a public service.

- The server listens on `127.0.0.1` only, accepts only `localhost`/`127.0.0.1` as `Host`, and guards the chat endpoint
  (JSON-only, origin check, body size limit, per-IP rate limit, concurrency limit). There is no login: do not expose it
  to the internet.
- With Docker, the server listens on all interfaces inside the container, and `compose.yaml` publishes the port on
  the host's `127.0.0.1` only; keep it that way. The image never contains `.env` or your data (`.dockerignore` is an
  allow-list), `.env` is mounted read-only, and the app runs as a non-root user on a read-only filesystem.
- PDF content is treated as untrusted. Everything from the papers or the user enters the prompt inside tags marked as
  DATA, with delimiter tags neutralized (also look-alike spellings such as fullwidth brackets or Cyrillic letters),
  in a single prompt-assembly function. This lowers the risk of prompt injection but cannot rule it out, so do not
  index PDFs from sources you do not trust.
- **Hidden text in a PDF is read like visible text** (white or 1-point text, for example). After building from PDFs
  you did not write, run `python corpus.py audit`: it scans the graph, the chunks, the community summaries and the
  cached Wikipedia/arXiv text for instruction-like phrases, delimiter tags and HTML event handlers, and prints the
  passage around each finding. It only reports; nothing is changed.
- The page escapes all graph-derived text and LLM output and is served with a hash-based Content Security Policy.
- **Your data leaves your machine**: PDF text, summaries and questions are sent to the provider of every LLM slot
  that gets used (by default Google Gemini, and Groq if configured and triggered). The prompt-injection defenses
  were tuned on Gemini; run `python evaluate.py --e2e` and the red-team checks above to check them on another model.
  Check the providers' free-tier data terms before indexing sensitive or copyrighted documents.
- Embeddings are computed locally. The embedding model is loaded from the local Hugging Face cache; the Hub is
  contacted only to download it the first time (or after its pinned revision changes).
- For definition questions, the **name of the entity** (not your question) is sent to Wikipedia or arXiv. Their
  text is treated as untrusted like PDF text. `EXTERNAL_CONTEXT=off` turns this off.
- Never commit `.env`. On Linux/macOS, `chmod 600 .env` so other accounts on the machine cannot read your keys
  (on Windows, keep the project inside your user folder). If a key ever lands in git history, rotate it.
- Building stays CLI-only; there is no HTTP endpoint that can trigger a build.

---

## Limitations

- **Text only.** Tables are read as text and charts are not read at all, so results that appear only in figures are
  missing from the graph.
- **Appendices are dropped.** Everything after the References heading is cut to avoid citation noise.
- **Two hops.** Facts three relations away (e.g. paper → author → institution → something else) are not retrieved.
- **Paraphrases in other languages** sometimes fail to resolve to the right entity; naming the entity explicitly helps.
- **Free-tier limits.** Daily quotas cap how many papers you can build and how many questions you can ask per day.
- **Single user.** Rate limiting is in-memory and per process; the app is not designed for concurrent public use.
- **External background coverage.** Recent or niche research terms often have no Wikipedia page and no arXiv paper
  named after them; those questions are answered from the papers alone.
- **LLM variability.** Extraction and answers can differ slightly between runs, even at temperature 0.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `UnicodeEncodeError` / garbled output on Windows | Run with `PYTHONUTF8=1` |
| "Daily quota exhausted" during build | Wait for the quota to reset and run `python main.py build` again; it resumes |
| Chat says the quota is exhausted | Every configured slot is exhausted; try again after the reset, or add another slot |
| Server refuses to start: manifest mismatch | The graph, vector store or embedding model changed. Rebuild, or `python corpus.py manifest` if the change was intentional |
| Build refuses to start: vector dimension mismatch | ChromaDB holds vectors from another embedding model. Run `python corpus.py reset-index` and rebuild |
| Answers mention papers you removed | Old chunks are still in ChromaDB: `python corpus.py clear` (after `backup`) and rebuild |
| Chat in the snapshot HTML says it cannot reach the server | Expected: the chat only works through `python server.py` |
| Changes to the graph do not show up | Restart `server.py`; it loads the graph once at startup |
| Docker: "bind source path does not exist: …/.env" | Create `.env` first: `cp .env.example .env` |
| Docker: "port is already allocated" | Something else (for example `python server.py`) uses the port: stop it, or set `SERVER_PORT` in `.env` |
| Docker: the page loads but the chat answers 403 | The port was remapped (e.g. `8080:8000`); set `SERVER_PORT` instead, so the host and the container use the same number |
| Docker: "Permission denied" on `data/` or `.env` | Your uid/gid is not 1000: set `APP_UID`/`APP_GID` in `.env`, then `docker compose build` |
| Docker: the stopped container shows `Exited (143)` | Normal: the server ends on the stop signal Docker sends |
| Docker GPU: `could not select device driver "nvidia"` | The NVIDIA Container Toolkit is missing, or Docker was not restarted after `nvidia-ctk runtime configure` |

---

## License

The code in this repository is released under the [MIT License](LICENSE).

Dependencies keep their own licenses. Note that **PyMuPDF** (used to read the PDFs) is licensed under **AGPL-3.0**
(or a commercial license from Artifex): if you distribute this application together with PyMuPDF or offer it as a
network service, its AGPL terms apply to that part. The other dependencies and the `BAAI/bge-m3` embedding model use
permissive licenses (MIT, BSD, Apache-2.0). The papers you index remain under their authors' copyright.
