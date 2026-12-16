import os
import re
import json
from dataclasses import dataclass
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, PrivateAttr

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Legacy variables: read only to fill the MAIN/SECONDARY slots when no LLM_*_MODEL is set (see load_llm_slots).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini/gemini-flash-lite-latest"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL") or None

# --- Constants ---
# Embedding model (local; GPU when available, otherwise CPU)
# bge-m3: multilingual (English corpus, questions often in Indonesian), no trust_remote_code, MIT.
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
# Pinned model revision (commit): a weight change on the hub must not silently change the embedding space.
# This value = the snapshot that built the current corpus. Changing it (or the model above) means the corpus
# must be rebuilt — the manifest (src/security/integrity.py) refuses to start on a mismatch.
EMBEDDING_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
EMBEDDING_DIMENSION = 1024  # bge-m3
# "auto" = cuda if a CUDA build of torch is installed and a GPU is detected, otherwise cpu. Vectors stay fp32
# so a build (e.g. on GPU) and queries (e.g. the server on CPU) live in the same space.
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto")  # auto | cpu | cuda
EMBEDDING_MAX_SEQ_LENGTH = 1024  # a 2000-character chunk is ~500 tokens; never exceeds the model's own limit
EMBEDDING_BATCH_SIZE = 16

# --- Security limits (see "Security conventions" in CLAUDE.md). All hard limits live in code, not in the prompt. ---
ANSWER_MAX_OUTPUT_TOKENS = 2048          # cap on the cost/latency of the final answer
LLM_MIN_INTERVAL = 6.0                   # default seconds between the STARTS of two calls to one slot (~10 req/min)
# A slot marked exhausted at query time (server/CLI) is tried again after this many seconds, so a long-running
# server returns to MAIN once its quota resets. During a build an exhausted slot is never tried again.
LLM_EXHAUSTED_RETRY = 3600.0


# --- LLM slots (src/llm/llm_client.py) ---
# Up to three models, tried in order MAIN -> SECONDARY -> TERTIARY. Each slot is configured with
# LLM_<SLOT>_MODEL (a LiteLLM "provider/model" name), LLM_<SLOT>_API_KEY, and optionally LLM_<SLOT>_API_BASE
# (an OpenAI-compatible or local endpoint), LLM_<SLOT>_MIN_INTERVAL and LLM_<SLOT>_MAX_TOKENS.
LLM_SLOT_NAMES = ("main", "secondary", "tertiary")


@dataclass(frozen=True)
class LLMSlot:
    name: str                    # main | secondary | tertiary
    model: str                   # LiteLLM name, e.g. "gemini/gemini-flash-lite-latest"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    min_interval: float = LLM_MIN_INTERVAL
    max_tokens: int = ANSWER_MAX_OUTPUT_TOKENS  # cap on the final answer (reasoning models may need more)


def _env_float(env, key: str, default: float) -> float:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        print(f"WARNING: {key}={raw!r} bukan angka; dipakai default {default}.")
        return default


def _env_int(env, key: str, default: int) -> int:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        print(f"WARNING: {key}={raw!r} bukan bilangan bulat; dipakai default {default}.")
        return default


def load_llm_slots(env=None) -> List[LLMSlot]:
    """The active slots, in order. A slot is active when it has a model and a key or an API base (a local
    server needs no key); an empty slot in the middle is skipped. Without any LLM_*_MODEL, the legacy
    GEMINI_* / GROQ_* variables become MAIN / SECONDARY, so an old .env keeps working."""
    env = os.environ if env is None else env
    slots: List[LLMSlot] = []
    configured = False
    for name in LLM_SLOT_NAMES:
        prefix = f"LLM_{name.upper()}_"
        model = (env.get(prefix + "MODEL") or "").strip()
        if not model:
            continue
        configured = True
        key = (env.get(prefix + "API_KEY") or "").strip() or None
        base = (env.get(prefix + "API_BASE") or "").strip() or None
        if not key and not base:
            print(f"WARNING: {prefix}MODEL diisi tapi {prefix}API_KEY/{prefix}API_BASE kosong; slot {name} dilewati.")
            continue
        slots.append(LLMSlot(
            name=name, model=model, api_key=key, api_base=base,
            min_interval=_env_float(env, prefix + "MIN_INTERVAL", LLM_MIN_INTERVAL),
            max_tokens=_env_int(env, prefix + "MAX_TOKENS", ANSWER_MAX_OUTPUT_TOKENS),
        ))
    if configured:
        if (env.get("GEMINI_API_KEY") or "").strip() or (env.get("GROQ_API_KEY") or "").strip():
            print("[LLM] Catatan: LLM_*_MODEL diisi, jadi GEMINI_*/GROQ_* diabaikan.")
        return slots

    # Legacy mapping
    gemini_key = (env.get("GEMINI_API_KEY") or "").strip()
    if gemini_key:
        slots.append(LLMSlot("main", (env.get("GEMINI_MODEL") or "").strip() or "gemini/gemini-flash-lite-latest",
                             api_key=gemini_key))
    groq_key, groq_model = (env.get("GROQ_API_KEY") or "").strip(), (env.get("GROQ_MODEL") or "").strip()
    if groq_key and groq_model:
        slots.append(LLMSlot("secondary" if slots else "main", groq_model, api_key=groq_key))
    return slots


LLM_SLOTS: List[LLMSlot] = load_llm_slots()

# --- External background (src/query/external.py): Wikipedia (en), fallback arXiv ---
# Only for definition questions (router flag `needs_background`) about a resolved entity of these types;
# only the entity NAME is sent out, never the user's question. EXTERNAL_CONTEXT=off disables it.
EXTERNAL_CONTEXT_ENABLED = os.getenv("EXTERNAL_CONTEXT", "on").strip().lower() not in ("0", "off", "false", "no")
EXTERNAL_CACHE_PATH = "data/processed/external_cache.json"   # per corpus: backed up, kept by reset-index
EXTERNAL_ENTITY_TYPES = ("Method", "Dataset", "Metric", "Task")  # never Paper/Author/Institution/Finding/Limitation
EXTERNAL_MAX_ENTITIES = 2                # entities looked up per question
EXTERNAL_MAX_CHARS = 800                 # cap on one extract in the prompt
EXTERNAL_TIMEOUT = 3.0                   # seconds for all lookups of one question; late = answered without them
EXTERNAL_TTL_DAYS = 90                   # a found entry is fetched again after this
EXTERNAL_NOT_FOUND_TTL_DAYS = 7          # "nothing matching" is retried after this
EXTERNAL_USER_AGENT = ("PaperVisualizer-GraphRAG/2.0 (local research tool; "
                       "+https://github.com/Adiieeee/PaperVisualizerV2.0)")  # Wikimedia policy: identify the client
MAX_CHAT_QUERY_LENGTH = 500              # maximum question length in /api/chat
MAX_CHAT_BODY_BYTES = 10_000             # maximum body size in /api/chat (also for chunked bodies)
CHAT_RATE_LIMIT_MAX = 8                  # per IP per window; one chat takes >= 6 s (2 calls, starts 6 s apart)
CHAT_RATE_LIMIT_WINDOW_SECONDS = 60
CHAT_MAX_CONCURRENT = 2                  # chats allowed to run concurrently (each chat = 2 LLM calls)
ALLOWED_HOSTS = ("127.0.0.1", "localhost")  # fixed Host allow-list (anti DNS rebinding)
MAX_PDF_PAGES = 500                      # PDFs above this are skipped at ingest
MAX_PDF_BYTES = 50 * 1024 * 1024

# --- Thresholds TIED to the embedding model: recalibrate when EMBEDDING_MODEL_NAME changes ---
# (each model's cosine score distribution differs; see scripts/calibrate_embedding.py)
# Dedup: entity pairs >= the threshold are sent to the LLM for confirmation (this determines quota usage).
# bge-m3 (calibrated 2026-10-21): 221 candidates vs 267 before; correct merges used to be >= 0.76, most
# wrong merges (different model versions, hypernyms) < 0.75. It used to be 0.85 for bge-small-en-v1.5.
DEDUP_SIMILARITY_THRESHOLD = 0.75
# Resolver layer 4: the embedding-nearest node is used when its similarity is >= this threshold.
# bge-m3: correct Indonesian paraphrases >= 0.638, wrong matches observed <= 0.600 (thin margin; recheck
# with evaluate.py after a build). It used to be 0.72 for bge-small-en-v1.5.
RESOLVER_SIM_THRESHOLD = 0.62
# Corpus topic terms: title words found in >= this share of the paper titles (here only "sycophancy", 7/8).
# They occur in almost every question and in many node names, so the resolver does not match nodes made of
# them alone, and a broad question about the topic is answered from community summaries. Fixed before
# measuring (2026-10-26); do not tune against the eval. Below MIN_PAPERS no term is derived.
TOPIC_TERM_MIN_SHARE = 0.5
# External background (src/query/external.py): a Wikipedia/arXiv candidate whose title names the entity is
# used only when its text has cosine >= this with the graph's "name: description". bge-m3 (2026-10-29, 18
# entities): correct pages 0.544-0.772 (lowest: Gemini (language model) 0.560, Accuracy and precision 0.544);
# the title gate removes most wrong ones, which reached 0.652 (Llama.cpp) on cosine alone.
EXTERNAL_MIN_SIMILARITY = 0.50
TOPIC_TERM_MIN_PAPERS = 3
# Vector paths (chunk fallback + thematic): results below the threshold are dropped; if all of them fall away, the engine
# refuses without an LLM call. bge-m3 (calibrated 2026-10-23, top-1 cosine): relevant fallbacks >= 0.563,
# clearly out-of-domain <= 0.466 (coffee, weather, translation); ResNet/ImageNet 0.529 deliberately passes (refused by the
# answer prompt's rules). Community summaries (in English): themes >= 0.557, but legitimate Indonesian paraphrases
# ("cara mengurangi sikap menjilat pada chatbot") score only 0.485-0.499 -> 0.50 rejects them (e2e
# 2026-10-26); out-of-domain <= 0.405 (ResNet), recipe 0.354. See scripts/calibrate_retrieval.py.
CHUNK_MIN_SIMILARITY = 0.50
COMMUNITY_MIN_SIMILARITY = 0.44

# --- Graph context budget per entity (relations kept by GraphFactReranker) ---
# Measured: splitting the budget (150//n) cut off hop-2 on hub nodes, so facts like
# Author->Institution were lost. 125/entity is enough for >1 entity. A server constant: the router cannot
# change it; `evaluate.py --budget N` overrides it ONLY for experiments.
ENTITY_BUDGET_SINGLE = 150
ENTITY_BUDGET_MULTI = 125

# Supporting chunks on the entity path: after the graph traversal, the top-k chunks most similar to the user's
# question, searched ONLY in the papers the resolved entities appear in (source_chunk_id of the node and of its
# edges) and kept above CHUNK_MIN_SIMILARITY, are sent as a separate raw-text block after the graph block. They
# carry what extraction left out of the graph (figures, formulas, technical terms). 0 = graph only (the behaviour
# before 2026-11-03). A server constant like the budget; `evaluate.py --entity-chunks N` overrides it for experiments.
ENTITY_CHUNK_TOP_K = 3

# --- Community (graph-only; does not touch the chunk vector store) ---
# Louvain runs on the co-occurrence graph: two entities are linked when they are mentioned in the same chunk.
# Paper is excluded (it becomes a hub, community = one paper), and so are Author/Institution (the first chunk
# contains all the authors + the abstract and would connect everything). Communities < MIN_SIZE are not
# summarized; the remaining nodes are treated as outliers.
COMMUNITY_MIN_SIZE = 3
COMMUNITY_EXCLUDED_TYPES = ("Paper", "Author", "Institution")
COMMUNITY_SEED = 42  # Louvain is random; a fixed seed = a reproducible build

# --- Post-extraction cleaning (graph quality; does NOT affect the vector store) ---
MIN_ENTITY_NAME_LENGTH = 2  # Entities whose normalized name is shorter than this are dropped.

# Generic terms that carry no graph value even if the LLM extracts them.
# Stored already-normalized (lowercase, punctuation-stripped) for O(1) matching.
GENERIC_ENTITY_BLOCKLIST = {
    "the model", "the approach", "the method", "the dataset",
    "the system", "the algorithm", "this model", "our model",
    "the proposed method", "our approach", "the proposed approach",
    "the framework", "our framework", "this framework",
    "the technique", "the network", "the architecture",
    "a model", "a method", "an approach",
    "model", "method", "approach", "technique", "network",
    "the paper", "this paper", "the authors", "our method",
}

# --- Section filter (ingestion) ---
# Matches a *lone* terminal-section heading (optionally numbered) on its own line.
# Everything from the first such heading in the latter half of a document is dropped
# before chunking, so References/Bibliography/Acknowledgements pollute neither the
# graph (citation authors, bibliography entries) nor the vector store.
SECTION_FILTER_PATTERN = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|acknowledge?ments?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Minimum position (fraction of the document) at which a terminal heading counts as valid.
# This guard keeps the word "References" appearing too early (e.g. in the table of contents)
# from cutting off the paper body. A VALUE OF 0.5 IS TOO STRICT for modern papers: those with a long
# appendix put References at ~29-47% of the document, so the filter never fires and
# the whole bibliography + appendix get chunked (wasting quota + citation noise).
SECTION_FILTER_MIN_POSITION = 0.20

# --- Paper metadata (B1 title injection + B2 model↔paper link) ---
# NOT hardcoded per corpus: auto-generated at build time (one LLM call per PDF extracts the
# title + the popular model names the paper's model is known by) and cached to this JSON.
# Papers rarely use their own popular name (the VGG paper never writes "VGG-16"), so we rely on
# the LLM's world knowledge for the model aliases — which generalizes to any paper corpus.
PAPER_METADATA_PATH = "data/processed/paper_metadata.json"
# Embedding cache of graph fact texts for rerank (query-time, derived; safe to delete at any time).
FACT_EMBEDDINGS_PATH = "data/processed/fact_embeddings.npz"
# Acronyms defined by the corpus itself, "Full Name (ACR)" (written by build / `corpus.py acronyms`; derived from
# the chunks, so the resolver rebuilds them when the file is missing).
ACRONYMS_PATH = "data/processed/acronyms.json"


def load_paper_metadata() -> dict:
    """Load the auto-generated {doc_id: {title, models}} map, or {} if not built yet. Every entry passes
    sanitize_paper_meta: the file holds LLM output read from the PDFs, and one written before that check (or
    edited by hand) must not put markup into Paper nodes, prompts or the UI."""
    from src.security.sanitize import sanitize_paper_meta  # lazy, like the integrity imports below
    if not os.path.exists(PAPER_METADATA_PATH):
        return {}
    try:
        with open(PAPER_METADATA_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {doc_id: sanitize_paper_meta(meta, doc_id) for doc_id, meta in raw.items()}


def save_paper_metadata(metadata: dict):
    from src.security.integrity import atomic_write_json  # lazy: integrity imports config
    atomic_write_json(PAPER_METADATA_PATH, metadata, indent=2)


def load_acronyms() -> Optional[dict]:
    """acronym (lowercased) -> full name as written in the corpus; None when the file is missing or unreadable."""
    try:
        with open(ACRONYMS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_acronyms(acronyms: dict):
    from src.security.integrity import atomic_write_json  # lazy: integrity imports config
    atomic_write_json(ACRONYMS_PATH, acronyms, indent=2)


def load_model_to_paper() -> dict:
    """popular model name (lowercased) -> canonical paper title (for paper-context resolution)."""
    meta = load_paper_metadata()
    return {m.lower(): d["title"] for d in meta.values() for m in d.get("models", []) if m}

# Types
ENTITY_TYPES = Literal[
    "Paper", "Author", "Institution", "Method", "Dataset", 
    "Metric", "Finding", "Limitation", "Task"
]

# Relations OFFERED to the LLM (part of the extraction schema).
LLM_RELATION_TYPES = Literal[
    "uses_method", "uses_dataset", "uses_metric", "has_limitation", 
    "compares", "finds", "proposes_method", "criticizes", 
    "builds_on", "written_by", "affiliated_with", "mentioned_in",
    "addresses_task", "introduces_dataset", "evaluated_on",
]
# Relations that may be STORED: + `related_to`, used only when salvaging LLM output that contains
# relations outside the list (the original label is kept in the description). Deliberately not offered to the LLM so
# it is not used as a shortcut.
RELATION_TYPES = Literal[LLM_RELATION_TYPES, "related_to"]


# --- Pydantic Schemas for LLM Extraction ---

class PaperMeta(BaseModel):
    title: str = Field(description="The exact, full title of THIS paper.")
    models: List[str] = Field(
        default_factory=list,
        description="Popular short names/acronyms the main model/method this paper introduces is "
                    "commonly known by (e.g. 'ResNet', 'VGG-16'). Empty if it introduces no named model.",
    )

class FamilyDecision(BaseModel):
    same_family: bool = Field(
        description="True hanya jika kedua nama merujuk pada keluarga produk/model yang SAMA."
    )
    canonical: str = Field(
        description="Nama induk yang sebaiknya dipakai (salah satu dari dua nama yang diberikan)."
    )
    reason: str = Field(description="Alasan singkat.")

class Entity(BaseModel):
    name: str = Field(description="The normalized name of the entity. Use canonical naming if possible.")
    type: ENTITY_TYPES = Field(description="The category of the entity.")
    description: Optional[str] = Field(None, description="A brief description of the entity based on the context.")
    _source_chunk_id: Optional[str] = PrivateAttr(default=None)

# Note: Pydantic class docstrings end up in the JSON schema sent to the LLM, so use comments.
# Relations as the LLM may write them (extraction schema).
class LLMRelationship(BaseModel):
    source_entity: str = Field(description="The name of the source entity.")
    target_entity: str = Field(description="The name of the target entity.")
    relation_type: LLM_RELATION_TYPES = Field(description="The type of relationship between source and target.")
    description: Optional[str] = Field(None, description="A brief explanation of how they are related in this context.")
    _source_chunk_id: Optional[str] = PrivateAttr(default=None)

# Stored relations (cleaner/dedup/graph): also accept the `related_to` produced by salvaging.
class Relationship(LLMRelationship):
    relation_type: RELATION_TYPES = Field(description="The type of relationship between source and target.")

# Schema SENT to the LLM during extraction (without `related_to`).
class LLMExtractedKnowledge(BaseModel):
    entities: List[Entity] = Field(default_factory=list, description="List of all distinct entities found in the text.")
    relationships: List[LLMRelationship] = Field(default_factory=list, description="List of relationships connecting the extracted entities.")

class ExtractedKnowledge(LLMExtractedKnowledge):
    relationships: List[Relationship] = Field(default_factory=list, description="List of relationships connecting the extracted entities.")

# --- Schema for Entity Linking / Dedup ---

class DedupDecision(BaseModel):
    is_duplicate: bool = Field(description="True if the candidate is the same entity as the master entity.")
    reason: str = Field(description="Brief reason for the decision.")
    merged_name: str = Field(description="The chosen canonical name if it is a duplicate. Otherwise, the original candidate name.")

# --- Schema for Query Routing ---

# off_topic: clearly not a question about research/papers -> the engine refuses without retrieval and without a second LLM call.
INTENT_TYPES = Literal["entity", "thematic", "counting", "structural", "off_topic"]

class QueryRouting(BaseModel):
    intent: INTENT_TYPES = Field(description="The classification of the user's query.")
    target_type: Optional[ENTITY_TYPES] = Field(None, description="Required for 'counting' intent. The type of entity being counted or ranked (e.g., 'Method').")
    search_query: Optional[str] = Field(None, description="The refined text query for 'entity' or 'thematic' search. Leave empty for counting if not applicable.")
    # Not an intent (INTENT_TYPES is in the manifest's schema fingerprint): a flag on 'entity' questions.
    needs_background: bool = Field(False, description="True only for 'entity' questions asking what the entity IS or how it works in general (a definition), not about its role in the papers.")
