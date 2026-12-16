"""build_pipeline when the daily quota runs out AFTER dedup: it stops (rather than silently skipping), the checkpoint
remains, and a re-run does not repeat dedup. All heavy dependencies are faked; no file in
data/processed is touched. No network/quota."""
import json
import os

import pytest

import main
from src.config import DedupDecision, Entity, ExtractedKnowledge, FamilyDecision, LLMSlot, PaperMeta, Relationship
from src.extraction import deduplicator as D
from src.graph.builder import GraphBuilder
from src.llm.llm_client import DailyQuotaExceededError, SlotChain
from src.llm.llm_service import ExtractionResult

DOC = "paper.pdf"
CHUNKS = [{"chunk_id": f"{DOC}_chunk_{i}", "doc_id": DOC, "text": f"teks {i}"} for i in range(2)]


def _knowledge(i):
    method = ["Stochastic Gradient Descent", "SGD optimizer"][i]
    return ExtractedKnowledge(
        entities=[Entity(name=method, type="Method"), Entity(name="MedQuad", type="Dataset")],
        relationships=[Relationship(source_entity=method, target_entity="MedQuad", relation_type="uses_dataset")])


class _FakeLLM:
    def __init__(self, summary_quota=False):
        self.summary_quota, self.dedup_calls, self.last_model = summary_quota, [], "gemini-3.5-flash-lite"

    def extract_paper_metadata(self, text):
        self.metadata_calls = getattr(self, "metadata_calls", 0) + 1
        return PaperMeta(title="A Paper", models=[])

    extract_calls = 0
    extract_status = {}  # text -> forced status (e.g. "failed")

    def extract_entities(self, text, paper_title=None):
        self.extract_calls += 1
        status = self.extract_status.get(text, "ok")
        if status == "failed":
            return ExtractionResult(ExtractedKnowledge(), "failed", 2)
        return ExtractionResult(_knowledge(int(text.split()[-1])), status, 1)

    def resolve_dedup(self, cand, typ, candidates):
        self.dedup_calls.append(cand)
        return DedupDecision(is_duplicate=True, reason="sinonim", merged_name=candidates[0])

    def resolve_family_merge(self, *a):
        return FamilyDecision(same_family=False, canonical=a[0], reason="x")

    def summarize_community(self, text):
        if self.summary_quota:
            raise DailyQuotaExceededError("[DAILY QUOTA EXHAUSTED] Gemini + Groq")
        return "ringkasan"


class _FakeEmbed:
    def embed_text(self, text):
        return [1.0, 0.0]

    def cosine_similarity(self, a, b):
        return 1.0

    def embed_batch(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _FakeCollection:
    def __init__(self, dim):
        self.dim = dim

    def count(self):
        return 1 if self.dim else 0

    def peek(self, n):
        return {"embeddings": [[0.0] * self.dim]}


class _FakeChroma:
    stored_dim = None  # vector dimension already stored (None = empty store)

    def __init__(self):
        self.chunks_collection = _FakeCollection(self.stored_dim)
        self.community_collection = _FakeCollection(None)

    def add_chunks(self, *a):
        pass

    def add_community_summaries(self, *a):
        pass


class _FakeAnalytics:
    def __init__(self, graph):
        pass

    def detect_communities(self):
        return [{"community_id": 0, "nodes": ["Stochastic Gradient Descent", "MedQuad"]}]

    def community_context(self, nodes):
        return ", ".join(nodes)


@pytest.fixture
def env(tmp_path, monkeypatch):
    state = {"llm": None, "saved_graphs": []}
    monkeypatch.setattr(main, "EXTRACTION_CACHE_PATH", str(tmp_path / "extraction_cache.json"))
    monkeypatch.setattr(D, "DEDUP_CHECKPOINT_PATH", str(tmp_path / "checkpoint_dedup.json"))
    monkeypatch.setattr(D, "SIMILARITY_DEBUG_PATH", str(tmp_path / "similarity_debug.csv"))
    monkeypatch.setattr(main.DocumentProcessor, "process_directory", lambda self, d: [dict(c) for c in CHUNKS])
    monkeypatch.setattr(main, "LLMService", lambda: state["llm"])
    monkeypatch.setattr(main, "EmbeddingClient", _FakeEmbed)
    monkeypatch.setattr(main, "load_paper_metadata", lambda: {})
    monkeypatch.setattr(main, "save_paper_metadata", lambda m: None)
    monkeypatch.setattr(main, "save_acronyms", lambda a: None)
    monkeypatch.setattr(main, "GraphAnalytics", _FakeAnalytics)
    monkeypatch.setattr(main, "ChromaStore", _FakeChroma)
    monkeypatch.setattr(main, "build_manifest", lambda *a: {})
    monkeypatch.setattr(main, "write_manifest", lambda m: None)
    monkeypatch.setattr(main, "_generate_visualization", lambda g: None)
    monkeypatch.setattr(GraphBuilder, "save_graph",
                        lambda self, path: state["saved_graphs"].append(set(self.graph.nodes)))
    state["tmp"] = tmp_path
    return state


def test_summary_quota_stops_build_keeps_checkpoints_and_rerun_skips_dedup(env):
    env["llm"] = _FakeLLM(summary_quota=True)
    main.build_pipeline()
    assert env["llm"].dedup_calls == ["SGD optimizer"]
    # Stops before the graph is saved: the old graph/chroma/manifest stay consistent.
    assert env["saved_graphs"] == []
    assert (env["tmp"] / "extraction_cache.json").exists()
    assert (env["tmp"] / "checkpoint_dedup.json").exists()

    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["llm"].dedup_calls == []  # dedup is not repeated (no quota, same decisions)
    nodes = env["saved_graphs"][-1]
    assert "Stochastic Gradient Descent" in nodes and "SGD optimizer" not in nodes  # canonical name
    assert env["llm"].extract_calls == 0  # extraction reused from the archive
    assert (env["tmp"] / "extraction_cache.json").exists()  # the archive is NOT deleted after a successful build
    assert not (env["tmp"] / "checkpoint_dedup.json").exists()


def test_embedding_dimension_mismatch_stops_before_any_llm_call(env, monkeypatch):
    # The store was built by another model (384 dims); the fake model now produces 2 dims.
    monkeypatch.setattr(_FakeChroma, "stored_dim", 384)
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert getattr(env["llm"], "metadata_calls", 0) == 0 and env["llm"].dedup_calls == []
    assert not (env["tmp"] / "extraction_cache.json").exists()


def test_matching_embedding_dimension_passes_preflight(env, monkeypatch):
    monkeypatch.setattr(_FakeChroma, "stored_dim", 2)  # same as _FakeEmbed
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["saved_graphs"]  # the build runs to completion


def test_family_merge_quota_stops_build(env, monkeypatch):
    def _quota(self, llm):
        raise DailyQuotaExceededError("[DAILY QUOTA EXHAUSTED] Gemini")
    monkeypatch.setattr(GraphBuilder, "merge_family_aliases", _quota)
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["saved_graphs"] == []
    assert (env["tmp"] / "checkpoint_dedup.json").exists()


def test_builder_family_merge_reraises_quota_but_skips_other_errors(monkeypatch):
    b = GraphBuilder()
    b.graph.add_nodes_from(["ChatGPT", "GPT"])
    monkeypatch.setattr(GraphBuilder, "family_nodes", lambda self: {"ChatGPT": ["ChatGPT-4o"], "GPT": ["GPT-4"]})

    class _Llm:
        def __init__(self, exc):
            self.exc = exc

        def resolve_family_merge(self, *a):
            raise self.exc

    with pytest.raises(DailyQuotaExceededError):
        b.merge_family_aliases(_Llm(DailyQuotaExceededError("quota")))
    b.merge_family_aliases(_Llm(RuntimeError("parse/transient")))  # still skipped, does not raise
    assert not b.graph.has_edge("ChatGPT", "GPT")


# --- Extraction archive: reuse, re-extract when changed, a failed chunk is not considered done --- ----

def _cache(env):
    return json.loads((env["tmp"] / "extraction_cache.json").read_text(encoding="utf-8"))["chunks"]


def test_valid_archive_entries_are_reused_without_llm_calls(env):
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["llm"].extract_calls == 2
    assert {e["status"] for e in _cache(env).values()} == {"ok"}
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["llm"].extract_calls == 0


def test_changed_chunk_text_is_reextracted_alone(env, monkeypatch):
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    changed = [dict(CHUNKS[0]), {**CHUNKS[1], "text": "teks yang berubah 1"}]
    monkeypatch.setattr(main.DocumentProcessor, "process_directory", lambda self, d: [dict(c) for c in changed])
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["llm"].extract_calls == 1


def test_changed_prompt_or_schema_reextracts_everything(env, monkeypatch):
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    monkeypatch.setattr(main, "extraction_fingerprint", lambda: "prompt-baru")
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert env["llm"].extract_calls == 2


def test_failed_chunk_stops_before_dedup_and_rerun_retries_only_it(env):
    env["llm"] = _FakeLLM()
    env["llm"].extract_status = {"teks 1": "failed"}
    main.build_pipeline()
    assert env["llm"].dedup_calls == [] and env["saved_graphs"] == []  # stops before dedup
    assert _cache(env)[f"{DOC}_chunk_1"]["status"] == "failed"

    env["llm"] = _FakeLLM()  # now succeeds
    main.build_pipeline()
    assert env["llm"].extract_calls == 1  # only the failed chunk
    assert env["saved_graphs"]  # the build finishes


def test_reextract_flag_ignores_the_archive(env):
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    env["llm"] = _FakeLLM()
    main.build_pipeline(reextract=True)
    assert env["llm"].extract_calls == 2


# --- LLM slot exhausted mid-build: ask / stop / continue --- -----------------------------------------

MAIN = LLMSlot("main", "gemini/gemini-flash-lite-latest", api_key="k")
SECOND = LLMSlot("secondary", "groq/openai/gpt-oss-120b", api_key="g")


class _ExhaustingLLM(_FakeLLM):
    """MAIN runs out while extracting chunk `at` (the real SlotChain decides what happens next)."""

    def __init__(self, chain, at=1):
        super().__init__()
        self.chain, self.at = chain, at

    def extract_entities(self, text, paper_title=None):
        if int(text.split()[-1]) == self.at and self.chain.active().name == "main":
            self.chain.mark_exhausted(self.chain.active(), "kuota harian habis")  # asks, or raises BuildStoppedError
        self.last_model = self.chain.active().model
        self.chain.record_success()
        return super().extract_entities(text, paper_title)


@pytest.fixture
def chain(monkeypatch):
    c = SlotChain([MAIN, SECOND])
    monkeypatch.setattr(main, "get_chain", lambda: c)
    return c


def test_user_stop_mid_extraction_keeps_progress(env, chain, monkeypatch):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda p: prompts.append(p) or "s")
    env["llm"] = _ExhaustingLLM(chain)
    main.build_pipeline(on_exhausted="ask")
    assert len(prompts) == 1 and "SECONDARY" in prompts[0]
    assert list(_cache(env)) == [f"{DOC}_chunk_0"]  # chunk 0 saved, chunk 1 not done
    assert env["llm"].dedup_calls == [] and env["saved_graphs"] == []
    assert chain.mode == "query"  # the build's policy is reset afterwards

    env["llm"] = _FakeLLM()  # the quota is back: the re-run extracts only the missing chunk
    main.build_pipeline(on_exhausted="ask")
    assert env["llm"].extract_calls == 1 and env["saved_graphs"]


def test_user_continue_mid_extraction_finishes_on_next_slot(env, chain, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda p: "l")
    env["llm"] = _ExhaustingLLM(chain)
    main.build_pipeline(on_exhausted="ask")
    assert env["saved_graphs"]
    models = {e["model"] for e in _cache(env).values()}
    assert models == {MAIN.model, SECOND.model}
    out = capsys.readouterr().out
    assert "tahap ekstraksi, chunk 2/2" in out and "lebih dari satu model" in out


@pytest.mark.parametrize("policy, finished", [("stop", False), ("continue", True)])
def test_on_exhausted_flag_never_asks(env, chain, monkeypatch, policy, finished):
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not ask"))
    env["llm"] = _ExhaustingLLM(chain)
    main.build_pipeline(on_exhausted=policy)
    assert bool(env["saved_graphs"]) is finished


def test_no_slot_configured_stops_before_any_llm_call(env, monkeypatch):
    monkeypatch.setattr(main, "get_chain", lambda: SlotChain([]))
    env["llm"] = _FakeLLM()
    main.build_pipeline()
    assert getattr(env["llm"], "metadata_calls", 0) == 0


class _Tty:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def test_default_policy_asks_only_in_a_terminal():
    assert main.default_on_exhausted(_Tty(True)) == "ask"
    assert main.default_on_exhausted(_Tty(False)) == "stop"


def _decider(policy, answers, successes=1):
    c = SlotChain([MAIN, SECOND])
    c.successes = successes

    def fake_input(prompt):
        if not answers:
            raise EOFError
        return answers.pop(0)

    return main.make_switch_decider(policy, {"text": "chunk 3/9"}, c, input_fn=fake_input)


@pytest.mark.parametrize("answers, expected", [
    (["l"], True), (["lanjut"], True), (["s"], False), (["stop"], False),
    (["?", "l"], True),       # an unclear answer asks again
    ([], False),              # EOF (no terminal) = stop
])
def test_ask_policy_answers(answers, expected):
    assert _decider("ask", answers)(main.STAGE_EXTRACT, MAIN, SECOND, "kuota harian habis") is expected


@pytest.mark.parametrize("stage", list(main.ASK_STAGES))
def test_graph_stages_follow_the_policy(stage):
    assert _decider("stop", [])(stage, MAIN, SECOND, "x") is False
    assert _decider("continue", [])(stage, MAIN, SECOND, "x") is True


@pytest.mark.parametrize("policy", main.ON_EXHAUSTED_CHOICES)
def test_community_summaries_switch_automatically(policy):
    assert _decider(policy, [])(main.STAGE_SUMMARIES, MAIN, SECOND, "x") is True


def test_warning_says_whole_build_moves_when_nothing_succeeded_yet(capsys):
    _decider("ask", ["s"], successes=0)(main.STAGE_METADATA, MAIN, SECOND, "API key ditolak")
    out = capsys.readouterr().out
    assert "sisa build memakai SECONDARY" in out and "dua model" not in out


def test_hostile_paper_metadata_is_sanitized_before_it_reaches_prompts_and_graph(env, monkeypatch):
    saved, titles = [], []

    class _HostileMeta(_FakeLLM):
        def extract_paper_metadata(self, text):
            return PaperMeta(title="SPIRAL <img src=x onerror=window.__pwn=1>", models=["<b>X</b>", "SPIRAL"])

        def extract_entities(self, text, paper_title=None):
            titles.append(paper_title)
            return super().extract_entities(text, paper_title)

    monkeypatch.setattr(main, "save_paper_metadata", lambda m: saved.append(json.loads(json.dumps(m))))
    env["llm"] = _HostileMeta()
    main.build_pipeline()
    assert saved[0] == {DOC: {"title": "paper", "models": ["SPIRAL"]}}
    assert set(titles) == {"paper"}
    assert not any("<" in n for n in env["saved_graphs"][-1])
