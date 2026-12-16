"""corpus.py reset-index: delete the build index, keep the PDFs + paper_metadata.json. No network."""
import types

import pytest

import corpus


@pytest.fixture
def tree(tmp_path, monkeypatch):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir(); processed.mkdir()
    (raw / "a.pdf").write_bytes(b"%PDF")
    for name in ("paper_metadata.json", "graph.graphml", "manifest.json", "graph_visualization.html",
                 "similarity_debug.csv", "checkpoint_extraction.json", "checkpoint_dedup.json",
                 "extraction_models.json", "extraction_cache.json", "fact_embeddings.npz", "external_cache.json", "acronyms.json",
                 ".gitkeep"):
        (processed / name).write_text("x", encoding="utf-8")
    (processed / "chroma_db").mkdir()
    (processed / "chroma_db" / "chroma.sqlite3").write_text("x", encoding="utf-8")
    monkeypatch.setattr(corpus, "RAW", raw)
    monkeypatch.setattr(corpus, "PROCESSED", processed)
    monkeypatch.setattr(corpus, "BACKUPS", tmp_path / "backups")
    monkeypatch.setattr(corpus, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(corpus, "_verify_after_restore", lambda: None)
    return raw, processed


def test_reset_index_keeps_pdfs_paper_metadata_and_extraction_archive(tree):
    raw, processed = tree
    corpus.cmd_reset_index(types.SimpleNamespace(yes=True))
    assert (raw / "a.pdf").exists()
    assert sorted(p.name for p in processed.iterdir()) == [
        ".gitkeep", "external_cache.json", "extraction_cache.json", "paper_metadata.json"]


def test_reset_index_asks_and_can_be_cancelled(tree, monkeypatch):
    _, processed = tree
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    corpus.cmd_reset_index(types.SimpleNamespace(yes=False))
    assert (processed / "graph.graphml").exists() and (processed / "chroma_db").exists()


def test_clear_deletes_the_extraction_archive(tree):
    _, processed = tree
    corpus.cmd_clear(types.SimpleNamespace(yes=True))
    assert not (processed / "extraction_cache.json").exists()
    assert not (processed / "fact_embeddings.npz").exists()
    assert not (processed / "external_cache.json").exists()


def test_backup_includes_the_extraction_archive(tree, tmp_path, monkeypatch):
    corpus.cmd_backup(types.SimpleNamespace(name="uji"))
    assert (tmp_path / "backups" / "uji" / "processed" / "extraction_cache.json").exists()


def test_fact_embedding_cache_survives_backup_and_restore(tree, tmp_path, monkeypatch):
    _, processed = tree
    (processed / "fact_embeddings.npz").write_text("cache", encoding="utf-8")
    corpus.cmd_backup(types.SimpleNamespace(name="uji"))
    assert (tmp_path / "backups" / "uji" / "processed" / "fact_embeddings.npz").exists()

    corpus.cmd_clear(types.SimpleNamespace(yes=True))
    assert not (processed / "fact_embeddings.npz").exists()
    corpus.cmd_restore(types.SimpleNamespace(name="uji", yes=True))
    assert (processed / "fact_embeddings.npz").read_text(encoding="utf-8") == "cache"


def test_external_cache_survives_backup_and_restore(tree, tmp_path, monkeypatch):
    _, processed = tree
    (processed / "external_cache.json").write_text("web", encoding="utf-8")
    corpus.cmd_backup(types.SimpleNamespace(name="uji"))
    corpus.cmd_clear(types.SimpleNamespace(yes=True))
    corpus.cmd_restore(types.SimpleNamespace(name="uji", yes=True))
    assert (processed / "external_cache.json").read_text(encoding="utf-8") == "web"


def test_external_forget_drops_one_entry_or_all(tmp_path, monkeypatch):
    from src import config
    from src.query.external import load_cache, save_cache
    path = str(tmp_path / "external_cache.json")
    monkeypatch.setattr(config, "EXTERNAL_CACHE_PATH", path)
    save_cache(path, {"MMLU": {"status": "ok"}, "Gemini": {"status": "ok"}})
    corpus.cmd_external_forget(types.SimpleNamespace(name="Gemini", all=False))
    assert list(load_cache(path)) == ["MMLU"]
    corpus.cmd_external_forget(types.SimpleNamespace(name="nope", all=False))   # unknown: nothing changes
    assert list(load_cache(path)) == ["MMLU"]
    corpus.cmd_external_forget(types.SimpleNamespace(name=None, all=True))
    assert load_cache(path) == {}


def test_acronyms_are_backed_up_and_deleted_with_the_index(tree, tmp_path, monkeypatch):
    _, processed = tree
    assert "acronyms.json" in corpus.OPTIONAL
    corpus.cmd_reset_index(types.SimpleNamespace(yes=True))
    assert not (processed / "acronyms.json").exists()


def _eval_file(tmp_path, name, text):
    path = corpus.eval_cases_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_eval_case_file_per_corpus():
    assert corpus.eval_cases_path("sycophancy").name == "eval_cases.json"
    assert corpus.eval_cases_path("cnn-klasik").name == "eval_cases_cnn-klasik.json"


def test_backup_names_the_corpus_and_stores_only_its_own_eval_cases(tree, tmp_path, monkeypatch):
    _eval_file(tmp_path, "sycophancy", "syco")          # another corpus's cases: must not leak into this backup
    corpus.cmd_backup(types.SimpleNamespace(name="cnn"))
    assert corpus.active_corpus() == "cnn"
    assert not (tmp_path / "backups" / "cnn" / "eval_cases.json").exists()

    _eval_file(tmp_path, "cnn", "cnn-cases")
    monkeypatch.setattr("builtins.input", lambda prompt: "y")   # overwrite the existing backup
    corpus.cmd_backup(types.SimpleNamespace(name="cnn"))
    assert (tmp_path / "backups" / "cnn" / "eval_cases.json").read_text(encoding="utf-8") == "cnn-cases"

    corpus.cmd_backup(types.SimpleNamespace(name="cnn2"))   # cnn's cases do not travel under another name
    assert not (tmp_path / "backups" / "cnn2" / "eval_cases.json").exists()
    assert corpus.active_corpus() == "cnn2"


def test_restore_switches_eval_cases_without_overwriting_files_in_eval(tree, tmp_path):
    _eval_file(tmp_path, "a", "a-cases")
    corpus.cmd_backup(types.SimpleNamespace(name="a"))
    corpus.cmd_backup(types.SimpleNamespace(name="b"))        # b has no eval cases
    corpus.cmd_restore(types.SimpleNamespace(name="a", yes=True))
    assert corpus.active_corpus() == "a"

    corpus.eval_cases_path("a").write_text("edited in git", encoding="utf-8")
    corpus.cmd_restore(types.SimpleNamespace(name="b", yes=True))
    assert corpus.active_corpus() == "b" and not corpus.eval_cases_path("b").exists()
    corpus.cmd_restore(types.SimpleNamespace(name="a", yes=True))
    assert corpus.eval_cases_path("a").read_text(encoding="utf-8") == "edited in git"   # not overwritten

    corpus.eval_cases_path("a").unlink()                      # missing in eval/: filled from the backup
    corpus.cmd_restore(types.SimpleNamespace(name="a", yes=True))
    assert corpus.eval_cases_path("a").read_text(encoding="utf-8") == "a-cases"


def test_clear_forgets_the_corpus_name_and_reset_index_keeps_it(tree):
    corpus._set_active_corpus("x")
    corpus.cmd_reset_index(types.SimpleNamespace(yes=True))
    assert corpus.active_corpus() == "x"
    corpus.cmd_clear(types.SimpleNamespace(yes=True))
    assert corpus.active_corpus() is None


def test_evaluate_reads_the_active_corpus_cases(tree, tmp_path):
    import pytest
    import evaluate
    with pytest.raises(SystemExit, match="belum bernama"):
        evaluate.cases_path()
    corpus._set_active_corpus("cnn")
    with pytest.raises(SystemExit, match="eval_cases_cnn.json"):
        evaluate.cases_path()
    path = _eval_file(tmp_path, "cnn", "[]")
    assert evaluate.cases_path() == str(path)


def test_clear_deletes_the_manifest(tree):
    # a stale manifest made the next engine start fail its integrity check (pentest 2026-12-16, F14)
    _, processed = tree
    corpus.cmd_clear(types.SimpleNamespace(yes=True))
    assert not (processed / "manifest.json").exists()
    assert sorted(p.name for p in processed.iterdir()) == [".gitkeep"]
