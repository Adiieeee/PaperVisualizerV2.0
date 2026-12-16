"""Choosing the embedding device (without loading the model, without network)."""
import types

import pytest

from src.llm import embedding as E


@pytest.fixture
def fake_torch(monkeypatch):
    def install(cuda_available):
        mod = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda_available))
        monkeypatch.setitem(__import__("sys").modules, "torch", mod)
    return install


@pytest.mark.parametrize("cuda, expected", [(True, "cuda"), (False, "cpu")])
def test_auto_uses_gpu_only_when_available(fake_torch, cuda, expected):
    fake_torch(cuda)
    assert E.resolve_device("auto") == expected


@pytest.mark.parametrize("setting, expected", [("cpu", "cpu"), ("CUDA", "cuda"), (" cpu ", "cpu")])
def test_explicit_setting_is_respected(fake_torch, setting, expected):
    fake_torch(True)  # a GPU exists, but the explicit choice wins
    assert E.resolve_device(setting) == expected


def test_empty_setting_means_auto(fake_torch):
    fake_torch(False)
    assert E.resolve_device("") == "cpu"


# --- loading from the local cache first (pentest 2026-12-16, F4) ----------------------------------

class _FakeST:
    calls = []
    cached = True

    def __init__(self, name, device=None, revision=None, local_files_only=False):
        type(self).calls.append({"name": name, "device": device, "revision": revision,
                                 "local_files_only": local_files_only})
        if local_files_only and not type(self).cached:
            raise OSError("not in the local cache")  # like huggingface_hub's LocalEntryNotFoundError


@pytest.fixture
def fake_st(monkeypatch):
    _FakeST.calls = []
    monkeypatch.setattr(E, "SentenceTransformer", _FakeST)
    return _FakeST


def test_cached_model_loads_without_contacting_the_hub(fake_st):
    fake_st.cached = True
    E.load_model("cpu")
    assert fake_st.calls == [{"name": E.EMBEDDING_MODEL_NAME, "device": "cpu",
                              "revision": E.EMBEDDING_MODEL_REVISION, "local_files_only": True}]


def test_missing_model_is_downloaded_at_the_pinned_revision(fake_st):
    fake_st.cached = False
    E.load_model("cuda")
    assert [c["local_files_only"] for c in fake_st.calls] == [True, False]
    assert {c["revision"] for c in fake_st.calls} == {E.EMBEDDING_MODEL_REVISION}


def test_loading_disables_the_hub_safetensors_conversion_thread(fake_st, monkeypatch):
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    fake_st.cached = True
    E.load_model("cpu")
    assert __import__("os").environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"
