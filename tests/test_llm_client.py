"""llm_client: slot configuration, exhaustion classification, slot switching (query and build mode), parsing.
No network/quota (the router is faked)."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.llm import llm_client as lc  # before litellm: this module is what disables the cost map download
from src.config import LLMSlot, load_llm_slots

litellm = lc.litellm
ROOT = Path(__file__).resolve().parent.parent

MAIN = LLMSlot("main", "gemini/gemini-flash-lite-latest", api_key="k")
SECOND = LLMSlot("secondary", "groq/openai/gpt-oss-120b", api_key="g")
THIRD = LLMSlot("tertiary", "openai/local-model", api_base="http://localhost:11434/v1")
MODELS = {"main": "gemini-flash-lite-latest", "secondary": "openai/gpt-oss-120b", "tertiary": "local-model"}


class _Decision(BaseModel):
    is_duplicate: bool
    merged_name: str


class _FakeRouter:
    """`errors[slot]` = the error that slot raises (an exception, or a list consumed one per call)."""

    def __init__(self, content=None, errors=None):
        self.content, self.errors, self.calls = content, dict(errors or {}), []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        err = self.errors.get(kwargs["model"])
        if isinstance(err, list):
            err = err.pop(0) if err else None
        if err:
            raise err
        msg = types.SimpleNamespace(content=self.content)
        return types.SimpleNamespace(model=MODELS[kwargs["model"]], choices=[types.SimpleNamespace(message=msg)])

    def slots(self):
        return [c["model"] for c in self.calls]


def _call(router, chain, **kw):
    return lc.call_llm(MSGS, router=router, chain=chain, pace=False, **kw)


def _rate_limit(msg):
    return litellm.RateLimitError(message=msg, llm_provider="gemini", model="x")


MSGS = [{"role": "user", "content": "q"}]
GEMINI_DAILY = "429 Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
GEMINI_MINUTE = "429 Quota exceeded for metric: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
GROQ_DAILY = "Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000"
GROQ_MINUTE = "Rate limit reached on requests per minute (RPM): Limit 30"
OK_JSON = '{"is_duplicate": true, "merged_name": "SGD"}'


_NO_NETWORK_PROBE = """
import socket
attempts, orig = [], socket.socket.connect
def guarded(self, addr, *a):
    if isinstance(addr, tuple) and addr[0] in ("127.0.0.1", "::1"):
        return orig(self, addr, *a)
    attempts.append(addr)
    raise OSError("network blocked")
socket.socket.connect = guarded
import src.llm.llm_client as lc
from src.config import LLMSlot
lc.build_router([LLMSlot("main", "gemini/x", api_key="k"), LLMSlot("secondary", "groq/openai/gpt-oss-20b", api_key="g")])
print(len(attempts))
"""


def test_import_and_router_make_no_network_calls():
    # Subprocess without the env from conftest: proves llm_client itself disables the download.
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"}
    out = subprocess.run([sys.executable, "-c", _NO_NETWORK_PROBE], env=env, cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "0"


# --- Slot configuration (src/config.py) ---

def test_legacy_env_maps_gemini_to_main_and_groq_to_secondary():
    slots = load_llm_slots({"GEMINI_API_KEY": "k", "GROQ_API_KEY": "g", "GROQ_MODEL": "groq/openai/gpt-oss-120b"})
    assert [(s.name, s.model, s.api_key) for s in slots] == [
        ("main", "gemini/gemini-flash-lite-latest", "k"), ("secondary", "groq/openai/gpt-oss-120b", "g")]


def test_legacy_env_without_groq_model_has_no_secondary():
    assert [s.name for s in load_llm_slots({"GEMINI_API_KEY": "k", "GROQ_API_KEY": "g"})] == ["main"]


def test_slot_env_overrides_legacy_and_reads_options():
    slots = load_llm_slots({
        "GEMINI_API_KEY": "old",
        "LLM_MAIN_MODEL": "openrouter/z-ai/glm", "LLM_MAIN_API_KEY": "or", "LLM_MAIN_MIN_INTERVAL": "0",
        "LLM_MAIN_MAX_TOKENS": "8192",
        "LLM_TERTIARY_MODEL": "openai/local", "LLM_TERTIARY_API_BASE": "http://localhost:11434/v1",
    })
    assert [s.name for s in slots] == ["main", "tertiary"]  # an empty SECONDARY is skipped
    main, local = slots
    assert (main.model, main.api_key, main.min_interval, main.max_tokens) == ("openrouter/z-ai/glm", "or", 0.0, 8192)
    assert local.api_key is None and local.api_base == "http://localhost:11434/v1"  # a local server needs no key


def test_slot_without_key_or_base_is_skipped():
    assert load_llm_slots({"LLM_MAIN_MODEL": "openai/x", "LLM_SECONDARY_MODEL": "groq/y",
                           "LLM_SECONDARY_API_KEY": "g"})[0].name == "secondary"


def test_bad_number_falls_back_to_default():
    (s,) = load_llm_slots({"LLM_MAIN_MODEL": "openai/x", "LLM_MAIN_API_KEY": "k", "LLM_MAIN_MIN_INTERVAL": "abc"})
    assert s.min_interval == lc.LLMSlot.__dataclass_fields__["min_interval"].default


# --- Exhaustion classification ---

@pytest.mark.parametrize("exc", [
    _rate_limit(GEMINI_DAILY),
    _rate_limit("Rate limit reached for model `openai/gpt-oss-120b` on requests per day (RPD): Limit 1000"),
    _rate_limit(GROQ_DAILY),
    _rate_limit("You exceeded your current quota: insufficient_quota"),
    litellm.AuthenticationError(message="401 invalid key", llm_provider="openai", model="x"),
    litellm.BadRequestError(message="400 API key not valid. Please pass a valid API key.", llm_provider="gemini", model="x"),
    litellm.PermissionDeniedError(message="403", llm_provider="openai", model="x",
                                  response=__import__("httpx").Response(403, request=__import__("httpx").Request("POST", "http://x"))),
    litellm.NotFoundError(message="404 model not found", llm_provider="openai", model="x"),
    litellm.APIError(status_code=402, message="Insufficient balance", llm_provider="openai", model="x"),
])
def test_exhausted_errors(exc):
    assert lc.exhausted_reason(exc)


@pytest.mark.parametrize("exc", [
    _rate_limit(GEMINI_MINUTE),
    _rate_limit(GROQ_MINUTE),
    litellm.ServiceUnavailableError(message="503 model overloaded", llm_provider="gemini", model="x"),
    litellm.InternalServerError(message="500 internal", llm_provider="gemini", model="x"),
    litellm.Timeout(message="timeout", llm_provider="gemini", model="x"),
])
def test_transient_errors_are_not_exhausted(exc):
    assert lc.exhausted_reason(exc) is None


def test_daily_markers():
    assert lc.is_daily_quota_error(_rate_limit(GEMINI_DAILY))
    assert not lc.is_daily_quota_error(_rate_limit(GEMINI_MINUTE))
    assert lc.LLMQuotaError is lc.DailyQuotaExceededError
    assert issubclass(lc.BuildStoppedError, lc.DailyQuotaExceededError)


# --- Query mode: switch automatically ---

def test_query_mode_moves_to_next_slot_on_exhaustion():
    r = _FakeRouter(content=OK_JSON, errors={"main": _rate_limit(GEMINI_DAILY)})
    chain = lc.SlotChain([MAIN, SECOND])
    out, model, slot = _call(r, chain, schema=_Decision)
    assert out.merged_name == "SGD" and (model, slot) == ("openai/gpt-oss-120b", "secondary")
    assert r.slots() == ["main", "secondary"]
    # sticky: the next call goes straight to SECONDARY, no wasted request on MAIN
    _call(r, chain)
    assert r.slots() == ["main", "secondary", "secondary"]


def test_query_mode_retries_exhausted_slot_after_ttl():
    now = [0.0]
    r = _FakeRouter(content="ok", errors={"main": [_rate_limit(GEMINI_DAILY)]})
    chain = lc.SlotChain([MAIN, SECOND], clock=lambda: now[0])
    _call(r, chain)
    now[0] += lc.LLM_EXHAUSTED_RETRY
    _, _, slot = _call(r, chain)
    assert slot == "main" and r.slots() == ["main", "secondary", "main"]


@pytest.mark.parametrize("exc", [
    _rate_limit(GEMINI_MINUTE),
    litellm.ServiceUnavailableError(message="503 model overloaded", llm_provider="gemini", model="x"),
    litellm.Timeout(message="timeout", llm_provider="gemini", model="x"),
])
def test_transient_errors_stay_on_the_same_slot(exc):
    # Re-raised as-is -> tenacity in LLMService retries the same slot with a delay.
    r = _FakeRouter(content=OK_JSON, errors={"main": exc})
    with pytest.raises(type(exc)):
        _call(r, lc.SlotChain([MAIN, SECOND]))
    assert r.slots() == ["main"]


def test_all_slots_exhausted_raises_quota_error():
    r = _FakeRouter(errors={"main": _rate_limit(GEMINI_DAILY), "secondary": _rate_limit(GROQ_DAILY)})
    with pytest.raises(lc.DailyQuotaExceededError):
        _call(r, lc.SlotChain([MAIN, SECOND]))
    assert r.slots() == ["main", "secondary"]


def test_single_slot_exhausted_raises_quota_error():
    r = _FakeRouter(errors={"main": _rate_limit(GEMINI_DAILY)})
    with pytest.raises(lc.DailyQuotaExceededError):
        _call(r, lc.SlotChain([MAIN]))


def test_no_slot_configured_raises_quota_error():
    with pytest.raises(lc.DailyQuotaExceededError):
        _call(_FakeRouter(content="x"), lc.SlotChain([]))


def test_per_minute_limit_on_the_next_slot_is_reraised_for_retry():
    r = _FakeRouter(errors={"main": _rate_limit(GEMINI_DAILY), "secondary": _rate_limit(GROQ_MINUTE)})
    with pytest.raises(litellm.RateLimitError) as ei:
        _call(r, lc.SlotChain([MAIN, SECOND]))
    assert not isinstance(ei.value, lc.DailyQuotaExceededError)


# --- Build mode: the callback decides ---

def _build_chain(slots, answers):
    asked = []

    def decide(stage, old, new, reason):
        asked.append((stage, old.name, new.name, reason))
        return answers.pop(0)

    chain = lc.SlotChain(slots)
    chain.configure_build(decide)
    return chain, asked


def test_build_continue_switches_and_is_sticky():
    r = _FakeRouter(content="ok", errors={"main": _rate_limit(GEMINI_DAILY)})
    chain, asked = _build_chain([MAIN, SECOND], [True])
    chain.stage = "ekstraksi"
    assert _call(r, chain)[2] == "secondary"
    assert asked == [("ekstraksi", "main", "secondary", "kuota harian habis")]
    r.errors.clear()  # MAIN would work again, but a build never goes back
    assert _call(r, chain)[2] == "secondary" and len(asked) == 1


def test_build_stop_raises_build_stopped_and_stays_stopped():
    r = _FakeRouter(content="ok", errors={"main": _rate_limit(GEMINI_DAILY)})
    chain, asked = _build_chain([MAIN, SECOND], [False])
    with pytest.raises(lc.BuildStoppedError):
        _call(r, chain)
    with pytest.raises(lc.BuildStoppedError):  # no further request once stopped
        _call(r, chain)
    assert r.slots() == ["main"] and len(asked) == 1


def test_build_asks_again_when_the_second_slot_runs_out():
    r = _FakeRouter(content="ok", errors={"main": _rate_limit(GEMINI_DAILY),
                                          "secondary": [None, _rate_limit(GROQ_DAILY)]})
    chain, asked = _build_chain([MAIN, SECOND, THIRD], [True, True])
    assert _call(r, chain)[2] == "secondary"
    assert _call(r, chain)[2] == "tertiary"
    assert [(a[1], a[2]) for a in asked] == [("main", "secondary"), ("secondary", "tertiary")]


def test_build_last_slot_exhausted_raises_quota_error_without_asking():
    r = _FakeRouter(errors={"main": _rate_limit(GEMINI_DAILY)})
    chain, asked = _build_chain([MAIN], [])
    with pytest.raises(lc.DailyQuotaExceededError) as ei:
        _call(r, chain)
    assert not isinstance(ei.value, lc.BuildStoppedError) and asked == []


def test_configure_query_resets_build_state():
    r = _FakeRouter(content="ok", errors={"main": [_rate_limit(GEMINI_DAILY)]})
    chain, _ = _build_chain([MAIN, SECOND], [False])
    with pytest.raises(lc.BuildStoppedError):
        _call(r, chain)
    chain.configure_query()
    assert _call(r, chain)[2] == "main"


# --- Request shape and parsing ---

def test_schema_result_model_and_slot():
    r = _FakeRouter(content=OK_JSON)
    out, model, slot = _call(r, lc.SlotChain([MAIN]), schema=_Decision)
    assert out == _Decision(is_duplicate=True, merged_name="SGD")
    assert (model, slot) == ("gemini-flash-lite-latest", "main")
    assert r.calls[0]["model"] == "main"
    assert r.calls[0]["response_format"] == lc.response_format_for(_Decision, MAIN.model)


def test_schema_follows_the_answering_slot():
    r = _FakeRouter(content=OK_JSON, errors={"main": _rate_limit(GEMINI_DAILY)})
    _call(r, lc.SlotChain([MAIN, SECOND]), schema=_Decision)
    assert r.calls[1]["response_format"] == lc.response_format_for(_Decision, SECOND.model)


def test_cap_output_uses_the_slot_max_tokens():
    r = _FakeRouter(content="x")
    _call(r, lc.SlotChain([LLMSlot("main", "openai/x", api_key="k", max_tokens=9000)]), cap_output=True)
    assert r.calls[0]["max_tokens"] == 9000
    _call(r, lc.SlotChain([MAIN]))
    assert "max_tokens" not in r.calls[1]


def test_validate_false_returns_raw_text_but_still_sends_schema():
    r = _FakeRouter(content='{"is_duplicate": "bukan bool"')  # invalid AND truncated
    out, model, _ = _call(r, lc.SlotChain([MAIN]), schema=_Decision, validate=False)
    assert out == '{"is_duplicate": "bukan bool"' and model == "gemini-flash-lite-latest"
    assert "response_format" in r.calls[0]


@pytest.mark.parametrize("wrapped", [
    "```json\n" + OK_JSON + "\n```",
    "```\n" + OK_JSON + "\n```",
    "  ```JSON\n" + OK_JSON + "```  ",
])
def test_json_fence_is_stripped(wrapped):
    out, _, _ = _call(_FakeRouter(content=wrapped), lc.SlotChain([MAIN]), schema=_Decision)
    assert out.merged_name == "SGD"
    raw, _, _ = _call(_FakeRouter(content=wrapped), lc.SlotChain([MAIN]), schema=_Decision, validate=False)
    assert raw == OK_JSON


def test_plain_text_is_not_stripped():
    text = "```python\nprint(1)\n```"
    assert _call(_FakeRouter(content=text), lc.SlotChain([MAIN]))[0] == text


def test_parse_failure_is_not_retried_by_default():
    r = _FakeRouter(content="bukan json")
    with pytest.raises(ValueError):
        _call(r, lc.SlotChain([MAIN]), schema=_Decision)
    assert len(r.calls) == 1  # every retry = a request + quota


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_text_returns_empty_string(empty):
    out, _, _ = _call(_FakeRouter(content=empty), lc.SlotChain([MAIN]))
    assert out == ""


def test_non_gemini_schema_is_standard_json_schema():
    fmt = lc.response_format_for(_Opt, "groq/openai/gpt-oss-120b")
    desc = fmt["json_schema"]["schema"]["properties"]["description"]
    assert "anyOf" in desc and "nullable" not in json.dumps(fmt)
    assert fmt["json_schema"]["strict"] is False


class _Opt(BaseModel):
    name: str
    description: str | None = None


def test_gemini_schema_keeps_optional_fields_optional():
    # Measured regression: a raw Pydantic class -> LiteLLM strict -> `description` becomes required and
    # Gemini names entities differently from the old google-genai path ("MedQuad dataset" -> "MedQuad").
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
    from src.config import ExtractedKnowledge
    cfg = VertexGeminiConfig().map_openai_params(
        non_default_params={"response_format": lc.response_format_for(ExtractedKnowledge, MAIN.model)},
        optional_params={}, model="gemini-flash-lite-latest", drop_params=False)
    props = cfg["response_schema"]["properties"]
    assert props["entities"]["items"]["required"] == ["name", "type"]
    assert props["relationships"]["items"]["required"] == ["source_entity", "target_entity", "relation_type"]
    assert "$ref" not in json.dumps(cfg["response_schema"])  # $defs are unpacked for Gemini
    # Optional is sent like google-genai: a nullable string, not anyOf
    desc = props["entities"]["items"]["properties"]["description"]
    assert desc["type"] == "string" and desc["nullable"] is True and "anyOf" not in desc


# --- Router configuration ---

def test_router_has_one_deployment_per_slot_and_no_automatic_fallbacks():
    # The Router's automatic fallback would switch on EVERY error; there must be none.
    r = lc.build_router([MAIN, SECOND, THIRD])
    assert sorted(r.get_model_names()) == ["main", "secondary", "tertiary"]
    assert not r.fallbacks
    assert r.num_retries == 0
    assert r.disable_cooldowns is True
    local = next(d for d in r.model_list if d["model_name"] == "tertiary")["litellm_params"]
    assert local["api_base"] == "http://localhost:11434/v1"


def test_router_without_slots_still_builds():
    assert lc.build_router([]).get_model_names() == ["none"]
