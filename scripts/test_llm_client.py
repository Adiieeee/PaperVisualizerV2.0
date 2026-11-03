"""
Manual test (uses the network + quota) for src/llm/llm_client.py. NOT part of pytest
(pytest.ini: testpaths = tests). Run: PYTHONUTF8=1 python -m scripts.test_llm_client

Checks every configured LLM slot on its own (one plain call + one structured ExtractedKnowledge call, so a
model of your own, e.g. via OpenRouter or a local server, can be tried before a build), then simulates
MAIN running out (no real request to MAIN) to check the switch to the next slot.
About 2 requests per slot + 1 for the switch (if there are 2+ slots).
"""
import logging

from pydantic import BaseModel

from src.config import ExtractedKnowledge, LLM_SLOTS
# llm_client must be imported before litellm: it is what disables the cost map download from GitHub.
from src.llm.llm_client import BuildStoppedError, SlotChain, build_router, call_llm

import litellm
from litellm.integrations.custom_logger import CustomLogger

logging.basicConfig(level=logging.INFO)
for noisy in ("LiteLLM", "LiteLLM Router", "httpx"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


class DedupDecision(BaseModel):
    is_duplicate: bool
    merged_name: str | None = None


PROMPT = (
    "Apakah 'SGD' dan 'Stochastic Gradient Descent' merujuk entitas yang sama? "
    "Jawab dalam JSON dengan field is_duplicate (bool) dan merged_name (string atau null)."
)
MESSAGES = [{"role": "user", "content": PROMPT}]

EXTRACT_MESSAGES = [{"role": "user", "content": (
    "Extract entities and relationships strictly from the text below.\n"
    "<teks_paper>\nWe train ResNet-50 on ImageNet with Stochastic Gradient Descent and report "
    "Top-1 Error. Our method, proposed by Kaiming He, outperforms VGG-16.\n</teks_paper>"
)}]


class _RequestSpy(CustomLogger):
    """Record the generationConfig KEYS sent to Gemini (not the URL: the Gemini URL contains the key)."""

    def __init__(self):
        self.gen_config_keys = []

    def log_pre_api_call(self, model, messages, kwargs):
        body = (kwargs.get("additional_args") or {}).get("complete_input_dict") or {}
        gen = body.get("generationConfig") or body.get("generation_config")
        if isinstance(gen, dict):
            self.gen_config_keys.append(sorted(gen.keys()))


class _MainExhaustedRouter:
    """The real router, but MAIN fails with a DAILY quota 429 without a real request."""

    def __init__(self, real):
        self.real = real

    def completion(self, model, **kwargs):
        if model == "main":
            raise litellm.RateLimitError(
                message="429 Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                llm_provider="gemini", model="main")
        return self.real.completion(model=model, **kwargs)


def test_slot(slot, router):
    chain = SlotChain([slot])
    tag = slot.name.upper()
    print(f"\n[{tag}] {slot.model}  (api_base: {slot.api_base or '-'}, min_interval: {slot.min_interval}s, "
          f"max_tokens: {slot.max_tokens})")
    print(f"[{tag}] supports_response_schema:", litellm.supports_response_schema(model=slot.model))
    spy = _RequestSpy()
    litellm.callbacks = [spy]
    try:
        out, model, _ = call_llm(MESSAGES, schema=DedupDecision, router=router, chain=chain)
    finally:
        litellm.callbacks = []
    print(f"[{tag}] schema DedupDecision OK, model: {model}, hasil: {out}")
    if spy.gen_config_keys:
        print(f"[{tag}]   generationConfig keys yang dikirim:", spy.gen_config_keys)
    # The riskiest production schema: nested $defs, Literal enum, Optional with a default.
    out, model, _ = call_llm(EXTRACT_MESSAGES, schema=ExtractedKnowledge, router=router, chain=chain)
    print(f"[{tag}] ExtractedKnowledge OK, model: {model}, "
          f"{len(out.entities)} entity / {len(out.relationships)} relasi")
    print(f"[{tag}]  ", [(e.name, e.type) for e in out.entities])


def test_switch(router):
    if len(LLM_SLOTS) < 2:
        print("\n[switch] DILEWATI: hanya satu slot yang dikonfigurasi")
        return
    fake = _MainExhaustedRouter(router)
    # Query mode: moves on automatically (one real request to the next slot).
    out, model, slot = call_llm(MESSAGES, schema=DedupDecision, router=fake, chain=SlotChain(LLM_SLOTS))
    print(f"\n[switch] query: MAIN habis -> {slot.upper()} menjawab, model: {model}, hasil: {out}")
    # Build mode, user says stop: no request to the next slot.
    chain = SlotChain(LLM_SLOTS)
    chain.configure_build(lambda stage, old, new, reason: False)
    try:
        call_llm(MESSAGES, router=fake, chain=chain)
        print("[switch] GAGAL: build seharusnya berhenti")
    except BuildStoppedError as e:
        print(f"[switch] build + stop OK: {e}")


if __name__ == "__main__":
    if not LLM_SLOTS:
        print("Tidak ada slot LLM yang dikonfigurasi (lihat .env.example).")
        raise SystemExit(1)
    router = build_router()
    for s in LLM_SLOTS:
        try:
            test_slot(s, router)
        except Exception as e:  # one failing slot must not hide the results of the others
            print(f"[{s.name.upper()}] ERROR {type(e).__name__}: {str(e)[:500]}")
    try:
        test_switch(router)
    except Exception as e:
        print(f"[switch] ERROR {type(e).__name__}: {str(e)[:500]}")
