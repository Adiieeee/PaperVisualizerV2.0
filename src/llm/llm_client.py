"""
The only path to the LLM providers: an in-process LiteLLM Router (no proxy, no cache).

Slots (src/config.py, LLM_SLOTS): up to three models tried in order MAIN -> SECONDARY -> TERTIARY. Each slot
is one Router deployment named after the slot. The default ($0) chain is Gemini free tier -> Groq (optional).

When a slot moves on: only when it is EXHAUSTED or unusable (daily quota, no credit/balance, key rejected,
model not found; see `exhausted_reason`). Per-minute 429s, 5xx and timeouts are re-raised as-is and retried
on the SAME slot by tenacity in LLMService. The Router's own `fallbacks=` is deliberately not used (it
switches on every error), and the Router neither retries (num_retries=0) nor cools down: two layers of
retries would multiply requests and burn the quota.

The switch policy lives in `SlotChain`:
- query mode (default: server, CLI query, evaluate): move to the next slot automatically; an exhausted slot is
  tried again after LLM_EXHAUSTED_RETRY so a long-running server returns to MAIN after its quota resets.
- build mode (`configure_build`): a callback decides whether to move on (main.py asks the user, because the
  extraction/dedup results of two models differ); the choice is sticky for the rest of the build. Refusing
  raises BuildStoppedError, a DailyQuotaExceededError, so every existing stop-and-checkpoint path applies.
"""
import json
import logging
import os
import re
import threading
import time
from typing import Callable, List, Optional, Type

# Without this, `import litellm` downloads the model cost map from GitHub (pytest must run without network).
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from litellm import Router
from pydantic import BaseModel, ValidationError

from src.config import LLM_EXHAUSTED_RETRY, LLM_SLOTS, LLMSlot

litellm.suppress_debug_info = True
# A parameter a model does not support (e.g. `temperature` on some reasoning models) is dropped instead of
# failing the call. Parameters a provider supports are sent unchanged.
litellm.drop_params = True
# A build makes thousands of calls: the Gemini 3+ `temperature` DeprecationWarning (WARNING, every call) and
# the Router's error-body dump (ERROR, printed twice) would drown the output. The error still reaches the
# caller as an exception; slot switches are logged by the "llm" logger below.
logging.getLogger("LiteLLM").setLevel(logging.ERROR)
logging.getLogger("LiteLLM Router").setLevel(logging.CRITICAL)
log = logging.getLogger("llm")


class DailyQuotaExceededError(Exception):
    """Raised when no usable slot is left (quota/credit exhausted). Retrying is pointless."""
    pass


# An alias, not a new class: server.py and the tests already catch DailyQuotaExceededError.
LLMQuotaError = DailyQuotaExceededError


class BuildStoppedError(DailyQuotaExceededError):
    """The build was stopped instead of switching to the next slot (the user's choice, or --on-exhausted stop)."""
    pass


# Marker of a DAILY quota in a 429 message. Gemini: "GenerateRequestsPerDayPerProjectPerModel...".
# Groq: "... on requests per day (RPD)" / "tokens per day (TPD)". Anything else = a per-minute limit.
_DAILY_MARKERS = ("perday", "per day")
# Credit/balance exhausted on a paid provider (OpenAI-compatible "insufficient_quota", "insufficient balance", ...).
_CREDIT_MARKERS = ("insufficient_quota", "insufficient balance", "insufficient_balance", "insufficient credit",
                   "out of credit", "credit balance", "billing")
# A key rejected with a 400 instead of a 401 (Gemini: "API key not valid").
_AUTH_MARKERS = ("api key not valid", "invalid api key", "invalid_api_key", "incorrect api key")

_EXHAUSTED_MESSAGE = (
    "\n\n[LLM QUOTA EXHAUSTED]\n"
    "No usable LLM slot is left for this call (last: {slot} = {model}: {reason}).\n"
    "Progress has been saved. Run 'python main.py build' again once a quota resets or a slot is fixed\n"
    "(Gemini free tier resets at midnight Pacific Time / ~15:00 WIB).\n"
)


def is_daily_quota_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(m in msg for m in _DAILY_MARKERS)


def exhausted_reason(exc: BaseException) -> Optional[str]:
    """Why this error makes the slot unusable for now, or None for a transient error (retry the same slot)."""
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if isinstance(exc, litellm.RateLimitError):
        if is_daily_quota_error(exc):
            return "kuota harian habis"
        if any(m in msg for m in _CREDIT_MARKERS):
            return "kuota/kredit habis"
        return None  # per-minute limit
    if status == 402 or any(m in msg for m in _CREDIT_MARKERS):
        return "saldo/kredit habis"
    if isinstance(exc, litellm.AuthenticationError) or status == 401 or any(m in msg for m in _AUTH_MARKERS):
        return "API key ditolak"
    if isinstance(exc, litellm.PermissionDeniedError) or status == 403:
        return "akses ditolak (403)"
    if isinstance(exc, litellm.NotFoundError) or status == 404:
        return "model tidak ditemukan (404)"
    return None


# decide(stage, from_slot, to_slot, reason) -> True = move on to to_slot, False = stop the build
SwitchDecider = Callable[[Optional[str], LLMSlot, LLMSlot, str], bool]


class SlotChain:
    """Which slot answers the next call. Thread-safe (concurrent chats share one chain)."""

    def __init__(self, slots: List[LLMSlot], clock: Callable[[], float] = time.monotonic):
        self.slots = list(slots)
        self._clock = clock
        self._lock = threading.Lock()
        self._exhausted = {}          # slot name -> time it was marked exhausted
        self.mode = "query"
        self.stage: Optional[str] = None
        self._decide: Optional[SwitchDecider] = None
        self._current = 0             # build mode: index of the slot in use (sticky)
        self._stopped: Optional[str] = None
        self.successes = 0            # calls answered since the mode was set

    def configure_build(self, decide: SwitchDecider):
        with self._lock:
            self.mode, self._decide = "build", decide
            self._exhausted.clear()
            self._current, self._stopped, self.successes, self.stage = 0, None, 0, None

    def configure_query(self):
        with self._lock:
            self.mode, self._decide = "query", None
            self._exhausted.clear()
            self._current, self._stopped, self.successes, self.stage = 0, None, 0, None

    def active(self) -> LLMSlot:
        """The slot to call now. Raises DailyQuotaExceededError when none is usable."""
        with self._lock:
            if self._stopped:
                raise BuildStoppedError(self._stopped)
            if not self.slots:
                raise DailyQuotaExceededError("Tidak ada slot LLM yang dikonfigurasi (isi LLM_MAIN_MODEL + "
                                              "LLM_MAIN_API_KEY, atau GEMINI_API_KEY, di .env).")
            if self.mode == "build":
                return self.slots[self._current]
            now = self._clock()
            for slot in self.slots:
                since = self._exhausted.get(slot.name)
                if since is None or now - since >= LLM_EXHAUSTED_RETRY:
                    self._exhausted.pop(slot.name, None)
                    return slot
            last = self.slots[-1]
            raise DailyQuotaExceededError(_EXHAUSTED_MESSAGE.format(
                slot=last.name.upper(), model=last.model, reason="semua slot habis"))

    def record_success(self):
        with self._lock:
            self.successes += 1

    def mark_exhausted(self, slot: LLMSlot, reason: str):
        """`slot` cannot be used now. Moves on (asking the build's callback first) or raises."""
        with self._lock:
            if self.mode == "query":
                if slot.name not in self._exhausted:
                    self._exhausted[slot.name] = self._clock()
                    log.warning("Slot %s (%s) tidak bisa dipakai: %s.", slot.name.upper(), slot.model, reason)
                return  # active() picks the next usable slot or raises
            if self._stopped:
                raise BuildStoppedError(self._stopped)
            idx = self.slots.index(slot)
            if idx != self._current:
                return  # another caller already moved on from this slot
            if idx + 1 >= len(self.slots):
                raise DailyQuotaExceededError(_EXHAUSTED_MESSAGE.format(
                    slot=slot.name.upper(), model=slot.model, reason=reason))
            nxt = self.slots[idx + 1]
            # The lock is held while the user answers: other callers wait for the decision instead of asking too.
            go_on = self._decide(self.stage, slot, nxt, reason) if self._decide else True
            if not go_on:
                self._stopped = (f"Build dihentikan: slot {slot.name.upper()} ({slot.model}) {reason}; "
                                 f"tidak pindah ke {nxt.name.upper()} ({nxt.model}).")
                raise BuildStoppedError(self._stopped)
            log.warning("Slot %s (%s) %s; build lanjut dengan %s (%s).",
                        slot.name.upper(), slot.model, reason, nxt.name.upper(), nxt.model)
            self._current = idx + 1


def build_router(slots: Optional[List[LLMSlot]] = None) -> Router:
    slots = LLM_SLOTS if slots is None else slots
    if not slots:
        print("WARNING: tidak ada slot LLM yang dikonfigurasi (LLM_MAIN_MODEL/LLM_MAIN_API_KEY atau GEMINI_API_KEY).")
    model_list = []
    for s in slots:
        params = {"model": s.model}
        if s.api_key:
            params["api_key"] = s.api_key
        if s.api_base:
            params["api_base"] = s.api_base
        model_list.append({"model_name": s.name, "litellm_params": params})
    # A Router needs at least one deployment; with no slot every call fails in SlotChain.active() first.
    if not model_list:
        model_list = [{"model_name": "none", "litellm_params": {"model": "gemini/none"}}]
    return Router(model_list=model_list, num_retries=0, disable_cooldowns=True)


# --- Rate limit: one start slot per LLM slot -------------------------------------------------------------
# The pause is taken BEFORE a call, only as long as needed since the previous call's start on the same LLM
# slot, so nobody waits after the last call (e.g. after a chat's answer) and work done between two calls
# (retrieval) overlaps the pause. One start time per call across threads (concurrent chats).
_pace_lock = threading.Lock()
_next_start: dict = {}


def _wait_for_turn(slot: LLMSlot):
    with _pace_lock:
        now = time.monotonic()
        start = max(now, _next_start.get(slot.name, 0.0))
        _next_start[slot.name] = start + slot.min_interval
    if start > now:
        time.sleep(start - now)


def _flatten_optional(node):
    """Pydantic `Optional[X]` = anyOf[X, null] -> X + nullable (the shape google-genai sends)."""
    if isinstance(node, list):
        return [_flatten_optional(n) for n in node]
    if not isinstance(node, dict):
        return node
    node = {k: _flatten_optional(v) for k, v in node.items()}
    variants = node.get("anyOf")
    if isinstance(variants, list) and len(variants) == 2 and {"type": "null"} in variants:
        (inner,) = [v for v in variants if v != {"type": "null"}]
        if "type" in inner:
            node.pop("anyOf")
            node.pop("default", None)
            node = {**inner, **node, "nullable": True}
    return node


def _is_gemini(model: Optional[str]) -> bool:
    return model is None or model.startswith(("gemini/", "vertex_ai/"))


def response_format_for(schema: Type[BaseModel], model: Optional[str] = None) -> dict:
    """NON-strict JSON schema of a Pydantic model. LiteLLM turns a Pydantic class passed directly into
    OpenAI-style strict mode: ALL fields become required (e.g. the Optional `description` on
    Entity/Relationship) -> Gemini's output changes and the required description tokens add up.
    For Gemini, Optional is flattened to `nullable` (as close as possible to what google-genai sends, the
    shape the extraction was measured with); other providers get standard JSON Schema (anyOf null)."""
    raw = schema.model_json_schema()
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": _flatten_optional(raw) if _is_gemini(model) else raw,
            "strict": False,
        },
    }


_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.S)


def strip_json_fence(text: str) -> str:
    """Some providers wrap JSON output in a ```json ... ``` block even when asked for JSON."""
    m = _FENCE.match(text or "")
    return m.group(1) if m else text


_router: Optional[Router] = None
_chain: Optional[SlotChain] = None


def get_router() -> Router:
    global _router
    if _router is None:
        _router = build_router()
    return _router


def get_chain() -> SlotChain:
    global _chain
    if _chain is None:
        _chain = SlotChain(LLM_SLOTS)
    return _chain


def call_llm(
    messages: list[dict],
    schema: Optional[Type[BaseModel]] = None,
    temperature: float = 0.0,
    max_parse_retries: int = 0,
    router: Optional[Router] = None,
    chain: Optional[SlotChain] = None,
    validate: bool = True,
    cap_output: bool = False,
    pace: bool = True,
    **extra,
):
    """Return (result, model_name_used, slot_name_used).

    With a schema, the result is a Pydantic instance (ValueError if validation fails).
    Without one, a string ("" if the model returns no text, e.g. blocked by a safety filter).
    validate=False: the schema is still sent as response_format, but the result is raw text (a ```json fence
    removed) — used to retry/salvage part of an output that failed validation.
    cap_output=True: max_tokens = the slot's LLM_<SLOT>_MAX_TOKENS (the final answer).
    Raises DailyQuotaExceededError (= LLMQuotaError; BuildStoppedError in a build the user stopped) when no
    usable slot is left; per-minute 429s and other errors are re-raised as-is so the caller retries the same slot.
    """
    router = router or get_router()
    chain = chain or get_chain()

    last_err = None
    for attempt in range(max_parse_retries + 1):
        while True:
            slot = chain.active()
            kwargs = {"messages": messages, "temperature": temperature, **extra}
            if schema is not None:
                kwargs["response_format"] = response_format_for(schema, slot.model)
            if cap_output:
                kwargs["max_tokens"] = slot.max_tokens
            if pace:
                _wait_for_turn(slot)
            try:
                resp = router.completion(model=slot.name, **kwargs)
            except Exception as e:
                reason = exhausted_reason(e)
                if reason is None:
                    raise
                chain.mark_exhausted(slot, reason)  # moves on, or raises
                continue
            break
        chain.record_success()

        used_model = resp.model
        log.info("slot=%s model=%s usage=%s", slot.name, used_model, getattr(resp, "usage", None))

        content = resp.choices[0].message.content or ""
        if schema is not None:
            content = strip_json_fence(content)
        if schema is None or not validate:
            return content, used_model, slot.name
        try:
            return schema.model_validate(json.loads(content)), used_model, slot.name
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
            log.warning("parse gagal (percobaan %d): %s", attempt + 1, e)

    raise ValueError(f"Output tidak lolos validasi schema: {last_err}")
