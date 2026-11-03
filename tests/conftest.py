"""
Test configuration. All tests run WITHOUT network and WITHOUT LLM quota (the LLM is mocked).
Run: python -m pytest tests -q
"""
import os

# Fake key: just enough for `src.config` to be importable. `load_dotenv()` does not override existing env vars,
# so the real key in .env is never used by the tests.
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
os.environ["GROQ_API_KEY"] = ""  # an empty string also stops load_dotenv from loading the real Groq key
# The same for the slot variables: the tests run on the legacy mapping (fake Gemini key -> MAIN), never on
# the slots of the developer's own .env.
for _slot in ("MAIN", "SECONDARY", "TERTIARY"):
    for _field in ("MODEL", "API_KEY", "API_BASE", "MIN_INTERVAL", "MAX_TOKENS"):
        os.environ[f"LLM_{_slot}_{_field}"] = ""
# Must be set before `import litellm` anywhere; without it litellm downloads the cost map from GitHub.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
