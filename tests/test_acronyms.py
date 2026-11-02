"""Corpus acronyms: extraction from "Full Name (ACR)" and the resolver layer that uses them. No network, no LLM."""
import networkx as nx

from src.extraction.deduplicator import extract_acronyms_from_texts
from src.query.resolver import QueryResolver, acronym_aliases


def test_expansion_skips_function_words():
    found = extract_acronyms_from_texts(["using reinforcement learning from human feedback (RLHF) to train"])
    assert found == {"rlhf": "reinforcement learning from human feedback"}


def test_expansion_keeps_a_function_word_that_is_spelled():
    assert extract_acronyms_from_texts(["the Chain of Thought (COT)"]) == {"cot": "Chain of Thought"}


def test_expansion_without_function_words_is_unchanged():
    found = extract_acronyms_from_texts(["we use Batch Normalization (BN) and large language models (LLMs)"])
    assert found == {"bn": "Batch Normalization", "llms": "large language models"}


def test_words_that_do_not_spell_the_acronym_are_rejected():
    assert extract_acronyms_from_texts(["a method called something else (RLHF)"]) == {}


def _resolver(*nodes, acronyms):
    g = nx.Graph()
    g.add_nodes_from(nodes)
    r = QueryResolver.__new__(QueryResolver)
    r.graph, r.model_to_paper = g, {}
    r._aliases = acronym_aliases(acronyms, g.nodes())
    r._embedding_resolve = lambda q, t: "hh-rlhf"  # what layer 4 really returned for "RLHF" (sim 0.85)
    return r


RLHF = "reinforcement learning from human feedback"
ACR = {"rlhf": RLHF, "ct": "Critical Thinking", "ai": "Artificial intelligence"}


def test_aliases_need_the_full_name_as_a_node():
    assert acronym_aliases(ACR, [RLHF, "hh-rlhf"]) == {"rlhf": RLHF}


def test_alias_is_dropped_when_the_acronym_is_a_node_itself():
    assert acronym_aliases({"rlhf": RLHF}, [RLHF, "RLHF"]) == {}


def test_alias_to_an_excluded_node_is_dropped():
    assert acronym_aliases({"rlhf": RLHF}, [RLHF], excluded=frozenset({RLHF})) == {}


def test_acronym_beats_the_embedding_layer():
    r = _resolver(RLHF, "hh-rlhf", acronyms=ACR)
    assert r.resolve_entities("Apa itu RLHF?", context_query="Apa itu RLHF?") == [RLHF]
    assert r.resolve_entities("apa itu rlhf?", context_query="apa itu rlhf?") == [RLHF]


def test_a_named_node_is_not_taken_for_its_acronym_part():
    r = _resolver(RLHF, "hh-rlhf", acronyms=ACR)
    assert r.resolve_entities("dataset hh-rlhf", context_query="dataset hh-rlhf") == ["hh-rlhf"]


def test_short_acronym_in_lowercase_is_an_ordinary_word():
    r = _resolver("Critical Thinking", "Other", acronyms=ACR)
    r._embedding_resolve = lambda q, t: None
    assert r.resolve_entities("xyz ct", context_query="xyz ct") == []
    assert r.resolve_entities("xyz CT", context_query="xyz CT") == ["Critical Thinking"]


def test_acronym_counts_as_a_second_entity():
    r = _resolver(RLHF, "DPO", acronyms=ACR)
    assert set(r.resolve_entities("RLHF dan DPO", context_query="RLHF dan DPO")) == {RLHF, "DPO"}
