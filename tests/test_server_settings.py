"""SERVER_HOST / SERVER_PORT / SERVER_OPEN_BROWSER (server_settings) and how main() wires them (no torch, no LLM)."""
import sys
import types

import networkx as nx
import pytest
from starlette.testclient import TestClient

import server
from src import config


# --- server_settings ------------------------------------------------------------------------------

def test_defaults():
    s = server.server_settings({})
    assert (s.host, s.port, s.open_browser) == ("127.0.0.1", 8000, True)


def test_empty_values_mean_defaults():
    s = server.server_settings({"SERVER_HOST": "", "SERVER_PORT": "", "SERVER_OPEN_BROWSER": ""})
    assert (s.host, s.port, s.open_browser) == ("127.0.0.1", 8000, True)


def test_overrides():
    s = server.server_settings({"SERVER_HOST": " 0.0.0.0 ", "SERVER_PORT": " 8010 ", "SERVER_OPEN_BROWSER": "0"})
    assert (s.host, s.port, s.open_browser) == ("0.0.0.0", 8010, False)


@pytest.mark.parametrize("word", ["0", "off", "OFF", "false", "no"])
def test_open_browser_false_words(word):
    assert server.server_settings({"SERVER_OPEN_BROWSER": word}).open_browser is False


@pytest.mark.parametrize("word", ["1", "on", "yes", "true"])
def test_open_browser_true_words(word):
    assert server.server_settings({"SERVER_OPEN_BROWSER": word}).open_browser is True


@pytest.mark.parametrize("port", ["0", "65536", "-1", "abc", "80.5", "8000x"])
def test_bad_port_rejected(port):
    with pytest.raises(ValueError, match="SERVER_PORT"):
        server.server_settings({"SERVER_PORT": port})


@pytest.mark.parametrize("port", ["1", "65535"])
def test_port_bounds_accepted(port):
    assert server.server_settings({"SERVER_PORT": port}).port == int(port)


@pytest.mark.parametrize("host", ["localhost", "192.168.1.5", "::", "::1", "example.com", "127.0.0.2"])
def test_other_bind_hosts_rejected(host):
    with pytest.raises(ValueError, match="SERVER_HOST"):
        server.server_settings({"SERVER_HOST": host})


def test_host_allow_list_unchanged():
    # Binding to 0.0.0.0 must not widen the Host header allow-list (anti DNS rebinding).
    assert config.ALLOWED_HOSTS == ("127.0.0.1", "localhost")


# --- create_app: Origin follows the port -----------------------------------------------------------

class _Engine:
    def query(self, q):
        return "ok"


def _chat(app, origin, base="http://127.0.0.1:8010", host=None):
    headers = {"Content-Type": "application/json", "Origin": origin}
    if host:
        headers["Host"] = host
    return TestClient(app, base_url=base).post("/api/chat", content='{"query": "halo"}', headers=headers)


def test_origin_follows_port():
    app = server.create_app(_Engine(), "<html></html>", port=8010)
    assert _chat(app, "http://127.0.0.1:8010").status_code == 200
    assert _chat(app, "http://localhost:8010").status_code == 200
    assert _chat(app, "http://127.0.0.1:8000").status_code == 403
    assert _chat(app, "http://127.0.0.1:8010", host="evil.example:8010").status_code == 400


def test_default_port_origin_unchanged():
    app = server.create_app(_Engine(), "<html></html>")
    assert _chat(app, "http://127.0.0.1:8000", base="http://127.0.0.1:8000").status_code == 200
    assert _chat(app, "http://127.0.0.1:8010", base="http://127.0.0.1:8000").status_code == 403


# --- main(): exit codes and wiring -----------------------------------------------------------------

class _Slot:
    name, model = "main", "gemini/test"


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Run main() with a fake engine/visualizer, a tiny graph and a captured uvicorn.run / browser timer."""
    graph = tmp_path / "graph.graphml"
    g = nx.Graph()
    g.add_node("A", type="Method")
    nx.write_graphml(g, graph)
    monkeypatch.setattr(server, "GRAPH_PATH", str(graph))
    monkeypatch.setattr(config, "LLM_SLOTS", [_Slot()])

    engine_mod = types.ModuleType("src.engine")
    engine_mod.GraphRAGEngine = lambda path: _Engine()
    vis_mod = types.ModuleType("src.graph.visualizer")
    vis_mod.GraphVisualizer = lambda graph: types.SimpleNamespace(build_html=lambda: "<html></html>")
    monkeypatch.setitem(sys.modules, "src.engine", engine_mod)
    monkeypatch.setitem(sys.modules, "src.graph.visualizer", vis_mod)

    calls = {"run": [], "timers": []}

    def fake_run(app, **kw):
        calls["run"].append((app, kw))

    class FakeTimer:
        def __init__(self, delay, fn):
            calls["timers"].append(fn)

        def start(self):
            pass

    import uvicorn
    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(server.threading, "Timer", FakeTimer)
    for k in ("SERVER_HOST", "SERVER_PORT", "SERVER_OPEN_BROWSER"):
        monkeypatch.delenv(k, raising=False)
    return calls


def test_main_defaults(started, capsys):
    assert server.main() == 0
    (app, kw), = started["run"]
    assert (kw["host"], kw["port"], kw["server_header"]) == ("127.0.0.1", 8000, False)
    assert len(started["timers"]) == 1
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8000" in out and "Peringatan" not in out


def test_main_container_settings(started, monkeypatch, capsys):
    monkeypatch.setenv("SERVER_HOST", "0.0.0.0")
    monkeypatch.setenv("SERVER_PORT", "8010")
    monkeypatch.setenv("SERVER_OPEN_BROWSER", "0")
    assert server.main() == 0
    (app, kw), = started["run"]
    assert (kw["host"], kw["port"]) == ("0.0.0.0", 8010)
    assert started["timers"] == []
    out = capsys.readouterr().out
    assert "Peringatan" in out and "0.0.0.0" in out
    assert "http://127.0.0.1:8010" in out  # the printed URL is the loopback one
    assert _chat(app, "http://127.0.0.1:8010").status_code == 200
    assert _chat(app, "http://127.0.0.1:8000").status_code == 403


def test_main_bad_setting_exits_1(started, monkeypatch, capsys):
    monkeypatch.setenv("SERVER_PORT", "abc")
    assert server.main() == 1
    assert started["run"] == []
    assert "SERVER_PORT" in capsys.readouterr().out


def test_main_no_llm_exits_1(started, monkeypatch):
    monkeypatch.setattr(config, "LLM_SLOTS", [])
    assert server.main() == 1
    assert started["run"] == []


def test_main_no_graph_exits_1(started, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "GRAPH_PATH", str(tmp_path / "missing.graphml"))
    assert server.main() == 1
    assert started["run"] == []


def test_main_integrity_error_exits_1(started, monkeypatch):
    def broken(path):
        raise server.ArtifactIntegrityError("manifest tidak cocok")
    sys.modules["src.engine"].GraphRAGEngine = broken
    assert server.main() == 1
    assert started["run"] == []
