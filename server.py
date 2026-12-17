"""
Web server for the GraphRAG Explorer.

Serves the interactive graph visualization at  /  and answers chatbot questions at
POST /api/chat, reusing the same query pipeline as `python main.py query`.

Run:
    python server.py
It loads the graph + embeddings + LLM once, then opens http://127.0.0.1:8000 in
your browser. Requires a completed build (data/processed/graph.graphml).

Environment (all optional; see `server_settings`):
    SERVER_PORT=8000          port to listen on; the allowed Origins follow it
    SERVER_HOST=127.0.0.1     or 0.0.0.0, only inside a container whose port is published to 127.0.0.1
    SERVER_OPEN_BROWSER=1     0/off/false/no: do not open a browser tab (set in the Docker image)

Note: each chat message makes 2 LLM calls on the active LLM slot (MAIN, moving on to SECONDARY/TERTIARY
when a slot's quota is gone), so it consumes the same quota as the CLI query. With the default slots
(Gemini free tier, optional Groq) the budget stays $0 (local server, local embeddings).

Security (see "Security conventions" in CLAUDE.md): this server is for LOCAL use. Fixed Host allow-list, request guards
(size/Content-Type/Origin/rate limit/concurrency), security headers + hash-based CSP,
generic errors to the client. Do not expose it to the internet.
"""
import logging
import os
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src import config
from src.llm.llm_service import DailyQuotaExceededError, EmptyResponseError
from src.security.integrity import ArtifactIntegrityError
from src.security.guards import (
    ChatGuard,
    ConcurrencyGate,
    SecurityHeaders,
    SlidingWindowLimiter,
    build_index_csp,
)

GRAPH_PATH = "data/processed/graph.graphml"
HOST, PORT = "127.0.0.1", 8000  # defaults; SERVER_HOST / SERVER_PORT override them (server_settings)
# Bind addresses SERVER_HOST may name. 0.0.0.0 is for a container only: Docker publishes the port to the host,
# and compose.yaml publishes it to 127.0.0.1. The Host allow-list (config.ALLOWED_HOSTS) is the same either way.
BIND_HOSTS = ("127.0.0.1", "0.0.0.0")
_FALSE_WORDS = ("0", "off", "false", "no")

logger = logging.getLogger("graphrag.server")

_NOT_BUILT_HTML = "<h1>Graph not built. Run 'python main.py build' first.</h1>"

MSG_INVALID = (
    f"Pertanyaan tidak valid. Pastikan tidak kosong dan maksimal {config.MAX_CHAT_QUERY_LENGTH} karakter."
)
MSG_QUOTA = ("Kuota semua model LLM yang dikonfigurasi sudah habis. Coba lagi nanti "
             "(kuota Gemini free tier reset sekitar tengah malam waktu Pasifik).")
MSG_EMPTY = "Model tidak menghasilkan jawaban (kemungkinan diblokir filter keamanan). Coba ubah pertanyaan Anda."
MSG_ERROR = "Maaf, terjadi kesalahan saat memproses pertanyaan. Silakan coba lagi."


class ChatRequest(BaseModel):
    query: str

    @field_validator("query")
    @classmethod
    def _validate_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("empty")
        if len(v) > config.MAX_CHAT_QUERY_LENGTH:
            raise ValueError("too long")
        return v


def allowed_origins(port: int = PORT) -> list:
    return [f"http://{h}:{port}" for h in config.ALLOWED_HOSTS]


@dataclass(frozen=True)
class ServerSettings:
    host: str = HOST
    port: int = PORT
    open_browser: bool = True


def server_settings(env=None) -> ServerSettings:
    """Read SERVER_HOST / SERVER_PORT / SERVER_OPEN_BROWSER. Raises ValueError (Indonesian message) on bad values."""
    env = os.environ if env is None else env
    host = (env.get("SERVER_HOST") or HOST).strip()
    if host not in BIND_HOSTS:
        raise ValueError(f"SERVER_HOST hanya boleh {' atau '.join(BIND_HOSTS)} (didapat: {host!r}).")
    raw_port = (env.get("SERVER_PORT") or str(PORT)).strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise ValueError(f"SERVER_PORT harus angka 1-65535 (didapat: {raw_port!r}).")
    open_browser = (env.get("SERVER_OPEN_BROWSER") or "1").strip().lower() not in _FALSE_WORDS
    return ServerSettings(host=host, port=port, open_browser=open_browser)


def create_app(engine, html: str = _NOT_BUILT_HTML, *, limiter=None, gate=None, port: int = PORT) -> FastAPI:
    """
    Build the app. `engine` only needs a `.query(str) -> str`. Kept separate from main() so it can be tested
    without loading torch/the graph. `limiter`/`gate` can be injected by tests. `port` is the port the browser
    uses (the Origin it sends); with Docker the published host port must equal the container port.
    """
    # docs/redoc/openapi are disabled: the UI does not use them and they need not be visible.
    app = FastAPI(title="GraphRAG Explorer", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request, exc):
        # Fixed message (does not reflect the input) in the {"answer": ...} shape the UI understands.
        return JSONResponse(status_code=422, content={"answer": MSG_INVALID})

    @app.get("/", response_class=HTMLResponse)
    def index():
        return html

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        start = time.monotonic()
        status, body = 200, None
        try:
            body = {"answer": engine.query(req.query)}
        except DailyQuotaExceededError:
            status, body = 429, {"answer": MSG_QUOTA}
        except EmptyResponseError:
            status, body = 503, {"answer": MSG_EMPTY}
        except Exception:  # never crash the endpoint; never leak internals to the client
            logger.exception("chat failed")  # details + traceback only in the server log
            status, body = 503, {"answer": MSG_ERROR}
        # One log line per chat, WITHOUT the question/answer text (privacy).
        logger.info("chat status=%s latency_ms=%d", status, (time.monotonic() - start) * 1000)
        return JSONResponse(status_code=status, content=body)

    # Order: the one added LAST = the outermost layer. SecurityHeaders is outermost so the headers
    # are also attached to the 400/403/413/415/429 rejections from the layers inside it.
    app.add_middleware(
        ChatGuard,
        path="/api/chat",
        max_body_bytes=config.MAX_CHAT_BODY_BYTES,
        allowed_origins=allowed_origins(port),
        limiter=limiter or SlidingWindowLimiter(config.CHAT_RATE_LIMIT_MAX, config.CHAT_RATE_LIMIT_WINDOW_SECONDS),
        gate=gate or ConcurrencyGate(config.CHAT_MAX_CONCURRENT),
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(config.ALLOWED_HOSTS))  # anti DNS rebinding
    app.add_middleware(SecurityHeaders, csp_index=build_index_csp(html))
    return app


def main() -> int:
    """Start the server. Returns 1 when it cannot start (so a container exits with an error), else 0."""
    import networkx as nx
    import uvicorn

    # Root at WARNING (third-party INFO such as httpx request lines is noise); our own loggers at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("graphrag.server", "graphrag.security"):
        logging.getLogger(name).setLevel(logging.INFO)

    try:
        settings = server_settings()
    except ValueError as e:
        print(f"[Error] {e}")
        return 1
    # Configuration is validated only in the server (evaluate.py retrieval mode does not need a key).
    if not config.LLM_SLOTS:
        print("[Error] Belum ada model LLM. Salin .env.example menjadi .env lalu isi LLM_MAIN_MODEL + "
              "LLM_MAIN_API_KEY (atau GEMINI_API_KEY).")
        return 1
    print("[LLM] Slot: " + ", ".join(f"{s.name.upper()}={s.model}" for s in config.LLM_SLOTS))
    if not os.path.exists(GRAPH_PATH):
        print(f"[Error] {GRAPH_PATH} not found. Run 'python main.py build' first.")
        return 1

    # Heavy imports (torch, chromadb) are deferred to here so `import server` is fast and testable.
    from src.engine import GraphRAGEngine
    from src.graph.visualizer import GraphVisualizer

    print("Loading graph + embeddings + LLM (one-time startup)...")
    try:
        engine = GraphRAGEngine(GRAPH_PATH)
    except ArtifactIntegrityError as e:
        print(f"\n[Error] {e}")
        return 1
    html = GraphVisualizer(nx.read_graphml(GRAPH_PATH)).build_html()
    app = create_app(engine, html, port=settings.port)
    if settings.host != HOST:
        print(f"[Peringatan] SERVER_HOST={settings.host}: server menerima koneksi dari semua antarmuka jaringan. "
              "Ini hanya untuk container Docker yang port-nya dipublikasikan ke 127.0.0.1 (lihat compose.yaml), "
              "jangan dipakai langsung di laptop.")
    # The address to open is always the loopback one, also when the container listens on 0.0.0.0.
    url = f"http://{HOST}:{settings.port}"
    print(f"Ready. Serving GraphRAG Explorer at {url}  (Ctrl+C to stop)")

    if settings.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url + "/")).start()
    # server_header=False: no "server: uvicorn" header (a version banner helps nobody on a local tool).
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning", server_header=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
