"""A stand-in for a model server, so the whole application can run without one.

THIS IS NOT A LANGUAGE MODEL. Nothing it returns says anything about either
retrieval method:

* extraction requests are answered from the hand-written reference graph;
* answer requests get a banner followed by the start of the retrieved context;
* embeddings are hashed character trigrams.

The application recognises the ``test-fixture`` model name and labels every
status and benchmark result produced this way.

Usage, from the repository root with backend/requirements.txt installed:

    python scripts/fixture_model_server.py --port 8766

Then start the backend with:

    LLM_BASE_URL=http://127.0.0.1:8766/v1
    LLM_MODEL=test-fixture-model
    LLM_EXTRACTION_MODEL=test-fixture-model
    EMBEDDING_MODEL=test-fixture-embedding      (or EMBEDDING_PROVIDER=local)

Failures can be injected while it runs, to exercise error handling:

    POST /__control {"mode": "down"}                    every request gets 503
    POST /__control {"mode": "empty", "match": "R-17"}  empty answers if matched
    POST /__control {"mode": "garbage"}                 replies that are not JSON
    POST /__control {"mode": "ok", "delay": 2}          slow but working
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "backend"), str(HERE)]

CHAT_MODEL = "test-fixture-model"
EMBEDDING_MODEL = "test-fixture-embedding"
BANNER = "[TEST FIXTURE - not a language model]"
MODES = ("ok", "down", "empty", "garbage")
EMBEDDING_DIM = 64
OUTAGE = {"error": {"message": "fixture: injected outage"}}


def embed(text: str) -> List[float]:
    """Hashed character trigrams: deterministic, with some lexical overlap."""
    vector = [0.0] * EMBEDDING_DIM
    lowered = (text or "").lower()
    for i in range(max(len(lowered) - 2, 0)):
        digest = hashlib.sha256(lowered[i : i + 3].encode("utf-8")).digest()
        vector[digest[0] % EMBEDDING_DIM] += 1.0
    if not any(vector):
        vector[0] = 1.0
    return vector


class FixtureState:
    """Behaviour switches and a record of what was asked."""

    def __init__(self, documents_dir: Optional[Path] = None) -> None:
        self.lock = threading.Lock()
        self.mode = "ok"
        self.match = ""
        self.delay = 0.0
        self.calls = {"chat": 0, "extraction": 0, "embeddings": 0}
        self._documents_dir = documents_dir
        self._extractions: Optional[Dict[str, Any]] = None

    def control(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            mode = body.get("mode", self.mode)
            if mode not in MODES:
                raise ValueError(f"mode must be one of {', '.join(MODES)}")
            self.mode = mode
            self.match = str(body.get("match", ""))
            self.delay = max(0.0, float(body.get("delay", 0.0)))
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "match": self.match,
            "delay": self.delay,
            "calls": dict(self.calls),
        }

    def count(self, kind: str) -> None:
        with self.lock:
            self.calls[kind] += 1

    def extraction(self, doc_id: str) -> Dict[str, Any]:
        with self.lock:
            if self._extractions is None:
                self._extractions = _reference_payloads(self._documents_dir)
        return self._extractions.get(doc_id, {"entities": [], "relationships": []})


def _reference_payloads(documents_dir: Optional[Path]) -> Dict[str, Any]:
    from app.dataset.corpus import read_corpus
    from reference_graph import extraction_for

    payloads = {}
    for doc in read_corpus(documents_dir):
        found = extraction_for(doc)
        payloads[doc.doc_id] = {
            "entities": [
                {"id": e.id, "name": e.name, "type": e.type,
                 "attributes": {}, "evidence": ""}
                for e in found.entities
            ],
            "relationships": [
                {"source": r.source, "target": r.target, "type": r.type, "evidence": ""}
                for r in found.relationships
            ],
        }
    return payloads


def answer_for(prompt: str) -> str:
    context = prompt.split("Context:\n\n", 1)[-1].rsplit("\n\nQuestion:", 1)[0]
    return f"{BANNER}\nThe retrieved context begins:\n\n{context[:1500]}"


def make_handler(state: FixtureState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "fixture-model-server"

        def log_message(self, *_: Any) -> None:  # keep test output readable
            pass

        def _send(self, status: int, body: Any, raw: Optional[bytes] = None) -> None:
            data = raw if raw is not None else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def _fault(self, prompt: str) -> bool:
            """Apply an injected failure. True when the request has been answered."""
            if state.delay:
                time.sleep(state.delay)
            if state.mode == "ok" or (state.match and state.match not in prompt):
                return False
            if state.mode == "down":
                self._send(503, OUTAGE)
            elif state.mode == "garbage":
                self._send(200, None, raw=b"<html>fixture: not JSON</html>")
            else:  # empty
                self._send(200, _completion(""))
            return True

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/__control":
                return self._send(200, state.snapshot())
            if self.path.rstrip("/").endswith("/models"):
                if state.mode == "down":
                    return self._send(503, OUTAGE)
                models = [{"id": CHAT_MODEL}, {"id": EMBEDDING_MODEL}]
                return self._send(200, {"object": "list", "data": models})
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._body()
                if self.path == "/__control":
                    return self._send(200, state.control(body))
                if self.path.endswith("/chat/completions"):
                    return self._chat(body)
                if self.path.endswith("/embeddings"):
                    return self._embeddings(body)
            except (ValueError, TypeError, KeyError) as exc:
                return self._send(400, {"error": {"message": str(exc)}})
            self._send(404, {"error": {"message": "not found"}})

        def _chat(self, body: Dict[str, Any]) -> None:
            prompt = body["messages"][-1]["content"]
            found = re.search(r"^DOCUMENT ID: (\S+)$", prompt, re.MULTILINE)
            state.count("extraction" if found else "chat")
            if self._fault(prompt):
                return
            if found:
                extraction = state.extraction(found.group(1))
                return self._send(200, _completion(json.dumps(extraction)))
            self._send(200, _completion(answer_for(prompt)))

        def _embeddings(self, body: Dict[str, Any]) -> None:
            texts = body["input"]
            if not isinstance(texts, list):
                texts = [texts]
            state.count("embeddings")
            matched = not state.match or any(state.match in text for text in texts)
            if state.mode == "down" and matched:
                return self._send(503, OUTAGE)
            data = [
                {"object": "embedding", "index": i, "embedding": embed(text)}
                for i, text in enumerate(texts)
            ]
            self._send(200, {"object": "list", "model": EMBEDDING_MODEL, "data": data})

    return Handler


def _completion(content: str) -> Dict[str, Any]:
    return {
        "id": "fixture",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": CHAT_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def serve(port: int, documents_dir: Optional[Path] = None) -> ThreadingHTTPServer:
    """A ready-to-run server on 127.0.0.1. Port 0 picks a free port."""
    state = FixtureState(documents_dir)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    server.daemon_threads = True
    server.fixture = state  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--documents", type=Path, default=None, help="corpus folder")
    args = parser.parse_args()
    server = serve(args.port, args.documents)
    print(f"{BANNER} listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
