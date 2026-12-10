"""HTTP server: one library on one engine, started once and shared by all requests.

Endpoints:
  POST /v1/chat/completions  OpenAI-compatible; the last user message is the question. Extra request
                             fields `k` and `mode`; the response also carries `doc_ids`.
  POST /ask                  {"question", "k", "mode", "max_new_tokens"} -> {"answer", "doc_ids"}
  GET  /v1/models, /health

Requests are answered concurrently (one thread each); vLLM and SGLang batch them.
"""

from contextlib import asynccontextmanager
import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


class AskRequest(BaseModel):
    question: str
    k: int = 3
    mode: str | None = None  # default: the library's
    max_new_tokens: int | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # other OpenAI fields are accepted and ignored
    messages: list[dict]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    k: int = 3
    mode: str | None = None


def question_of(messages: list[dict]) -> str:
    """Text of the last user message (string content or a list of text parts)."""
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content") or ""
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if part.get("type") == "text")
            return content
    raise HTTPException(400, "no user message")


def create_app(lib, backend, name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        yield
        if hasattr(backend, "close"):  # on shutdown (Ctrl-C, SIGTERM): stop the engine's worker processes
            backend.close()

    app = FastAPI(title="prag-serve", lifespan=lifespan)

    def answer(question, k, mode, max_new_tokens):
        if mode not in (None, "prag", "combine"):
            raise HTTPException(400, "mode must be 'prag' or 'combine'")
        try:
            return lib.ask(backend, question, k=k, mode=mode, max_new_tokens=max_new_tokens)
        except ValueError as e:  # e.g. a mode the library's method does not support
            raise HTTPException(400, str(e))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "prag-serve"}]}

    @app.post("/ask")
    def ask(req: AskRequest):
        a = answer(req.question, req.k, req.mode, req.max_new_tokens)
        return {"answer": a.text, "doc_ids": a.doc_ids}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if req.stream:
            raise HTTPException(400, "streaming is not supported")
        a = answer(question_of(req.messages), req.k, req.mode, req.max_completion_tokens or req.max_tokens)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": a.text}, "finish_reason": "stop"}],
            "doc_ids": a.doc_ids,
        }

    return app
