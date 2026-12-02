"""The two structured-output backends, instrumented.

``constrained``
    One request to Ollama's chat endpoint with ``format=<JSON schema>``, which
    makes the server constrain decoding to the schema. This is exactly the call
    that ``outlines`` 1.2.12 issues in ``outlines.models.ollama.Ollama.generate``
    (``client.chat(..., format=json_schema)`` and return ``message.content``);
    it is made directly so that the server's token counts and durations are
    available. No retries: a response that fails validation is a failure.

``instructor``
    ``instructor.from_provider("ollama/<model>", mode=JSON)``, which talks to
    Ollama's OpenAI-compatible endpoint in JSON mode (valid JSON, schema not
    enforced by the server; instructor adds the schema to the prompt),
    validates the response against the Pydantic schema, and re-asks with the
    validation error up to ``max_retries`` times. Attempt counts and per-attempt
    token usage are collected through instructor's hooks.

Context window: the OpenAI-compatible endpoint accepts no Ollama options, so
the context length must be set server-side (``OLLAMA_CONTEXT_LENGTH=8192``)
to be identical for both backends; the constrained call also passes
``num_ctx=8192`` explicitly, which is the same value.

The submitted version called ``from_provider`` without the ``ollama/`` prefix,
which raised before any request was sent; every instructor configuration
therefore failed. That is fixed here.

Transport errors are not model failures. A request that cannot reach the server
(connection refused or dropped, or a 5xx server error), or that times out, is
re-sent once after ``TRANSPORT_PAUSE`` seconds; the record keeps the count in
``transport_retries``. If the second attempt fails the same way, the server is
treated as down or hung: ``ServerUnreachable`` is raised, the run stops without
recording anything for the in-flight examples, and a new run of the same set
resumes once the server answers again (``wait_for_server``). A server restart or
a stalled model runner is therefore not scored as a model failure. Both backends get exactly one HTTP attempt per request (the OpenAI
client's own retries are disabled, and instructor's re-ask loop is told not to
retry transport errors), so their failure rates are comparable. One exception:
when the second attempt is a *timeout* and the server still answers, the example
itself is the problem (a runaway generation), and it is recorded as a failure
instead of stopping the run.

Thinking is disabled on every call (``think=False`` on the native endpoint,
``reasoning_effort="none"`` on the OpenAI-compatible one). gemma4 is a thinking
model and Ollama enables thinking for it by default. Without the switch its
answers at the base configuration would carry hidden reasoning tokens, so that the
base configuration would contain a hidden chain of thought and its token and
latency figures would not be comparable across models. The other models have no
thinking capability and accept the switch.
The raw answer text and any thinking text are kept in each call record.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Type

import httpx
import instructor
import openai
import ollama
from pydantic import BaseModel
from tenacity import Retrying, retry_if_exception, stop_after_attempt

DEFAULT_NUM_CTX = 8192
DEFAULT_TIMEOUT = 300.0
TRANSPORT_PAUSE = 30.0
THINK = False                                   # native endpoint: ``think`` argument
INSTRUCTOR_EXTRA_BODY = {"reasoning_effort": "none"}   # OpenAI-compatible endpoint equivalent
# Cap on generated tokens per request, identical on both backends (``num_predict`` / ``max_tokens``).
# Without it a degenerate generation, such as JSON mode repeating list items, runs until the
# context is full. The cap records such a generation as a failure; valid answers, chain-of-thought
# answers included, stay far below it.
MAX_TOKENS = 4096

_ollama = ollama.Client(timeout=DEFAULT_TIMEOUT)
# One shared OpenAI-compatible client for the instructor backend: no client-side retries
# (so that one request is one HTTP attempt, as for the constrained backend) and the same
# timeout. Thread-safe; the per-call instructor wrapper holds the hooks.
_openai = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama",
                        max_retries=0, timeout=DEFAULT_TIMEOUT)


class TransportError(RuntimeError):
    """The request did not complete at the transport level; the model may never have seen it."""

    def __init__(self, kind: str, exc: BaseException):
        super().__init__(f"{kind}: {_err(exc)}")
        self.kind = kind          # "connection", "timeout" or "server_error" (5xx)


class ServerUnreachable(RuntimeError):
    """The server could not be reached twice in a row; the run must stop and resume later."""


def _transport_kind(exc: BaseException) -> Optional[str]:
    if isinstance(exc, (httpx.TimeoutException, openai.APITimeoutError)):
        return "timeout"
    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, openai.APIConnectionError,
                        ConnectionError)):
        return "connection"
    # 5xx = the server (or its model runner) failed, not the model's answer. Re-sent once like a
    # connection error; if it repeats while the server answers, it is this request (e.g. Ollama's
    # "prediction aborted, token repeat limit reached") and is recorded as a failure by call().
    status = getattr(exc, "status_code", None)
    if isinstance(exc, (ollama.ResponseError, openai.APIStatusError)) and isinstance(status, int) and status >= 500:
        return "server_error"
    return None


@dataclass
class CallResult:
    backend: str
    schema: str
    parsed: Optional[BaseModel]
    error: Optional[str]
    attempts: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    wall_s: float
    model_s: Optional[float]           # server-side total_duration (constrained only)
    raw: Optional[str] = None
    transport_retries: int = 0         # re-sends after a connection error or timeout
    thinking: Optional[str] = None     # hidden reasoning text, if the server returned any (should be None)

    @property
    def ok(self) -> bool:
        return self.parsed is not None

    def as_dict(self) -> dict:
        return {
            "backend": self.backend, "schema": self.schema, "ok": self.ok, "error": self.error,
            "attempts": self.attempts, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "wall_s": round(self.wall_s, 3),
            "model_s": None if self.model_s is None else round(self.model_s, 3),
            "transport_retries": self.transport_retries,
            "raw": self.raw, "thinking": self.thinking or None,
        }


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


def call_constrained(model_tag: str, prompt: str, schema: Type[BaseModel], temperature: float,
                     num_ctx: int = DEFAULT_NUM_CTX, think: bool = THINK) -> CallResult:
    t0 = time.perf_counter()
    raw = thinking = None
    try:
        r = _ollama.chat(
            model=model_tag,
            messages=[{"role": "user", "content": prompt}],
            format=schema.model_json_schema(),
            options={"temperature": temperature, "num_ctx": num_ctx, "num_predict": MAX_TOKENS},
            think=think,
        )
        raw = r.message.content
        thinking = getattr(r.message, "thinking", None)
        parsed = schema.model_validate_json(raw)
        return CallResult("constrained", schema.__name__, parsed, None, 1,
                          r.prompt_eval_count, r.eval_count, time.perf_counter() - t0,
                          (r.total_duration or 0) / 1e9, raw, thinking=thinking)
    except Exception as exc:  # validation or HTTP error; transport errors are re-sent by call()
        kind = _transport_kind(exc)
        if kind:
            raise TransportError(kind, exc) from exc
        return CallResult("constrained", schema.__name__, None, _err(exc), 1, None, None,
                          time.perf_counter() - t0, None, raw, thinking=thinking)


def _instructor_retrying(max_retries: int) -> Retrying:
    """instructor's re-ask loop: the same attempt budget as ``max_retries=<int>`` would give
    (``stop_after_attempt``), but a transport error is not retried, it is raised at once so that
    ``call()`` applies the same single re-send as for the constrained backend. Validation errors
    (the backend feature under study) are re-asked as before."""
    return Retrying(stop=stop_after_attempt(max_retries), reraise=True,
                    retry=retry_if_exception(lambda e: _transport_kind(e) is None))


def call_instructor(model_tag: str, prompt: str, schema: Type[BaseModel], temperature: float,
                    max_retries: int = 3, timeout: float = DEFAULT_TIMEOUT, think: bool = THINK) -> CallResult:
    # An instructor wrapper per call keeps the hook counters private to this call under
    # concurrency; the underlying OpenAI-compatible client is shared (see ``_openai``). This is
    # what ``from_provider("ollama/<tag>", mode=JSON)`` builds, minus the client's own retries.
    # Built before the timer starts so that construction is not charged to the call.
    client = instructor.from_openai(_openai, mode=instructor.Mode.JSON)
    state = {"attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "raw": None, "thinking": None}
    t0 = time.perf_counter()

    def on_response(response, *_, **__):
        state["attempts"] += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            state["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            state["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        try:
            msg = response.choices[0].message
            state["raw"] = msg.content
            state["thinking"] = getattr(msg, "reasoning", None) or None
        except Exception:
            pass

    def on_error(*_, **__):
        # a transport error counts as an attempt too
        state["attempts"] += 1

    client.on("completion:response", on_response)
    client.on("completion:error", on_error)
    try:
        # No ``timeout`` kwarg here: instructor would turn it into a time budget for its
        # re-asks, making the attempt count depend on model speed. The HTTP timeout is on
        # the shared client.
        parsed, _completion = client.create_with_completion(
            model=model_tag,
            messages=[{"role": "user", "content": prompt}],
            response_model=schema,
            max_retries=_instructor_retrying(max_retries),
            temperature=temperature,
            max_tokens=MAX_TOKENS,
            extra_body={} if think else INSTRUCTOR_EXTRA_BODY,   # the server's default is thinking on
        )
        return CallResult("instructor", schema.__name__, parsed, None, max(1, state["attempts"]),
                          state["prompt_tokens"] or None, state["completion_tokens"] or None,
                          time.perf_counter() - t0, None, state["raw"], thinking=state["thinking"])
    except Exception as exc:
        kind = _transport_kind(exc) or _transport_kind(getattr(exc, "__cause__", None) or exc)
        if kind:
            raise TransportError(kind, exc) from exc
        return CallResult("instructor", schema.__name__, None, _err(exc), max(1, state["attempts"]),
                          state["prompt_tokens"] or None, state["completion_tokens"] or None,
                          time.perf_counter() - t0, None, state["raw"], thinking=state["thinking"])


def _dispatch(backend: str, model_tag: str, prompt: str, schema: Type[BaseModel], temperature: float,
              max_retries: int, think: bool = THINK) -> CallResult:
    if backend == "constrained":
        return call_constrained(model_tag, prompt, schema, temperature, think=think)
    if backend == "instructor":
        return call_instructor(model_tag, prompt, schema, temperature, max_retries=max_retries, think=think)
    raise ValueError(f"Unknown backend: {backend}")


def call(backend: str, model_tag: str, prompt: str, schema: Type[BaseModel], temperature: float,
         max_retries: int = 3, think: bool = THINK) -> CallResult:
    """One backend call with a single transport-level re-send (see module docstring).
    ``think=True`` enables the model's native thinking (the declared arm for gemma4)."""
    t0 = time.perf_counter()
    try:
        return _dispatch(backend, model_tag, prompt, schema, temperature, max_retries, think)
    except TransportError as first:
        first_msg = str(first)
        print(f"[backend] {first}; re-sending in {TRANSPORT_PAUSE:.0f} s", file=sys.stderr)
        time.sleep(TRANSPORT_PAUSE)
    try:
        r = _dispatch(backend, model_tag, prompt, schema, temperature, max_retries, think)
        r.transport_retries = 1
        return r
    except TransportError as second:
        if second.kind in ("timeout", "server_error") and server_alive():
            # The server answers but this request fails twice in the same way: a runaway or
            # degenerate generation on this example (request timeout, or the server's own abort
            # such as "prediction aborted, token repeat limit reached"), not an outage. Recorded
            # as a failure so the run is not wedged on it.
            msg = f"{second.kind} twice with the server answering: {first_msg}; then {second}"
            print(f"[backend] {msg}; recorded as a failure", file=sys.stderr)
            return CallResult(backend, schema.__name__, None, msg, 2, None, None,
                              time.perf_counter() - t0, None, None, transport_retries=1)
        # twice in a row: the server is down or hung; stop the run, record nothing for this example
        raise ServerUnreachable(f"{first_msg}; then {second} ({time.perf_counter() - t0:.0f} s)") from second


def _version_response(timeout: float) -> httpx.Response:
    # through the ollama client's own httpx client, which knows the base URL
    return _ollama._client.get("/api/version", timeout=timeout)


def server_alive(timeout: float = 5.0) -> bool:
    """True if the server answers its version endpoint within ``timeout`` seconds."""
    try:
        return _version_response(timeout).status_code == 200
    except Exception:
        return False


def wait_for_server(max_wait: float = 600.0, poll: float = 15.0) -> None:
    """Block until the server answers; raise ServerUnreachable after ``max_wait`` seconds.
    Called before each configuration so that a restarting server is waited for, not skipped."""
    t0 = time.monotonic()
    while True:
        try:
            _ollama.list()
            return
        except Exception as exc:
            if _transport_kind(exc) is None:
                raise
            if time.monotonic() - t0 > max_wait:
                raise ServerUnreachable(f"server not answering after {max_wait:.0f} s: {_err(exc)}") from exc
            print(f"[backend] server not answering ({_err(exc)}); waiting {poll:.0f} s", file=sys.stderr)
            time.sleep(poll)


def model_available(model_tag: str) -> bool:
    """True if the server holds the model and can load it (a one-token generation).
    A transport error is not 'model missing': it raises ServerUnreachable so the run stops
    and resumes later instead of skipping the configuration."""
    try:
        _ollama.generate(model=model_tag, prompt="OK", options={"num_predict": 1})
        return True
    except Exception as exc:
        if _transport_kind(exc):
            raise ServerUnreachable(f"while checking {model_tag}: {_err(exc)}") from exc
        print(f"[backend] {model_tag}: {_err(exc)}")
        return False


def server_version() -> Optional[str]:
    """Version string of the Ollama server, recorded with each run; None if the endpoint does not answer."""
    try:
        return _version_response(5.0).json().get("version")
    except Exception:
        return None


def model_digests() -> dict[str, str]:
    """tag -> digest for every model the local server holds."""
    out = {}
    for m in _ollama.list().models:
        out[m.model] = m.digest
    return out
