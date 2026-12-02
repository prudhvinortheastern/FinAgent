"""LLM backends for the agent loop.

Each backend hides one provider's message format behind the same four calls:

    conv = backend.start(system_prompt, question)
    step = backend.step(conv, tools)          # one model call; appends the reply to conv
    backend.add_tool_results(conv, results)   # [(call, output_text, is_error), ...]
    backend.add_user(conv, text)

`step` returns a Step with the reply text, the tool calls the model made,
why it stopped, and the tokens used for that call.

- GeminiBackend: Google Gemini via AI Studio's free tier (needs GEMINI_API_KEY in .env).
- OllamaBackend: local model through Ollama (free, no key, slower).
"""

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class BackendError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Step:
    text: str
    calls: list
    stop: str                 # "tool_use" | "end" | "length" | "refusal"
    usage: dict = field(default_factory=dict)


def _parse_args(arguments):
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Gemini (Google AI Studio, OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class GeminiBackend:
    """Gemini through its OpenAI-compatible Chat Completions endpoint.

    Standard library only. Tool calls are sent back to the API exactly as
    received, because Gemini 3+ attaches a "thought signature" to each one
    (under extra_content) that must be returned unchanged.

    Free-tier keys are rate limited, so requests are spaced at least
    `min_interval` seconds apart (shared across threads) and HTTP 429 / 5xx
    responses are retried with backoff.
    """

    name = "gemini"

    def __init__(self, api_key, model, base_url=GEMINI_URL, min_interval=4.0,
                 max_retries=6, timeout=300, reasoning_effort=None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._lock = threading.Lock()
        self._last_request = 0.0

    def config(self):
        return {"backend": self.name, "model": self.model, "temperature": 0,
                "reasoning_effort": self.reasoning_effort or "model default",
                "min_interval_s": self.min_interval}

    # -- HTTP ------------------------------------------------------------------
    def _wait_turn(self):
        with self._lock:
            delay = self._last_request + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()

    def request(self, method, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            req = urllib.request.Request(
                f"{self.base_url}/{path}", data=data, method=method,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                retryable = e.code == 429 or e.code >= 500
                if not retryable or attempt == self.max_retries:
                    hint = ""
                    if e.code in (401, 403):
                        hint = " (check GEMINI_API_KEY in .env)"
                    elif e.code == 429:
                        hint = " (free-tier rate limit; try again later or raise min_interval)"
                    raise BackendError(f"Gemini HTTP {e.code}{hint}: {body}") from None
                wait = float(e.headers.get("Retry-After") or 0) or min(60, 5 * 2 ** attempt)
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries:
                    raise BackendError(f"Could not reach Gemini: {e}") from None
                time.sleep(min(60, 5 * 2 ** attempt))

    def list_models(self):
        return sorted(m["id"].removeprefix("models/")
                      for m in self.request("GET", "models").get("data", []))

    # -- conversation ----------------------------------------------------------
    def start(self, system_prompt, question):
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]

    def step(self, conv, tools):
        payload = {
            "model": self.model,
            "messages": conv,
            "tools": [{"type": "function", "function": t} for t in tools],
            "tool_choice": "auto",
            "temperature": 0,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        response = self.request("POST", "chat/completions", payload)

        choices = response.get("choices") or []
        if not choices:
            raise BackendError(f"Gemini returned no choices: {json.dumps(response)[:300]}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        raw_calls = message.get("tool_calls") or []
        # Keep the assistant turn exactly as returned (thought signatures included).
        assistant = {"role": "assistant", "content": message.get("content")}
        if raw_calls:
            assistant["tool_calls"] = raw_calls
        conv.append(assistant)

        calls = [ToolCall(c.get("id", f"call_{i}"), c.get("function", {}).get("name", ""),
                          _parse_args(c.get("function", {}).get("arguments")))
                 for i, c in enumerate(raw_calls)]
        finish = choice.get("finish_reason")
        if finish == "length":
            stop = "length"
        elif finish == "content_filter":
            stop = "refusal"
        else:
            stop = "tool_use" if calls else "end"
        u = response.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0) or 0,
                 "output_tokens": u.get("completion_tokens", 0) or 0}
        return Step(text.strip(), calls, stop, usage)

    def add_tool_results(self, conv, results):
        for call, output, _ in results:
            conv.append({"role": "tool", "tool_call_id": call.id, "content": output})

    def add_user(self, conv, text):
        conv.append({"role": "user", "content": text})

    def cost(self, usage):
        return 0.0      # free tier


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaClient:
    """Minimal client for Ollama's /api/chat endpoint (standard library only)."""

    def __init__(self, base_url=DEFAULT_OLLAMA_URL, timeout=600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, **payload):
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps({**payload, "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise BackendError(f"HTTP {e.code}: {e.read().decode()[:300]}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise BackendError(f"Could not reach Ollama at {self.base_url} "
                               f"(is `ollama serve` running?): {e}") from None


class OllamaBackend:
    name = "ollama"

    def __init__(self, model="qwen3:4b", think=True, base_url=DEFAULT_OLLAMA_URL,
                 client=None, seed=42, num_ctx=16384, num_predict=8192):
        self.client = client or OllamaClient(base_url)
        self.model = model
        self.think = think
        self.options = {"temperature": 0, "seed": seed,
                        "num_ctx": num_ctx, "num_predict": num_predict}

    def config(self):
        return {"backend": self.name, "model": self.model, "think": self.think,
                "options": self.options}

    def start(self, system_prompt, question):
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]

    def step(self, conv, tools):
        response = self.client.chat(
            model=self.model,
            messages=conv,
            tools=[{"type": "function", "function": t} for t in tools],
            options=self.options,
            **({"think": True} if self.think else {}),   # non-thinking models reject think
        )
        message = response.get("message", {})
        text = _strip_think(message.get("content") or "")
        raw_calls = message.get("tool_calls") or []
        # Send back content and tool calls, not the model's thinking.
        conv.append({"role": "assistant", "content": text,
                     **({"tool_calls": raw_calls} if raw_calls else {})})
        calls = [ToolCall(c.get("id", f"call_{i}"), c.get("function", {}).get("name", ""),
                          _parse_args(c.get("function", {}).get("arguments")))
                 for i, c in enumerate(raw_calls)]
        if response.get("done_reason") == "length":
            stop = "length"
        else:
            stop = "tool_use" if calls else "end"
        usage = {"input_tokens": response.get("prompt_eval_count", 0) or 0,
                 "output_tokens": response.get("eval_count", 0) or 0}
        return Step(text, calls, stop, usage)

    def add_tool_results(self, conv, results):
        for call, output, _ in results:
            conv.append({"role": "tool", "tool_name": call.name, "content": output})

    def add_user(self, conv, text):
        conv.append({"role": "user", "content": text})

    def cost(self, usage):
        return 0.0


def _strip_think(text):
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:          # opening tag missing
        text = text.split("</think>", 1)[1]
    return text.strip()
