"""LLM backends for the agent loop.

Each backend hides one provider's message format behind the same four calls:

    conv = backend.start(system_prompt, question)
    step = backend.step(conv, tools)          # one model call; appends the reply to conv
    backend.add_tool_results(conv, results)   # [(call, output_text, is_error), ...]
    backend.add_user(conv, text)

`step` returns a Step with the reply text, the tool calls the model made,
why it stopped, and the tokens used for that call.

- ClaudeBackend: Anthropic API (needs ANTHROPIC_API_KEY, e.g. in .env).
- OllamaBackend: local model through Ollama (free, no key, slower).
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

try:
    import anthropic
except ImportError:          # only needed for the Claude backend
    anthropic = None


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
# Claude (Anthropic API)
# ---------------------------------------------------------------------------

# USD per million tokens, used only for the cost estimate in the logs.
CLAUDE_PRICING = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
}


class ClaudeBackend:
    name = "claude"

    def __init__(self, model="claude-opus-5-5", effort="medium", max_tokens=16000, client=None):
        if client is None:
            if anthropic is None:
                raise BackendError("The anthropic package is not installed: "
                                   "pip install -r requirements.txt")
            client = anthropic.Anthropic(max_retries=5)
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def config(self):
        # Thinking is always on (adaptive) for current Claude models; effort controls depth.
        # Temperature cannot be set on these models, so runs are not fully deterministic.
        return {"backend": self.name, "model": self.model, "effort": self.effort,
                "max_tokens": self.max_tokens, "thinking": "adaptive (model default)"}

    def start(self, system_prompt, question):
        return {"system": system_prompt, "messages": [{"role": "user", "content": question}]}

    def step(self, conv, tools):
        api_errors = anthropic.APIError if anthropic else ()
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=conv["system"],
                tools=[{**t, "strict": True} for t in _claude_tools(tools)],
                messages=conv["messages"],
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
            )
        except api_errors as e:
            raise BackendError(f"{type(e).__name__}: {e}") from None

        # Append the full content (incl. thinking blocks) unchanged, as the API expects.
        conv["messages"].append({"role": "assistant", "content": response.content})
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input))
                 for b in response.content if b.type == "tool_use"]
        stop = {"tool_use": "tool_use", "max_tokens": "length",
                "refusal": "refusal"}.get(response.stop_reason, "end")
        u = response.usage
        usage = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
                 "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
                 "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0}
        return Step(text, calls, stop, usage)

    def add_tool_results(self, conv, results):
        conv["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": output,
             "is_error": is_error}
            for call, output, is_error in results
        ]})

    def add_user(self, conv, text):
        conv["messages"].append({"role": "user", "content": text})

    def cost(self, usage):
        p = CLAUDE_PRICING.get(self.model)
        if p is None:
            return None
        return round((usage.get("input_tokens", 0) * p["input"]
                      + usage.get("output_tokens", 0) * p["output"]
                      + usage.get("cache_creation_input_tokens", 0) * p["cache_write"]
                      + usage.get("cache_read_input_tokens", 0) * p["cache_read"]) / 1e6, 6)


def _claude_tools(tools):
    return [{"name": t["name"], "description": t["description"],
             "input_schema": t["parameters"]} for t in tools]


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
