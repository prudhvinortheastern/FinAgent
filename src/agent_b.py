"""System B: a tool-using agent (retrieval + calculator) for FinQA questions.

The agent sees only the question. It must call `search_financial_report` to
get the evidence (which may contain injected errors), use `calculator` for
arithmetic, and finish with `submit_answer`.

The LLM runs locally through Ollama (http://localhost:11434), so no API key
or paid account is needed. Start the server with `ollama serve`.

The loop is written by hand so the experiment controls exactly what every
tool returns and logs every step. System C can subclass ToolAgent and add a
verification tool.
"""

import json
import re
import time
import urllib.error
import urllib.request

from tools import (
    CALCULATOR_TOOL,
    SEARCH_TOOL,
    SUBMIT_TOOL,
    CalculatorError,
    calculate,
    format_number,
    search_evidence,
)

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_MAX_TURNS = 12
DEFAULT_OLLAMA_URL = "http://localhost:11434"
SEED = 42
NUM_CTX = 16384       # context window passed to Ollama
NUM_PREDICT = 8192    # max tokens generated per call (thinking included)

SYSTEM_PROMPT_B = """You are a financial analyst answering a question about one company's annual financial report.

You do not have the report in front of you. Use the search_financial_report tool to retrieve the passages and table rows you need. Base your answer only on figures that come from the retrieved evidence.

Use the calculator tool for every arithmetic step instead of computing in your head. Keep full precision in intermediate steps.

When you have the result, call submit_answer exactly once:
- If the question asks for a percentage, percent change, growth rate or share, give the answer in percent units (e.g. 37.81 for 37.81%) and set is_percentage to true.
- Otherwise give the number in the units the question implies (e.g. millions if the report states figures in millions) and set is_percentage to false.
- Do not round more than the calculator result requires."""

NUDGE = ("You have not submitted an answer yet. Call submit_answer now with "
         "your final numeric answer.")


class OllamaError(RuntimeError):
    pass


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
            raise OllamaError(f"HTTP {e.code}: {e.read().decode()[:300]}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise OllamaError(f"Could not reach Ollama at {self.base_url} "
                              f"(is `ollama serve` running?): {e}") from None


def as_ollama_tool(tool):
    return {"type": "function", "function": tool}


class ToolAgent:
    """Generic agent loop. Subclasses define the tools and the system prompt."""

    system_name = "B"
    system_prompt = SYSTEM_PROMPT_B
    tools = [SEARCH_TOOL, CALCULATOR_TOOL, SUBMIT_TOOL]

    def __init__(self, client=None, model=DEFAULT_MODEL, think=True,
                 max_turns=DEFAULT_MAX_TURNS, top_k=5, log=None):
        self.client = client or OllamaClient()
        self.model = model
        self.think = think
        self.max_turns = max_turns
        self.top_k = top_k
        self.log = log or (lambda message: None)   # e.g. log=print for live progress

    # -- settings, saved with every run for reproducibility -----------------
    def options(self):
        return {"temperature": 0, "seed": SEED,
                "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}

    def config(self):
        return {
            "system": self.system_name,
            "backend": "ollama",
            "model": self.model,
            "think": self.think,
            "options": self.options(),
            "max_turns": self.max_turns,
            "retrieval_top_k": self.top_k,
            "system_prompt": self.system_prompt,
            "tools": self.tools,
        }

    # -- tool dispatch -------------------------------------------------------
    def execute_tool(self, name, args, record):
        """Return (output_text, is_error)."""
        if name == "search_financial_report":
            return search_evidence(record["retrieval_evidence"],
                                   str(args.get("query", "")), self.top_k), False
        if name == "calculator":
            try:
                return format_number(calculate(str(args.get("expression", "")))), False
            except CalculatorError as e:
                return f"Error: {e}", True
        return f"Error: unknown tool '{name}'.", True

    # -- main loop -----------------------------------------------------------
    def answer(self, record):
        """Run the agent on one experiment record and return a log dict."""
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": record["question"]}]
        usage = {"prompt_tokens": 0, "output_tokens": 0}
        tool_calls = []
        done_reasons = []
        submitted = None
        nudged = False
        error = None
        final_text = ""
        llm_calls = 0

        start = time.perf_counter()
        try:
            for turn in range(self.max_turns):
                self.log(f"    step {turn + 1}: waiting for the model...")
                response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    tools=[as_ollama_tool(t) for t in self.tools],
                    options=self.options(),
                    **({"think": True} if self.think else {}),
                )
                llm_calls += 1
                done_reasons.append(response.get("done_reason"))
                usage["prompt_tokens"] += response.get("prompt_eval_count", 0) or 0
                usage["output_tokens"] += response.get("eval_count", 0) or 0

                message = response.get("message", {})
                text = strip_think(message.get("content") or "")
                calls = message.get("tool_calls") or []
                if text:
                    final_text = text
                # Send back content and tool calls, not the model's thinking.
                messages.append({"role": "assistant", "content": text,
                                 **({"tool_calls": calls} if calls else {})})

                if response.get("done_reason") == "length":
                    error = "max_tokens"
                    break

                if not calls:
                    # Small local models often write submit_answer's arguments
                    # as JSON text instead of a tool call: accept that.
                    text_submission = extract_json_answer(text)
                    if text_submission is not None:
                        submitted = text_submission
                        tool_calls.append({"name": "submit_answer", "input": submitted,
                                           "via": "text_json"})
                        self.log(f"    submit_answer -> {submitted.get('answer')}")
                        break
                    # Ended without submitting: nudge once, then give up.
                    if nudged:
                        break
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE})
                    continue

                for call in calls:
                    fn = call.get("function", {})
                    name, args = fn.get("name", ""), parse_args(fn.get("arguments"))
                    if name == "submit_answer":
                        submitted = args
                        tool_calls.append({"name": name, "input": args})
                        self.log(f"    submit_answer -> {args.get('answer')}")
                        continue
                    output, is_error = self.execute_tool(name, args, record)
                    tool_calls.append({"name": name, "input": args,
                                       "output": output, "is_error": is_error})
                    self.log(f"    {name}({json.dumps(args)}) -> {output[:120]!r}")
                    messages.append({"role": "tool", "tool_name": name, "content": output})
                if submitted is not None:
                    break
            else:
                error = "max_turns"
        except OllamaError as e:
            error = str(e)
        latency = time.perf_counter() - start

        answer, is_pct, source = None, None, None
        if submitted is not None:
            answer = to_float(submitted.get("answer"))
            is_pct = to_bool(submitted.get("is_percentage"))
            source = tool_calls[-1].get("via", "submit_answer")
        if answer is None:
            answer = parse_number(final_text)
            if answer is not None:
                is_pct, source = "%" in final_text, "parsed_text"
        if answer is not None and error == "max_turns":
            error = None

        return {
            "id": record["id"],
            "system": self.system_name,
            "severity": record.get("severity"),
            "complexity": record.get("complexity"),
            "num_operations": record.get("num_operations"),
            "question": record["question"],
            "answer": answer,
            "is_percentage": is_pct,
            # Answer on FinQA's scale: percentages as fractions (37.81% -> 0.3781).
            "answer_normalized": (answer / 100 if (answer is not None and is_pct) else answer),
            "answer_source": source,
            "explanation": (submitted or {}).get("explanation"),
            "final_text": final_text,
            "gold_answer": record.get("gold_answer"),
            "gold_numeric_answer": record.get("gold_numeric_answer"),
            "corruption_metadata": record.get("corruption_metadata"),
            "tool_calls": tool_calls,
            "num_tool_calls": sum(1 for c in tool_calls if c["name"] != "submit_answer"),
            "num_searches": sum(1 for c in tool_calls if c["name"] == "search_financial_report"),
            "num_calculations": sum(1 for c in tool_calls if c["name"] == "calculator"),
            "llm_calls": llm_calls,
            "nudged": nudged,
            "done_reasons": done_reasons,
            "usage": usage,
            "latency_s": round(latency, 3),
            "error": error,
            "model": self.model,
        }


class AgentB(ToolAgent):
    """Retrieval + calculator agent, no verification."""


# ---------------------------------------------------------------------------
# Helpers for loosely-typed local-model output
# ---------------------------------------------------------------------------

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def strip_think(text):
    text = _THINK.sub("", text)
    if "</think>" in text:          # opening tag missing
        text = text.split("</think>", 1)[1]
    return text.strip()


def extract_json_answer(text):
    """Return a dict with an "answer" key if `text` contains one as JSON."""
    if not text or "{" not in text:
        return None
    candidates = [text[text.find("{"): text.rfind("}") + 1]]
    candidates += re.findall(r"\{[^{}]*\}", text)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            if isinstance(value.get("arguments"), dict):   # {"name":..., "arguments": {...}}
                value = value["arguments"]
            if "answer" in value:
                return value
    return None


def parse_args(arguments):
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def to_float(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return parse_number(value)
    return None


def to_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def parse_number(text):
    """Fallback: take the last number in free text."""
    matches = _NUM.findall(text or "")
    if not matches:
        return None
    try:
        return float(matches[-1].replace("$", "").replace(",", ""))
    except ValueError:
        return None
