"""System B: a tool-using agent (retrieval + calculator) for FinQA questions.

The agent sees only the question. It must call `search_financial_report` to
get the evidence (which may contain injected errors), use `calculator` for
arithmetic, and finish with `submit_answer`.

The model is reached through a backend (see llm_backends.py): Google Gemini
(AI Studio free tier), or a local model via Ollama.

The loop is written by hand so the experiment controls exactly what every
tool returns and logs every step. System C can subclass ToolAgent and add a
verification tool.
"""

import json
import re
import time

from llm_backends import BackendError, OllamaBackend
from tools import (
    CALCULATOR_TOOL,
    SEARCH_TOOL,
    SUBMIT_TOOL,
    CalculatorError,
    calculate,
    format_number,
    search_evidence,
)

DEFAULT_MAX_TURNS = 12

SYSTEM_PROMPT_B = """You are a financial analyst answering a question about one company's annual financial report.

You do not have the report in front of you. Use the search_financial_report tool to retrieve the passages and table rows you need. Base your answer only on figures that come from the retrieved evidence.

The report excerpts are short, and table rows are written as sentences (for example "the total of 2002 is $ 22258 ;" means the 2002 column of the total row is 22258). One search usually returns everything available, so work with what it returns rather than searching repeatedly with different words.

Use the calculator tool for every arithmetic step instead of computing in your head. Keep full precision in intermediate steps.

When you have the result, call submit_answer exactly once:
- If the question asks for a percentage, percent change, growth rate or share, give the answer in percent units (e.g. 37.81 for 37.81%) and set is_percentage to true.
- Otherwise give the number in the units the question implies (e.g. millions if the report states figures in millions) and set is_percentage to false.
- Do not round more than the calculator result requires."""

NUDGE = ("You have not submitted an answer yet. Call submit_answer now with "
         "your final numeric answer.")


class ToolAgent:
    """Generic agent loop. Subclasses define the tools and the system prompt."""

    system_name = "B"
    system_prompt = SYSTEM_PROMPT_B
    tools = [SEARCH_TOOL, CALCULATOR_TOOL, SUBMIT_TOOL]

    def __init__(self, backend=None, max_turns=DEFAULT_MAX_TURNS, top_k=5, log=None):
        self.backend = backend or OllamaBackend()
        self.max_turns = max_turns
        self.top_k = top_k
        self.log = log or (lambda message: None)   # e.g. log=print for live progress

    # -- settings, saved with every run for reproducibility -----------------
    def config(self):
        return {
            "system": self.system_name,
            **self.backend.config(),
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
        conv = self.backend.start(self.system_prompt, record["question"])
        usage = {}
        tool_calls = []
        stops = []
        submitted = None
        nudged = False
        error = None
        final_text = ""
        llm_calls = 0

        start = time.perf_counter()
        try:
            for turn in range(self.max_turns):
                self.log(f"    step {turn + 1}: waiting for the model...")
                step = self.backend.step(conv, self.tools)
                llm_calls += 1
                stops.append(step.stop)
                for key, value in step.usage.items():
                    usage[key] = usage.get(key, 0) + value
                if step.text:
                    final_text = step.text

                if step.stop in ("length", "refusal"):
                    error = "max_tokens" if step.stop == "length" else "refusal"
                    break

                if not step.calls:
                    # Small local models often write submit_answer's arguments
                    # as JSON text instead of a tool call: accept that.
                    text_submission = extract_json_answer(step.text)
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
                    self.backend.add_user(conv, NUDGE)
                    continue

                results = []
                for call in step.calls:
                    if call.name == "submit_answer":
                        submitted = call.args
                        tool_calls.append({"name": call.name, "input": call.args})
                        self.log(f"    submit_answer -> {call.args.get('answer')}")
                        continue
                    output, is_error = self.execute_tool(call.name, call.args, record)
                    tool_calls.append({"name": call.name, "input": call.args,
                                       "output": output, "is_error": is_error})
                    self.log(f"    {call.name}({json.dumps(call.args)}) -> {output[:120]!r}")
                    results.append((call, output, is_error))
                if submitted is not None:
                    break
                self.backend.add_tool_results(conv, results)
            else:
                error = "max_turns"
        except BackendError as e:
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
            "stop_reasons": stops,
            "usage": usage,
            "cost_usd": self.backend.cost(usage),
            "latency_s": round(latency, 3),
            "error": error,
            "backend": self.backend.name,
            "model": self.backend.model,
        }


class AgentB(ToolAgent):
    """Retrieval + calculator agent, no verification."""


# ---------------------------------------------------------------------------
# Helpers for loosely-typed model output
# ---------------------------------------------------------------------------

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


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
