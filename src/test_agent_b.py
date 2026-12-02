"""Offline tests for tools.py and agent_b.py (no API calls).

Run from the repo root:  python src/test_agent_b.py
"""

import json

from agent_b import AgentB, parse_number
import llm_backends
from llm_backends import GeminiBackend, OllamaBackend, OllamaClient
from tools import CalculatorError, calculate, search_evidence


def test_calculator():
    assert calculate("(137.81 - 100) / 100") == 0.3781 or abs(calculate("(137.81 - 100) / 100") - 0.3781) < 1e-12
    assert calculate("-5 + 2 * 3") == 1
    assert calculate("$1200 / 4") == 300
    assert calculate("sqrt(16) + abs(-2)") == 6
    for bad in ["1,234 + 1", "1/0", "__import__('os')", "2**1000", "", "x + 1"]:
        try:
            calculate(bad)
        except CalculatorError:
            continue
        raise AssertionError(f"expected error for {bad!r}")


def test_search():
    evidence = {"text_1": "revenue was $ 50 million in 2016",
                "table_2": "the net income of 2016 is 12 ;"}
    out = search_evidence(evidence, "net income 2016")
    assert out.startswith("[table_2]") and "[text_1]" in out


def test_parse_number():
    assert parse_number("The answer is $1,234.5 million") == 1234.5
    assert parse_number("no numbers") is None


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def response(content="", calls=None, done_reason="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"message": message, "done_reason": done_reason,
            "prompt_eval_count": 100, "eval_count": 20}


class FakeClient:
    """Replays scripted Ollama responses and records the requests it received."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def chat(self, **payload):
        self.requests.append(json.loads(json.dumps(payload["messages"])))
        return self.script.pop(0)


RECORD = {
    "id": "TEST/1", "severity": "subtle", "complexity": "medium", "num_operations": 2,
    "question": "what was the percent return from 2009 to 2014",
    "retrieval_evidence": {"table_1": "value of 12/09 is 100.00 ; value of 12/14 is 139.19 ;"},
    "gold_numeric_answer": 0.3781,
}


def test_agent_loop():
    script = [
        response(calls=[call("search_financial_report", query="value 12/09 12/14")]),
        response(calls=[call("calculator", expression="(139.19 - 100) / 100 * 100")]),
        response(calls=[call("submit_answer", answer=39.19, is_percentage=True,
                             explanation="(139.19-100)/100")]),
    ]
    client = FakeClient(script)
    row = AgentB(backend=OllamaBackend(client=client)).answer(RECORD)

    # The agent saw the (corrupted) retrieval evidence via the tool result.
    tool_msg = client.requests[1][-1]
    assert tool_msg["role"] == "tool" and "139.19" in tool_msg["content"]
    assert client.requests[0][0]["role"] == "system"
    assert row["answer"] == 39.19 and abs(row["answer_normalized"] - 0.3919) < 1e-12
    assert row["num_searches"] == 1 and row["num_calculations"] == 1
    assert row["llm_calls"] == 3 and row["error"] is None
    assert row["usage"]["input_tokens"] == 300


def test_agent_nudge_and_fallback():
    script = [
        response("<think>hmm</think>I think it is 12.5%"),
        response("The answer is 12.5%"),
    ]
    row = AgentB(backend=OllamaBackend(client=FakeClient(script))).answer(RECORD)
    assert row["nudged"] and row["answer_source"] == "parsed_text"
    assert row["answer"] == 12.5 and row["is_percentage"] is True


def test_string_arguments_and_calculator_error():
    script = [
        response(calls=[{"function": {"name": "calculator",
                                      "arguments": '{"expression": "1,000 / 2"}'}}]),
        response(calls=[call("submit_answer", answer="500", is_percentage="false",
                             explanation="x")]),
    ]
    client = FakeClient(script)
    row = AgentB(backend=OllamaBackend(client=client)).answer(RECORD)
    assert client.requests[1][-1]["content"].startswith("Error:")
    assert row["tool_calls"][0]["is_error"] is True
    assert row["answer"] == 500 and row["is_percentage"] is False


def test_json_text_submission():
    # Real qwen3:4b behaviour: writes submit_answer's arguments as text.
    text = ('{\n  "answer": 57.53,\n  "explanation": "(12806 / 22258) * 100 = '
            '57.534369664839616%, rounded.",\n  "is_percentage": true\n}')
    script = [response(calls=[call("calculator", expression="12806 / 22258 * 100")]),
              response(text)]
    row = AgentB(backend=OllamaBackend(client=FakeClient(script))).answer(RECORD)
    assert row["answer"] == 57.53 and row["is_percentage"] is True
    assert row["answer_source"] == "text_json" and not row["nudged"]
    assert row["llm_calls"] == 2


def test_ollama_down():
    row = AgentB(backend=OllamaBackend(client=OllamaClient("http://localhost:1"))).answer(RECORD)
    assert row["error"].startswith("Could not reach Ollama")


# -- Gemini backend, with a fake HTTP layer ----------------------------------

def gemini_response(calls=None, content=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 50}}


def gemini_call(i, name, signature=None, **args):
    call = {"id": i, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}
    if signature:
        call["extra_content"] = {"google": {"thought_signature": signature}}
    return call


class FakeGemini(GeminiBackend):
    def __init__(self, script):
        super().__init__(api_key="test", model="gemini-test", min_interval=0)
        self.script = list(script)
        self.payloads = []

    def request(self, method, path, payload=None):
        self.payloads.append(json.loads(json.dumps(payload)))
        return self.script.pop(0)


def test_gemini_backend_loop():
    backend = FakeGemini([
        gemini_response([gemini_call("c1", "search_financial_report", signature="SIG1",
                                     query="value 12/09 12/14")], finish="tool_calls"),
        gemini_response([gemini_call("c2", "calculator", expression="(139.19 - 100)")],
                        finish="tool_calls"),
        gemini_response([gemini_call("c3", "submit_answer", answer=39.19,
                                     is_percentage=True, explanation="x")]),
    ])
    row = AgentB(backend=backend).answer(RECORD)

    second = backend.payloads[1]
    assert second["temperature"] == 0 and second["tools"][0]["type"] == "function"
    assistant, tool_msg = second["messages"][-2], second["messages"][-1]
    # The thought signature goes back exactly as received.
    assert assistant["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "SIG1"
    assert tool_msg == {"role": "tool", "tool_call_id": "c1",
                        "content": tool_msg["content"]} and "139.19" in tool_msg["content"]
    assert abs(row["answer_normalized"] - 0.3919) < 1e-12 and row["error"] is None
    assert row["usage"] == {"input_tokens": 1500, "output_tokens": 150}
    assert row["backend"] == "gemini"


def test_gemini_retries_rate_limit():
    import io
    import urllib.error

    attempts = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        attempts.append(req.full_url)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests",
                                         {"Retry-After": "0.01"}, io.BytesIO(b"slow down"))
        return Resp(json.dumps({"data": [{"id": "models/gemini-test"}]}).encode())

    original = llm_backends.urllib.request.urlopen
    llm_backends.urllib.request.urlopen = fake_urlopen
    try:
        models = GeminiBackend(api_key="k", model="gemini-test", min_interval=0).list_models()
    finally:
        llm_backends.urllib.request.urlopen = original
    assert models == ["gemini-test"] and len(attempts) == 2


def test_gemini_bad_key_message():
    import io
    import urllib.error

    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad"))

    original = llm_backends.urllib.request.urlopen
    llm_backends.urllib.request.urlopen = fake_urlopen
    try:
        row = AgentB(backend=GeminiBackend(api_key="bad", model="m", min_interval=0)).answer(RECORD)
    finally:
        llm_backends.urllib.request.urlopen = original
    assert "401" in row["error"] and "GEMINI_API_KEY" in row["error"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("All tests passed.")
