"""Tools shared by the agent systems (B, and later C).

- search_financial_report: keyword retrieval over a question's FinQA evidence.
  The evidence it searches is the record's `retrieval_evidence`, which may
  contain injected errors (see error_injection.py).
- calculator: safe arithmetic evaluation (no eval()).
- submit_answer: how the agent returns its final answer.
"""

import ast
import math
import operator
import re

# ---------------------------------------------------------------------------
# Tool schemas (Ollama / OpenAI function-calling format)
# ---------------------------------------------------------------------------

SEARCH_TOOL = {
    "name": "search_financial_report",
    "description": (
        "Search the company's financial report (text passages and table rows) "
        "that this question is about. Returns the most relevant passages, each "
        "tagged with its source id, e.g. [table_1] or [text_4]. Use specific "
        "keywords such as the line item, metric and year."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords describing the figures you need.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

CALCULATOR_TOOL = {
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression and return the exact result. "
        "Supports + - * / ** and parentheses, plus abs(), round(), min(), "
        "max(), sqrt(). Write plain numbers without thousands separators or "
        "units, e.g. (137.81 - 100) / 100."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The arithmetic expression to evaluate.",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
}

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": (
        "Submit your final numeric answer. Call this exactly once, after you "
        "have retrieved the figures and done the calculations."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "number",
                "description": (
                    "The final numeric answer. If the question asks for a "
                    "percentage, give it in percent units (37.81 for 37.81%)."
                ),
            },
            "is_percentage": {
                "type": "boolean",
                "description": "True if `answer` is expressed in percent.",
            },
            "explanation": {
                "type": "string",
                "description": "One or two sentences: which figures and formula you used.",
            },
        },
        "required": ["answer", "is_percentage", "explanation"],
        "additionalProperties": False,
    },
}


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "of", "a", "an", "and", "or", "in", "on", "for", "to", "is",
    "was", "what", "were", "by", "from", "at", "as", "with", "this", "that",
}


def _tokens(text):
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS}


def search_evidence(evidence, query, top_k=5):
    """Rank evidence passages by keyword overlap with the query.

    `evidence` is a dict {source_id: text}. Passages with zero overlap are
    still returned (after the matching ones) so the agent is never starved of
    context; FinQA gold evidence is short (1-5 passages), so with the default
    top_k the agent sees every passage, the same text System A receives.
    """
    query_tokens = _tokens(query)
    scored = []
    for order, (source_id, text) in enumerate(evidence.items()):
        if not isinstance(text, str):
            continue
        overlap = len(query_tokens & _tokens(text))
        scored.append((-overlap, order, source_id, text))
    scored.sort()
    hits = scored[:top_k]
    if not hits:
        return "No passages found."
    result = "\n\n".join(f"[{sid}] {text}" for _, _, sid, text in hits)
    if len(hits) == len(scored):
        result += ("\n\n(These are all the passages available for this question; "
                   "searching again will return the same passages.)")
    return result


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}


class CalculatorError(ValueError):
    pass


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalculatorError("Exponent too large.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    if isinstance(node, ast.Tuple):
        raise CalculatorError(
            "Commas are not allowed in numbers; write 1234567 not 1,234,567."
        )
    raise CalculatorError(f"Unsupported expression element: {ast.dump(node)[:60]}")


def calculate(expression):
    """Evaluate an arithmetic expression safely. Raises CalculatorError."""
    expression = expression.strip().replace("$", "").replace("%", "")
    if not expression:
        raise CalculatorError("Empty expression.")
    if len(expression) > 500:
        raise CalculatorError("Expression too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise CalculatorError(f"Could not parse expression: {e.msg}") from None
    try:
        result = _eval_node(tree)
    except ZeroDivisionError:
        raise CalculatorError("Division by zero.") from None
    except (OverflowError, TypeError, ValueError) as e:
        if isinstance(e, CalculatorError):
            raise
        raise CalculatorError(str(e)) from None
    if isinstance(result, float) and not math.isfinite(result):
        raise CalculatorError("Result is not a finite number.")
    return result


def format_number(value):
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value)
