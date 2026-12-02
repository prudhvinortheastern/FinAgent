"""One-click entry point for System B.

Open this file in VS Code and press Run (or F5). It will:
  1. check the model is reachable (Claude API key, or the local Ollama server),
  2. run the offline tests,
  3. run System B on the questions,
  4. print a short summary.

Edit the settings below to choose the backend and how many questions to run.
For Claude, put your key in a file named .env in the FinAgent folder:
    ANTHROPIC_API_KEY=sk-ant-...
(.env is in .gitignore, so it is never committed.)
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings: edit these
# ---------------------------------------------------------------------------
MODE = "smoke"          # "smoke" = 3 clean questions
                        # "full"  = all 120 records (resumes if stopped)
BACKEND = "claude"      # "claude" = Anthropic API: seconds per question, costs money, needs .env key
                        # "ollama" = free local model: minutes per question
CLAUDE_MODEL = "claude-opus-5-5"   # or "claude-haiku-5-5" (much cheaper, less capable)
CLAUDE_EFFORT = "medium"           # low | medium | high: how hard Claude thinks
OLLAMA_MODEL = "qwen3:4b"
OLLAMA_URL = "http://localhost:11434"
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS = {
    "smoke": ["--severity", "clean", "--limit", "3", "--run-name", "smoke_b"],
    "full": ["--run-name", "pilot_b"],
}


def ollama_up():
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def ensure_ollama():
    tags = ollama_up()
    if tags is None:
        if shutil.which("ollama") is None:
            sys.exit("Ollama is not installed. Install it from https://ollama.com and run again.")
        print("Starting Ollama server in the background...")
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(30):
            time.sleep(1)
            tags = ollama_up()
            if tags is not None:
                break
        else:
            sys.exit("Ollama did not start. Run `ollama serve` in a terminal and try again.")
    print("Ollama is running.")

    names = {m.get("name") for m in tags.get("models", [])}
    if OLLAMA_MODEL not in names:
        sys.exit(f"Model {OLLAMA_MODEL} is not downloaded. Run this once in a terminal:\n"
                 f"    ollama pull {OLLAMA_MODEL}")
    print(f"Model {OLLAMA_MODEL} is available.")


def ensure_claude():
    try:
        import anthropic  # noqa: F401
    except ImportError:
        sys.exit("The anthropic package is not installed for this Python.\n"
                 "In VS Code: Cmd+Shift+P -> 'Python: Select Interpreter' -> pick ./.venv\n"
                 "or run:  pip install -r requirements.txt")
    from run_system_b import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        sys.exit("No Anthropic API key found.\n"
                 f"Open {REPO_ROOT / '.env'} and set:\n"
                 "    ANTHROPIC_API_KEY=sk-ant-...")
    print(f"Anthropic API key found. Model: {CLAUDE_MODEL} (effort {CLAUDE_EFFORT}).")


def run_tests():
    print("\n=== Step 1: offline tests ===")
    result = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "test_agent_b.py")],
                            cwd=REPO_ROOT)
    if result.returncode != 0:
        sys.exit("Tests failed; fix them before running the experiment.")


def matches(answer, gold):
    """Rough check only (within 1%). Official scoring is in the scoring code."""
    if answer is None or gold is None:
        return False
    return abs(answer - gold) <= max(0.01 * abs(gold), 1e-4)


def summarize(run_name):
    path = REPO_ROOT / "results" / run_name / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    print(f"\n=== Summary: {path.relative_to(REPO_ROOT)} ===")
    by_severity = {}
    for row in rows:
        ok = matches(row["answer_normalized"], row["gold_numeric_answer"])
        mark = "OK " if ok else "BAD"
        print(f"  [{mark}] {row['severity']:<8} answer={row['answer_normalized']} "
              f"gold={row['gold_numeric_answer']}  {row['question'][:60]}")
        stats = by_severity.setdefault(row["severity"], [0, 0])
        stats[0] += ok
        stats[1] += 1
    print("\n  Rough accuracy (within 1% of gold):")
    for severity, (ok, total) in by_severity.items():
        print(f"    {severity:<8} {ok}/{total}")


def main():
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    print(f"FinAgent System B | mode={MODE} | backend={BACKEND}\n")
    if BACKEND == "claude":
        ensure_claude()
        model_args = ["--backend", "claude", "--model", CLAUDE_MODEL, "--effort", CLAUDE_EFFORT]
    else:
        ensure_ollama()
        model_args = ["--backend", "ollama", "--model", OLLAMA_MODEL, "--ollama-url", OLLAMA_URL]
    run_tests()

    print(f"\n=== Step 2: running System B ({MODE}, {BACKEND}) ===")
    if BACKEND == "ollama":
        print("Each question takes a few minutes on a laptop; steps print as they happen.")
    import run_system_b
    args = list(RUNS[MODE])
    run_name = args[args.index("--run-name") + 1] + ("_claude" if BACKEND == "claude" else "")
    args[args.index("--run-name") + 1] = run_name
    run_system_b.main(args + model_args)

    summarize(run_name)


if __name__ == "__main__":
    main()
