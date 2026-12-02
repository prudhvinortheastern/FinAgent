"""One-click entry point for System B.

Open this file in VS Code and press Run (or F5). It will:
  1. check the model is reachable (Gemini API key, or the local Ollama server),
  2. run the offline tests,
  3. run System B on the questions,
  4. print a short summary.

Edit the settings below to choose the backend and how many questions to run.
For Gemini, put your free AI Studio key in a file named .env in the FinAgent folder:
    GEMINI_API_KEY=...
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
BACKEND = "gemini"      # "gemini" = Google AI Studio free tier: fast, needs GEMINI_API_KEY in .env
                        # "ollama" = free local model, no key: minutes per question
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_MIN_INTERVAL = 4.0          # seconds between requests, to stay under free-tier limits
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


def ensure_gemini():
    from llm_backends import BackendError, GeminiBackend
    from run_system_b import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        sys.exit("No Gemini API key found.\n"
                 f"Create {REPO_ROOT / '.env'} containing:\n"
                 "    GEMINI_API_KEY=your-key-from-aistudio.google.com")
    try:
        models = GeminiBackend(api_key=key, model=GEMINI_MODEL, max_retries=1).list_models()
    except BackendError as e:
        sys.exit(f"Could not use the Gemini key: {e}")
    if GEMINI_MODEL not in models:
        flash = [m for m in models if "flash" in m]
        sys.exit(f"Model {GEMINI_MODEL} is not available to this key.\n"
                 f"Set GEMINI_MODEL in main.py to one of: {', '.join(flash or models)}")
    print(f"Gemini key works. Model: {GEMINI_MODEL}.")


def run_tests():
    print("\n=== Step 1: offline tests ===")
    result = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "test_agent_b.py")],
                            cwd=REPO_ROOT)
    if result.returncode != 0:
        sys.exit("Tests failed; fix them before running the experiment.")


def matches(answer, gold):
    """Rough check only (within 1%). Official scoring is in the scoring code.

    FinQA stores most percentages as fractions (0.34) but some in percent
    units (16.94), so a match on either scale counts here.
    """
    if answer is None or gold is None:
        return False
    if any(abs(answer * scale - gold) <= max(0.01 * abs(gold), 1e-4) for scale in (100, 0.01)):
        return True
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
    if BACKEND == "gemini":
        ensure_gemini()
        model_args = ["--backend", "gemini", "--model", GEMINI_MODEL,
                      "--min-interval", str(GEMINI_MIN_INTERVAL)]
    else:
        ensure_ollama()
        model_args = ["--backend", "ollama", "--model", OLLAMA_MODEL, "--ollama-url", OLLAMA_URL]
    run_tests()

    print(f"\n=== Step 2: running System B ({MODE}, {BACKEND}) ===")
    if BACKEND == "ollama":
        print("Each question takes a few minutes on a laptop; steps print as they happen.")
    import run_system_b
    args = list(RUNS[MODE])
    run_name = args[args.index("--run-name") + 1] + ("_gemini" if BACKEND == "gemini" else "")
    args[args.index("--run-name") + 1] = run_name
    run_system_b.main(args + model_args)

    summarize(run_name)


if __name__ == "__main__":
    main()
