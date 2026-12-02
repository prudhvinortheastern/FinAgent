"""One-click entry point for System B.

Open this file in VS Code and press Run (or F5). It will:
  1. start the local Ollama server if it is not already running,
  2. check the model is downloaded,
  3. run the offline tests,
  4. run System B on the questions and print every step live,
  5. print a short summary.

Change MODE below to choose how many questions to run.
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
QUICK = False           # False = qwen3:4b with thinking: minutes per question, uses tools well
                        # True  = llama3.2:3b, no thinking: seconds per question, but often
                        #         skips the calculator; only for checking the pipeline runs
MODEL = "llama3.2:3b" if QUICK else "qwen3:4b"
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
    if MODEL not in names:
        sys.exit(f"Model {MODEL} is not downloaded. Run this once in a terminal:\n"
                 f"    ollama pull {MODEL}")
    print(f"Model {MODEL} is available.")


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
    print(f"FinAgent System B | mode={MODE} | model={MODEL} | quick={QUICK}\n")
    ensure_ollama()
    run_tests()

    print(f"\n=== Step 2: running System B ({MODE}) ===")
    print("Each question takes a few minutes on a laptop; steps print as they happen.")
    import run_system_b
    run_name = RUNS[MODE][RUNS[MODE].index("--run-name") + 1] + ("_quick" if QUICK else "")
    args = [a for a in RUNS[MODE]]
    args[args.index("--run-name") + 1] = run_name
    args += ["--model", MODEL, "--ollama-url", OLLAMA_URL] + (["--no-think"] if QUICK else [])
    run_system_b.main(args)

    summarize(args[args.index("--run-name") + 1])


if __name__ == "__main__":
    main()
