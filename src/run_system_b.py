"""Run System B over the experiment records and save one JSON line per record.

Backends:
    --backend gemini   Google AI Studio free tier; needs GEMINI_API_KEY in .env (git ignores .env)
    --backend ollama   local model; needs `ollama serve` and the model pulled; no key

Examples (from the repo root):
    python src/run_system_b.py --severity clean --limit 3        # smoke test
    python src/run_system_b.py --run-name pilot_b                 # all 120 records
    python src/run_system_b.py --run-name pilot_b                 # re-run resumes

Output:
    results/<run-name>/results.jsonl   one line per (id, severity)
    results/<run-name>/config.json     model settings, prompts, tool schemas
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from agent_b import DEFAULT_MAX_TURNS, AgentB
from llm_backends import DEFAULT_OLLAMA_URL, GeminiBackend, OllamaBackend

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "ollama": "qwen3:4b"}


def load_dotenv(path=".env"):
    """Load KEY=value lines from .env without overriding variables already set."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            os.environ.setdefault(key, value.strip().strip("'\""))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/processed/experiment_data.json")
    parser.add_argument("--run-name", default="system_b")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    parser.add_argument("--model", help="Default: gemini-3.5-flash-lite (gemini) or qwen3:4b (ollama)")
    parser.add_argument("--min-interval", type=float, default=4.0,
                        help="Gemini only: seconds between requests (free-tier rate limit)")
    parser.add_argument("--no-think", action="store_true",
                        help="Ollama only: disable thinking (faster, usually less accurate)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--severity", nargs="*", help="Only these severities")
    parser.add_argument("--ids", nargs="*", help="Only these question ids")
    parser.add_argument("--limit", type=int, help="Max records to run")
    parser.add_argument("--workers", type=int,
                        help="Parallel questions (default 1; requests are rate limited anyway)")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print one line per finished question")
    args = parser.parse_args(argv)
    model = args.model or DEFAULT_MODELS[args.backend]
    workers = args.workers or 1
    quiet = args.quiet or workers > 1     # step-by-step lines would interleave

    records = json.loads(Path(args.data).read_text())
    if args.severity:
        records = [r for r in records if r["severity"] in args.severity]
    if args.ids:
        records = [r for r in records if r["id"] in args.ids]

    out_dir = Path("results") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "results.jsonl"

    # Resume: keep successful rows, drop failed ones so they are retried.
    done = set()
    if out_file.exists():
        kept = []
        for line in out_file.read_text().splitlines():
            row = json.loads(line)
            if row.get("error") is None:
                done.add((row["id"], row["severity"]))
                kept.append(line)
        out_file.write_text("".join(l + "\n" for l in kept))
    todo = [r for r in records if (r["id"], r["severity"]) not in done]
    if args.limit:
        todo = todo[: args.limit]

    if args.backend == "gemini":
        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            sys.exit("No Gemini API key found.\n"
                     "Create a file named .env in the FinAgent folder containing:\n"
                     "    GEMINI_API_KEY=your-key-from-aistudio.google.com\n"
                     "(.env is in .gitignore, so it will not be committed.)")
        backend = GeminiBackend(api_key=key, model=model, min_interval=args.min_interval)
    else:
        backend = OllamaBackend(model=model, think=not args.no_think, base_url=args.ollama_url)

    agent = AgentB(backend=backend, max_turns=args.max_turns,
                   log=None if quiet else (lambda m: print(m, flush=True)))

    config = agent.config() | {
        "data": args.data,
        "git_commit": git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"{len(done)} already done, running {len(todo)} -> {out_file}")

    with ThreadPoolExecutor(max_workers=workers) as pool, out_file.open("a") as f:
        def run_one(position, record):
            if not quiet:
                print(f"\n[{position}/{len(todo)}] {record['id']} ({record['severity']}): "
                      f"{record['question']}", flush=True)
            return agent.answer(record)

        futures = [pool.submit(run_one, i, r) for i, r in enumerate(todo, 1)]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            status = row["error"] or f"answer={row['answer_normalized']} gold={row['gold_numeric_answer']}"
            print(f"  done {i}/{len(todo)}: {row['id']} ({row['severity']}): {status} "
                  f"| tools={row['num_tool_calls']} {row['latency_s']}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
