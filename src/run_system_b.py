"""Run System B over the experiment records and save one JSON line per record.

Backends:
    --backend claude   Anthropic API; needs ANTHROPIC_API_KEY (put it in .env, which git ignores)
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
from llm_backends import DEFAULT_OLLAMA_URL, ClaudeBackend, OllamaBackend

DEFAULT_MODELS = {"claude": "claude-opus-5-5", "ollama": "qwen3:4b"}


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
    parser.add_argument("--backend", choices=["claude", "ollama"], default="claude")
    parser.add_argument("--model", help="Default: claude-opus-5-5 (claude) or qwen3:4b (ollama)")
    parser.add_argument("--effort", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="Claude only: how hard the model thinks")
    parser.add_argument("--no-think", action="store_true",
                        help="Ollama only: disable thinking (faster, usually less accurate)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--severity", nargs="*", help="Only these severities")
    parser.add_argument("--ids", nargs="*", help="Only these question ids")
    parser.add_argument("--limit", type=int, help="Max records to run")
    parser.add_argument("--workers", type=int,
                        help="Parallel questions. Default: 4 for claude, 1 for ollama")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print one line per finished question")
    args = parser.parse_args(argv)
    model = args.model or DEFAULT_MODELS[args.backend]
    workers = args.workers or (4 if args.backend == "claude" else 1)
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

    if args.backend == "claude":
        load_dotenv()
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            sys.exit("No Anthropic API key found.\n"
                     "Create a file named .env in the FinAgent folder containing:\n"
                     "    ANTHROPIC_API_KEY=sk-ant-...\n"
                     "(.env is in .gitignore, so it will not be committed.)")
        backend = ClaudeBackend(model=model, effort=args.effort)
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

    total_cost = 0.0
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
            total_cost += row["cost_usd"] or 0
            print(f"  done {i}/{len(todo)}: {row['id']} ({row['severity']}): {status} "
                  f"| tools={row['num_tool_calls']} {row['latency_s']}s "
                  f"${row['cost_usd'] or 0:.4f}", flush=True)
    print(f"\nEstimated API cost for this run: ${total_cost:.4f}")


if __name__ == "__main__":
    sys.exit(main())
