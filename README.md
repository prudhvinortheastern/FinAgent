# FinAgent

When do tool-using AI agents beat a single-pass LLM on FinQA financial
questions, and how do unreliable tool outputs (and verification) change that?

## Layout

| Path | What it is |
|---|---|
| `src/prepare_data.py`, `src/error_injection.py`, `src/generate_experiments.py` | FinQA question selection and error injection → `data/processed/experiment_data.json` |
| `src/main.py` | **One-click entry point**: starts Ollama, runs tests, runs System B, prints a summary |
| `src/tools.py` | Agent tools: evidence search, safe calculator, submit_answer |
| `src/agent_b.py` | **System B**: retrieval + calculator agent loop (local LLM via Ollama) |
| `src/run_system_b.py` | Runs System B over the experiment records and logs results |
| `src/test_agent_b.py` | Offline tests for the tools and agent loop |

## Quick start (one click in VS Code)

1. Install [Ollama](https://ollama.com) and download the model once: `ollama pull qwen3:4b`
2. In VS Code, open the `FinAgent` folder, open `src/main.py`, and press **Run** (or F5).

`main.py` starts Ollama if needed, runs the tests, runs System B with every
step printed live, and ends with a summary. Set `MODE = "full"` at the top of
`main.py` for the full 120-record run.

## Running System B from the command line

No API key is needed: the model runs on your machine through [Ollama](https://ollama.com).

1. Install Ollama, then start it and pull the model (one time, ~2.5 GB):

   ```bash
   ollama serve          # leave this running in its own terminal
   ollama pull qwen3:4b
   ```

2. From the repo root, run the offline tests (Python 3.10+, standard library only):

   ```bash
   python3 src/test_agent_b.py
   ```

3. Smoke test on 3 clean questions:

   ```bash
   python3 src/run_system_b.py --severity clean --limit 3 --run-name smoke_b
   ```

4. Full pilot run (120 records = 30 questions × 4 severities):

   ```bash
   python3 src/run_system_b.py --run-name pilot_b
   ```

   Re-running the same command resumes: finished rows are kept, failed rows are retried.

Useful options: `--model qwen3:14b` (larger, more accurate; pull it first),
`--no-think` (faster, less accurate), `--severity clean extreme`, `--ids <id> ...`.

### Output

- `results/<run-name>/results.jsonl`: one JSON line per (question, severity) with the
  answer, `answer_normalized` (percentages as fractions, FinQA's scale), every
  tool call with input/output, token counts, latency, errors, and the corruption metadata.
- `results/<run-name>/config.json`: model, options (temperature 0, seed 42),
  system prompt and tool schemas, git commit.

Speed: with `qwen3:4b` on an Apple M1 Max, one question takes about 1–3 minutes,
so a full 120-record run takes a few hours.
