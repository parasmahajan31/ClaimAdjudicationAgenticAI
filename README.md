# Claim Adjudication Agent — Project Overview

This repository contains a small offline experiment framework to compare multiple local LLM models
for a simple insurance claim adjudication task (decide PASS or DENY). The goal is to
run experiments, compare model outputs, and pick a production model based on correctness,
latency and robustness.

This document explains the project layout, how to run the experiments, how the judge and
selection work, how to persist and inspect memory (per-model transcripts), and a short note
about Python bytecode files (`.pyc`) and how to generate them.

If you only want a quick start, search for the "Quick start" section below.

---

## Repository layout

- `claim_adjudication_agent.py`
  - Main experiment script. Runs candidate models, collects transcripts, applies a scorer,
    and asks an offline judge model to synthesize a human-readable verdict.

- `prompts/`
  - `agent_system.txt` — system prompt used by the tool-enabled agent (calls tools to fetch
    CLAIM and POLICY).
  - `prompt_only_system.txt` — system prompt used for prompt-only models (they get CLAIM/POLICY
    via the prompt and must return strict JSON).
  - `judge_system.txt` — system prompt used by the offline judge to evaluate candidates.

- `memory/`
  - `memory/memory_manager.py` — small helper that persists per-model interactions (file-backed).
  - `memory/data/` — created at runtime; contains JSON files per model (e.g. `qwen2.5_3b.json`) sized
    as a list of interaction entries ({ts, transcript, decision, latency, error}).

- `best_model.txt`
  - Written by the experiment script. Contains the chosen production model name (one line).

- `README.md` (this file)

---

## Concepts and flow

1. The script defines a set of candidate models and a judge model. A mapping `TOOL_CAPABLE_MODELS`
   indicates which models support the Ollama-style tool/function-calling interface.

2. For each candidate model the script creates a runner:
   - If the model supports tools, the runner uses a LangGraph agent that calls `get_claim()` and
     `get_policy()` tools (these tools return the centralized `CLAIM`/`POLICY` constants during
     experimentation).
   - If the model does not support tools, the runner is a prompt-only runner that supplies the
     CLAIM and POLICY inside the prompt and asks the model to return strict JSON.

3. Each model run is recorded (transcript, decision JSON, latency, error) and appended to per-model
   memory files (best-effort, file-backed).

4. After all runs, the script computes a small weighted score per model (default weights: correctness = 0.7,
   latency = 0.2, robustness = 0.1). Correctness in offline experiments is a binary match with the
   `EXPECTED_DECISION` constant. The top-scoring model is written to `best_model.txt`.

5. The script also requests a human-friendly verdict from the judge model (offline). The judge
   receives the CLAIM, POLICY, expected decision and the candidate results and returns a
   structured JSON verdict.

Note: The ground-truth (`EXPECTED_DECISION`) is used only for offline evaluation. In production
you should NOT pass ground-truth to live calls.

---

## Quick start (local)

Prerequisites: Python 3.10+ (virtualenv recommended), Ollama server running locally (or other API endpoint
compatible with your ChatOpenAI client config), the models you want pulled to Ollama.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   & .\.venv\Scripts\Activate.ps1
   ```

2. Install Python dependencies (inside the venv):

   ```powershell
   pip install langchain-openai langchain langgraph pydantic
   ```

3. Run the experiment script:

   ```powershell
   & "C:/Project Mtech/.venv/Scripts/python.exe" "c:/Project Mtech/claim_adjudication_agent.py"
   ```

   Output will show transcripts, per-model metadata, scores, and a judge verdict. The selected model
   will be written to `best_model.txt`.

---

## Editing prompts

All major prompts are in the `prompts/` directory. Edit them to adjust system instructions or to add
examples. The script will load these files at runtime; if a file is missing it falls back to an inline default.

Tips:
- Keep system prompts concise and include an example of valid output when appropriate.
- For prompt-only models, emphasize `"Return ONLY strict JSON"` to avoid commentary that interferes with parsing.

---

## Memory (per-model transcripts)

The memory manager stores an array of interaction entries in `memory/data/<model_name>.json`.
You can inspect these JSON files to review model transcripts and diagnose failures. Use
the helper in `memory/memory_manager.py` to read or append programmatically:

```python
from memory.memory_manager import read_memory
print(read_memory('qwen2.5:3b'))
```

Optional Chroma DB integration
--------------------------------

If you prefer a vector-backed memory, the project includes an optional Chroma integration
(`memory/chroma_memory.py`). If the `chromadb` package is installed, the top-level
`memory` package will automatically use Chroma instead of the file-backed storage.

To enable Chroma usage:

```powershell
pip install chromadb
```

Note: The included Chroma adapter uses a deterministic hash-to-vector function for demo
purposes (no external embedder required). For production, replace the hashing function with
real semantic embeddings (OpenAI embeddings, sentence-transformers, etc.).

---

## How selection and judge work

- Selection: `select_best_model(results, expected)` computes a score for each candidate using
  three signals: correctness (binary), latency (normalized), and robustness (success/no error). You
  can tune weights in the code.

- Judge: `evaluate_models()` asks the `JUDGE_MODEL` to evaluate candidates. The judge receives the
  claim, policy, expected decision and the candidates' outputs and returns a strict JSON verdict. Use
  `prompts/judge_system.txt` to edit judge instructions.

---

## Python bytecode files (`.pyc`) — what they are and how to create them

When Python imports a module it compiles it to bytecode and stores this in a `.pyc` file under
an `__pycache__` folder. `.pyc` files speed up subsequent imports because the interpreter can load
the compiled bytecode directly.

You do not need to create `.pyc` files manually. To compile all Python files in the project (force
creation of `.pyc` files), run:

```powershell
python -m compileall -q .
```

This will create `__pycache__` folders with `.pyc` files for imported modules. If you deploy
your application, including `.pyc` files is optional — they are regenerated on import if missing.

---

## Production recommendations

- Use `best_model.txt` produced by offline evaluation as the primary model selection for live traffic.
- Implement a production wrapper that reads `best_model.txt`, calls the model, and falls back to
  a pre-defined list of alternate models if the first is unavailable.
- Monitor latency, error rates and sample correctness regularly. Re-run offline experiments on new
  labeled data and update `best_model.txt` via a controlled process (canary/feature flag).

---

## Next steps / possible improvements

- Implement majority-vote ensemble among top-K models for production consensus.
- Expand the judge prompt to include examples of correct/incorrect JSON and reasons.
- Add unit tests for `safe_parse_json`, scorer and memory manager.
- Add a small `production_helper.py` that demonstrates safe live usage (reads `best_model.txt`, calls model, fallback chain).

If you want, I can implement any of the above and add tests and a short README for production usage.
