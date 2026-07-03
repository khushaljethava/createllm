# createllm improvement pass — design

Date: 2026-07-03
Status: approved

## Goal

One pass over the createllm package: fix defects and metadata, remove cruft,
add two high-value features, rewrite the README for discoverability (SEO), and
replace the stale Sphinx docs with content that matches the real API. Version
bumps to 0.2.0.

## Scope

### 1. Cleanup & fixes

- Delete the stale nested `createllm/createllm/` directory (accidental old copy
  of the whole project).
- `pyproject.toml`:
  - `requires-python = ">=3.9"` (torch>=2.0 requires it; 3.7 claim is wrong).
  - Remove the bogus `dataclasses` dependency (stdlib since 3.7).
  - Add `keywords` for PyPI search (llm, gpt, transformer, train, language model,
    pytorch, text generation, from scratch).
  - Update classifiers (3.9–3.12, drop 3.7/3.8).
  - Add optional extras: `serve = [fastapi, uvicorn, pydantic]`,
    `bpe = [sentencepiece]`, `yaml = [pyyaml]`.
  - Version 0.2.0 (also in `src/createllm/__init__.py` if present).
- `src/createllm/createllm.py`:
  - Remove module-level `torch.manual_seed(1337)` import side effect; seed in
    the trainer (`seed` param, default 1337) and CLI instead.
  - Fix `export_onnx`: export via a small wrapper module that takes only
    `input_ids` and returns logits (current code passes `targets=None`
    positionally, which breaks ONNX tracing).
- README/CLI mismatch: README references `vocab.pt` and `--vocab-path`; the CLI
  writes `tokenizer.pt` and prefers `--tokenizer-path`. Align README to code.

### 2. New features

- **`CreateLLM` high-level class** (in `createllm.py`, exported from
  `__init__.py`):
  - `CreateLLM.train(input_file, epochs=5, save_dir="checkpoints", **kwargs)`
    → classmethod: reads, tokenizes, trains, saves tokenizer; returns a ready
    instance.
  - `CreateLLM.load(save_dir)` → classmethod: loads latest checkpoint +
    tokenizer from a training dir.
  - `llm.generate(prompt, max_new_tokens=100, **sampling_kwargs) -> str`.
  - Thin wrapper (~80 lines) over TextFileProcessor / GPTLanguageModel /
    GPTTrainer. No new behavior, just ergonomics.
- **`createllm serve` CLI subcommand**: `--checkpoint`, `--tokenizer-path`,
  `--host`, `--port`. Wires the existing `create_fastapi_app` factory to
  uvicorn. Errors clearly if fastapi/uvicorn missing.

Dropped (YAGNI): gradient checkpointing — target model sizes don't need it.

### 3. README rewrite

- H1 + keyword-rich tagline: "Train your own GPT-style language model from
  scratch in Python — on your own data, on your own machine."
- Badges: PyPI version, Python versions, license, downloads.
- Table of contents.
- 30-second quickstart using `CreateLLM` (3 lines of code).
- Feature list (merge the bolted-on "Advanced Features Added" tail into it).
- Full usage section (low-level API), CLI reference incl. serve, config table.
- FAQ section (SEO long-tail): difference vs nanoGPT / Hugging Face, data size
  needed, CPU training, commercial use.
- Architecture note, limitations, contributing, license.

### 4. Docs overhaul (`docs/`)

- `index.rst`: real landing page with toctree.
- `installation.rst`: pip install + extras.
- `usage.rst`: quickstart, training, generation, CLI, serving.
- New `api.rst`: autodoc for ModelConfig, TextFileProcessor, GPTLanguageModel,
  GPTTrainer, CreateLLM.
- `history.rst`: 0.2.0 entry.
- Remove/neutralize dead cookiecutter references.

## Testing

- Existing tests must pass.
- New tests: CreateLLM train/generate/load roundtrip on a tiny corpus (1 epoch,
  tiny config), serve parser wiring, ONNX export smoke test (skip if onnx
  missing).
- Run: `pytest`.

## Non-goals

- No module split (single file stays; import path stability matters for
  published package).
- No new heavy dependencies.
- No gradient checkpointing, W&B, or HF datasets integration this pass.
