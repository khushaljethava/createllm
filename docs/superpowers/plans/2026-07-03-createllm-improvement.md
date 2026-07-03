# createllm Improvement Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix defects/metadata, remove cruft, add a `CreateLLM` high-level API and a `createllm serve` CLI command, and rewrite README + Sphinx docs; bump to 0.2.0.

**Architecture:** All library code stays in the single module `src/createllm/createllm.py` (published import path must not change). New `CreateLLM` class wraps the existing `TextFileProcessor`/`GPTLanguageModel`/`GPTTrainer`. The serve subcommand wires the existing `create_fastapi_app` factory to uvicorn.

**Tech Stack:** Python ≥3.9, PyTorch ≥2.0, pytest; optional: sentencepiece, fastapi/uvicorn/pydantic, pyyaml.

## Global Constraints

- `requires-python = ">=3.9"`; version `0.2.0` everywhere.
- No new required dependencies; fastapi/uvicorn/sentencepiece/pyyaml remain optional extras.
- Single-module layout: do not split `src/createllm/createllm.py`.
- Run tests with `python -m pytest tests/ -q` from repo root.
- Spec: `docs/superpowers/specs/2026-07-03-createllm-improvement-design.md`.

---

### Task 1: Repo cleanup + pyproject metadata

**Files:**
- Delete: `createllm/` (the stale nested project copy containing `pyproject.toml`, `src/`, `tests/`, `docs/`, `README.md`, `.github/`, `.travis.yml`, `ruff.toml`)
- Modify: `pyproject.toml`
- Modify: `src/createllm/__init__.py`

**Interfaces:**
- Consumes: nothing.
- Produces: version string `0.2.0` in `pyproject.toml` and `__init__.py` (`__version__ = "0.2.0"`); optional extras named `serve`, `bpe`, `yaml`.

- [ ] **Step 1: Verify the nested directory is a stale copy, then delete it**

Run: `git log --oneline -3 -- createllm/ && diff -q createllm/src/createllm/createllm.py src/createllm/createllm.py | head -1`
Expected: diff reports the files differ (nested one is old). Then:

```bash
git rm -r -q createllm/
```

- [ ] **Step 2: Update pyproject.toml**

Apply these changes to `[project]`:
- `version = "0.2.0"`
- `requires-python = ">=3.9"`
- dependencies: remove `"dataclasses>=0.6"` and `"typing-extensions>=4.5.0"` (unused); keep torch, tqdm, numpy.
- add below `requires-python`:

```toml
keywords = [
    "llm", "gpt", "transformer", "language-model", "pytorch",
    "text-generation", "train-llm", "custom-llm", "nlp", "deep-learning",
]
```

- replace classifiers with:

```toml
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
```

- extend `[project.optional-dependencies]`:

```toml
serve = ["fastapi", "uvicorn", "pydantic"]
bpe = ["sentencepiece"]
yaml = ["pyyaml"]
```

- [ ] **Step 3: Update `src/createllm/__init__.py` version**

Set `__version__ = "0.2.0"` (add the attribute if missing, keep existing exports).

- [ ] **Step 4: Verify package still imports and tests pass**

Run: `python -c "import createllm; print(createllm.__version__)" && python -m pytest tests/ -q`
Expected: `0.2.0`, all tests pass.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "chore: remove stale nested project copy, fix packaging metadata, bump to 0.2.0"
```

### Task 2: Remove import-time seed; seed via trainer

**Files:**
- Modify: `src/createllm/createllm.py:34` (module-level `torch.manual_seed(1337)`)
- Modify: `GPTTrainer.__init__` (~line 514)
- Test: `tests/test_createllm.py`

**Interfaces:**
- Produces: `GPTTrainer(..., seed: Optional[int] = 1337)` — seeds torch when not None.

- [ ] **Step 1: Write the failing tests**

```python
def test_trainer_seed_param():
    config = ModelConfig(vocab_size=32, n_embd=32, n_layer=1, n_head=4, block_size=8)
    model = GPTLanguageModel(config)
    data = torch.randint(0, 32, (100,))
    trainer = GPTTrainer(model, data, data, config, batch_size=8, seed=123)
    assert trainer is not None


def test_no_import_time_seed():
    import inspect
    import createllm.createllm as m
    src = inspect.getsource(m)
    head = src.split("class ModelConfig")[0]
    assert "torch.manual_seed" not in head
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_createllm.py::test_trainer_seed_param tests/test_createllm.py::test_no_import_time_seed -q`
Expected: FAIL (`seed` unexpected kwarg; seed present at module top).

- [ ] **Step 3: Implement**

Delete the module-level line `torch.manual_seed(1337)`. In `GPTTrainer.__init__`, add parameter `seed: Optional[int] = 1337` and as the first statement:

```python
if seed is not None:
    torch.manual_seed(seed)
```

- [ ] **Step 4: Run full test suite**

Run: `python -m pytest tests/ -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "fix: remove import-time torch.manual_seed; add seed param to GPTTrainer"
```

### Task 3: Fix ONNX export

**Files:**
- Modify: `src/createllm/createllm.py` (`GPTLanguageModel.export_onnx`, ~line 508)
- Test: `tests/test_createllm.py`

**Interfaces:**
- Produces: `export_onnx(path)` exporting a logits-only wrapper with input `input_ids`, output `logits`.

- [ ] **Step 1: Write the failing test**

```python
def test_onnx_export(tmp_path):
    onnx = pytest.importorskip("onnx")
    config = ModelConfig(vocab_size=64, n_embd=32, n_layer=1, n_head=4, block_size=16)
    model = GPTLanguageModel(config)
    path = tmp_path / "model.onnx"
    model.export_onnx(str(path))
    onnx.checker.check_model(onnx.load(str(path)))
```

- [ ] **Step 2: Run test**

Run: `python -m pytest tests/test_createllm.py::test_onnx_export -q`
Expected: FAIL or ERROR from the `(dummy, None)` targets arg (test skips if onnx not installed; `pip install onnx` in dev env if needed).

- [ ] **Step 3: Implement**

Replace `export_onnx` with:

```python
def export_onnx(self, path: str):
    self.eval()

    class _LogitsOnly(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids):
            logits, _ = self.inner(input_ids)
            return logits

    dummy = torch.randint(0, self.config.vocab_size, (1, min(8, self.config.block_size)), dtype=torch.long, device=next(self.parameters()).device)
    torch.onnx.export(_LogitsOnly(self), (dummy,), path, input_names=['input_ids'], output_names=['logits'], dynamic_axes={'input_ids': {0: 'batch', 1: 'seq'}, 'logits': {0: 'batch', 1: 'seq'}}, opset_version=17)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/ -q`
Expected: PASS (onnx test may skip if onnx absent).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "fix: ONNX export via logits-only wrapper with dynamic axes"
```

### Task 4: CreateLLM high-level class

**Files:**
- Modify: `src/createllm/createllm.py` (move `_build_model_from_checkpoint` above `GPTTrainer`; add `CreateLLM` after `GPTTrainer`)
- Modify: `src/createllm/__init__.py` (export `CreateLLM`)
- Test: `tests/test_createllm.py`

**Interfaces:**
- Consumes: `GPTTrainer(..., seed=...)` from Task 2; existing `TextFileProcessor`, `GPTLanguageModel`, `_build_model_from_checkpoint`.
- Produces:
  - `CreateLLM.train(input_file: str, epochs: int = 5, save_dir: str = "checkpoints", tokenizer_type: str = "char", n_embd=384, block_size=256, n_layer=4, n_head=4, dropout=0.2, batch_size=64, learning_rate=3e-4, seed=1337) -> "CreateLLM"`
  - `CreateLLM.load(save_dir: str) -> "CreateLLM"` (latest `checkpoint_epoch_*.pt` + `tokenizer.pt`)
  - `CreateLLM.generate(prompt: str, max_new_tokens: int = 100, **sampling_kwargs) -> str`

- [ ] **Step 1: Write the failing test**

```python
def test_createllm_end_to_end(tmp_path):
    from createllm.createllm import CreateLLM
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world. " * 200, encoding="utf-8")
    save_dir = tmp_path / "ckpt"
    llm = CreateLLM.train(str(corpus), epochs=1, save_dir=str(save_dir), n_embd=32, block_size=16, n_layer=1, n_head=4, batch_size=8)
    out = llm.generate("hello", max_new_tokens=5)
    assert isinstance(out, str) and len(out) >= len("hello")
    llm2 = CreateLLM.load(str(save_dir))
    out2 = llm2.generate("hello", max_new_tokens=5)
    assert isinstance(out2, str)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_createllm.py::test_createllm_end_to_end -q`
Expected: FAIL, ImportError.

- [ ] **Step 3: Implement**

Move `_build_model_from_checkpoint` (currently near the CLI code) above `GPTTrainer`. Add after `GPTTrainer`:

```python
class CreateLLM:
    """High-level one-object API: train, load, and generate."""

    def __init__(self, model: GPTLanguageModel, processor: TextFileProcessor):
        self.model = model.to(device)
        self.processor = processor

    @classmethod
    def train(cls, input_file: str, epochs: int = 5, save_dir: str = 'checkpoints', tokenizer_type: str = 'char', n_embd: int = 384, block_size: int = 256, n_layer: int = 4, n_head: int = 4, dropout: float = 0.2, batch_size: int = 64, learning_rate: float = 3e-4, seed: Optional[int] = 1337) -> 'CreateLLM':
        processor = TextFileProcessor(input_file)
        text = processor.read_file()
        if text is None:
            raise ValueError(f'Could not read training file: {input_file}')
        train_data, val_data, vocab_size, _, _ = processor.tokenize(text, tokenizer_type=tokenizer_type)
        config = ModelConfig(vocab_size=vocab_size, n_embd=n_embd, block_size=block_size, n_layer=n_layer, n_head=n_head, dropout=dropout)
        model = GPTLanguageModel(config)
        trainer = GPTTrainer(model, train_data, val_data, config, learning_rate=learning_rate, batch_size=batch_size, seed=seed)
        os.makedirs(save_dir, exist_ok=True)
        processor.save_tokenizer(os.path.join(save_dir, 'tokenizer.pt'))
        trainer.train(max_epochs=epochs, save_dir=save_dir)
        return cls(model, processor)

    @classmethod
    def load(cls, save_dir: str) -> 'CreateLLM':
        processor = TextFileProcessor()
        processor.load_tokenizer(os.path.join(save_dir, 'tokenizer.pt'))
        ckpts = sorted(glob(os.path.join(save_dir, 'checkpoint_epoch_*.pt')), key=lambda p: int(Path(p).stem.rsplit('_', 1)[-1]))
        if not ckpts:
            raise FileNotFoundError(f'No checkpoints found in {save_dir}')
        checkpoint = torch.load(ckpts[-1], map_location='cpu')
        model = _build_model_from_checkpoint(checkpoint, processor.vocab_size())
        return cls(model, processor)

    def generate(self, prompt: str, max_new_tokens: int = 100, **sampling_kwargs) -> str:
        ids = self.processor.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = self.model.generate(x, max_new_tokens=max_new_tokens, **sampling_kwargs)
        return self.processor.decode(y[0].tolist())
```

Add `CreateLLM` to the imports/`__all__` in `src/createllm/__init__.py`.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/ -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: CreateLLM high-level train/load/generate API"
```

### Task 5: `createllm serve` CLI subcommand

**Files:**
- Modify: `src/createllm/createllm.py` (`_build_arg_parser`, `main`)
- Test: `tests/test_createllm.py`

**Interfaces:**
- Consumes: `create_fastapi_app(model, processor)` (existing), `_build_model_from_checkpoint`.
- Produces: `createllm serve --checkpoint C --tokenizer-path T [--host 0.0.0.0] [--port 8000]`.

- [ ] **Step 1: Write the failing test**

```python
def test_cli_serve_parser():
    parser = _build_arg_parser()
    sv = parser.parse_args(["serve", "--checkpoint", "a.pt", "--tokenizer-path", "tok.pt", "--port", "9000"])
    assert sv.command == "serve" and sv.port == 9000 and sv.host == "0.0.0.0"
```

- [ ] **Step 2: Run test**

Run: `python -m pytest tests/test_createllm.py::test_cli_serve_parser -q`
Expected: FAIL (invalid choice 'serve').

- [ ] **Step 3: Implement**

In `_build_arg_parser`, after the benchmark subparser:

```python
sv = sub.add_parser('serve', help='Serve a trained model over HTTP (requires createllm[serve])')
sv.add_argument('--checkpoint', required=True)
sv.add_argument('--tokenizer-path', required=True)
sv.add_argument('--host', default='0.0.0.0')
sv.add_argument('--port', type=int, default=8000)
```

In `main()`, after the benchmark branch:

```python
elif args.command == 'serve':
    try:
        import uvicorn
    except ImportError as e:
        raise RuntimeError('uvicorn is required for serving: pip install "createllm[serve]"') from e
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    proc = TextFileProcessor()
    proc.load_tokenizer(args.tokenizer_path)
    model = _build_model_from_checkpoint(checkpoint, proc.vocab_size()).to(device)
    app = create_fastapi_app(model, proc)
    uvicorn.run(app, host=args.host, port=args.port)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/ -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: createllm serve CLI subcommand"
```

### Task 6: README rewrite (SEO)

**Files:**
- Rewrite: `README.md`

**Interfaces:**
- Consumes: `CreateLLM` API from Task 4, serve CLI from Task 5, `tokenizer.pt` naming.

- [ ] **Step 1: Rewrite README.md**

Write full prose, accurate to the code, with this structure:

1. H1 `# createllm — Train Your Own GPT-Style LLM from Scratch in Python` + one-paragraph tagline with keywords (train a language model on your own dataset, PyTorch, text generation, runs on a single GPU or CPU).
2. Badges: `![PyPI](https://img.shields.io/pypi/v/createllm)`, `![Python](https://img.shields.io/pypi/pyversions/createllm)`, `![License](https://img.shields.io/github/license/khushaljethava/createllm)`, `![Downloads](https://img.shields.io/pypi/dm/createllm)`.
3. Table of contents.
4. **Quickstart (30 seconds)**:

```python
from createllm import CreateLLM

llm = CreateLLM.train("my_data.txt", epochs=5)
print(llm.generate("Once upon a time", max_new_tokens=100))
```

plus reload later with `CreateLLM.load("checkpoints")`.
5. Features table (merge old "Advanced Features Added" bullets: char/BPE tokenizers, KV-cache generation, sampling controls incl. temperature/top-k/top-p/min-p/no-repeat-ngram/bad-words/frequency+presence penalties, LoRA adapters, AMP, OneCycleLR + grad accumulation, TensorBoard, TorchScript/ONNX export, FastAPI serving, streaming/memmap datasets).
6. Installation: `pip install createllm`; extras `createllm[serve]`, `createllm[bpe]`, `createllm[yaml]`.
7. Full API usage (updated low-level example: `tokenizer.pt`, `--tokenizer-path`, device handling — define `device` before use in the generation example).
8. CLI reference: train / generate / benchmark / serve with real flags.
9. Model configuration table (ModelConfig fields + guidance).
10. FAQ (SEO long-tail): "How is createllm different from nanoGPT?", "How is this different from fine-tuning a Hugging Face model?", "How much training data do I need?", "Can I train on CPU?", "Can I use the trained models commercially?" (MIT).
11. Architecture (decoder-only transformer, learned positional embeddings, pre-LN blocks, SDPA attention).
12. Limitations, Contributing, License, Acknowledgments.

- [ ] **Step 2: Verify the quickstart executes**

Run a scratch script that mirrors the quickstart against a tiny temp corpus with small kwargs (epochs=1, n_embd=32, block_size=16, n_layer=1, n_head=4, batch_size=8).
Expected: prints generated text without error.

- [ ] **Step 3: Commit**

```bash
git add README.md && git commit -m "docs: rewrite README as SEO-friendly landing page"
```

### Task 7: Sphinx docs overhaul

**Files:**
- Modify: `docs/index.rst`, `docs/installation.rst`, `docs/usage.rst`, `docs/history.rst`, `docs/conf.py`
- Create: `docs/api.rst`

**Interfaces:**
- Consumes: public API names — `ModelConfig`, `TextFileProcessor`, `GPTLanguageModel`, `GPTTrainer`, `CreateLLM`.

- [ ] **Step 1: Rewrite the .rst files**

- `index.rst`: project intro (2 paragraphs mirroring README tagline) + toctree: installation, usage, api, contributing, authors, history.
- `installation.rst`: `pip install createllm`; extras section (`serve`, `bpe`, `yaml`); from-source install.
- `usage.rst`: quickstart with `CreateLLM`; low-level training walkthrough; generation + sampling parameters; CLI reference (train/generate/benchmark/serve); serving section.
- `api.rst`:

```rst
API Reference
=============

.. automodule:: createllm.createllm
   :members: ModelConfig, TextFileProcessor, GPTLanguageModel, GPTTrainer, CreateLLM
   :undoc-members:
```

- `history.rst`: add `0.2.0 (2026-07-03)` entry: CreateLLM API, serve command, ONNX fix, import-time seed fix, packaging metadata fixes, README/docs rewrite.
- `docs/conf.py`: ensure `extensions` includes `sphinx.ext.autodoc` and the top has:

```python
import os, sys
sys.path.insert(0, os.path.abspath('../src'))
```

- [ ] **Step 2: Build docs to verify**

Run: `pip show sphinx >/dev/null 2>&1 && sphinx-build -W --keep-going -b html docs docs/_build 2>&1 | tail -5 || echo "sphinx not installed; skipping build check"`
Expected: build succeeds (or check skipped).

- [ ] **Step 3: Commit**

```bash
git add docs/ && git commit -m "docs: rewrite Sphinx docs to match real API, add API reference"
```

### Task 8: Final verification

**Files:**
- None new; verification only.

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Full test suite**

Run: `python -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 2: CLI smoke test**

Run: `python -m createllm --help && python -m createllm train --help`
Expected: help text lists train, generate, benchmark, serve.

- [ ] **Step 3: Grep for stale references**

Run: `grep -rn "vocab\.pt\|vocab-path\|Python 3\.7" README.md docs/*.rst pyproject.toml || true`
Expected: no stale `vocab.pt` / Python 3.7 references remain (mentioning `--vocab-path` as a deliberate backward-compatible alias is acceptable).

- [ ] **Step 4: Commit any stragglers**

```bash
git add -A && git commit -m "chore: final pass fixes" || echo "clean"
```
