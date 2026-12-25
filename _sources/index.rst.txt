:og:description: Train your own GPT-style language model from scratch on your own text, in Python with PyTorch. pip install createllm and train in three lines.

.. meta::
   :description: createllm is a Python library to train your own GPT-style language model from scratch on your own text, with PyTorch. Install with pip and train in three lines.
   :keywords: train LLM from scratch, train your own language model, custom LLM Python, GPT from scratch, PyTorch transformer, text generation, createllm

createllm: Train Your Own GPT-Style LLM from Scratch in Python
==============================================================

.. image:: https://img.shields.io/pypi/v/createllm.svg
   :target: https://pypi.org/project/createllm/
   :alt: PyPI version

.. image:: https://img.shields.io/pypi/pyversions/createllm.svg
   :target: https://pypi.org/project/createllm/
   :alt: Supported Python versions

.. image:: https://img.shields.io/pypi/l/createllm.svg
   :target: https://github.com/khushaljethava/createllm/blob/main/LICENSE
   :alt: MIT license

**createllm** is an open-source Python library for training a GPT-style language
model **from scratch on your own text**. Point it at a text file, and it builds the
tokenizer, trains a decoder-only transformer in PyTorch, saves checkpoints, and
generates text. It runs on a laptop CPU for small models and on a CUDA GPU for
bigger ones.

Use it to learn how large language models work end to end, to build a small
domain-specific model, or to experiment with transformer training without
writing the training loop yourself.

Quickstart: train a language model in 30 seconds
------------------------------------------------

.. code-block:: bash

   pip install createllm

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.train("my_data.txt", epochs=5)
   print(llm.generate("Once upon a time", max_new_tokens=100))

   # Later, reload the trained model without retraining:
   llm = CreateLLM.load("checkpoints")

``my_data.txt`` can be any plain UTF-8 text: books, documentation, chat logs,
code. See :doc:`usage` for every option and :doc:`examples` for complete recipes.

Features
--------

* **One-line training** with :class:`~createllm.createllm.CreateLLM`, or full
  control with the lower-level model, tokenizer and trainer classes.
* **Tokenizers:** character-level out of the box, or BPE (byte-pair encoding)
  via ``pip install "createllm[bpe]"``.
* **Modern transformer:** pre-LayerNorm blocks and PyTorch's fused
  scaled-dot-product attention.
* **Training:** AdamW, OneCycle learning-rate schedule, gradient clipping,
  gradient accumulation, mixed precision (AMP) on CUDA, early stopping, and
  resumable checkpoints.
* **Metrics:** loss and perplexity per epoch in ``metrics.jsonl``, plus optional
  TensorBoard logging.
* **Text generation:** KV-cache, temperature, top-k, top-p (nucleus), min-p,
  no-repeat n-grams, banned word sequences, and frequency/presence penalties.
* **Export and serve:** ONNX export, and a FastAPI app factory for an HTTP
  ``/generate`` endpoint.
* **Command line:** ``createllm train``, ``createllm generate`` and
  ``createllm benchmark``.

How createllm works
-------------------

1. **Read and tokenize.** Your text is split into tokens (characters or BPE
   pieces), then into a 90% training and 10% validation set.
2. **Build the model.** A decoder-only transformer, the same family as GPT-2,
   sized by :class:`~createllm.createllm.ModelConfig`: embedding width, number of
   layers and heads, and context length.
3. **Train.** The model learns to predict the next token. After each epoch,
   createllm measures validation loss and saves a checkpoint whenever it improves.
4. **Generate.** Give it a prompt and it predicts one token at a time, using the
   sampling settings you choose.

Frequently asked questions
--------------------------

How is createllm different from nanoGPT?
   nanoGPT is a minimal training script that you copy and edit. createllm is a
   pip-installable library: tokenizer, trainer, checkpointing, generation
   controls and a CLI are already built in, so you call an API instead of
   maintaining a fork.

Should I train from scratch or fine-tune a pretrained model?
   A model trained from scratch only knows your data. That is ideal for
   learning, for full control, or for narrow domains. If you need broad general
   knowledge, fine-tuning an existing pretrained model will give better results
   for far less compute.

How much training data do I need?
   A character-level model picks up spelling and style from a few megabytes of
   text. For fluent, coherent output, plan on tens of megabytes or more, and a
   larger model to match.

Can I train on a CPU?
   Yes. Small models (a few million parameters) train on a laptop CPU. A CUDA
   GPU is much faster and enables mixed precision automatically.

Where are trained models saved?
   In ``save_dir`` (``checkpoints`` by default): ``checkpoint_epoch_N.pt`` for
   each improvement, ``tokenizer.pt``, and ``metrics.jsonl``.

Can I use createllm commercially?
   Yes. createllm is MIT licensed. Rights to a model you train also depend on
   the license of the text you train it on.

Documentation
-------------

.. toctree::
   :maxdepth: 2

   installation
   usage
   examples
   api
   contributing
   history
   authors

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
