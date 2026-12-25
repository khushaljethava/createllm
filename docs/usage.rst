.. meta::
   :description: How to use createllm to train a GPT-style language model on your own text in Python: the CreateLLM API, model size settings, training options, text generation parameters, checkpoints and the command line.

Usage Guide
===========

This guide covers everything createllm can do, from the one-line API to every
training and generation setting. For complete, copy-paste recipes see
:doc:`examples`.

The one-line API: CreateLLM
---------------------------

:class:`~createllm.createllm.CreateLLM` wraps the whole pipeline (reading text,
tokenizing, building the model, training, saving and generating) in three
methods:

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.train("my_data.txt", epochs=5)      # train and save to ./checkpoints
   text = llm.generate("Once upon a time", max_new_tokens=100)
   llm = CreateLLM.load("checkpoints")                 # reload later, no retraining

``CreateLLM.train()`` accepts these settings:

===================  ===============  ==========================================================
Argument             Default          What it does
===================  ===============  ==========================================================
``input_file``       (required)       Path to a UTF-8 text file to train on.
``epochs``           ``5``            Passes over the training data.
``save_dir``         ``checkpoints``  Where checkpoints and the tokenizer are saved.
``tokenizer_type``   ``"char"``       ``"char"`` or ``"bpe"`` (needs ``createllm[bpe]``).
``n_embd``           ``384``          Embedding width. Must be divisible by ``n_head``.
``n_layer``          ``4``            Number of transformer blocks.
``n_head``           ``4``            Attention heads per block.
``block_size``       ``256``          Context length: how many tokens the model sees at once.
``dropout``          ``0.2``          Dropout rate, to reduce overfitting.
``batch_size``       ``64``           Sequences per training step.
``learning_rate``    ``3e-4``         Peak learning rate.
``seed``             ``1337``         Random seed for reproducible runs; ``None`` to skip.
===================  ===============  ==========================================================

``CreateLLM.generate()`` takes a prompt, ``max_new_tokens``, and any of the
:ref:`sampling-parameters` below. ``CreateLLM.load()`` reloads the newest
``checkpoint_epoch_N.pt`` and ``tokenizer.pt`` from a directory.

Use a separate ``save_dir`` for each training run, so ``load()`` can't pick up a
checkpoint from an older run.

How training works
------------------

Under the hood, createllm runs the same steps you would write by hand. You can
use each building block directly; see the low-level recipe in :doc:`examples`.

1. :class:`~createllm.createllm.TextFileProcessor` reads your text, builds a
   tokenizer, and splits the token IDs 90/10 into training and validation data.
2. :class:`~createllm.createllm.ModelConfig` sets the model's size, and
   :class:`~createllm.createllm.GPTLanguageModel` builds a decoder-only
   transformer: token and position embeddings, pre-LayerNorm transformer
   blocks with causal self-attention, and a final projection to the vocabulary.
3. :class:`~createllm.createllm.GPTTrainer` trains it to predict the next token
   with AdamW and a OneCycle learning-rate schedule. After each epoch it reports
   validation loss and perplexity, saves a checkpoint when validation loss
   improves, and stops early after 5 epochs without improvement.

Choosing a model size
---------------------

Bigger models learn more but need more data, memory and time. Some starting
points:

=====================  ==========================================  ===========================
Hardware               Settings                                    Approximate size
=====================  ==========================================  ===========================
Laptop CPU             ``n_embd=128, n_layer=2, block_size=64``    under 1M parameters
Consumer GPU (4-8 GB)  ``n_embd=384, n_layer=4, block_size=256``   about 7M parameters
Larger GPU (16 GB+)    ``n_embd=768, n_layer=8, block_size=512``   about 60M parameters
=====================  ==========================================  ===========================

The exact count depends on your vocabulary size; ``model.n_params`` reports it.
If validation loss stops improving while training loss keeps falling, the
model is overfitting: add data, raise ``dropout``, or use a smaller model.

Training options
----------------

:class:`~createllm.createllm.GPTTrainer` accepts these options in addition to
the model, data and config:

======================  ==========  ===================================================
Option                  Default     What it does
======================  ==========  ===================================================
``learning_rate``       ``3e-4``    Peak learning rate for the OneCycle schedule.
``batch_size``          ``64``      Sequences per step.
``accumulation_steps``  ``1``       Accumulate gradients over N steps before updating,
                                    for a larger effective batch on a small GPU.
``gradient_clip``       ``1.0``     Maximum gradient norm, for stability.
``warmup_steps``        ``1000``    Steps spent warming up the learning rate.
``use_amp``             ``True``    Mixed precision on CUDA. Ignored on CPU.
``num_workers``         ``0``       DataLoader worker processes.
``log_dir``             ``None``    Write TensorBoard logs here (``pip install tensorboard``).
``seed``                ``1337``    Random seed; ``None`` to skip seeding.
======================  ==========  ===================================================

``trainer.train(max_epochs, save_dir, resume_from=None)`` returns a list of
per-epoch metrics and also appends them to ``save_dir/metrics.jsonl``.

.. _sampling-parameters:

Text generation parameters
--------------------------

These work with both ``CreateLLM.generate()`` and ``GPTLanguageModel.generate()``:

=========================  ==========  ==============================================================
Parameter                  Default     Effect
=========================  ==========  ==============================================================
``max_new_tokens``         (required)  How many tokens to generate.
``temperature``            ``1.0``     Below 1 is more focused, above 1 more random. Must be > 0.
``top_k``                  ``None``    Sample only from the k most likely tokens.
``top_p``                  ``None``    Nucleus sampling: the smallest set of tokens whose
                                       probabilities add up to p, in (0, 1].
``min_p``                  ``None``    Drop tokens less likely than ``min_p`` times the top token.
``no_repeat_ngram_size``   ``0``       Never repeat an n-gram of this length.
``frequency_penalty``      ``0.0``     Penalize tokens in proportion to how often they appeared.
``presence_penalty``       ``0.0``     Penalize any token that has already appeared.
``bad_words_ids``          ``None``    Token-ID sequences that must never be generated.
``eos_token_id``           ``None``    Stop when this token is generated.
``use_cache``              ``True``    Reuse attention keys and values for faster generation.
=========================  ==========  ==============================================================

.. note::

   In version 0.2.0, cached generation becomes inaccurate once the prompt plus
   the generated text is longer than ``block_size``. For long outputs, pass
   ``use_cache=False``. This is fixed in an upcoming release.

Checkpoints and saved files
---------------------------

Training writes these files to ``save_dir``:

* ``checkpoint_epoch_N.pt``: model weights, model config, optimizer and
  scheduler state, written each time validation loss improves.
* ``tokenizer.pt``: the tokenizer, needed to encode prompts and decode output.
* ``metrics.jsonl``: one line of loss and perplexity per epoch.
* ``run_config.json``: the command-line settings (CLI runs only).

Files are loaded with ``torch.load(weights_only=True)``, so loading a
checkpoint can't run code hidden in the file.

Command line
------------

Installing createllm adds a ``createllm`` command with three subcommands.

``createllm train``
   Train from ``--input-file`` (one file) or ``--input-glob`` (patterns), with
   ``--save-dir``, ``--max-epochs``, ``--batch-size``, ``--learning-rate``,
   ``--block-size``, ``--n-embd``, ``--n-layer``, ``--n-head``, ``--dropout``,
   ``--accumulation-steps``, ``--tokenizer-type`` (``char`` or ``bpe``),
   ``--bpe-vocab-size``, ``--log-dir`` and ``--resume-from``. ``--config``
   loads any of these from a JSON or YAML file.

``createllm generate``
   Generate from ``--checkpoint`` and ``--tokenizer-path`` with ``--prompt``,
   ``--max-new-tokens``, ``--temperature``, ``--top-k``, ``--top-p``,
   ``--min-p`` and ``--use-cache``.

``createllm benchmark``
   Measure generation speed for ``--checkpoint`` and ``--tokenizer-path``.

Run ``createllm <command> --help`` for the full list. To resume an interrupted
run, pass ``--resume-from`` with the same ``--max-epochs`` as the original run.

Troubleshooting
---------------

Out of memory
   Lower ``batch_size`` (and raise ``accumulation_steps`` to keep the same
   effective batch), or shrink ``block_size``, ``n_embd`` or ``n_layer``.

Output is gibberish
   The model is undertrained or too small for the data. Train for more epochs,
   add more text, or increase the model size. Check that validation loss in
   ``metrics.jsonl`` is still falling.

Output repeats itself
   Try ``no_repeat_ngram_size=3``, a ``frequency_penalty`` around 0.3, or a
   slightly higher ``temperature``.

BPE training fails with ``!sentences_.empty()``
   sentencepiece skips lines longer than about 4,000 characters. Make sure your
   text has line breaks, for example one paragraph per line.

Training is slow
   Use a CUDA GPU if you have one: createllm uses it automatically, with mixed
   precision. Check with ``python -c "import torch; print(torch.cuda.is_available())"``.

Getting help
------------

Search or open an issue on
`GitHub <https://github.com/khushaljethava/createllm/issues>`_, including your
code, the full error message, and your Python, PyTorch and createllm versions.
