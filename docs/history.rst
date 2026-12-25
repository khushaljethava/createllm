.. meta::
   :description: Release history and changelog for createllm, the Python library for training GPT-style language models from scratch.

Changelog
=========

All notable changes to this project will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[0.2.0] - Unreleased
--------------------

Added
~~~~~
* ``CreateLLM``: train, load and generate in one line each
* BPE tokenizer option (``createllm[bpe]``), KV-cache generation, and new
  sampling controls: min-p, no-repeat n-grams, banned word sequences,
  frequency and presence penalties
* Optional TensorBoard logging and per-epoch ``metrics.jsonl``
* ONNX export, FastAPI serving helper, and ``createllm benchmark``

Changed
~~~~~~~
* Requires Python 3.10 or later
* Checkpoints and tokenizers load with ``torch.load(weights_only=True)``, so a
  file can't run code when loaded. BPE tokenizers saved by earlier versions
  must be re-saved.
* Tokenizer files are named ``tokenizer.pt``; ``--vocab-path`` still works as
  an alias for ``--tokenizer-path``

Fixed
~~~~~
* Training used a learning rate 25 times lower than requested, so models
  barely learned. On the bundled sample text, best validation loss improves
  from 2.96 to 1.89 with the same settings.
* Cached generation produced wrong tokens once the text grew past
  ``block_size``
* ``repetition_penalty`` made repeated tokens *more* likely when their score
  was negative, and penalized a token once per occurrence
* Generated text could contain ``<pad>``, ``<unk>`` and other special tokens
* Resuming with a larger ``--max-epochs`` crashed
* ``CreateLLM.train()`` returned the last epoch's weights instead of the best
  checkpoint's
* LoRA adapters were randomly initialized instead of starting at zero; new
  ``mark_only_lora_as_trainable()`` freezes everything else for fine-tuning
* ONNX export
* TorchScript export works again on PyTorch versions that include TorchScript.
  It is now deprecated, because PyTorch has removed TorchScript; use
  ``export_onnx()`` instead.
* Importing createllm configured the root logger and reset PyTorch's random
  seed; generation no longer prints a progress bar
* BPE training failed on small files and on lines longer than about 4,000
  characters
* Very small ``warmup_steps`` values crashed the learning-rate scheduler

[0.1.9] - 2024-01-31
--------------------

Added
~~~~~
* OneCycleLR scheduler for more efficient training
* Advanced text generation with temperature, top-k, and top-p sampling
* Built-in validation and early stopping
* Automatic device selection (CPU/GPU)
* Improved checkpointing system
* Better error handling and logging

Changed
~~~~~~~
* Updated model architecture for better performance
* Improved tokenization process
* Enhanced training progress tracking
* Better memory management
* More efficient data loading

Fixed
~~~~~
* Fixed learning rate scheduler configuration
* Resolved validation dataset length issues
* Fixed text generation tensor shape issues
* Improved error messages and logging
* Fixed device handling in text generation

[0.1.8] - 2024-01-30
--------------------

Added
~~~~~
* Support for custom model configurations
* Improved documentation
* Better type hints
* More comprehensive tests

Changed
~~~~~~~
* Updated package structure
* Improved code organization
* Enhanced error handling
* Better logging system

Fixed
~~~~~
* Fixed installation issues
* Resolved dependency conflicts
* Fixed documentation formatting
* Improved test coverage

[0.1.7] - 2024-01-29
--------------------

Added
~~~~~
* Basic model architecture
* Simple text generation
* Basic training functionality
* Initial documentation

Changed
~~~~~~~
* Improved code structure
* Enhanced error handling
* Better logging
* Updated dependencies

Fixed
~~~~~
* Fixed basic bugs
* Improved error messages
* Enhanced stability
* Fixed documentation issues

[0.1.0] - 2024-01-28
--------------------

Added
~~~~~
* Initial release
* Basic package structure
* Core functionality
* Basic documentation

[Unreleased]
------------

Added
~~~~~
* None

Changed
~~~~~~~
* None

Fixed
~~~~~
* None

Deprecated
~~~~~~~~~~
* None

Removed
~~~~~~~
* None

Security
~~~~~~~~
* None
