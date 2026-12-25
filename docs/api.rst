.. meta::
   :description: API reference for createllm: CreateLLM, ModelConfig, TextFileProcessor, GPTLanguageModel and GPTTrainer, the classes for training a GPT-style language model in Python.

API Reference
=============

.. module:: createllm.createllm

Every class lives in the ``createllm.createllm`` module. The main ones are also
importable from the package root: ``from createllm import CreateLLM``.

High-level API
--------------

.. autoclass:: createllm.createllm.CreateLLM
   :members:

Configuration
-------------

.. autoclass:: createllm.createllm.ModelConfig
   :members:
   :undoc-members:

Tokenizer and data
------------------

.. autoclass:: createllm.createllm.TextFileProcessor
   :members:

.. autoclass:: createllm.createllm.TextDataset
   :members:

Model
-----

.. autoclass:: createllm.createllm.GPTLanguageModel
   :members: forward, generate, save_model, load_model, export_onnx, export_torchscript, mark_only_lora_as_trainable

Training
--------

.. autoclass:: createllm.createllm.GPTTrainer
   :members: train

Serving and benchmarking
------------------------

.. autofunction:: createllm.createllm.create_fastapi_app

.. autofunction:: createllm.createllm.benchmark_generation
