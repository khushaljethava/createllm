.. meta::
   :description: Copy-paste createllm examples: train a language model on your own text, use a BPE tokenizer, tune text generation, train from the command line, serve a model over HTTP, and export to ONNX.

Examples
========

Complete recipes you can copy and run. Each assumes ``pip install createllm``
and a UTF-8 text file to train on.

Train a language model on your own text
---------------------------------------

The shortest path from a text file to generated text:

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.train("my_data.txt", epochs=10, save_dir="checkpoints")
   print(llm.generate("The meaning of life is", max_new_tokens=200))

Choose the model size to match your data and hardware. These are the
:class:`~createllm.createllm.CreateLLM` defaults, which suit a GPU:

.. code-block:: python

   llm = CreateLLM.train(
       "my_data.txt",
       epochs=10,
       n_embd=384,      # width of each token's vector
       n_layer=4,       # transformer blocks
       n_head=4,        # attention heads; n_embd must be divisible by n_head
       block_size=256,  # context length in tokens
       dropout=0.2,
       batch_size=64,
       learning_rate=3e-4,
   )

On a CPU, start much smaller, for example ``n_embd=128, n_layer=2,
block_size=64, batch_size=16``.

Use a BPE tokenizer
-------------------

The default character tokenizer works on any text. A BPE (byte-pair encoding)
tokenizer learns sub-word pieces, so each token carries more meaning and the
model sees more text per context window. Install the extra first:

.. code-block:: bash

   pip install "createllm[bpe]"

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.train("my_data.txt", epochs=10, tokenizer_type="bpe")

The tokenizer is saved as ``checkpoints/tokenizer.pt`` and reloaded
automatically by ``CreateLLM.load()``.

Control how text is generated
-----------------------------

The same model can write focused or creative text depending on the sampling
settings:

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.load("checkpoints")

   # Focused: low temperature, keep only the most likely tokens
   print(llm.generate("Once upon a time", max_new_tokens=150, temperature=0.7, top_k=40))

   # Creative: higher temperature with nucleus sampling
   print(llm.generate("Once upon a time", max_new_tokens=150, temperature=1.1, top_p=0.95))

   # Less repetitive: block repeated 3-grams and penalize frequent tokens
   print(llm.generate(
       "Once upon a time",
       max_new_tokens=150,
       no_repeat_ngram_size=3,
       frequency_penalty=0.3,
   ))

See :ref:`sampling-parameters` for what each setting does.

Full control with the lower-level API
-------------------------------------

Use the building blocks directly to change anything ``CreateLLM`` doesn't
expose, such as gradient accumulation or TensorBoard logging:

.. code-block:: python

   import torch
   from createllm.createllm import GPTLanguageModel, GPTTrainer, ModelConfig, TextFileProcessor, device

   processor = TextFileProcessor("my_data.txt")
   text = processor.read_file()
   train_data, val_data, vocab_size, encode, decode = processor.tokenize(text)

   config = ModelConfig(vocab_size=vocab_size, n_embd=256, n_layer=4, n_head=4, block_size=128)
   model = GPTLanguageModel(config)
   print(f"{model.n_params / 1e6:.1f}M parameters")

   trainer = GPTTrainer(
       model, train_data, val_data, config,
       batch_size=32,
       accumulation_steps=4,  # effective batch size of 128
       log_dir="runs/exp1",   # TensorBoard; needs `pip install tensorboard`
   )
   history = trainer.train(max_epochs=10, save_dir="checkpoints")
   processor.save_tokenizer("checkpoints/tokenizer.pt")  # needed to reload the model later

   prompt = torch.tensor([encode("Hello")], dtype=torch.long, device=device)
   print(decode(model.generate(prompt, max_new_tokens=100)[0].tolist()))

Train from the command line
---------------------------

Train on one file, or on many with a glob pattern (quote it so your shell
doesn't expand it):

.. code-block:: bash

   createllm train --input-file my_data.txt --save-dir checkpoints --max-epochs 10
   createllm train --input-glob "corpus/*.txt" --tokenizer-type bpe --save-dir checkpoints

Resume an interrupted run from its last checkpoint. Use the same
``--max-epochs`` as the original run: the learning-rate schedule is planned for
that many epochs, so a larger value fails when the schedule runs out.

.. code-block:: bash

   createllm train --input-file my_data.txt --save-dir checkpoints --max-epochs 10 \
       --resume-from checkpoints/checkpoint_epoch_4.pt

Generate from a checkpoint:

.. code-block:: bash

   createllm generate --checkpoint checkpoints/checkpoint_epoch_9.pt \
       --tokenizer-path checkpoints/tokenizer.pt \
       --prompt "Once upon a time" --max-new-tokens 200 --temperature 0.8 --top-k 40

Keep training settings in a config file
---------------------------------------

Any ``createllm train`` option can go in a JSON or YAML file. Keys use the
option names, with underscores or dashes:

.. code-block:: json

   {
     "input_file": "my_data.txt",
     "save_dir": "checkpoints",
     "max_epochs": 10,
     "n_embd": 256,
     "n_layer": 6,
     "n_head": 8,
     "block_size": 256,
     "tokenizer_type": "bpe"
   }

.. code-block:: bash

   createllm train --config train.json

Values in the config file override the same options given on the command line.
YAML needs ``pip install "createllm[yaml]"``.

Serve a model over HTTP
-----------------------

Install the serving extra, then wrap a trained model in a FastAPI app:

.. code-block:: bash

   pip install "createllm[serve]"

.. code-block:: python

   import uvicorn
   from createllm import CreateLLM
   from createllm.createllm import create_fastapi_app

   llm = CreateLLM.load("checkpoints")
   app = create_fastapi_app(llm.model, llm.processor)
   uvicorn.run(app, host="127.0.0.1", port=8000)

Then call it:

.. code-block:: bash

   curl -X POST http://127.0.0.1:8000/generate \
        -H "Content-Type: application/json" \
        -d '{"prompt": "Once upon a time", "max_new_tokens": 100}'

The response is JSON: ``{"text": "Once upon a time..."}``.

Export to ONNX
--------------

Export the model to run it with ONNX Runtime or other ONNX tools. The export
takes token IDs and returns next-token logits:

.. code-block:: python

   from createllm import CreateLLM

   llm = CreateLLM.load("checkpoints")
   llm.model.export_onnx("model.onnx")

Measure generation speed
------------------------

.. code-block:: bash

   createllm benchmark --checkpoint checkpoints/checkpoint_epoch_9.pt \
       --tokenizer-path checkpoints/tokenizer.pt --max-new-tokens 128 --use-cache

This prints the elapsed time, the number of new tokens, and tokens per second.
