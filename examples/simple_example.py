"""Train a tiny language model on examples/sample.txt and generate text.

Run from anywhere:  python examples/simple_example.py
"""

from pathlib import Path

from createllm import CreateLLM

HERE = Path(__file__).parent


def main():
    # A tiny model so this runs in about a minute on a CPU.
    llm = CreateLLM.train(
        str(HERE / "sample.txt"),
        epochs=20,
        save_dir=str(HERE / "checkpoints"),
        n_embd=64,
        block_size=64,
        n_layer=2,
        n_head=4,
        batch_size=16,
    )
    print(f"Model has {llm.model.n_params / 1e6:.2f}M parameters")

    text = llm.generate("Once upon a time", max_new_tokens=100, temperature=0.8, top_k=50)
    print(f"\nGenerated text:\n{text}")

    # Later, reload the trained model without retraining:
    #   llm = CreateLLM.load("examples/checkpoints")


if __name__ == "__main__":
    main()
