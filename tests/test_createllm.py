import os

import pytest
import torch

from createllm.createllm import (
    GPTLanguageModel,
    GPTTrainer,
    ModelConfig,
    TextFileProcessor,
    _build_arg_parser,
    benchmark_generation,
)


def test_model_initialization():
    model = GPTLanguageModel(ModelConfig(vocab_size=1000))
    assert model.n_params > 0


def test_text_processor_char_tokenize_roundtrip(tmp_path):
    txt = "Hello world"
    fp = tmp_path / "a.txt"
    fp.write_text(txt, encoding="utf-8")
    p = TextFileProcessor(str(fp))
    text = p.read_file()
    train, val, vocab, _, _ = p.tokenize(text, tokenizer_type="char")
    assert len(train) > 0 and len(val) > 0 and vocab > 0
    assert p.decode(p.encode(txt)) == txt


def test_text_processor_bpe_fallback_if_missing():
    p = TextFileProcessor()
    _, _, vocab, _, _ = p.tokenize("abc abc abc", tokenizer_type="bpe", bpe_vocab_size=32)
    assert vocab > 0
    assert p.tokenizer_type in {"bpe", "char"}


def test_tokenizer_save_load(tmp_path):
    p = TextFileProcessor()
    p.tokenize("abcabc")
    tok = tmp_path / "tokenizer.pt"
    p.save_tokenizer(str(tok))
    q = TextFileProcessor()
    q.load_tokenizer(str(tok))
    assert q.decode(q.encode("abc")) == "abc"


def test_bpe_tokenizer_save_load(tmp_path):
    pytest.importorskip("sentencepiece")
    text = "the quick brown fox jumps over the lazy dog. " * 50
    p = TextFileProcessor()
    p.tokenize(text, tokenizer_type="bpe", bpe_vocab_size=60)
    tok = tmp_path / "tokenizer.pt"
    p.save_tokenizer(str(tok))
    q = TextFileProcessor()
    q.load_tokenizer(str(tok))
    assert q.tokenizer_type == "bpe"
    assert q.decode(q.encode("the lazy dog")) == "the lazy dog"


def test_model_forward_pass():
    config = ModelConfig(vocab_size=1000)
    model = GPTLanguageModel(config)
    x = torch.randint(0, config.vocab_size, (4, 8))
    y = torch.randint(0, config.vocab_size, (4, 8))
    logits, loss = model(x, y)
    assert logits.shape == (4, 8, config.vocab_size)
    assert loss is not None


def test_generate_with_cache_and_sampling_options():
    config = ModelConfig(vocab_size=64, n_embd=64, n_layer=2, n_head=4, block_size=16)
    model = GPTLanguageModel(config)
    x = torch.randint(0, config.vocab_size, (1, 4))
    out = model.generate(
        x,
        max_new_tokens=4,
        use_cache=True,
        min_p=0.01,
        no_repeat_ngram_size=2,
        bad_words_ids=[[1], [2, 3]],
        frequency_penalty=0.1,
        presence_penalty=0.1,
    )
    assert out.shape[1] >= 8


def test_generation_arg_validation():
    model = GPTLanguageModel(ModelConfig(vocab_size=32))
    x = torch.randint(0, 32, (1, 4))
    with pytest.raises(ValueError):
        model.generate(x, max_new_tokens=2, temperature=0)
    with pytest.raises(ValueError):
        model.generate(x, max_new_tokens=2, top_p=2)
    with pytest.raises(ValueError):
        model.generate(x, max_new_tokens=2, min_p=2)


def test_lora_adapter_save_load(tmp_path):
    config = ModelConfig(vocab_size=64, n_embd=64, n_layer=1, n_head=4, block_size=16, lora_r=4)
    model = GPTLanguageModel(config)
    path = tmp_path / "lora.pt"
    model.save_lora_adapters(str(path))
    model.load_lora_adapters(str(path))
    assert path.exists()


def test_trainer_metrics_and_resume(tmp_path):
    config = ModelConfig(vocab_size=32, n_embd=32, n_layer=1, n_head=4, block_size=8)
    model = GPTLanguageModel(config)
    train_data = torch.randint(0, config.vocab_size, (200,))
    val_data = torch.randint(0, config.vocab_size, (100,))
    trainer = GPTTrainer(model, train_data, val_data, config, batch_size=16)
    trainer._save_checkpoint(str(tmp_path), epoch=0, val_loss=1.2, val_perplexity=3.3)
    start = trainer._load_checkpoint(os.path.join(str(tmp_path), "checkpoint_epoch_0.pt"))
    assert start == 1
    loss, ppl = trainer._validate()
    assert loss >= 0 and ppl >= 1


def test_benchmark_generation_runs():
    config = ModelConfig(vocab_size=64, n_embd=64, n_layer=1, n_head=4, block_size=16)
    model = GPTLanguageModel(config)
    x = torch.randint(0, config.vocab_size, (1, 4))
    stats = benchmark_generation(model, x, max_new_tokens=4, use_cache=True)
    assert stats["new_tokens"] >= 1


def test_onnx_export(tmp_path):
    onnx = pytest.importorskip("onnx")
    config = ModelConfig(vocab_size=64, n_embd=32, n_layer=1, n_head=4, block_size=16)
    model = GPTLanguageModel(config)
    path = tmp_path / "model.onnx"
    model.export_onnx(str(path))
    onnx.checker.check_model(onnx.load(str(path)))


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


def test_fastapi_generate_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from createllm.createllm import create_fastapi_app

    p = TextFileProcessor()
    _, _, vocab, _, _ = p.tokenize("hello world " * 20)
    model = GPTLanguageModel(ModelConfig(vocab_size=vocab, n_embd=32, n_layer=1, n_head=4, block_size=16))
    r = TestClient(create_fastapi_app(model, p)).post("/generate", json={"prompt": "hello", "max_new_tokens": 3})
    assert r.status_code == 200, r.text
    assert r.json()["text"].startswith("hello")


def test_cli_parser_commands():
    parser = _build_arg_parser()
    tr = parser.parse_args(["train", "--input-file", "data.txt", "--config", "cfg.json"])
    assert tr.command == "train"
    gn = parser.parse_args(["generate", "--checkpoint", "a.pt", "--tokenizer-path", "tok.pt", "--prompt", "hi"])
    assert gn.command == "generate"


# --- regression tests for known bugs ---------------------------------------


def _tiny_trainer(tmp_path, lr=1e-3):
    config = ModelConfig(vocab_size=32, n_embd=32, n_layer=1, n_head=4, block_size=8, dropout=0.0)
    data = torch.randint(0, 32, (400,))
    return GPTTrainer(GPTLanguageModel(config), data, data[:100], config, learning_rate=lr, batch_size=16, warmup_steps=1)


def test_onecycle_peaks_at_requested_learning_rate(tmp_path):
    trainer = _tiny_trainer(tmp_path, lr=1e-3)
    trainer.train(max_epochs=1, save_dir=str(tmp_path))
    assert trainer.optimizer.param_groups[0]["max_lr"] == pytest.approx(1e-3)


def test_resume_with_more_epochs_than_original_run(tmp_path):
    trainer = _tiny_trainer(tmp_path)
    trainer.train(max_epochs=2, save_dir=str(tmp_path))
    ckpt = max(tmp_path.glob("checkpoint_epoch_*.pt"), key=lambda q: int(q.stem.rsplit("_", 1)[-1]))
    resumed = _tiny_trainer(tmp_path)
    history = resumed.train(max_epochs=4, save_dir=str(tmp_path), resume_from=str(ckpt))
    assert len(history) >= 1


def test_cached_generation_matches_uncached_past_block_size():
    torch.manual_seed(0)
    model = GPTLanguageModel(ModelConfig(vocab_size=16, n_embd=32, n_layer=2, n_head=4, block_size=8, dropout=0.0))
    x = torch.randint(0, 16, (1, 3))
    cached = model.generate(x, max_new_tokens=20, top_k=1, use_cache=True)
    uncached = model.generate(x, max_new_tokens=20, top_k=1, use_cache=False)
    assert torch.equal(cached, uncached)


def test_repetition_penalty_discourages_seen_tokens():
    from createllm.createllm import _apply_repetition_penalty

    logits = torch.tensor([[-1.0, 2.0, 0.5]])
    out = _apply_repetition_penalty(logits.clone(), torch.tensor([[0, 1, 1]]), 2.0)
    # seen tokens 0 and 1 both become less likely (negative logits go down, positive go down), once each
    assert torch.allclose(out, torch.tensor([[-2.0, 1.0, 0.5]]))


def test_generated_text_has_no_special_tokens(tmp_path):
    from createllm.createllm import CreateLLM

    p = TextFileProcessor()
    _, _, vocab, _, _ = p.tokenize("abcdefgh " * 30)
    model = GPTLanguageModel(ModelConfig(vocab_size=vocab, n_embd=32, n_layer=1, n_head=4, block_size=16))
    text = CreateLLM(model, p).generate("abc", max_new_tokens=300, use_cache=False)
    for tok in ("<pad>", "<unk>", "<s>", "</s>", "<mask>"):
        assert tok not in text


def test_import_does_not_configure_root_logging():
    import subprocess
    import sys

    code = "import logging, createllm; print(len(logging.getLogger().handlers))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"


def test_lora_adapters_start_as_identity_and_can_train_alone():
    torch.manual_seed(0)
    model = GPTLanguageModel(ModelConfig(vocab_size=32, n_embd=32, n_layer=1, n_head=4, block_size=8, lora_r=4))
    attn = model.blocks[0].attn.query
    assert torch.count_nonzero(attn.lora_b.weight) == 0  # adapter adds nothing until trained
    model.mark_only_lora_as_trainable()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="TorchScript removed from this PyTorch version")
def test_torchscript_export_roundtrip(tmp_path):
    model = GPTLanguageModel(ModelConfig(vocab_size=32, n_embd=32, n_layer=1, n_head=4, block_size=8))
    path = tmp_path / "model.pt"
    with pytest.warns(DeprecationWarning):
        model.export_torchscript(str(path))
    loaded = torch.jit.load(str(path))
    assert loaded(torch.randint(0, 32, (1, 5))).shape == (1, 5, 32)


def test_bpe_handles_very_long_lines():
    pytest.importorskip("sentencepiece")
    p = TextFileProcessor()
    text = "the quick brown fox jumps over the lazy dog " * 400  # one ~18k-char line
    _, _, vocab, _, _ = p.tokenize(text, tokenizer_type="bpe", bpe_vocab_size=60)
    assert p.tokenizer_type == "bpe" and vocab > 0
