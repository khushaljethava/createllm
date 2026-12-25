"""Top-level package for createllm."""

__author__ = """Khushal Jethava"""
__email__ = "khushaljethwa14@gmail.com"
__version__ = "0.2.0"

from .createllm import CreateLLM, GPTLanguageModel, GPTTrainer, ModelConfig, TextDataset, TextFileProcessor, main

__all__ = [
    'ModelConfig',
    'TextDataset',
    'TextFileProcessor',
    'GPTLanguageModel',
    'GPTTrainer',
    'CreateLLM',
    'main',
]
