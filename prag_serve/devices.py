"""Where models run. The selected GPUs (--gpus, i.e. CUDA_VISIBLE_DEVICES) hold one copy of the model
together, so a model larger than one GPU still fits: inference engines shard it with tensor
parallelism, training code spreads its layers over the GPUs."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def gpu_count() -> int:
    return torch.cuda.device_count()


def load(model: str, dtype=torch.float32):
    """Tokenizer and model, layers spread over the visible GPUs (CPU when there is none)."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    net = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, device_map="auto" if gpu_count() else None)
    return tokenizer, net


def isolated(fn, *args):
    """fn(*args) in a fresh process, so all of its GPU memory is released when it returns."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(fn, *args).result()
