"""Engine backends. Each exposes `tokenizer` and `generate(prompt_ids, loras, max_new_tokens, stop)`."""


def load_backend(engine: str, model: str, **kwargs):
    if engine == "hf":
        from prag_serve.backends.hf import HFBackend

        return HFBackend(model, **kwargs)
    if engine == "vllm":
        from prag_serve.backends.vllm import VLLMBackend

        return VLLMBackend(model, **kwargs)
    if engine == "sglang":
        from prag_serve.backends.sglang import SGLangBackend

        return SGLangBackend(model, **kwargs)
    raise ValueError(f"Unknown engine: {engine}")
