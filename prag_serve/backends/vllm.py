"""vLLM backend, tensor-parallel over the visible GPUs. vLLM mounts one LoRA per request, so the
k document LoRAs are merged by rank concatenation, written as a PEFT adapter under /dev/shm, and
passed as a LoRARequest.

`generate` is thread-safe: call it from many threads and the async engine batches the requests.
"""

import asyncio
from collections import OrderedDict
import itertools
import shutil
import tempfile
import threading
from pathlib import Path

from prag_serve.devices import gpu_count
from prag_serve.lora import LoRA, concat, save_peft


class VLLMBackend:
    def __init__(self, model: str, *, max_lora_rank=16, max_loras=32, max_cpu_loras=256,
                 dtype="bfloat16", gpu_memory_utilization=0.8, max_model_len=4096, **engine_args):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        self.model_name = model
        self.max_cpu_loras = max_cpu_loras
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        args = AsyncEngineArgs(
            model=model, enable_lora=True, max_lora_rank=max_lora_rank, max_loras=max_loras,
            max_cpu_loras=max_cpu_loras, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len, **{"tensor_parallel_size": max(gpu_count(), 1), **engine_args},
        )
        self.engine = self._run(self._create(AsyncLLMEngine, args))
        self.tokenizer = self._run(self._tokenizer())
        self._dir = Path(tempfile.mkdtemp(prefix="prag-vllm-", dir="/dev/shm"))
        self._adapters: OrderedDict = OrderedDict()  # key -> (LoRARequest, refs)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._requests = itertools.count()

    async def _create(self, cls, args):
        return cls.from_engine_args(args)

    async def _tokenizer(self):
        tokenizer = self.engine.get_tokenizer()
        return await tokenizer if asyncio.iscoroutine(tokenizer) else tokenizer

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _lora_request(self, loras: list[tuple[LoRA, float]]):
        """Merged adapter for this LoRA combination; reused while it stays in the local cache."""
        from vllm.lora.request import LoRARequest

        if not loras:
            return None
        key = tuple((id(l), w) for l, w in loras)
        with self._lock:
            if key in self._adapters:
                self._adapters.move_to_end(key)
                return self._adapters[key][0]
            lora_id = next(self._ids)
        path = self._dir / str(lora_id)
        save_peft(concat(loras), path, self.model_name)
        request = LoRARequest(f"prag-{lora_id}", lora_id, str(path))
        with self._lock:
            # keep references so id() keys stay valid while cached
            self._adapters[key] = (request, [l for l, _ in loras])
            while len(self._adapters) > self.max_cpu_loras:
                _, (old, _) = self._adapters.popitem(last=False)
                shutil.rmtree(old.lora_path, ignore_errors=True)
        return request

    def reset(self):
        """Forget merged adapters so later requests use fresh adapter ids (cold LoRA cache)."""
        with self._lock:
            for request, _ in self._adapters.values():
                shutil.rmtree(request.lora_path, ignore_errors=True)
            self._adapters.clear()

    async def _generate(self, prompt_ids, lora_request, max_new_tokens, stop):
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop=list(stop))
        final = None
        async for out in self.engine.generate(
            {"prompt_token_ids": prompt_ids}, params, f"req-{next(self._requests)}",
            lora_request=lora_request,
        ):
            final = out
        return final.outputs[0].text

    def generate(self, prompt_ids, loras, max_new_tokens=128, stop=()) -> str:
        return self._run(self._generate(prompt_ids, self._lora_request(loras), max_new_tokens, stop))

    def close(self):
        shutdown = getattr(self.engine, "shutdown", None)
        if callable(shutdown):
            shutdown()
        shutil.rmtree(self._dir, ignore_errors=True)
