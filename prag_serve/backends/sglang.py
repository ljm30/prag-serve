"""SGLang backend, tensor-parallel over the visible GPUs. Like vLLM, SGLang applies one LoRA per
request, so the k document LoRAs are merged by rank concatenation, written as a PEFT adapter under
/dev/shm, loaded into the running engine by name, and unloaded when they fall out of the local cache.

`generate` is thread-safe: call it from many threads and the engine batches the requests.
"""

import asyncio
from collections import OrderedDict
import itertools
import shutil
import tempfile
import threading
from pathlib import Path

from prag_serve.devices import gpu_count
from prag_serve.lora import LoRA, TARGETS, concat, save_peft


class SGLangBackend:
    def __init__(self, model: str, *, max_lora_rank=16, max_loras_per_batch=32, max_loaded_loras=256,
                 dtype="bfloat16", mem_fraction_static=0.8, context_length=4096, **engine_args):
        self.model_name = model
        self.max_loaded_loras = max_loaded_loras
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        args = dict(
            model_path=model, enable_lora=True, max_lora_rank=max_lora_rank,
            lora_target_modules=list(TARGETS), max_loras_per_batch=max_loras_per_batch,
            max_loaded_loras=max_loaded_loras, dtype=dtype, mem_fraction_static=mem_fraction_static,
            context_length=context_length, **{"tp_size": max(gpu_count(), 1), **engine_args},
        )
        self.engine = self._run(self._create(args))  # created on our loop so it uses it
        self.tokenizer = self.engine.tokenizer_manager.tokenizer
        self._dir = Path(tempfile.mkdtemp(prefix="prag-sglang-", dir="/dev/shm"))
        self._adapters: OrderedDict = OrderedDict()  # key -> (future of adapter name, refs)
        self._ids = itertools.count(1)

    async def _create(self, args):
        import sglang

        return sglang.Engine(**args)

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def _load(self, loras, name):
        path = self._dir / name
        await asyncio.to_thread(save_peft, concat(loras), path, self.model_name)
        await self.engine.async_load_lora_adapter(name, str(path))
        return name

    async def _unload(self, future):
        name = await future
        await self.engine.async_unload_lora_adapter(name)
        shutil.rmtree(self._dir / name, ignore_errors=True)

    async def _adapter(self, loras: list[tuple[LoRA, float]]):
        """Name of the loaded merged adapter for this LoRA combination (loaded once, LRU-evicted)."""
        if not loras:
            return None
        key = tuple((id(l), w) for l, w in loras)
        if key in self._adapters:
            self._adapters.move_to_end(key)
        else:
            # keep references so id() keys stay valid while cached
            future = asyncio.ensure_future(self._load(loras, f"prag-{next(self._ids)}"))
            self._adapters[key] = (future, [l for l, _ in loras])
            while len(self._adapters) > self.max_loaded_loras - 1:
                _, (old, _) = self._adapters.popitem(last=False)
                await self._unload(old)
        return await self._adapters[key][0]

    async def _generate(self, prompt_ids, loras, max_new_tokens, stop):
        out = await self.engine.async_generate(
            input_ids=prompt_ids, lora_path=await self._adapter(loras),
            sampling_params={"temperature": 0.0, "max_new_tokens": max_new_tokens, "stop": list(stop)},
        )
        return out["text"]

    def generate(self, prompt_ids, loras, max_new_tokens=128, stop=()) -> str:
        return self._run(self._generate(prompt_ids, loras, max_new_tokens, stop))

    async def _reset(self):
        while self._adapters:
            _, (future, _) = self._adapters.popitem(last=False)
            await self._unload(future)

    def reset(self):
        """Unload merged adapters so later requests use fresh adapters (cold LoRA cache)."""
        self._run(self._reset())

    def close(self):
        self.reset()
        self.engine.shutdown()
        shutil.rmtree(self._dir, ignore_errors=True)
