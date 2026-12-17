# prag-serve

**Parametric RAG as a tool.** Retrieval-augmented generation usually pastes the retrieved passages into the
prompt. Parametric RAG instead turns each passage into a small set of parameters ahead of time, a LoRA or a
gradient. To answer a question, it retrieves passages, combines their parameters into one adapter, and
mounts that adapter on the model.

prag-serve covers both halves:

- **build**: turn your own passages into a *library* of per-passage parameters on a GPU machine;
- **serve**: answer questions with that library on a standard inference engine (vLLM, SGLang, or
  Transformers). Retrieval, merging and mounting happen per request.

It implements three methods, each following its original paper and code:

| Method | Stored per passage | Adapter for a question (top-k passages) | You provide |
|---|---|---|---|
| [PRAG](https://arxiv.org/abs/2501.15915) | a LoRA trained on generated QA about the passage | sum of the k LoRAs | passages |
| [D-PRAG (OSD)](https://arxiv.org/abs/2604.26768) | a LoRA kept orthogonal to a shared Task LoRA | Task LoRA + mean of the k LoRAs | passages |
| [ReGrad](https://arxiv.org/abs/2606.15734) | the gradient of the passage's LM loss | θ₀ − γ·α·Σ gradients, with meta-learned θ₀ and step sizes α | passages + QA pairs with gold answers (for meta-training) |

Every method is prepared on your own model and data, so nothing has to be downloaded besides the model.
Models with a Llama-style FFN (`gate_proj` / `up_proj` / `down_proj`) are supported, for example the Llama,
Qwen and Mistral families.

## Install

Requires Linux, a CUDA GPU and Python ≥ 3.10.

```bash
git clone https://github.com/ljm30/prag-serve && cd prag-serve
uv sync --extra vllm --extra server                                         # vLLM
UV_PROJECT_ENVIRONMENT=.venvs/sglang uv sync --extra sglang --extra server  # SGLang, in its own environment
```

Install vLLM first: building PRAG and OSD libraries uses it to generate training data. SGLang is optional
and goes into a separate environment because the two need different PyTorch versions. Without uv:
`pip install -e ".[vllm,server]"`. The `server` extra is only needed for `prag serve`.

## Quick start

Passages go in JSONL, one document per line. Long documents are split into passages of about 100 words;
pass `--no-split` if your rows are already passages.

```json
{"id": "doc-1", "text": "Scott Derrickson (born July 16, 1966) is an American director, ..."}
```

```bash
# build a library: one command per method
prag build --model meta-llama/Llama-3.2-1B-Instruct --docs docs.jsonl --method prag --out prag_lib/
prag build --model meta-llama/Llama-3.2-1B-Instruct --docs docs.jsonl --method osd --out osd_lib/
prag build --model meta-llama/Llama-3.2-1B-Instruct --docs docs.jsonl --method regrad --qa qa.jsonl --out regrad_lib/

# ask
prag ask --library prag_lib/ --engine vllm "Who directed Doctor Strange?"
```

ReGrad also needs `qa.jsonl`, question–answer pairs (`{"question", "answer"}`) to meta-train on.

## Ways to answer

A library works the same way whichever method built it. There are four ways to use one; all except the
first start the engine once and keep it for every question.

**One question** from the command line. The engine starts, answers, and exits:

```bash
prag ask --library my_lib/ --engine vllm "Who directed Doctor Strange?"
```

**Interactive**: leave out the question, then type questions one per line. Questions can also be piped in:

```bash
prag ask --library my_lib/ --engine vllm
question> Who directed Doctor Strange?
```

**HTTP server**, OpenAI-compatible, for other programs and clients:

```bash
prag serve --library my_lib/ --engine vllm --port 8000
```

```bash
curl localhost:8000/ask -d '{"question": "Who directed Doctor Strange?"}' -H 'Content-Type: application/json'
# {"answer": "Scott Derrickson", "doc_ids": ["doc-1", ...]}
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(model="my_lib", messages=[{"role": "user", "content": "Who directed Doctor Strange?"}])
print(reply.choices[0].message.content)
```

The last user message is the question. Optional request fields `k` and `mode` (with the OpenAI client,
pass them in `extra_body`) choose how many passages to retrieve and the answer mode, and the response
also lists the passages used (`doc_ids`). Requests are answered concurrently, and vLLM and SGLang batch
them. Streaming is not supported.

**Python**, inside your own program:

```python
from prag_serve import Library, load_backend

lib = Library("my_lib/")
backend = load_backend("vllm", lib.meta["base_model"])   # or "sglang", "hf"
answer = lib.ask(backend, "Who directed Doctor Strange?", k=3)
print(answer.text, answer.doc_ids)
```

`lib.ask` can be called from many threads at once.

## Building a library

`prag build` runs these stages and times each one. The timings are appended to `build_stats.jsonl`.

1. **split** the documents into passages, skipping passages already in the library. Libraries can be
   extended, and an existing library keeps the settings it was built with.
2. **augment** (PRAG, OSD): the model rewrites each passage and writes QA pairs about it, with one vLLM
   engine. `--augment-model` uses a different model for this, as the OSD paper does with
   Llama-3-8B-Instruct. `--augment-file` reuses data that was already generated.
3. **set up** the method, once per library:
   - OSD trains the Task LoRA on 1,500 generated QA pairs (`--task-lora` reuses one);
   - ReGrad meta-trains the learner (`--meta-learner` reuses one). Meta-training saves a checkpoint every
     500 steps, and rerunning the same command resumes it.
4. **train** one LoRA per passage (PRAG, OSD), or compute one gradient per passage (ReGrad).
5. **index** the passages with BM25.

The two preparation steps also exist as separate commands, so their result can be shared across
libraries: `prag train-task` (OSD Task LoRA) and `prag train-meta` (ReGrad meta-learner).

### Settings

Every method setting defaults to the value in the original paper or code, and every setting is a flag
named `--<group>-<setting>`:

| Group | Covers | Examples |
|---|---|---|
| `augment` | training-data generation | `--augment-model`, `--augment-temperature` |
| `doc` | per-passage LoRAs (PRAG, OSD) | `--doc-rank`, `--doc-lr`, `--doc-epochs` |
| `osd` | Task LoRA and orthogonality loss | `--osd-lambda-orth`, `--osd-task-samples` |
| `regrad` | meta-learner, gradient bank, generation | `--regrad-batch-size`, `--regrad-context`, `--regrad-save-every` |

`prag build --help` lists all of them with their defaults. The settings a library was built with are
recorded in its `library.json`.

`--fewshot examples.json` switches PRAG and OSD to the chain-of-thought prompt of the PRAG paper.
`--regrad-context` trains ReGrad + ICL: the retrieved passages are also in the question prompt, both in
meta-training and when answering.

### GPUs

All commands take `--gpus 0,1` (default: all visible GPUs). The selected GPUs hold one copy of the
model together, so models larger than one GPU work too:

- vLLM and SGLang run tensor-parallel over the selected GPUs;
- training and the Transformers backend spread the layers over them (`device_map="auto"`).

Extra engine options go through `--engine-arg key=value`, for example `--engine-arg max_model_len=8192`.

## Engines and modes

| Engine | How the adapter is mounted |
|---|---|
| `vllm`, `sglang` | The k passages' parameters are merged into one standard LoRA adapter per request, which the engine loads and caches. |
| `hf` | Transformers. The adapter is applied directly to the model. Slower; no extra engine needed. |

`--mode prag` (default) answers from the parameters alone; `--mode combine` also puts the retrieved
passages in the prompt. A ReGrad library answers in the mode its meta-learner was trained for.

## Library layout

```text
my_lib/
  library.json            # base model, method, settings, generation settings
  docs.jsonl              # passages: {"id", "row", "text", "trained"}
  augment.jsonl           # generated training data (PRAG, OSD)
  init.safetensors        # LoRA initialisation shared by all passages (PRAG, OSD)
  loras/<row>.safetensors # one LoRA per passage, or one gradient (ReGrad); PEFT tensor names
  task.safetensors        # OSD Task LoRA
  regrad/                 # ReGrad meta-learner: init.safetensors, steps.pt, prompt.txt, config.json
  index/                  # BM25 index
  build_stats.jsonl       # per-build stage timings and hardware
```

## Benchmarks

HotpotQA, the 300-question set of the PRAG paper, with Llama-3.2-1B-Instruct, top-3 passages, and each
method in its paper's setup. Single A800 80GB, 16 concurrent requests.

| Method | F1, vLLM | F1, SGLang | Queries/s, vLLM | Queries/s, SGLang | Output tokens/s, vLLM | Output tokens/s, SGLang |
|---|---|---|---|---|---|---|
| Closed-book | 16.5 | 19.2 | 48.0 | 34.8 | 4,175 | 3,105 |
| Standard RAG | 28.2 | 28.4 | 50.1 | 35.0 | 4,149 | 2,944 |
| PRAG | 13.7 | 16.5 | 12.3 | 21.1 | 1,340 | 1,440 |
| PRAG, combine | 16.7 | 20.3 | 11.2 | 19.1 | 1,249 | 1,526 |
| OSD | 20.0 | 19.4 | 14.9 | 23.0 | 1,072 | 1,157 |
| OSD, combine | 35.4 | 34.9 | 18.1 | 24.0 | 637 | 526 |
| ReGrad | 30.4 | 26.3 | 45.4 | 30.4 | 139 | 95 |

Output tokens/s counts all answer tokens over the whole run, including adapter loading and prefill.
PRAG and OSD answer with a short chain of thought and ReGrad in a few tokens, so queries per second
also depend on answer length.

Building the 896-passage library takes about 30 minutes for PRAG and OSD. ReGrad needs 82 seconds,
after a one-time meta-training of 21 hours.

[bench/README.md](bench/README.md) has the full grids (top-1/3, concurrency 1–64, latency, tokens), the build
times, and how to reproduce them.

## Development

```bash
uv sync --extra dev && uv run pytest      # unit tests on a tiny CPU model
```

## Citation

If you use prag-serve, please cite the papers of the methods you use.

```bibtex
@inproceedings{su2025parametric,
  title     = {Parametric Retrieval Augmented Generation},
  author    = {Su, Weihang and Tang, Yichen and Ai, Qingyao and Yan, Junxi and Wang, Changyue and
               Wang, Hongning and Ye, Ziyi and Zhou, Yujia and Liu, Yiqun},
  booktitle = {Proceedings of the 48th International ACM SIGIR Conference on Research and
               Development in Information Retrieval},
  year      = {2025}
}

@misc{su2026decoupling,
  title         = {Decoupling Knowledge and Task Subspaces for Composable Parametric Retrieval
                   Augmented Generation},
  author        = {Su, Weihang and Zhang, Hanwen and Ai, Qingyao and Liu, Yiqun},
  year          = {2026},
  eprint        = {2604.26768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}

@inproceedings{su-etal-2026-retrievable,
  title     = {Retrievable Gradients: Continual Post-Training Without Cumulative Weight Drift},
  author    = {Su, Weihang and Kang, Jiacheng and Xu, Jingyan and Ai, Qingyao and Long, Jianming and
               Zhang, Hanwen and Du, Bangde and Cao, Xinyuan and Zhang, Min and Liu, Yiqun},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  pages     = {27407--27426},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.emnlp-main.1197/}
}
```

## License

MIT. See [LICENSE](LICENSE).
