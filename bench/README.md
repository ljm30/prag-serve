# Benchmarks

Each method is run on HotpotQA in the setup of its paper. The bench records build time per stage,
then F1, throughput and latency on vLLM and SGLang, over an engine × mode × top-k × concurrency grid.

## Setup

- **Data**: the HotpotQA set of the PRAG paper. It is the first 300 dev questions (248 bridge,
  52 comparison), each with its top-3 BM25 passages from the DPR Wikipedia dump: 896 unique passages.
  Every method builds its library from these passages.
- **Model**: Llama-3.2-1B-Instruct.
- **Hardware**: one A800 80GB GPU per run.
- **Metric**: F1 with PRAG's answer extraction. For ReGrad, the first line of the answer, as in its
  original evaluation.
- **Modes**:

  | Mode | Prompt | Parameters |
  |---|---|---|
  | `prag` | question only | method's adapter |
  | `combine` | question and passages | method's adapter |
  | `closed` (baseline) | question only | none |
  | `rag` (baseline) | question and passages | none |

  The baselines use PRAG's prompt. ReGrad has its own closed-book baseline with its own prompt.
- **Tokens**: prompt tokens are counted from the prompt sent to the engine; answer tokens by
  re-tokenizing the answer text. Each run's answers are saved in `predictions.jsonl`.
- **Latency**: from submitting a request to receiving the full answer. It includes merging the LoRAs
  and writing the adapter on a cache miss. The adapter cache is cleared before each configuration.

Method setups, following each paper:

| Method | Setup |
|---|---|
| PRAG | Self-augmentation by the 1B model. Chain-of-thought few-shot prompt (`fewshot/hotpotqa.json` of PRAG). LoRA rank 2, lr 3e-4, 1 epoch, fp32. |
| OSD | Augmentation by Llama-3-8B-Instruct, 4 QA pairs per passage. Task LoRA trained on the authors' released task data (`kit.json`, 1,500 samples). λ = 10. Documents weighted 1/k. |
| ReGrad | Meta-learner trained on the authors' mixed training data: 299,507 questions from 2WikiMultihopQA, HotpotQA, ComplexWebQuestions and PopQA, each with its top-3 passages. 18,720 steps, batch 16, lr 4e-4. Original Llama-3 prompt. Answers are capped at 20 tokens and stop at a newline. |

## Results

F1 / queries per second / median latency in seconds. Top-3 passages unless noted.

### vLLM

| Method | Concurrency 1 | Concurrency 4 | Concurrency 16 | Concurrency 64 |
|---|---|---|---|---|
| Closed-book | 17.9 / 4.4 / 0.33 | 17.8 / 16.1 / 0.35 | 16.5 / 48.0 / 0.44 | 18.7 / 107.4 / 0.64 |
| Standard RAG | 28.7 / 4.3 / 0.26 | 27.8 / 16.3 / 0.27 | 28.2 / 50.1 / 0.35 | 28.8 / 101.3 / 0.61 |
| PRAG | 12.6 / 1.9 / 0.59 | 13.1 / 6.1 / 0.72 | 13.7 / 12.3 / 1.44 | 13.0 / 11.9 / 5.40 |
| PRAG, combine | 17.6 / 2.0 / 0.57 | 17.6 / 5.9 / 0.75 | 16.7 / 11.2 / 1.58 | 18.0 / 10.5 / 6.16 |
| OSD | 19.8 / 2.6 / 0.36 | 19.6 / 8.4 / 0.47 | 20.0 / 14.9 / 1.02 | 20.6 / 13.5 / 4.51 |
| OSD, combine | 35.4 / 4.7 / 0.11 | 35.4 / 11.7 / 0.18 | 35.4 / 18.1 / 0.52 | 35.1 / 16.2 / 2.76 |
| ReGrad | 29.9 / 16.4 / 0.05 | 30.1 / 45.4 / 0.08 | 30.4 / 45.4 / 0.34 | 29.9 / 35.8 / 1.53 |
| ReGrad closed-book | 15.7 / 69.7 / 0.01 | 15.4 / 196.8 / 0.02 | 15.7 / 621.1 / 0.02 | 15.7 / 1538.2 / 0.03 |

### SGLang

| Method | Concurrency 1 | Concurrency 4 | Concurrency 16 | Concurrency 64 |
|---|---|---|---|---|
| Closed-book | 19.3 / 3.9 / 0.35 | 19.3 / 13.5 / 0.40 | 19.2 / 34.8 / 0.56 | 19.5 / 79.6 / 0.94 |
| Standard RAG | 28.3 / 4.2 / 0.27 | 28.6 / 13.7 / 0.35 | 28.4 / 35.0 / 0.51 | 27.8 / 72.8 / 0.85 |
| PRAG | 11.6 / 2.5 / 0.44 | 15.2 / 9.3 / 0.39 | 16.5 / 21.1 / 0.70 | 16.3 / 26.0 / 2.22 |
| PRAG, combine | 17.3 / 2.4 / 0.44 | 20.8 / 9.4 / 0.39 | 20.3 / 19.1 / 0.72 | 18.8 / 23.3 / 2.46 |
| OSD | 20.3 / 3.7 / 0.25 | 19.7 / 12.8 / 0.26 | 19.4 / 23.0 / 0.56 | 18.7 / 26.0 / 2.12 |
| OSD, combine | 35.1 / 6.1 / 0.08 | 36.0 / 16.3 / 0.13 | 34.9 / 24.0 / 0.43 | 34.9 / 26.1 / 1.67 |
| ReGrad | 30.2 / 13.1 / 0.05 | 27.3 / 31.0 / 0.13 | 26.3 / 30.4 / 0.52 | 26.5 / 30.7 / 1.95 |
| ReGrad closed-book | 15.7 / 41.2 / 0.02 | 15.4 / 88.2 / 0.04 | 15.7 / 249.9 / 0.05 | 16.0 / 770.2 / 0.06 |

### Top-1 passage

F1 at concurrency 16, vLLM / SGLang:

| Method | Top-1 |
|---|---|
| Standard RAG | 25.1 / 25.8 |
| PRAG | 20.6 / 18.3 |
| PRAG, combine | 29.7 / 29.4 |
| OSD | 19.2 / 20.6 |
| OSD, combine | 32.0 / 32.7 |
| ReGrad | 27.3 / 23.8 |

### Tokens

Top-3 passages. Prompt tokens are the same on both engines; answer tokens are at concurrency 16.

| Method | Prompt tokens | Answer tokens, vLLM / SGLang | Output tokens/s at concurrency 1, vLLM / SGLang | at concurrency 16, vLLM / SGLang |
|---|---|---|---|---|
| Closed-book | 841 | 87 / 89 | 374 / 354 | 4,175 / 3,105 |
| Standard RAG | 1264 | 83 / 84 | 358 / 350 | 4,149 / 2,944 |
| PRAG | 841 | 109 / 68 | 206 / 271 | 1,340 / 1,440 |
| PRAG, combine | 1264 | 111 / 80 | 220 / 270 | 1,249 / 1,526 |
| OSD | 841 | 72 / 50 | 184 / 261 | 1,072 / 1,157 |
| OSD, combine | 1270 | 35 / 22 | 171 / 213 | 637 / 526 |
| ReGrad | 82 | 3 / 3 | 50 / 40 | 139 / 95 |
| ReGrad closed-book | 82 | 3 / 3 | 187 / 111 | 1,658 / 675 |

PRAG and OSD use the chain-of-thought prompt of the PRAG paper and write a short reasoning before the
answer, so their answer length varies by method and engine. ReGrad uses its own short prompt and
answers in a few tokens. Queries per second therefore compare methods only together with answer
length: per output token, the adapter methods run slower than the baselines.

### Build (896 passages)

| Method | One-time setup | Augmentation | Per-passage parameters | Total |
|---|---|---|---|---|
| PRAG | none | 69 s (22 passages failed and are skipped) | 1.95 s per passage, 1,711 s | about 30 min |
| OSD | Task LoRA, 54 s | 171 s with the 8B model (10 failed) | 1.97 s per passage, 1,749 s | about 33 min |
| ReGrad | meta-training, 75,400 s (21 h) | none | 0.08 s per passage, 82 s | 82 s after meta-training |

vLLM start-up takes about 37 s. BM25 retrieval takes about 0.2 ms per query.

## Reproduce

The scripts expect two environments in the repository: `.venv` with the `vllm` extra and
`.venvs/sglang` with the `sglang` extra. They also need these variables, which can be put in
`local/env.sh` (not in git; the scripts source it when it exists):

| Variable | Meaning |
|---|---|
| `PRAG_WORK` | Working directory. Runs go to `$PRAG_WORK/runs/<name>`. |
| `PRAG_MODEL` | Path of Llama-3.2-1B-Instruct. |
| `PRAG_AUG_MODEL` | Path of Meta-Llama-3-8B-Instruct, for OSD. |

Inputs under `$PRAG_WORK`:

| Path | Source |
|---|---|
| `data/hotpot/prag-augmented300.json` | HotpotQA 300 with top-3 passages: the output of the PRAG repository's `src/augment.py` for `hotpotqa` / `total`. Only the questions and passages are used. |
| `vendor/PRAG/` | https://github.com/oneal2000/PRAG (few-shot examples) |
| `vendor/OSD/doc_aug.tar.gz` | the OSD release, https://github.com/oneal2000/OSD (task data `kit.json`) |
| `data/regrad/tasks.jsonl` | `python bench/regrad_data.py --src <ReGrad data_aug> --out ...`, from the ReGrad release |

Run them in order. Each run directory gets a `log.txt` with the host, the code version and the commands.

```bash
bench/run_hotpot.sh prag-hotpot            # data, PRAG library, grids, baselines
bench/run_osd.sh osd-hotpot prag-hotpot    # OSD, on the same passages
bench/run_meta.sh regrad-meta              # ReGrad meta-training, about 21 h
bench/run_regrad.sh regrad-hotpot prag-hotpot $PRAG_WORK/runs/regrad-meta
```

`bench/run_meta.sh` resumes from its last checkpoint when it is run again. For ReGrad + ICL, add
`--regrad-context` to it; `run_regrad.sh` then evaluates the `combine` mode.
