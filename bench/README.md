# Benchmarks

Each method is run on HotpotQA in the setup of its paper. The bench records build time per stage,
then F1, throughput and latency on vLLM and SGLang, over an engine × mode × top-k × concurrency grid.

## Setup

- **Data**: the HotpotQA set of the PRAG paper. It is the first 300 dev questions (248 bridge,
  52 comparison), each with its top-3 BM25 passages from the DPR Wikipedia dump: 896 unique passages.
  Every method builds its library from these passages.
- **Model**: Llama-3.2-1B-Instruct.
- **Hardware**: every number comes from **one A800 80GB**, with each run pinned to a single GPU.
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
| Closed-book | 17.9 / 4.4 / 0.33 | 18.5 / 16.3 / 0.35 | 18.1 / 50.5 / 0.43 | 18.5 / 120.0 / 0.62 |
| Standard RAG | 28.7 / 4.4 / 0.26 | 28.8 / 16.8 / 0.27 | 28.7 / 50.0 / 0.36 | 29.2 / 105.7 / 0.59 |
| PRAG | 11.8 / 2.1 / 0.56 | 13.7 / 6.3 / 0.71 | 12.2 / 12.5 / 1.45 | 12.8 / 12.1 / 5.34 |
| PRAG, combine | 17.8 / 2.0 / 0.57 | 17.8 / 5.9 / 0.75 | 18.1 / 11.3 / 1.58 | 17.0 / 10.9 / 6.08 |
| OSD | 20.0 / 2.9 / 0.32 | 19.7 / 8.6 / 0.46 | 19.3 / 15.2 / 1.02 | 20.3 / 14.7 / 4.10 |
| OSD, combine | 35.3 / 4.9 / 0.10 | 35.1 / 11.9 / 0.17 | 35.4 / 18.4 / 0.38 | 35.2 / 16.8 / 2.73 |
| ReGrad | 29.9 / 20.6 / 0.05 | 30.0 / 45.3 / 0.09 | 29.9 / 47.0 / 0.33 | 30.0 / 43.9 / 1.33 |
| ReGrad closed-book | 15.7 / 67.8 / 0.01 | 15.4 / 196.6 / 0.02 | 15.7 / 633.4 / 0.02 | 15.7 / 1490.4 / 0.03 |

### SGLang

| Method | Concurrency 1 | Concurrency 4 | Concurrency 16 | Concurrency 64 |
|---|---|---|---|---|
| Closed-book | 19.3 / 4.0 / 0.35 | 19.4 / 13.6 / 0.40 | 19.1 / 34.5 / 0.57 | 19.4 / 78.9 / 0.97 |
| Standard RAG | 28.3 / 4.2 / 0.27 | 28.8 / 14.0 / 0.33 | 28.4 / 35.3 / 0.50 | 28.3 / 74.5 / 0.81 |
| PRAG | 11.6 / 2.6 / 0.44 | 14.4 / 10.8 / 0.33 | 16.6 / 22.8 / 0.64 | 16.9 / 26.4 / 2.20 |
| PRAG, combine | 17.3 / 2.6 / 0.44 | 18.1 / 9.3 / 0.39 | 21.3 / 19.4 / 0.70 | 19.7 / 22.9 / 2.43 |
| OSD | 20.3 / 3.7 / 0.25 | 19.6 / 13.4 / 0.24 | 19.6 / 23.8 / 0.55 | 19.0 / 27.3 / 1.90 |
| OSD, combine | 35.1 / 6.1 / 0.08 | 35.6 / 16.7 / 0.13 | 35.2 / 24.3 / 0.42 | 35.3 / 26.8 / 1.64 |
| ReGrad | 30.2 / 21.2 / 0.05 | 28.2 / 36.3 / 0.11 | 26.5 / 36.3 / 0.42 | 26.6 / 34.1 / 1.75 |
| ReGrad closed-book | 15.7 / 43.2 / 0.02 | 15.4 / 88.0 / 0.04 | 15.7 / 250.6 / 0.05 | 15.7 / 793.2 / 0.06 |

### Top-1 passage

F1 at concurrency 16, vLLM / SGLang:

| Method | Top-1 |
|---|---|
| Standard RAG | 25.0 / 25.8 |
| PRAG | 21.7 / 19.3 |
| PRAG, combine | 29.8 / 30.1 |
| OSD | 20.0 / 20.5 |
| OSD, combine | 31.6 / 32.4 |
| ReGrad | 27.6 / 23.7 |

### Build (896 passages)

| Method | One-time setup | Augmentation | Per-passage parameters | Total |
|---|---|---|---|---|
| PRAG | none | 69 s (22 passages failed and are skipped) | 1.95 s per passage, 1,711 s | about 30 min |
| OSD | Task LoRA, 54 s | 171 s with the 8B model (10 failed) | 1.97 s per passage, 1,749 s | about 33 min |
| ReGrad | meta-training, 75,400 s (21 h) | none | 0.08 s per passage, 82 s | 82 s after meta-training |

vLLM start-up takes about 37 s. BM25 retrieval takes about 0.2 ms per query.

## Comparison with the papers

- **PRAG**: the paper reports HotpotQA total F1 of 26.7 for standard RAG, 20.0 for PRAG and 26.9 for
  PRAG combine (Table 1, LLaMA-1B, top-3). Our standard RAG is 28.7. Our top-**1** PRAG (21.7) and
  PRAG combine (29.8) are close to the paper's top-3 numbers, while our top-3 PRAG is lower.
  - The likely reason: from the second question on, the original code mounts only the first
    passage's LoRA, so the paper's numbers effectively come from a single LoRA.
  - prag-serve sums all three LoRAs, as the paper describes, and with a 1B model the summed adapter
    answers worse.
- **OSD**: the paper reports its main results as a figure over top-k, without numbers in the text. It
  finds that OSD improves on PRAG, which holds here as well (19.3 vs 12.2 at top-3, 35.4 with combine).
- **ReGrad**: 29.9 F1, about 14 points over its closed-book baseline and slightly above standard RAG.
- **SGLang vs vLLM**: on SGLang, ReGrad's F1 drops as concurrency grows (30.2 → 26.6), while on vLLM it
  stays flat. The other methods vary by a few points across concurrency on both engines, an effect of
  batching in bf16.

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
CUDA_VISIBLE_DEVICES=0 bench/run_hotpot.sh prag-hotpot                # data, PRAG library, grids, baselines
CUDA_VISIBLE_DEVICES=0 bench/run_osd.sh osd-hotpot prag-hotpot        # OSD, on the same passages
CUDA_VISIBLE_DEVICES=1 bench/run_meta.sh regrad-meta                  # ReGrad meta-training, about 21 h
CUDA_VISIBLE_DEVICES=1 bench/run_regrad.sh regrad-hotpot prag-hotpot $PRAG_WORK/runs/regrad-meta
```

`bench/run_meta.sh` resumes from its last checkpoint when it is run again. For ReGrad + ICL, add
`--regrad-context` to it; `run_regrad.sh` then evaluates the `combine` mode.
