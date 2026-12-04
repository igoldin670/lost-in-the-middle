# Lost in the Middle on a Laptop

> Does a local language model find the same value when its entry moves to the middle of the prompt?

A small recreation of the synthetic key-value retrieval experiment in [Lost in the Middle](https://arxiv.org/html/2307.03172#S3). This is the second project in my paper recreation series, following [PrefDisco on a Laptop](https://github.com/igoldin670/PrefDisco).

[Laptop results](#laptop-results) · [Follow-up experiments](#follow-up-experiments) · [Runtime benchmark](#runtime-benchmark) · [Run it locally](#run-it-locally)

## Laptop results

Qwen3.8-27B returned the exact value in all 15 requests. There was no middle-position drop in this pilot.

| Target position | Correct value present | Exact match | Median request time |
| --- | ---: | ---: | ---: |
| Start | 5/5 | 5/5 | 32.5s |
| Middle | 5/5 | 5/5 | 32.3s |
| End | 5/5 | 5/5 | 32.4s |

The prompts were 2,739 to 2,784 tokens long. The model was quantized to UD-IQ2_XS and ran through CUDA-enabled llama.cpp on an RTX 3060 Laptop GPU with 6 GiB VRAM, using 30 layers on the GPU and the rest on the CPU. Request time includes processing the prompt and generating the answer.

This result covers five synthetic objects with 40 pairs each. The original paper started at 75 pairs and used 500 examples per tested length. Some models in the paper also performed nearly perfectly. In a RAG pipeline, this run most closely resembles looking up evidence that the retriever has already supplied.

[Download the 15 raw results](results/laptop.jsonl) · [Read the original experiment](https://arxiv.org/html/2307.03172#S3)

## Experiment

Five synthetic JSON objects each contain 40 random UUID key-value pairs. For each object, the model looks up the same key with the matching pair at the **start**, **middle**, and **end**. The distractors stay in the same relative order. The script shuffles request order within each case using a fixed seed.

```text
Start    [target]  [A]       [B]       [C]       [D]
Middle   [A]       [B]       [target]  [C]       [D]
End      [A]       [B]       [C]       [D]       [target]
```

All 15 requests use the same model, temperature of zero, and a 48-token output cap. It records the paper's scoring rule (whether the response contains the expected value) and a stricter check (whether the trimmed response is exactly that value). The original paper tested more examples and larger JSON objects.

This isolates one part of a retrieval-augmented generation (RAG) pipeline. A retriever finds relevant material. This pilot starts with the relevant entry already in the context and tests whether the model uses it at different positions.

## Follow-up experiments

### Matched context lengths

Run the same five cases at **40 and 60 pairs**. The shorter lists reproduce the original pilot prompts. Each longer list keeps the same target and the same 39 distractors in order, plus 20 new distractors. Each case covers start, middle, and end at both lengths, with six conditions shuffled in a reproducible order. Compare **30 fresh responses** to see which cases changed with length or position.

**Status:** The mock run produced all 30 cases and conditions. Live results are pending until the Qwen model drive is available. The original 40-pair results are above.

### Passage-based question answering

Ask five questions about a fictional community center. Each question sees the same 11 preselected notices in three orders. Exactly one notice contains the answer. The model gets the question after the passages and returns a short answer. These **15 requests** test the part of a RAG pipeline where the model reads material supplied by retrieval. [Passage fixture](data/passages.json) · [Paper's multi-document experiment](https://arxiv.org/html/2307.03172#S2)

**Status:** The mock run produced all 15 cases and conditions. Live results are pending until the Qwen model drive is available.

## Runtime benchmark

| Runtime | Laptop check | Output tokens/s |
| --- | --- | --- |
| llama.cpp | CUDA backend detects the RTX 3060. The Qwen3.8-27B model file is on the external drive. | Pending |
| Basalt | The v0.6.2 build check rejected the RTX 3060's CUDA capability 8.6. Basalt requires Blackwell capability 12.0 or 12.1. | Unavailable on this GPU |
| Strata | The SQ-10 setup plan reported about 20 GB needed on disk and 9 GB free. The Qwen3.8-Flash-Next plan reported about 74 GB needed. | Pending a larger model drive |

The original pilot took about 32 seconds per retrieval request, including prompt processing. The speed benchmark times output generation separately and reports tokens per second. [Benchmark commands, compatibility evidence, and a protocol for testing both engines on Blackwell](docs/runtime-benchmark.md)

## Run it locally

Python 3.9 or later is sufficient for the runner. Verify the experiment and the JSONL format without starting a model.

```bash
python3 -m unittest -v
python3 pilot.py --mock --output runs/mock.jsonl
python3 pilot.py --compare-lengths --mock --output runs/matched-lengths-mock.jsonl
python3 pilot.py --passages --mock --output runs/passages-mock.jsonl
```

Start your CUDA-enabled `llama-server` with the model you already used for PrefDisco. The runner defaults to Qwen3.8-27B in UD-IQ2_XS on a loopback OpenAI-compatible API. The [PrefDisco Linux instructions](https://github.com/igoldin670/PrefDisco#run-on-linux) cover the model and hardware.

```bash
llama-server --list-devices
MODEL_FILE='/path/to/Qwen3.8-27B-UD-IQ2_XS.gguf'
llama-server --model "$MODEL_FILE" --alias Qwen3.8-27B --host 127.0.0.1 \
  --port 9931 --ctx-size 5120 --parallel 1 --gpu-layers 30 \
  --batch-size 128 --ubatch-size 128 --cache-ram 0 --no-mmproj --reasoning off
```

Run the pilot in a separate terminal.

```bash
python3 pilot.py --output runs/laptop.jsonl
```

For the follow-up, run these commands in sequence. Each checks all formatted prompts using the local llama.cpp template and tokenizer before generating answers. It reserves the 48-token answer budget and 128 additional context tokens. An oversized prompt stops the run with its case and position.

```bash
python3 pilot.py --compare-lengths --output runs/matched-lengths.jsonl
python3 pilot.py --passages --output runs/passages.jsonl
```

Use a new output filename for each run. The runner keeps completed rows if a request fails. Mock output checks the runner and is generated without a model.

## How to read the results

Compare correct lookups out of five at each position and, for the length comparison, at each length. The primary score checks whether the expected text appears anywhere in the reply. The exact-match score requires the whole trimmed reply to equal the answer. Passage scores ignore differences in capitalization and repeated whitespace. Equal scores describe the tested model and prompts.
