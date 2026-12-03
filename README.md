# Lost in the Middle on a Laptop

> Does a local language model find the same value when its entry moves to the middle of the prompt?

A small recreation of the synthetic key-value retrieval experiment in [Lost in the Middle](https://arxiv.org/html/2307.03172#S3). This is the second project in my paper recreation series, following [PrefDisco on a Laptop](https://github.com/igoldin670/PrefDisco).

[Laptop results](#laptop-results) · [Experiment](#experiment) · [Run it locally](#run-it-locally) · [How to read the results](#how-to-read-the-results)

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

## Run it locally

Python 3.9 or later is sufficient for the runner. Verify the experiment and the JSONL format without starting a model.

```bash
python3 -m unittest -v
python3 pilot.py --mock --output runs/mock.jsonl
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

Use a new output filename for each run. The runner keeps any completed rows if a request fails.

## How to read the results

Compare correct lookups out of five at each position. Equal scores describe this model at the tested prompt length. More crowded prompts or other models may behave differently. If the response contains the right value with extra prose, it passes the paper's score and fails the exact-match check.
