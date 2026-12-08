<p align="center">
  <img src="assets/study-hero.png" alt="Lost in the Middle, a long-context study on a laptop. The diagram places the same answer passage first, in the middle, and last." width="100%">
</p>

# Lost in the Middle on a Laptop

**Can a local model still find the answer when the evidence moves to the middle?** I tested that question on an RTX 3060 laptop using Qwen3.8-27B and llama.cpp. I started with simple lookups, moved to real Wikipedia passages, and changed one part of the prompt at a time to investigate misses. This is the second project in my paper recreation series. [Original paper](https://aclanthology.org/2024.tacl-1.9/) · [PrefDisco on a Laptop](https://github.com/igoldin670/PrefDisco)

[**Read the research study (PDF)**](docs/Lost_in_the_Middle_Laptop_Study.pdf) · [Editable Word study](docs/Lost_in_the_Middle_Laptop_Study.docx) · [Run the experiments](#run-it-locally)

---

## Project findings

**At exactly 7,818 tokens, Qwen found Lady Gaga when the answer passage came first or last. In the middle it said the information was missing.** The question and passages were the same in all three runs. Only the answer passage moved. I selected this question after it failed in an earlier run. [Final test](docs/wikipedia-pilot.md#final-halftime-question-position-test) · [Raw responses](results/wikipedia-halftime-positions.jsonl)

![Three matched 7,818-token prompts. Qwen returned Lady Gaga with the evidence at the start and end and said the information was missing with it in the middle.](assets/evidence-position.png)

| What I tested | What happened |
| --- | --- |
| 40 versus 60 key-value pairs | **30/30 exact matches** across positions. Median wait rose from 29.9 to 40.3 seconds. |
| 11 versus 65 fictional notices | **15/15** contained the expected answer at each length. Every paired reply was identical. |
| Five Wikipedia questions at two lengths | **14/15** contained the reference with short excerpts, and **13/15** with expanded passages. In two long trials on one question, Qwen chose a related person. |
| One question with repeated names masked | At the same token count, changing mentions of Donald Richberg restored **Hugh S. Johnson** as the middle-position answer. |

The paper found a wider position pattern across models and tasks. This laptop project captures a concrete failure with one quantized model and a small set of questions. The study details how the early lookups, longer Wikipedia prompts, and follow-up tests fit together. [Study (PDF)](docs/Lost_in_the_Middle_Laptop_Study.pdf) · [Wikipedia methods](docs/wikipedia-pilot.md)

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

The model returned the exact UUID in all **30 live requests**. Increasing the length from 40 to 60 pairs raised median request time from **29.9 s** to **40.3 s**. Every case stayed correct when the target moved or the list grew.

| Pairs | Prompt tokens | Start exact | Middle exact | End exact | Median request time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 2,739–2,784 | 5/5 | 5/5 | 5/5 | 29.9 s |
| 60 | 4,079–4,152 | 5/5 | 5/5 | 5/5 | 40.3 s |

[Download the matched-length results](results/matched-lengths.jsonl)

### Passage-based question answering

Ask five questions about a fictional community center. Each question sees the same 11 preselected notices in three orders. Exactly one notice contains the answer. The model gets the question after the passages and returns a short answer. These **15 requests** test the part of a RAG pipeline where the model reads material supplied by retrieval. [Passage fixture](data/passages.json) · [Paper's multi-document experiment](https://arxiv.org/html/2307.03172#S2)

The model included the expected answer in all **15 live requests**. Exact match was **12/15**. The same question accounts for all three differences. The model answered “East Gate of Norwick Park” at every position, while the reference says “East Gate.”

| Answer position | Expected answer present | Exact match | Median request time |
| --- | ---: | ---: | ---: |
| Start | 5/5 | 4/5 | 9.1 s |
| Middle | 5/5 | 4/5 | 9.1 s |
| End | 5/5 | 4/5 | 9.2 s |

[Download the passage results](results/passages.jsonl)

#### Longer passage prompts

Repeat the same five questions and three answer positions with **65 notices** per prompt. The long fixture inserts 54 new notices among the original distractors and keeps the original notices in order. The extra notices name locations for other activities, including related ones such as bicycle workshops and photography classes. This tests longer prompts with more competing information. The short comparison uses the published 11-notice run. Both runs use the same model, decoding settings, and 5,120-token server context. [Added notices](data/passage-distractors.json)

| Notices | Prompt tokens | Start answer present | Middle answer present | End answer present | Exact match | Median request time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 670–671 | 5/5 | 5/5 | 5/5 | 12/15 | 9.1 s |
| 65 | 3,784–3,785 | 5/5 | 5/5 | 5/5 | 12/15 | 29.3 s |

All 15 paired responses had identical text across the two lengths, including “East Gate of Norwick Park” in all three positions. The longer prompts took about three times as long. Across these five questions, moving the evidence to the middle had no observed effect on accuracy at either length. [Download the longer passage results](results/long-passages.jsonl)

#### Wikipedia passage length

Five questions from the paper's released data use the same ten Wikipedia sources at two lengths. The long version expands each passage with additional prose from its original article. [Method and local commands](docs/wikipedia-pilot.md)

| Prompt | Total tokens | Start | Middle | End | Expected answer present |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released excerpts | 1,348–1,610 | 5/5 | 5/5 | 4/5 | 14/15 |
| Expanded passages | 7,818–8,856 | 4/5 | 4/5 | 5/5 | 13/15 |

For one question, expanding the passages made the model pick a different person at both the start and middle. The two misses came from the same question. The five-question run showed no consistent middle-position drop. With no passages, the model supplied the expected answer for two of the five questions. [Passage outputs](results/wikipedia.jsonl) · [No-passage outputs](results/wikipedia-closed-book.jsonl)

We reran that question at about **12,000 and 24,000 tokens**. Both lengths identified Hugh Johnson in all three positions. The middle and end answers omitted his middle initial, so each length scored 1/3 against the full reference string. Median request time rose from **92.7 s to 200.2 s**. [Context sweep method and outputs](docs/wikipedia-pilot.md#12k-and-24k-context-sweep)

At exactly **7,818 tokens**, masking repeated mentions of Donald Richberg restored Hugh S. Johnson as the middle-position answer. Ten new questions at 1,356–1,567 tokens produced no switches to the competing person in either condition. [Fixed-length test and raw outputs](docs/wikipedia-pilot.md#fixed-length-distractor-test)

The same ten questions near **8,000 tokens** also produced no competing-name switches with the answer in the middle. One question lost its correct answer in both variants even though its answer-bearing passage was unchanged. [Matched 8K results](docs/wikipedia-pilot.md#ten-middle-position-pairs-near-8k)

## Runtime benchmark

![Median request times increased from 9.1 to 29.3 seconds for 11 versus 65 fictional notices, and from 92.7 to 200.2 seconds for one Wikipedia question at 11,999 versus 23,991 prompt tokens.](assets/context-latency.png)

| Runtime | Laptop check | Output tokens/s |
| --- | --- | --- |
| llama.cpp | Qwen3.8-27B `UD-IQ2_XS`, with 30 layers on the RTX 3060. | **3.52 ± 0.10** |
| Basalt | The v0.6.2 build check rejected the RTX 3060's CUDA capability 8.6. Basalt requires Blackwell capability 12.0 or 12.1. | Unavailable on this GPU |
| Strata | Both model plans found enough space on the external drive. The Flash-Next plan flagged possible slowdown, and both models still need a live fit check. | Unmeasured |

The llama.cpp benchmark averaged **146.38 ± 0.95 prompt tokens/s** on its separate 512-token prompt test. Both rates report the mean and standard deviation across three runs. Retrieval request times combine prompt processing and answer generation. [Raw speed measurements](results/llama-bench-30gpu.json) · [Benchmark commands and Blackwell comparison protocol](docs/runtime-benchmark.md)

## Run it locally

Python 3.9 or later is sufficient for the runner. Verify the experiment and the JSONL format without starting a model.

```bash
python3 -m unittest -v
python3 pilot.py --mock --output runs/mock.jsonl
python3 pilot.py --compare-lengths --mock --output runs/matched-lengths-mock.jsonl
python3 pilot.py --passages --mock --output runs/passages-mock.jsonl
python3 pilot.py --passages long --mock --output runs/long-passages-mock.jsonl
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
python3 pilot.py --passages long --output runs/long-passages.jsonl
```

Use a new output filename for each run. The runner keeps completed rows if a request fails. Mock output checks the runner and is generated without a model.

## How to read the results

Compare correct lookups out of five at each position and, for the length comparison, at each length. The primary score checks whether the expected text appears anywhere in the reply. The exact-match score requires the whole trimmed reply to equal the answer. Passage scores ignore differences in capitalization and repeated whitespace. Equal scores describe the tested model and prompts.
