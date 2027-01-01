<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cover-dark.svg">
  <img src="assets/cover-light.svg" alt="Lost in the Middle, spelled out by the words of a 7,818-token prompt. The highlighted answer passage takes up 74 of them." width="100%">
</picture>

# Lost in the Middle on a Laptop

**Can a local model still find the answer when the evidence moves to the middle?** I tested Qwen3.8-27B on an RTX 3060 laptop by moving the same passage to three positions. On one question, Qwen found Lady Gaga at either end and said the answer was missing in the middle.

[Study (PDF)](docs/Lost_in_the_Middle_Laptop_Study.pdf) · [Editable Word study](docs/Lost_in_the_Middle_Laptop_Study.docx) · [Original paper](https://aclanthology.org/2024.tacl-1.9/) · [Run it locally](#run-it-locally)

## Who performed at halftime?

I picked this question because Qwen had already missed it [twice with the evidence in the middle](results/wikipedia-foil-8k-middle.jsonl). I kept the question last and moved just one of ten Wikipedia passages. It named Lady Gaga and occupied 74 of the 7,818 tokens, about 1% of the prompt. Tokens are the pieces of text the model reads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/one-page-three-places-dark.svg">
  <img src="assets/one-page-three-places-light.svg" alt="Who performed the halftime show at Super Bowl 51? In three 7,818-token prompts, Qwen answered Lady Gaga when the passage started at token 3 or token 7,710. When it started at token 4,150, Qwen said the passages lacked the information." width="100%">
</picture>

With the passage first or last, Qwen answered “Lady Gaga.” With the same passage in the middle, it answered **“The provided passages do not contain information about the Super Bowl 51 halftime show.”**

The middle prompt and reply matched the earlier trial exactly. This shows a position effect for one deliberately selected question. The paper found a broader pattern across models and tasks. [Three raw replies](results/wikipedia-halftime-positions.jsonl) · [How I moved the passage](docs/wikipedia-pilot.md#final-halftime-question-position-test)

<a id="follow-up-experiments"></a>

## What happened across 200 requests?

Qwen included the reference answer in 177 replies. Of the other 23, 15 name the right person under another name or spelling. That leaves **five wrong names and three claims that the information was missing**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/every-answer-dark.svg">
  <img src="assets/every-answer-light.svg" alt="Of 200 requests, 177 contained the reference and 15 named the same person differently. Five chose Donald Richberg and three missed the halftime answer. There were 3 misses at the start, 5 in the middle and 0 at the end." width="100%">
</picture>

I deliberately repeated the two questions that failed. I also ran 20 extra middle requests, giving me 60 at the start, 80 in the middle and 60 at the end. **These counts can’t estimate how often a model misses evidence in the middle.** The [five questions without passages](results/wikipedia-closed-book.jsonl) are separate. Two of those replies contained the reference.

## Why did Qwen pick Donald Richberg?

Across five Wikipedia questions, 14 of 15 replies contained the reference with short excerpts and 13 of 15 did with expanded passages. Both long misses came from one question. Who was appointed to manage the National Recovery Administration?

The answer was Hugh S. Johnson. Qwen got it right in all three short prompts. When I expanded the same articles, it picked Donald Richberg twice. His name appeared 18 times.

I replaced 16 mentions in the added biography with phrases like “the contributor.” I kept the facts, the answer passage and the token count fixed. **The middle answer switched to Johnson.** Qwen still chose Richberg with the evidence first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/name-masking-dark.svg">
  <img src="assets/name-masking-light.svg" alt="Six 7,818-token prompts. Reducing Richberg mentions from 18 to 2 changed only the middle reply to Hugh S. Johnson. Both start replies said Donald Richberg and both end replies said Hugh S. Johnson." width="100%">
</picture>

I tried the same edit on ten new questions. Qwen never chose the competing name in the [short prompts](docs/wikipedia-pilot.md#fixed-length-distractor-test) or the [longer middle pairs](docs/wikipedia-pilot.md#ten-middle-position-pairs-near-8k). When I added unrelated geology passages, Qwen missed the halftime question in both versions.

## What longer prompts cost

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/reading-cost-dark.svg">
  <img src="assets/reading-cost-light.svg" alt="All 200 request times. A line fitted to 170 requests rose by 8.3 seconds per 1,000 prompt tokens. Median time for the Johnson question went from 92.7 seconds at 11,999 tokens to 200.2 at 23,991." width="100%">
</picture>

I timed the whole request, including the reply. The fitted line rose by about 8.3 seconds per 1,000 prompt tokens on this laptop. Another local inference process overlapped part of the [30-request Wikipedia run](results/wikipedia.jsonl), so I plotted those times as rings and left them out of the fit. The three halftime retests also ran above the line, at 88.0 to 94.5 seconds. I don’t know why.

I used a compressed version of Qwen3.8-27B (`UD-IQ2_XS`) with CUDA-enabled llama.cpp. I put 30 layers on the RTX 3060 Laptop GPU with 6 GiB of video memory and the rest on the CPU.

| Runtime | Laptop check | Output tokens/s |
| --- | --- | --- |
| llama.cpp | Qwen3.8-27B `UD-IQ2_XS`, with 30 layers on the RTX 3060. | **3.52 ± 0.10** |
| Basalt | The v0.6.2 build check rejected the RTX 3060's CUDA capability 8.6. Basalt requires Blackwell capability 12.0 or 12.1. | Unavailable on this GPU |
| Strata | Both model plans found enough space on the external drive. The Flash-Next plan flagged possible slowdown, and both models still need a live fit check. | Unmeasured |

The llama.cpp benchmark averaged **146.38 ± 0.95 prompt tokens/s** on its separate 512-token prompt test. Both rates report the mean and standard deviation across three runs. [Raw speed measurements](results/llama-bench-30gpu.json) · [Benchmark commands and Blackwell comparison protocol](docs/runtime-benchmark.md)

## How each test works

I supplied the evidence directly. These tests measure how Qwen used what I gave it. For the position comparisons I moved the answer and kept the other entries in order. The links open the raw responses, one per line.

| Test | What changed | What stayed fixed | Requests |
| --- | --- | --- | ---: |
| Key-value lookup | Position of the requested pair | Five objects with 40 pairs each | [15](results/laptop.jsonl) |
| Longer lists | Position and 40 vs. 60 pairs | Same keys and original pairs | [30](results/matched-lengths.jsonl) |
| Fictional notices | Position and [11](results/passages.jsonl) vs. [65](results/long-passages.jsonl) notices | Five questions and the [original notices](data/passages.json) | 30 |
| Wikipedia | Position and excerpt length | Five questions, ten sources each | [30](results/wikipedia.jsonl) |
| Longer articles | Position and about 12,000 vs. 24,000 tokens | Johnson question and source articles | [6](results/wiki-context.jsonl) |
| Richberg | Position and 16 name mentions | Facts and 7,818 tokens | [6](results/wikipedia-richberg-mask.jsonl) |
| Ten new questions | Position and competing names | Same length within each question | [60](results/wikipedia-foil-mask.jsonl) |
| Added geology | Competing names | Same ten questions, evidence in the middle | [20](results/wikipedia-foil-8k-middle.jsonl) |
| Halftime retest | Position only | Question, passages and 7,818 tokens | [3](results/wikipedia-halftime-positions.jsonl) |

[Lookup scores and times by position](docs/lookup-tests.md) · [Added notices](data/passage-distractors.json) · [Wikipedia methods and commands](docs/wikipedia-pilot.md)

## Run it locally

Python 3.9 or later is sufficient for the runner. Verify the experiment and the JSONL format without starting a model.

```bash
python3 -m unittest -v
python3 pilot.py --mock --output runs/mock.jsonl
python3 pilot.py --compare-lengths --mock --output runs/matched-lengths-mock.jsonl
python3 pilot.py --passages --mock --output runs/passages-mock.jsonl
python3 pilot.py --passages long --mock --output runs/long-passages-mock.jsonl
```

Start a CUDA-enabled `llama-server` with the same model I used for PrefDisco. The runner defaults to Qwen3.8-27B in UD-IQ2_XS on a loopback OpenAI-compatible API. The [PrefDisco Linux instructions](https://github.com/igoldin670/PrefDisco#run-on-linux) cover the model and hardware.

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

Redraw all five figures from the [measured prompts](data/prompt-maps.json) and saved replies with `uv run -q --with fonttools --no-project python tools/render_figures.py` (Python 3.10+).

<details>
<summary>Rebuild the prompt measurements</summary>

After preparing the [Wikipedia](docs/wikipedia-pilot.md#reproduce-locally) and [name-masking](docs/wikipedia-pilot.md#fixed-length-distractor-test) fixtures, run `python3 tools/measure_prompts.py llama-tokenize "$MODEL_FILE"` with the tokenizer on your path. This reads the vocabulary and tokenizes each complete prompt once. Offsets start at zero. A name’s offset points to the token containing its first letter, even if that token includes a leading space.

</details>

## How to read the scores

The paper’s lookup score checks whether the reference appears anywhere in the reply. Exact match requires the entire trimmed reply to equal it. For passages I ignore capitalization and repeated whitespace. For example, “East Gate of Norwick Park” contains “East Gate” and fails exact match.

The chart treats names separately. It counts “Jimmy Flynn” (eight replies), “Hugh Johnson” (four), “Wilhem Conrad Röntgen” (two) and “B. Cummings” (one) as the right person. The ten-question test accepted “Jimmy Flynn” as an alias and marked the “Wilhem” typo wrong. The [original scores](docs/wikipedia-pilot.md#what-changed) remain in the result files.

The distinction matters in the [longer Johnson trials](docs/wikipedia-pilot.md#12k-and-24k-context-sweep). Qwen named Johnson in all six replies, yet only one of three at each length included his middle initial. Expanding the passages added facts along with tokens, so I can’t separate their effects.

This is the second project in my paper recreation series, after [PrefDisco on a Laptop](https://github.com/igoldin670/PrefDisco).
