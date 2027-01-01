# Key-value lookups and fictional notices

I started with two tasks where I could control exactly which entry contained the answer. In retrieval-augmented generation (RAG), a retriever finds relevant material and passes it to a model. I supplied that material myself to test how the model used it. [Run the tests](../README.md#run-it-locally)

## Looking up a value

I made five JSON objects with 40 pairs of random identifiers (UUIDs) each. I asked for the value of the same key three times per object. I moved the matching pair and kept the others in order. A fixed seed shuffled the requests within each case.

```text
Start    [target]  [A]       [B]       [C]       [D]
Middle   [A]       [B]       [target]  [C]       [D]
End      [A]       [B]       [C]       [D]       [target]
```

Qwen returned the exact value in all 15 requests at 2,739 to 2,784 prompt tokens. I used temperature zero and a 48-token output cap. Request times include processing the prompt and generating the answer.

| Target position | Correct value present | Exact match | Median request time |
| --- | ---: | ---: | ---: |
| Start | 5/5 | 5/5 | 32.5 s |
| Middle | 5/5 | 5/5 | 32.3 s |
| End | 5/5 | 5/5 | 32.4 s |

The [original experiment](https://arxiv.org/html/2307.03172#S3) started at 75 pairs and used 500 examples per length. Some models there also performed nearly perfectly. My five cases showed no drop in the middle. [Pilot responses](../results/laptop.jsonl)

## Adding 20 pairs

I reran the five cases at both lengths. Each longer object kept the target and all 39 other pairs in order and added 20 new pairs. I shuffled the six combinations of length and position within each case using a fixed seed. All 30 replies matched exactly. The 40-pair times below come from fresh requests using the original prompts. [Matched responses](../results/matched-lengths.jsonl)

| Pairs | Prompt tokens | Start exact | Middle exact | End exact | Median request time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 2,739–2,784 | 5/5 | 5/5 | 5/5 | 29.9 s |
| 60 | 4,079–4,152 | 5/5 | 5/5 | 5/5 | 40.3 s |

## Asking about a community center

I used [11 fictional notices and five questions](../data/passages.json). Only one notice answered each question. I put the question last and asked for a short answer, following the [paper’s multi-document experiment](https://arxiv.org/html/2307.03172#S2). [Short responses](../results/passages.jsonl)

| Answer position | Expected answer present | Exact match | Median request time |
| --- | ---: | ---: | ---: |
| Start | 5/5 | 4/5 | 9.1 s |
| Middle | 5/5 | 4/5 | 9.1 s |
| End | 5/5 | 4/5 | 9.2 s |

I inserted [54 more notices](../data/passage-distractors.json) among the other notices and kept the original ones in order. Some named locations for related activities, including bicycle workshops and photography classes. Both runs used the same model, decoding settings and 5,120-token server context. [Long responses](../results/long-passages.jsonl)

| Notices | Prompt tokens | Start answer present | Middle answer present | End answer present | Exact match | Median request time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 670–671 | 5/5 | 5/5 | 5/5 | 12/15 | 9.1 s |
| 65 | 3,784–3,785 | 5/5 | 5/5 | 5/5 | 12/15 | 29.3 s |

All 15 pairs of replies were identical across lengths. At each length, the same question accounts for all three differences between the two scores. Qwen answered “East Gate of Norwick Park” at every position. The reference says “East Gate.” Moving the notice had no observed effect on accuracy for these five questions. The longer prompts took about three times as long.
