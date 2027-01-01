# Wikipedia passage-length pilot

With one question, Qwen lost the answer only when its passage sat in the middle.
Across the other questions I saw no consistent middle-position drop. The table lists
the tests in the order I ran them.

| Test | Prompts | What happened |
| --- | --- | --- |
| [Short and long passages](#what-changed) | 5 questions, 2 lengths, 3 positions | 14/15 correct with short excerpts, 13/15 with expanded passages. Both long misses came from one question, where Qwen named Donald Richberg instead of Hugh S. Johnson. |
| [Longer context](#12k-and-24k-context-sweep) | That question at 11,999 and 23,991 tokens | Qwen identified Hugh Johnson in all six trials. Four left out his middle initial and count as misses under the strict rule. |
| [Masked name](#fixed-length-distractor-test) | That question at 7,818 tokens | Hiding repeated mentions of Richberg fixed the middle position. The start position stayed wrong. |
| [Ten new questions](#fixed-length-distractor-test) | 60 prompts at 1,356–1,567 tokens | Qwen never chose the competing name. |
| [The same ten near 8K](#ten-middle-position-pairs-near-8k) | 20 prompts, answer in the middle | Again no competing name, but the Super Bowl 51 halftime question lost its answer in both versions. |
| [Halftime question by position](#final-halftime-question-position-test) | 3 prompts at 7,818 tokens | Correct at the start and end, missed in the middle. I chose this question because it had already failed. |

This pilot varies the amount of text inside each passage while keeping the questions, source articles, and number of passages fixed. It uses five questions from the released Lost in the Middle QA data. Each question has one answer-bearing passage and nine distractor passages taken from the paper's retrieved candidates. [Paper's QA experiment](https://arxiv.org/html/2307.03172#S2) · [Released QA data](https://github.com/nelson-liu/lost-in-the-middle/tree/29b8a6d042ce29abccee3db1a73171a107d7e6af/qa_data)

The short prompts use the released excerpts. The long prompts preserve those excerpts and append up to 480 words of other prose from the same Wikipedia articles. The original excerpts and appended text can come from different revisions or sections. The source titles and revision IDs for the added prose are recorded in the [Wikipedia revision map](../data/wikipedia-revisions.json). Use `https://en.wikipedia.org/w/index.php?oldid=REVISION_ID` to view the source and its history.

I chose the five cases before inference based on article availability and the ability to expand ten distinct documents per case. Added paragraphs containing the reference answer or overlapping the original excerpt by an eight-word phrase were skipped. Among each prompt's ten documents, only the target contains the normalized reference string. Other passages can still contain related evidence or alternate names.

Each question appears at two lengths and three answer positions, for 30 requests in a seeded order. The target moves to the first, sixth, or tenth document while distractors keep their order. The question goes after the documents. Both lengths use Qwen3.8-27B `UD-IQ2_XS`, llama.cpp `b12756`, 30 GPU layers, a 9,216-token context limit, greedy decoding, and a 48-token answer cap. The tokenizer measured 59–256 tokens per short passage and 650–1,006 per expanded passage, excluding the title and prompt formatting. Each expanded passage reached at least twice the length of its matching short passage.

The primary score checks whether the reference answer appears in the reply, ignoring capitalization and whitespace differences. The exact-match score requires the entire normalized reply to equal the reference. A separate closed-book check sends each question followed by `Return the short answer only.` with the same model and generation settings. This helps check whether the model can supply an answer from memory, even when its passage-based answers are correct.

## What changed

| Prompt | Total tokens | Start | Middle | End | Expected answer present |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released excerpts | 1,348–1,610 | 5/5 | 5/5 | 4/5 | 14/15 |
| Expanded passages | 7,818–8,856 | 4/5 | 4/5 | 5/5 | 13/15 |

The short version scored 14/15 and the long version scored 13/15 under both scoring rules. The short miss was “B. Cummings” versus “Bart Cummings,” a name abbreviation. The two long misses came from the question about who was appointed to manage the National Recovery Administration. All three short prompts and the long prompt with the answer-bearing passage last returned “Hugh S. Johnson.” With the long answer-bearing passage first or in the middle, the model returned “Donald Richberg,” whose name appeared in related passages. The National Archives identifies Johnson as Roosevelt's appointee. [National Archives](https://www.archives.gov/milestone-documents/national-industrial-recovery-act)

In the closed-book check, 2/5 responses contained the reference answer and 1/5 matched it exactly. The model missed the Johnson question without passages, too. The results show a case where the expanded articles changed which name the model selected. Because the expansion adds facts and tokens together, the result measures their combined effect. With five cases and two long misses on one question, the pilot cannot establish a general position effect.

Median request times were 22.9 seconds for the short prompts and 110.1 seconds for the long prompts. Another local inference process overlapped part of the run, so treat these as observed request times. The published rows use `source_row`, a zero-based row number in the compressed source, to identify questions. [Passage outputs](../results/wikipedia.jsonl) · [No-passage outputs](../results/wikipedia-closed-book.jsonl)

## Reproduce locally

Download the paper's compressed QA file (15.2 MB). The preparation script checks its checksum and retrieves the pinned Wikipedia pages when they are absent from the local cache. Keep the extracted text and generated fixture under `runs/`.

```bash
mkdir -p runs
SOURCE_REV=29b8a6d042ce29abccee3db1a73171a107d7e6af
SOURCE_PATH=qa_data/20_total_documents/nq-open-20_total_documents_gold_at_0.jsonl.gz
curl -fL "https://raw.githubusercontent.com/nelson-liu/lost-in-the-middle/$SOURCE_REV/$SOURCE_PATH" \
  -o runs/wikipedia-source.jsonl.gz
python3 prepare_wikipedia.py runs/wikipedia-source.jsonl.gz data/wikipedia-revisions.json \
  runs/wikipedia-fixture.json --cache runs/wikipedia-pages
printf '%s  %s\n' '009859b31e7f742e76df7ed6abdb9ee86103537883db9d4c1af3eb96fbc94793' \
  runs/wikipedia-fixture.json | sha256sum --check
python3 pilot.py --wikipedia runs/wikipedia-fixture.json --mock --output runs/wikipedia-mock.jsonl
```

Start [the same local llama.cpp server](../README.md#run-it-locally) with `--ctx-size 9216`. The runner checks every rendered prompt before sending the first generation request.

```bash
python3 pilot.py --wikipedia runs/wikipedia-fixture.json --output runs/wikipedia.jsonl
```

## 12K and 24K context sweep

The sweep uses the National Recovery Administration question, selected because it changed answers in the 8K run. It preserves the ten source articles, their original excerpts, and the added-text prefixes from the 8K prompts. The same pinned articles supply the extra text at 12K and 24K. The tokenizer calibrates the whole prompt by increasing the word limit per passage. Short articles can contribute fewer words. At each length the answer-bearing document is first, sixth, or last, and the other documents keep their order. The recorded token offset indicates where the reference answer appears inside the entire prompt.

Use the same llama.cpp settings with `--ctx-size 25600` and run this command after preparing the Wikipedia fixture and page cache. The server and model settings are held fixed across the six new trials. Both lengths use the same reference and grading rules as the earlier run.

```bash
python3 wikipedia_context.py runs/wikipedia-fixture.json --cache runs/wikipedia-pages \
  --output runs/wiki-context.jsonl
```

| Prompt tokens | Start | Middle | End | Full name matched | Median request time |
| ---: | --- | --- | --- | ---: | ---: |
| 7,818 | Donald Richberg | Donald Richberg | Hugh S. Johnson | 1/3 | From the earlier run |
| 11,999 | Hugh S. Johnson | Hugh Johnson | Hugh Johnson | 1/3 | 92.7 s |
| 23,991 | Hugh S. Johnson | Hugh Johnson | Hugh Johnson | 1/3 | 200.2 s |

Both new lengths identified Hugh Johnson in all three positions. The two missing middle initials at each length count as misses under the full-reference scoring rule. The new answers were identical at 12K and 24K. In the middle trials, the reference occurred about 48% of the way through each prompt. At readiness, the server used 4,980 MiB of GPU memory with 30 of 65 layers offloaded. [Raw sweep outputs](../results/wiki-context.jsonl)

This question's two wrong-person answers at 7,818 tokens disappeared in the expanded prompts even though the strict score stayed at 1/3. The earlier run used a 9,216-token server context. The six new requests share a 25,600-token context. The sweep adds facts as it adds tokens and covers one question, so it describes how that case behaved under these particular expansions.

## Fixed-length distractor test

The first six requests repeat the National Recovery Administration question at 7,818 tokens. In the masked version, only the name mentions in the added Richberg biography are replaced by generic descriptions. The distractor title, original excerpt, all other passages, question, and answer-bearing text stay identical. This measures the effect of repeated naming while preserving the biographical facts and the remaining cues about the competing person.

The follow-up uses ten new questions, eight passages per prompt, and one related competing name per question. The foil articles and accepted answer aliases were selected before running those cases. Each foil gets up to 180 words of extra Wikipedia text from a pinned revision. Both variants retain the same facts and change only name mentions in the added text. Keeping the follow-up prompts shorter made it practical to repeat all six conditions on the laptop. [Case selection and revision IDs](../data/wikipedia-foil-cases.json)

Each of the three positions has a named and a masked version. All six prompts within a question use the same number of tokens and a seeded order. The same model, temperature, and answer cap are used. Score the reference and registered aliases as the correct person or entity, and report full-reference exact match separately.

| Answer passage position | Repeated Richberg name | Masked name mentions |
| --- | --- | --- |
| Start | Donald Richberg | Donald Richberg |
| Middle | Donald Richberg | Hugh S. Johnson |
| End | Hugh S. Johnson | Hugh S. Johnson |

Masking the repeated name improved this question from 1/3 to 2/3. The name change restored the reference in the middle while preserving the 7,818-token prompt length. Richberg still appeared in the distractor title and other material. This tests repeated name mentions in one added biography, with the rest of the cues intact. [Six Richberg trials](../results/wikipedia-richberg-mask.jsonl)

The ten new questions produced 60 responses. Prompt lengths ranged from 1,356 to 1,567 tokens, with exact length matches within each question. The only paired answer-text change was a typo, “Wilhem Conrad Röntgen” versus “Wilhelm Conrad Röntgen.” Both spellings refer to the same person, while the registered scoring rules count the typo as a miss. The three other strict misses in each version used the registered alias “Jimmy Flynn.” [Sixty follow-up trials](../results/wikipedia-foil-mask.jsonl)

| Follow-up condition | Reference or registered alias | Exact reference | Chose the competing name |
| --- | ---: | ---: | ---: |
| Named | 29/30 | 26/30 | 0/30 |
| Masked | 30/30 | 27/30 | 0/30 |

The ten shorter cases did not repeat the wrong-person switch. They test the same masking intervention on a new set of questions at shorter prompt lengths. The single 7,818-token result shows that a competing name can matter in that setup. Testing several cases at that same longer length would be needed to see how often it happens there.

Start the server with `--ctx-size 9216`. After preparing `runs/wikipedia-fixture.json` as above, run both comparisons with these commands.

```bash
python3 wikipedia_distractor.py runs/wikipedia-fixture.json --richberg --output runs/richberg.jsonl
python3 prepare_wikipedia.py runs/wikipedia-source.jsonl.gz data/wikipedia-foil-cases.json \
  runs/foil-fixture.json --cache runs/wikipedia-pages --foil-cases
printf '%s  %s\n' '8140d7e555805e5f17a65095c1cc75866e4cdb4764b8f24871d4df2500c6c20f' \
  runs/foil-fixture.json | sha256sum --check
python3 wikipedia_distractor.py runs/foil-fixture.json --output runs/foils.jsonl
```

### Ten middle-position pairs near 8K

I repeated the same ten questions and the same name-masking intervention with the answer in the middle. The original eight passages stayed in order, with one unrelated geology excerpt before them and one after them. The lengths of the two excerpts are set by a shared word cap that the tokenizer adjusts for each case. Paragraphs mentioning a registered answer or competing name are skipped. The original passage text and the two extra excerpts are identical within each pair apart from the same name substitutions used at the shorter length. [Basalt revision](https://en.wikipedia.org/w/index.php?oldid=1383015054) · [Granite revision](https://en.wikipedia.org/w/index.php?oldid=1385690911)

Both prompts in each pair had to fit the 9,216-token context, match in total tokens, and place the answer-bearing passage at exactly the same token offset. Across all ten pairs the preflight measured 7,814–7,818 tokens. The model, accepted answer aliases, and scoring rules are the same as in the shorter comparison.

| Middle-position prompts | Named, reference or alias | Masked, reference or alias | Named, exact reference | Masked, exact reference | Chose the competing name |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,356–1,567 tokens | 9/10 | 10/10 | 8/10 | 9/10 | 0/20 |
| 7,814–7,818 tokens | 8/10 | 9/10 | 7/10 | 8/10 | 0/20 |

Both versions answered “Lady Gaga” in the short prompts. In the long prompts both claimed the passages lacked information about the Super Bowl 51 halftime show. The original answer-bearing passage still contained Lady Gaga and began between 52% and 53.1% of the way through the prompt, as did the other nine answer passages. Every other response matched its corresponding short response, including the “Wilhem” spelling difference between named and masked prompts. The one-point masking difference at each length is therefore a spelling correction. [Twenty long middle trials](../results/wikipedia-foil-8k-middle.jsonl)

The added geology text was enough to produce an answer-finding failure on one question in both variants. None of these ten questions repeated the wrong-person switch seen in the Richberg case. The ten pairs cover the middle position with unrelated text on both sides of the original passage set, so the result describes that setup. Median request time was 67.8 seconds on the laptop.

```bash
python3 wikipedia_distractor.py runs/foil-fixture.json --long-middle-cache runs/wikipedia-pages \
  --output runs/foil-8k-middle.jsonl
```

### Final halftime question position test

The ten-question run found one question that failed after adding unrelated background. To see whether position mattered in that case, I repeated the named version of the Super Bowl 51 halftime question. The middle prompt matches the earlier request exactly. The start and end versions move only the answer-bearing passage across the full ten-passage prompt. The question stays last. All three use the same 7,818 tokens and the same model and generation settings.

| Answer passage position | Passage start token | Qwen response |
| --- | ---: | --- |
| Start | 3 | Lady Gaga |
| Middle | 4,150 | Said the passages did not contain information about the halftime show |
| End | 7,710 | Lady Gaga |

The middle request reproduced the exact earlier response. Moving the same passage to either end recovered the correct answer. This one question shows the position pattern reported in the paper under a fixed token count and fixed passage set. I selected it after it failed in the earlier run, so these three requests show how position affected this case. [Raw three-position results](../results/wikipedia-halftime-positions.jsonl) · [Paper's position results](https://arxiv.org/html/2307.03172#S2.SS3)

With the same 9,216-token server and prepared foil fixture, run the three positions with this command.

```bash
python3 wikipedia_distractor.py runs/foil-fixture.json --halftime-positions-cache runs/wikipedia-pages \
  --output runs/wikipedia-halftime-positions.jsonl
```
