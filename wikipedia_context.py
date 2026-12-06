"""Probe one matched Wikipedia question at about 12,000 and 24,000 prompt tokens."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from pilot import (
    CONTEXT_MARGIN, POSITIONS, SETTINGS, chat_client, count_tokens, payload_for,
    place_target, render_prompt, score, wikipedia_prompt,
)
from prepare_wikipedia import contains, expand, paragraphs


SOURCE_ROW = 310
MODEL = "Qwen3.8-27B"
QUANTIZATION = "UD-IQ2_XS"
WORD_LIMIT = 4000


def sources(fixture, cache):
    row = next(row for row in json.loads(fixture.read_text(encoding="utf-8")) if row["source_row"] == SOURCE_ROW)
    cache.mkdir(parents=True, exist_ok=True)
    additions = []
    for doc in row["documents"]:
        article = paragraphs(doc["revision"], cache)
        extra = expand(doc["short"], row["answer"], article, word_limit=WORD_LIMIT).split()
        if f"{doc['short']}\n\n{' '.join(extra[:480])}" != doc["long"]:
            raise ValueError(f"The pinned material no longer matches the 8K run for {doc['title']}.")
        additions.append(extra)
    return row, additions


def build_request(row, additions, words, position):
    docs = [dict(doc, long=f"{doc['short']}\n\n{' '.join(extra[:words])}")
            for doc, extra in zip(row["documents"], additions)]
    arranged = place_target(docs[0], docs[1:], position)
    text = wikipedia_prompt(arranged, row["question"], "long")
    return payload_for(MODEL, text), docs


def calibrate(client, row, additions, goal):
    # The tokenizer measures the complete chat prompt, including template and question.
    low, high = 480, WORD_LIMIT
    while low < high:
        middle = (low + high + 1) // 2
        payload, _ = build_request(row, additions, middle, "start")
        if count_tokens(client, render_prompt(client, payload)) <= goal:
            low = middle
        else:
            high = middle - 1
    return low


def run(row, additions, client, goals, output):
    context = client(native_route="/props")["default_generation_settings"]["n_ctx"]
    reserve = SETTINGS["max_tokens"] + CONTEXT_MARGIN
    with output.open("x", encoding="utf-8") as stream:
        for goal in goals:
            if goal + reserve > context:
                raise ValueError(f"A {goal:,}-token prompt needs about {goal + reserve:,} context tokens. The server allows {context:,}.")
            words = calibrate(client, row, additions, goal)
            requests = []
            for position in POSITIONS:
                payload, docs = build_request(row, additions, words, position)
                if [contains(doc["title"] + " " + doc["long"], row["answer"]) for doc in docs] != [True] + [False] * (len(docs) - 1):
                    raise ValueError("Only the target passage may contain the normalized reference answer.")
                rendered = render_prompt(client, payload)
                length = count_tokens(client, rendered)
                if abs(length - goal) > 32 or length + reserve > context:
                    raise ValueError(f"Could not reach {goal:,} tokens at {position} within the remaining budget. Measured {length:,}.")
                answer_start = re.search(re.escape(row["answer"]), rendered, re.IGNORECASE).start()
                offset = count_tokens(client, rendered[:answer_start])
                requests.append((position, payload, length, offset))
            print(f"{goal:,} target: all three prompts fit in the {context:,}-token context.", flush=True)
            for position, payload, length, offset in requests:
                started = perf_counter()
                response = client(payload)
                seconds = round(perf_counter() - started, 3)
                choice = response["choices"][0]
                answer = choice["message"]["content"]
                contains_answer, exact = score(answer, row["answer"], True)
                result = {
                    "study": "wikipedia_context_sweep", "mode": "local", "source_row": SOURCE_ROW,
                    "target_tokens": goal, "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                    "preflight_tokens": length, "context_tokens": context, "position": position,
                    "answer_token_offset": offset, "added_word_limit_per_passage": words,
                    "model": MODEL, "quantization": QUANTIZATION, "expected_value": row["answer"],
                    "response": answer, "contains_value": contains_answer, "exact_match": exact,
                    "finish_reason": choice.get("finish_reason"), "generation_seconds": seconds, "settings": SETTINGS,
                }
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                print(f"{goal:,} {position}: {answer!r} ({seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", choices=(12000, 24000), default=(12000, 24000))
    args = parser.parse_args()
    data, additions = sources(args.fixture, args.cache)
    run(data, additions, chat_client("http://127.0.0.1:9931/v1", timeout=900), args.tokens, args.output)
