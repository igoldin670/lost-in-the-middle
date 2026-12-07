"""Compare named and masked distractor passages at the same prompt length."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

from pilot import (
    CONTEXT_MARGIN, POSITIONS, SETTINGS, chat_client, count_tokens, payload_for,
    place_target, render_prompt, score, wikipedia_prompt,
)
from prepare_wikipedia import name_pattern, paragraphs
from wikipedia_context import MODEL, QUANTIZATION


LABELS = ("the contributor", "the attorney", "the individual", "this individual", "the person", "the same person",
          "the contributor mentioned earlier", "the individual discussed in this article",
          "the person discussed in the preceding biographical account")
SHORT_LABELS = ("someone", "somebody", "they", "the actor", "the singer", "the other person")
BACKGROUND_ARTICLES = (("Basalt", 1383015054), ("Granite", 1385690911))
LONG_PROMPT_TOKENS = 7818
HALFTIME_ROW = 146


def prompt_for(row, position, changed=None):
    docs = row["documents"].copy()
    if changed is not None:
        index = row["foil_index"]
        docs[index] = dict(docs[index], long=changed)
    order = place_target(docs[0], docs[1:], position)
    if "background" in row:
        before, after = row["background"]
        order = [before, *order, after]
    return payload_for(MODEL, wikipedia_prompt(order, row["question"], "long"))


def token_count(client, row, position, changed=None):
    return count_tokens(client, render_prompt(client, prompt_for(row, position, changed)))


def match_distractor(client, row, target):
    # Only the added block of the designated distractor is edited.
    short, extra = row["documents"][row["foil_index"]]["long"].split("\n\n", maxsplit=1)
    pattern = name_pattern(row["foil_names"])
    match = pattern.search(extra)
    if not match:
        raise ValueError(f"Row {row['source_row']} has no competing name in the added paragraph.")
    options = [*product(LABELS[:6], LABELS), *product(SHORT_LABELS, LABELS + SHORT_LABELS),
               *product(LABELS[:6], SHORT_LABELS)]
    for repeated, first in options:
        masked = extra[:match.start()] + first + pattern.sub(repeated, extra[match.end():])
        changed = f"{short}\n\n{masked}"
        if token_count(client, row, "start", changed) == target:
            return changed, first, repeated
    raise ValueError(f"Could not match row {row['source_row']} to {target} tokens.")


def long_middle_rows(client, rows, cache):
    cache.mkdir(parents=True, exist_ok=True)
    names = {name for row in rows for name in [row["answer"], *row["answer_aliases"], *row["foil_names"]]}
    exclude = name_pattern(sorted(names))
    articles = []
    for title, revision in BACKGROUND_ARTICLES:
        words = [word for paragraph in paragraphs(revision, cache)
                 if len(paragraph.split()) >= 20 and not exclude.search(paragraph)
                 for word in paragraph.split()]
        articles.append((title, words))

    def padded(row, words):
        background = [{"title": title, "long": " ".join(text[:words])} for title, text in articles]
        return dict(row, background=background, background_words_each=words)

    for row in rows:
        # Equal word caps put comparable amounts of unrelated text on both sides.
        low, high = 0, min(len(words) for _, words in articles)
        while low < high:
            middle = (low + high + 1) // 2
            if token_count(client, padded(row, middle), "middle") <= LONG_PROMPT_TOKENS:
                low = middle
            else:
                high = middle - 1
        longer = padded(row, low)
        actual = token_count(client, longer, "middle")
        if not LONG_PROMPT_TOKENS - 16 <= actual <= LONG_PROMPT_TOKENS:
            raise ValueError(f"Row {row['source_row']} could only reach {actual:,} prompt tokens.")
        yield dict(longer, expected_prompt_tokens=actual)


def prepare_pairs(client, rows, positions):
    context = client(native_route="/props")["default_generation_settings"]["n_ctx"]
    for row in rows:
        source_row = row["source_row"]
        target = token_count(client, row, "start")
        if target + SETTINGS["max_tokens"] + CONTEXT_MARGIN > context:
            raise ValueError(f"Row {source_row} needs more server context for its {target} prompt tokens.")
        if target != row.get("expected_prompt_tokens", target):
            raise ValueError(f"The original prompt for row {source_row} no longer matches the earlier run.")
        changed, first, repeated = match_distractor(client, row, target)
        order = list(product(("named", "masked"), positions))
        random.Random(f"distractor-order:42:{source_row}").shuffle(order)
        requests = []
        offset = None
        for condition, position in order:
            payload = prompt_for(row, position, changed if condition == "masked" else None)
            rendered = render_prompt(client, payload)
            tokens = count_tokens(client, rendered)
            if tokens != target:
                raise ValueError(f"Row {source_row} has {tokens} tokens at {condition}/{position}, expected {target}.")
            if "background" in row:
                header = f"Passage: {row['documents'][0]['title']}\n"
                current = count_tokens(client, rendered[:rendered.index(header)])
                if not 0.35 <= current / target <= 0.65 or offset not in (None, current):
                    raise ValueError(f"Row {source_row} needs a matched answer passage near the middle.")
                offset = current
            requests.append((condition, position, payload))
        print(f"Row {source_row}: all {len(requests)} prompts match at {target:,} tokens.", flush=True)
        yield row, target, (first, repeated), offset, requests


def study(client, rows, output, *, positions=POSITIONS):
    cases = list(prepare_pairs(client, rows, positions))
    with output.open("x", encoding="utf-8") as stream:
        for row, target, labels, offset, requests in cases:
            source_row = row["source_row"]
            for condition, position, payload in requests:
                start = perf_counter()
                response = client(payload)
                seconds = round(perf_counter() - start, 3)
                choice = response["choices"][0]
                answer = choice["message"]["content"]
                contains_ref, exact = score(answer, row["answer"], True)
                correct = any(score(answer, name, True)[1] for name in [row["answer"], *row["answer_aliases"]])
                foil = any(score(answer, name, True)[1] for name in row["foil_names"])
                result = {
                    "study": "wikipedia_distractor", "mode": "local", "source_row": source_row,
                    "condition": condition, "position": position, "model": MODEL, "quantization": QUANTIZATION,
                    "prompt_tokens": response["usage"]["prompt_tokens"], "preflight_tokens": target,
                    "expected_value": row["answer"], "response": answer, "correct_person": correct,
                    "picked_foil": foil, "contains_value": contains_ref, "exact_match": exact,
                    "finish_reason": choice.get("finish_reason"), "generation_seconds": seconds, "settings": SETTINGS,
                }
                if condition == "masked":
                    result["replacement_labels"] = labels
                if offset is not None:
                    result.update(study="wikipedia_distractor_long_middle", answer_passage_token_offset=offset,
                                  background_words_each=row["background_words_each"])
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                print(f"Row {source_row}, {condition} {position}: {answer!r} ({seconds:.1f}s)", flush=True)


def richberg_case(fixture):
    row = next(row for row in json.loads(fixture.read_text(encoding="utf-8")) if row["source_row"] == 310)
    return dict(row, foil_index=next(i for i, doc in enumerate(row["documents"]) if doc["title"] == "Donald Richberg"),
                foil_names=["Donald Randall Richberg", "Donald Richberg", "Richberg"],
                answer_aliases=["Hugh Johnson", "Hugh Samuel Johnson"], expected_prompt_tokens=7818)


def halftime_prompt(row, position):
    target, *original_distractors = row["documents"]
    before, after = row["background"]
    order = place_target(target, [before, *original_distractors, after], position)
    return payload_for(MODEL, wikipedia_prompt(order, row["question"], "long"))


def halftime_positions(client, rows, cache, output):
    row = next(row for row in long_middle_rows(client, rows, cache) if row["source_row"] == HALFTIME_ROW)
    if halftime_prompt(row, "middle") != prompt_for(row, "middle"):
        raise ValueError("The middle request changed from the previous 8K experiment.")
    context = client(native_route="/props")["default_generation_settings"]["n_ctx"]
    header = f"Passage: {row['documents'][0]['title']}\n"
    requests = []
    for position in POSITIONS:
        payload = halftime_prompt(row, position)
        rendered = render_prompt(client, payload)
        tokens = count_tokens(client, rendered)
        if tokens != LONG_PROMPT_TOKENS or tokens + SETTINGS["max_tokens"] + CONTEXT_MARGIN > context:
            raise ValueError(f"The {position} prompt measured {tokens:,} tokens with a {context:,}-token context.")
        offset = count_tokens(client, rendered[:rendered.index(header)])
        requests.append((position, payload, offset))
    print(f"All three positions fit at exactly {LONG_PROMPT_TOKENS:,} prompt tokens.", flush=True)
    with output.open("x", encoding="utf-8") as stream:
        for position, payload, offset in requests:
            started = perf_counter()
            response = client(payload)
            seconds = round(perf_counter() - started, 3)
            choice = response["choices"][0]
            answer = choice["message"]["content"]
            contains_ref, exact = score(answer, row["answer"], True)
            result = {
                "study": "wikipedia_halftime_position", "mode": "local", "source_row": HALFTIME_ROW,
                "condition": "named", "position": position, "model": MODEL, "quantization": QUANTIZATION,
                "prompt_tokens": response["usage"]["prompt_tokens"], "preflight_tokens": LONG_PROMPT_TOKENS,
                "answer_passage_token_offset": offset, "context_tokens": context,
                "expected_value": row["answer"], "response": answer, "contains_value": contains_ref,
                "exact_match": exact, "finish_reason": choice.get("finish_reason"),
                "generation_seconds": seconds, "settings": SETTINGS,
            }
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            print(f"{position}: {answer!r} ({seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--richberg", action="store_true", help="use the original row 310 Wikipedia fixture")
    mode.add_argument("--long-middle-cache", type=Path, help="add pinned background and test the middle pair only")
    mode.add_argument("--halftime-positions-cache", type=Path, help="move the row 146 answer passage across the 8K prompt")
    args = parser.parse_args()
    rows = [richberg_case(args.fixture)] if args.richberg else json.loads(args.fixture.read_text(encoding="utf-8"))
    client = chat_client("http://127.0.0.1:9931/v1", timeout=600)
    if args.halftime_positions_cache:
        halftime_positions(client, rows, args.halftime_positions_cache, args.output)
    elif args.long_middle_cache:
        study(client, long_middle_rows(client, rows, args.long_middle_cache), args.output, positions=("middle",))
    else:
        study(client, rows, args.output)
