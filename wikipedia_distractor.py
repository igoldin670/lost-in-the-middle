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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--richberg", action="store_true", help="use the original row 310 Wikipedia fixture")
    parser.add_argument("--long-middle-cache", type=Path, help="add pinned background and test the middle pair only")
    args = parser.parse_args()
    if args.richberg and args.long_middle_cache:
        parser.error("Use the ten-question foil fixture for the long-middle comparison.")
    rows = [richberg_case(args.fixture)] if args.richberg else json.loads(args.fixture.read_text(encoding="utf-8"))
    client = chat_client("http://127.0.0.1:9931/v1", timeout=600)
    if args.long_middle_cache:
        study(client, long_middle_rows(client, rows, args.long_middle_cache), args.output, positions=("middle",))
    else:
        study(client, rows, args.output)
