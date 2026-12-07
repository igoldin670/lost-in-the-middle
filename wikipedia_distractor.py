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
from prepare_wikipedia import name_pattern
from wikipedia_context import MODEL, QUANTIZATION


LABELS = ("the contributor", "the attorney", "the individual", "this individual", "the person", "the same person",
          "the contributor mentioned earlier", "the individual discussed in this article",
          "the person discussed in the preceding biographical account")
SHORT_LABELS = ("someone", "somebody", "they", "the actor", "the singer", "the other person")


def prompt_for(row, position, changed=None):
    docs = row["documents"].copy()
    if changed is not None:
        index = row["foil_index"]
        docs[index] = dict(docs[index], long=changed)
    order = place_target(docs[0], docs[1:], position)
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


def study(client, rows, output):
    context = client(native_route="/props")["default_generation_settings"]["n_ctx"]
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            source_row = row["source_row"]
            target = token_count(client, row, "start")
            if target + SETTINGS["max_tokens"] + CONTEXT_MARGIN > context:
                raise ValueError(f"Row {source_row} needs more server context for its {target} prompt tokens.")
            if target != row.get("expected_prompt_tokens", target):
                raise ValueError(f"The original prompt for row {source_row} no longer matches the earlier run.")
            changed, first, repeated = match_distractor(client, row, target)
            order = list(product(("named", "masked"), POSITIONS))
            random.Random(f"distractor-order:42:{source_row}").shuffle(order)
            requests = []
            for condition, position in order:
                payload = prompt_for(row, position, changed if condition == "masked" else None)
                tokens = count_tokens(client, render_prompt(client, payload))
                if tokens != target:
                    raise ValueError(f"Row {source_row} has {tokens} tokens at {condition}/{position}, expected {target}.")
                requests.append((condition, position, payload))
            print(f"Row {source_row}: all six prompts match at {target:,} tokens.", flush=True)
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
                    result["replacement_labels"] = [first, repeated]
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
    args = parser.parse_args()
    rows = [richberg_case(args.fixture)] if args.richberg else json.loads(args.fixture.read_text(encoding="utf-8"))
    study(chat_client("http://127.0.0.1:9931/v1", timeout=600), rows, args.output)
