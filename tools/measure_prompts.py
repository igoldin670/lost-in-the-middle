"""Rebuild the README prompt maps from the two fixtures in docs/wikipedia-pilot.md."""

import argparse
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_wikipedia import name_pattern, paragraphs
import wikipedia_distractor as wd


def results(name):
    return [json.loads(line) for line in (ROOT / "results" / f"wikipedia-{name}.jsonl").read_text().splitlines()]


def measure(args, row, payload, record):
    content = payload["messages"][0]["content"]
    # Qwen's single-user template with thinking disabled.
    chat = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    raw = subprocess.check_output(
        [args.tokenizer, "-m", args.model, "--log-disable", "--no-escape", "--stdin"], input=chat.encode()
    )
    # A piece can span lines or hold only part of a UTF-8 character.
    pieces = re.findall(rb"^ *\d+ -> '(.*?)'\n", raw, re.M | re.S)
    if b"".join(pieces) != chat.encode() or len(pieces) != record["prompt_tokens"]:
        raise ValueError(f"Tokenizer output differs from the saved prompt at {record['position']}")
    boundaries = list(accumulate(map(len, pieces), initial=0))

    def token(index):
        # A name can start inside a piece that also holds its leading space.
        return bisect_right(boundaries, len(chat[:index].encode())) - 1

    headers = list(re.finditer(r"^Passage: (.+)$", chat, re.M))
    target = next(i for i, m in enumerate(headers) if m[1] == row["documents"][0]["title"])
    passages = [[token(m.start()), m[1]] for m in headers]
    question = token(chat.rindex(row["question"]))
    start = passages[target][0]
    end = passages[target + 1][0] if target + 1 < len(headers) else question
    if "answer_passage_token_offset" in record:
        if start != record["answer_passage_token_offset"]:
            raise ValueError(f"Unexpected passage offset {start}")
        index = content.index(headers[target][0])
        stop = content.index("\n\n", index)
        return dict(total=len(pieces), passages=passages, question_at=question, target=[start, end],
                    words=list(map(len, content.split())), needle=[len(content[:index].split()), len(content[:stop].split())])
    return dict(total=len(pieces), target=[start, end],
                richberg=[token(m.start()) for m in name_pattern(row["foil_names"]).finditer(chat)],
                johnson=[token(m.start()) for m in re.finditer(r"\b(?:Hugh (?:S\. |Samuel )?)?Johnson\b", chat)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", help="path to llama-tokenize")
    parser.add_argument("model", type=Path, help="Qwen GGUF (vocabulary only)")
    parser.add_argument("--fixture", type=Path, default="runs/wikipedia-fixture.json")
    parser.add_argument("--foils", type=Path, default="runs/foil-fixture.json")
    parser.add_argument("--cache", type=Path, default="runs/wikipedia-pages")
    args = parser.parse_args()

    rows = json.loads(args.foils.read_text())
    row = next(r for r in rows if r["source_row"] == wd.HALFTIME_ROW)
    cap = next(r["background_words_each"] for r in results("foil-8k-middle") if r["source_row"] == wd.HALFTIME_ROW)
    exclude = name_pattern(sorted({n for r in rows for n in [r["answer"], *r["answer_aliases"], *r["foil_names"]]}))
    row["background"] = []
    for title, revision in wd.BACKGROUND_ARTICLES:
        words = [w for p in paragraphs(revision, args.cache) if len(p.split()) >= 20 and not exclude.search(p)
                 for w in p.split()]
        row["background"].append(dict(title=title, long=" ".join(words[:cap])))
    maps = dict(question=row["question"], halftime={}, masking={})
    for record in results("halftime-positions"):
        pos = record["position"]
        maps["halftime"][pos] = measure(args, row, wd.halftime_prompt(row, pos), record)

    row = wd.richberg_case(args.fixture)
    short, extra = row["documents"][row["foil_index"]]["long"].split("\n\n", 1)
    pattern = name_pattern(row["foil_names"])
    for record in results("richberg-mask"):
        pos, condition = record["position"], record["condition"]
        changed = None
        if condition == "masked":
            first, repeated = record["replacement_labels"]
            match = pattern.search(extra)
            changed = short + "\n\n" + extra[:match.start()] + first + pattern.sub(repeated, extra[match.end():])
        payload = wd.prompt_for(row, pos, changed)
        maps["masking"][f"{condition}/{pos}"] = measure(args, row, payload, record)
    (ROOT / "data/prompt-maps.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
