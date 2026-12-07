"""Build the matched Wikipedia fixture from the paper's data and pinned articles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
from html.parser import HTMLParser
from itertools import islice
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


UPSTREAM_SHA256 = "69a8dd87a45f07fb3ed9b804917a89db975cd6e488682fc838edca029cc3881f"
CASE_ROWS = (70, 310, 321, 351, 47)
WIKIPEDIA = "https://en.wikipedia.org"
USER_AGENT = "LostInTheMiddleLaptop/1.0 (https://github.com/igoldin670/lost-in-the-middle)"


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paragraphs = []
        self.parts = None
        self.superscript = 0

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.parts = []
        elif tag == "sup":
            self.superscript += 1

    def handle_endtag(self, tag):
        if tag == "p" and self.parts is not None:
            self.paragraphs.append(" ".join("".join(self.parts).split()))
            self.parts = None
        elif tag == "sup":
            self.superscript -= 1

    def handle_data(self, text):
        if self.parts is not None and not self.superscript:
            self.parts.append(text)


def get(url):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=25) as response:
        return response.read().decode("utf-8")


def paragraphs(revision, cache):
    path = cache / f"{revision}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    parsed = Paragraphs()
    parsed.feed(get(f"{WIKIPEDIA}/w/rest.php/v1/revision/{revision}/html"))
    path.write_text(json.dumps(parsed.paragraphs), encoding="utf-8")
    return parsed.paragraphs


def contains(text, answer):
    return " ".join(answer.casefold().split()) in " ".join(text.casefold().split())


def name_pattern(names):
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)


def phrases(text):
    words = re.findall(r"\w+", text.casefold())
    return set(zip(*(words[offset:] for offset in range(8))))


def expand(short, answer, article, *, word_limit=480):
    seen = phrases(short)
    extra = []
    for paragraph in article:
        words = paragraph.split()
        if len(words) < 20 or contains(paragraph, answer):
            continue
        overlap = phrases(paragraph)
        if seen & overlap:
            continue
        seen.update(overlap)
        extra.extend(words[:word_limit - len(extra)])
        if len(extra) == word_limit:
            break
    return " ".join(extra)


def build(source, manifest, fixture, cache):
    if sha256(source.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("The paper dataset does not match the pinned checksum.")
    with gzip.open(source, "rt", encoding="utf-8") as rows:
        cases = {i: json.loads(line) for i, line in enumerate(islice(rows, max(CASE_ROWS) + 1)) if i in CASE_ROWS}
    revisions = json.loads(manifest.read_text(encoding="utf-8"))
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(revisions.values()))
    with ThreadPoolExecutor(max_workers=3) as pool:
        articles = dict(zip(ids, pool.map(lambda revision: paragraphs(revision, cache), ids)))
    prepared = []
    for index in CASE_ROWS:
        case = cases[index]
        answer, = case["answers"]
        docs = case["ctxs"]
        selected = []
        used = set()
        for doc in docs:
            title = doc["title"]
            revision = revisions.get(title)
            if revision is None or revision in used:
                continue
            short = " ".join(doc["text"].split())
            if not doc["isgold"] and contains(title + " " + short, answer):
                continue
            extra = expand(short, answer, articles[revision])
            if len(extra.split()) < 320:
                continue
            selected.append({"title": title, "short": short, "long": f"{short}\n\n{extra}", "revision": revision})
            used.add(revision)
            if len(selected) == 10:
                break
        if len(selected) != 10 or selected[0]["title"] != docs[0]["title"] or not contains(selected[0]["short"], answer):
            raise ValueError(f"Row {index} needs ten expanded passages including the original answer.")
        prepared.append({"source_row": index, "question": case["question"], "answer": answer, "documents": selected})
        print(f"Row {index}: ten passages with {sum(len(doc['long'].split()) for doc in selected)} total words")
    with fixture.open("x", encoding="utf-8") as output:
        json.dump(prepared, output, indent=2, ensure_ascii=False)
        output.write("\n")


def foil_fixture(source, manifest, fixture, cache):
    if sha256(source.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("The paper dataset does not match the pinned checksum.")
    selected = json.loads(manifest.read_text(encoding="utf-8"))
    indexes = {case["source_row"] for case in selected}
    with gzip.open(source, "rt", encoding="utf-8") as rows:
        cases = {i: json.loads(line) for i, line in enumerate(islice(rows, max(indexes) + 1)) if i in indexes}
    cache.mkdir(parents=True, exist_ok=True)
    prepared = []
    for item in selected:
        index = item["source_row"]
        case = cases[index]
        answer, = case["answers"]
        true_names = [answer, *item["answer_aliases"]]
        gold, *candidates = case["ctxs"]
        foil_title = item["foil_title"]
        eligible = [doc for doc in candidates if not any(contains(doc["title"] + " " + doc["text"], name) for name in true_names)]
        foil = next((doc for doc in eligible if doc["title"] == foil_title), None)
        if foil is None:
            raise ValueError(f"Row {index} cannot use {foil_title} without including the reference answer.")
        seen_titles = {gold["title"].casefold(), foil_title.casefold()}
        chosen = [gold, foil]
        for doc in eligible:
            title = doc["title"].casefold()
            if title not in seen_titles:
                chosen.append(doc)
                seen_titles.add(title)
            if len(chosen) == 8:
                break
        if len(chosen) != 8 or not any(contains(gold["text"], name) for name in true_names):
            raise ValueError(f"Row {index} needs eight source passages including the original answer.")

        docs = [{"title": doc["title"], "long": " ".join(doc["text"].split())} for doc in chosen]
        pattern = name_pattern(item["foil_names"])
        overlap = phrases(docs[1]["long"])
        extra = []
        for paragraph in paragraphs(item["revision"], cache):
            words = paragraph.split()
            if len(words) < 20 or not pattern.search(paragraph) or any(contains(paragraph, name) for name in true_names):
                continue
            shared = phrases(paragraph)
            if overlap & shared:
                continue
            overlap.update(shared)
            extra.extend(words[:180 - len(extra)])
            if len(extra) == 180:
                break
        added = " ".join(extra)
        if not pattern.search(added):
            raise ValueError(f"Row {index} has no eligible extra text about its competitor.")
        docs[1]["long"] += "\n\n" + added
        prepared.append({**item, "question": case["question"], "answer": answer, "documents": docs, "foil_index": 1})
        print(f"Row {index}: eight passages and {len(extra)} added words in the distractor")
    with fixture.open("x", encoding="utf-8") as output:
        json.dump(prepared, output, indent=2, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the paper's gold-at-zero 20-document .jsonl.gz file")
    parser.add_argument("manifest", type=Path, help="pinned Wikipedia revision map")
    parser.add_argument("fixture", type=Path, help="a new JSON output path")
    parser.add_argument("--cache", type=Path, required=True, help="folder for extracted Wikipedia paragraphs")
    parser.add_argument("--foil-cases", action="store_true", help="build the related-name distractor cases")
    args = parser.parse_args()
    prepare = foil_fixture if args.foil_cases else build
    prepare(args.source, args.manifest, args.fixture, args.cache)
