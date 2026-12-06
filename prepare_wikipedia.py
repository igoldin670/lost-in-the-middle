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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the paper's gold-at-zero 20-document .jsonl.gz file")
    parser.add_argument("manifest", type=Path, help="pinned Wikipedia revision map")
    parser.add_argument("fixture", type=Path, help="a new JSON output path")
    parser.add_argument("--cache", type=Path, required=True, help="folder for extracted Wikipedia paragraphs")
    args = parser.parse_args()
    build(args.source, args.manifest, args.fixture, args.cache)
