"""Redraw the README from the published responses and measured prompt maps."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import linear_regression, median
from textwrap import wrap

from svgkit import face, render, width

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ("start", "middle", "end")
HALFTIME = "wikipedia-halftime-positions"
MASK = "wikipedia-richberg-mask"
MISSING = "The provided passages do not contain information about the Super Bowl 51 halftime show."
MAPS = json.loads((ROOT / "data/prompt-maps.json").read_text())
RUNS = {p.stem: list(map(json.loads, p.read_text().splitlines())) for p in sorted((ROOT / "results").glob("*.jsonl"))}
CLOSED = RUNS.pop("wikipedia-closed-book")
ROWS = [r for run in RUNS.values() for r in run]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def outcome(row):
    if row["contains_value"]:
        return "reference"
    if row["response"] == "Donald Richberg":
        return "wrong"
    if row["response"] == MISSING:
        return "missing"
    return "variant"


def verify():
    counts = {"laptop": 15, "matched-lengths": 30, "passages": 15, "long-passages": 15, "wikipedia": 30,
              "wiki-context": 6, MASK: 6, "wikipedia-foil-mask": 60, "wikipedia-foil-8k-middle": 20, HALFTIME: 3}
    check({name: len(rows) for name, rows in RUNS.items()} == counts and len(ROWS) == 200 and len(CLOSED) == 5,
          "Request counts changed")
    check(Counter(r["position"] for r in ROWS) == dict(start=60, middle=80, end=60), "Position counts changed")
    check(Counter(map(outcome, ROWS)) == dict(reference=177, variant=15, wrong=5, missing=3), "Scores changed")
    others = Counter((r["expected_value"], r["response"]) for r in ROWS if outcome(r) == "variant")
    check(others == {("James P. Flynn", "Jimmy Flynn"): 8, ("Hugh S. Johnson", "Hugh Johnson"): 4,
                     ("Wilhelm Conrad Röntgen", "Wilhem Conrad Röntgen"): 2, ("Bart Cummings", "B. Cummings"): 1},
          "Review the alternate names")
    misses = [r for r in ROWS if outcome(r) in ("wrong", "missing")]
    check(Counter(r["position"] for r in misses) == dict(start=3, middle=5), "Miss positions changed")
    check(Counter((r["source_row"], outcome(r)) for r in misses) == {(310, "wrong"): 5, (146, "missing"): 3},
          "Missed questions changed")
    check(tuple(r["position"] for r in RUNS[HALFTIME]) == POSITIONS, "Halftime order changed")
    check(set(MAPS["halftime"]) == set(POSITIONS) and len(MAPS["masking"]) == 6, "Prompt maps changed")
    check(Counter((r["length"], r["contains_value"]) for r in RUNS["wikipedia"])
          == {("short", True): 14, ("short", False): 1, ("long", True): 13, ("long", False): 2},
          "Wikipedia scores changed")
    for r, offset, reply in zip(RUNS[HALFTIME], [3, 4150, 7710], ["Lady Gaga", MISSING, "Lady Gaga"]):
        p = MAPS["halftime"][r["position"]]
        check(p["total"] == r["prompt_tokens"] == 7818 and p["target"] == [offset, offset + 75]
              and r["answer_passage_token_offset"] == offset and r["response"] == reply, "Halftime prompt changed")
        a, b = p["needle"]
        check(b - a == 54 and len(p["words"]) == 5261, "Halftime words changed")
    for r in RUNS[MASK]:
        p = MAPS["masking"][f'{r["condition"]}/{r["position"]}']
        check(p["total"] == r["prompt_tokens"] == 7818 and p["target"][1] - p["target"][0] == 658
              and len(p["johnson"]) == 5
              and len(p["richberg"]) == (18 if r["condition"] == "named" else 2), "Masking counts changed")
        correct = r["position"] == "end" or (r["position"] == "middle" and r["condition"] == "masked")
        check(r["response"] == ("Hugh S. Johnson" if correct else "Donald Richberg"), "Masking answer changed")


def word_paths(prompt, x, y, w, columns, pitch):
    # Wrap at word boundaries. Keep the 54 highlighted words together on one line.
    first, stop = prompt["needle"]
    wall, needle = [], []
    unit = w / columns
    col = line = 0
    for i, length in enumerate(prompt["words"]):
        if col + length > columns:
            line += 1
            col = 0
        if i == first:
            target = line
        dash = f"M{x + col * unit:.1f} {y + line * pitch:.1f}h{length * unit:.1f}"
        if first <= i < stop:
            check(line == target, "Answer passage wrapped")
            needle.append(dash)
        else:
            wall.append(dash)
        col += length + 1
    return "".join(wall), "".join(needle), target * pitch


def sweep(f, y, distance, starts=(0,), span=960):
    for x in starts:
        f.rect(x, y, span, 1.8, "blue", attrs='class="scan" opacity="0"')
    f.css(f"""
.scan{{animation:read 10s linear 3}}
@keyframes read{{0%,86%,100%{{opacity:0}} 5%,81%{{opacity:.48}} 86%,100%{{transform:translateY({distance}px)}}}}
""", ".scan{display:none}")


def passage(f, d, weight, at=None):
    f.add(f'<path d="{d}" stroke="{f.c["surface"]}" stroke-width="{weight + 2}"/>')
    style = f'class="answer{at}"' if at is not None else 'opacity=".75"'
    f.add(f'<path d="{d}" stroke="{f.c["blue"]}" stroke-width="{weight}" {style}/>')
    if at is not None:
        f.css(f""".answer{at}{{animation:light{at} 10s ease-in-out 3}}
@keyframes light{at}{{0%,{at-3}%,{at+12}%,100%{{stroke-width:{weight}}} {at}%,{at+4}%{{stroke-width:{weight+3}}}}}""")


def cover(f):
    wall, needle, offset = word_paths(MAPS["halftime"]["middle"], 0, 5, 960, 619, 4)
    title, size, tracking = "Lost in the Middle", 114, -3
    font = face("bold")
    scale = size / font.upem
    x = (960 - width(title, size, "bold", tracking)) / 2
    letters = []
    for c in title:
        if c != " ":
            letters.append(f'<path transform="translate({x:.1f} 98) scale({scale} {-scale})" d="{font.outline(c)}"/>')
        x += font.advance[font.name(c)][0] * scale + tracking
    f.defs.append(f'<clipPath id="title">{"".join(letters)}</clipPath><path id="words" d="{wall}"/>')
    f.add(f'<use href="#words" stroke="{f.c["faint"]}" stroke-width="1.7" opacity=".86"/>')
    f.add(f'<use href="#words" clip-path="url(#title)" stroke="{f.c["ink"]}" stroke-width="3.55"/>')
    sweep(f, 1, 224)
    passage(f, needle, 5, round((offset + 4) * 86 / 224))
    caption = [("This is one real prompt, ", "regular"), ("7,818 tokens.", "bold"),
               (" The blue words are the only ones that answer the question.", "regular")]
    x = (960 - sum(width(text, 20, font) for text, font in caption)) / 2
    for text, font in caption:
        x += f.text(x, 257, text, 20, "muted" if font == "regular" else "ink", font)


def verdict(f, x, y, correct):
    path = "m-8 0 5 5 11 -11" if correct else "m-6 -6 12 12 m-12 0 12 -12"
    f.path(f"M{x} {y}{path}", "blue" if correct else "orange", 4)


def pages(f):
    f.text(480, 30, f'“{MAPS["question"]}”', 26, weight="monobold", anchor="middle")
    f.text(480, 60, "Each page has 7,818 tokens. Each dash is a word. The blue line marks the answer passage.",
           18, "muted", anchor="middle")
    for x, label, r in zip((0, 330, 660), ("Passage first", "In the middle", "Passage last"), RUNS[HALFTIME]):
        p = MAPS["halftime"][r["position"]]
        f.text(x, 107, label, 23, weight="bold")
        f.text(x + 300, 107, f'token {p["target"][0]:,}', 18, "muted", "mono", "end")
        f.rect(x + .5, 122, 299, 322, "panel", 7, f'stroke="{f.c["faint"]}"')
        wall, needle, offset = word_paths(p, x + 13, 136, 274, 350, 3)
        f.add(f'<path d="{wall}" stroke="{f.c["faint"]}" stroke-width="1.55"/>')
        passage(f, needle, 6, round((offset + 14) * 86 / 322) if r["contains_value"] else None)
        verdict(f, x + 11, 476, r["contains_value"])
        for i, line in enumerate(wrap(f'“{r["response"]}”', width=25)):
            f.text(x + 32, 483 + i * 24, line, 22 if r["contains_value"] else 17.5, weight="monobold")
    sweep(f, 122, 322, (6, 336, 666), 288)


def heading(f, title, subtitle):
    f.text(2, 33, title, 31, weight="bold", track=-.4)
    f.text(3, 64, subtitle, 18, "muted")


def cell(f, x, y, kind):
    if kind == "reference":
        f.rect(x - 7, y - 7, 14, 14, "blue", 2)
    elif kind == "variant":
        f.path(f"M{x} {y-8}l8 8 -8 8 -8 -8Z", "teal", 1, "teal")
    elif kind == "wrong":
        verdict(f, x, y, False)
    else:
        f.circle(x, y, 6.5, "none", f'stroke="{f.c["orange"]}" stroke-width="3.5"')


def every_answer(f):
    heading(f, "All 8 misses came from two questions",
            "One mark per request, 200 total. I retested both questions after a miss. The middle got 20 extra trials.")
    for x, kind, count, label, detail in [
        (11, "reference", 177, "Text match", "Reference in the reply"),
        (231, "variant", 15, "Same person", "Different name or spelling"),
        (490, "wrong", 5, "Wrong person", "National Recovery Administration"),
        (791, "missing", 3, "Said missing", "Super Bowl 51 halftime"),
    ]:
        cell(f, x, 113, kind)
        f.text(x + 18, 124, str(count), 32, weight="bold")
        f.text(x + 24 + width(str(count), 32, "bold"), 122, label, 18, weight="bold")
        f.text(x - 8, 149, detail, 16, "muted")
    f.path("M3 171H957", "faint", 1)
    f.text(3, 203, "Test", 18, weight="bold")
    f.text(303, 203, "Prompt tokens", 18, weight="bold", anchor="end")
    centers = (428, 640, 852)
    for x, pos, count in zip(centers, POSITIONS, [60, 80, 60]):
        f.text(x, 203, f"{pos.title()} ({count})", 19, weight="bold", anchor="middle")
    groups = defaultdict(list)
    for name, rows in RUNS.items():
        for r in rows:
            groups[name, r.get("length") or r.get("pair_count") or r.get("target_tokens")].append(r)
    labels = {
        ("passages", None): "11 notices", ("wikipedia", "short"): "Wiki excerpts",
        ("wikipedia-foil-mask", None): "10 name tests", ("laptop", 40): "40 pairs, pilot",
        ("matched-lengths", 40): "40 pairs, rerun", ("long-passages", None): "65 notices",
        ("matched-lengths", 60): "60 pairs", ("wikipedia-foil-8k-middle", None): "Added geology",
        (MASK, None): "Richberg test", (HALFTIME, None): "Halftime retest",
        ("wikipedia", "long"): "Expanded Wiki", ("wiki-context", 12000): "Johnson at 12K",
        ("wiki-context", 24000): "Johnson at 24K",
    }
    y = 216
    for key, label in labels.items():
        rows = groups[key]
        tokens = [r["prompt_tokens"] for r in rows]
        span = f"{min(tokens):,}" if min(tokens) == max(tokens) else f"{min(tokens):,}–{max(tokens):,}"
        paired = len(rows) in (20, 60)
        h = 54 if paired else 36
        mid = y + h // 2
        f.path(f"M3 {y}H957", "track", 1)
        f.text(3, mid + 6, label, 18)
        f.text(303, mid + 6, span, 17, "muted", "mono", "end")
        for x, pos in zip(centers, POSITIONS):
            trials = sorted([r for r in rows if r["position"] == pos],
                            key=lambda r: (r.get("condition") == "masked", r.get("source_row", r.get("case"))))
            if not trials:
                f.text(x, mid + 6, "Not tested", 16, "muted", anchor="middle")
            for j, row in enumerate(trials):
                dx = (j % 10 - (min(len(trials), 10) - 1) / 2) * 19
                dy = (j // 10 - .5) * 20 if paired else 0
                cell(f, x + dx, mid + dy, outcome(row))
        y += h
    check(groups.keys() == labels.keys(), "Test groups changed")
    for x, count in zip(centers, (3, 5, 0)):
        f.text(x, y + 35, f"{count} misses", 25, weight="bold", anchor="middle")


def masking(f):
    heading(f, "Hiding 16 mentions of Richberg fixed the middle answer",
            "Six prompts, 7,818 tokens each. Qwen still chose Richberg when the answer passage came first.")
    f.rect(3, 95, 38, 16, "blue", 2)
    f.text(51, 109, "Passage naming Hugh S. Johnson", 18)
    f.path("M381 91v24", "orange", 3)
    f.text(393, 109, "Donald Richberg’s name", 18)
    f.text(740, 109, "Qwen’s answer", 18, weight="bold")
    replies = {(r["condition"], r["position"]): r for r in RUNS[MASK]}
    for i, pos in enumerate(POSITIONS):
        y = 165 + i * 110
        if pos == "middle":
            f.rect(0, y - 34, 960, 108, "panel", 6)
        f.text(9, y + 27, pos.title(), 21, weight="bold")
        for condition in ("named", "masked"):
            p = MAPS["masking"][f"{condition}/{pos}"]
            a, b = p["target"]
            unit = 470 / p["total"]
            f.text(201, y + 6, f'{len(p["richberg"])} mentions', 18, "muted", anchor="end")
            f.rect(216, y - 6, 470, 12, "track", 2)
            f.rect(216 + a * unit, y - 9, (b - a) * unit, 18, "blue", 1)
            for tick in p["richberg"]:
                f.path(f"M{216 + tick * unit:.2f} {y-12}v24", "orange", 2.1)
            row = replies[condition, pos]
            verdict(f, 717, y, row["contains_value"])
            f.text(740, y + 6, row["response"], 21, weight="monobold" if pos == "middle" else "mono")
            y += 40


def cost(f):
    clean = [r for name, rows in RUNS.items() if name != "wikipedia" for r in rows]
    slope, intercept = linear_regression([r["prompt_tokens"] for r in clean], [r["generation_seconds"] for r in clean])
    check(len(clean) == 170 and round(slope * 1000, 2) == 8.34, "Timing fit changed")
    check(all(r["generation_seconds"] > intercept + slope * r["prompt_tokens"] for r in RUNS[HALFTIME]),
          "Halftime timings changed")
    heading(f, f"About {slope * 1000:.1f} more seconds per 1,000 prompt tokens",
            "Each point is one request. The least-squares fit uses 170 of 200, excluding the run with other activity.")

    def x(tokens):
        return 64 + tokens * 862 / 24000

    def y(seconds):
        return 476 - seconds * 1.65

    for s in range(0, 201, 50):
        f.text(48, y(s) + 6, f"{s}s", 17, "muted", "mono", "end")
        f.path(f"M64 {y(s)}H930", "track" if s else "faint", 1.3)
    for t in range(0, 24001, 4000):
        f.text(x(t), 505, f"{t:,}", 17, "muted", "mono", "middle")
    f.text(495, 540, "Prompt tokens", 18, "muted", anchor="middle")
    f.path(f"M64 {y(intercept):.1f}L926 {y(intercept + slope*24000):.1f}", "muted", 1.8, attrs='stroke-dasharray="6 6"')
    for name in sorted(RUNS, key=lambda n: (n == HALFTIME, n == "wikipedia")):
        for row in RUNS[name]:
            a, b = x(row["prompt_tokens"]), y(row["generation_seconds"])
            if name == "wikipedia":
                f.circle(a, b, 5, "none", f'stroke="{f.c["muted"]}" stroke-width="2"')
            elif name == HALFTIME:
                f.path(f"M{a:.1f} {b-7:.1f}l7 7 -7 7 -7 -7Z", "surface", 1, "teal")
            else:
                f.circle(a, b, 4.5, "blue", 'opacity=".76"')
    f.path("M377 237l-38 -44H88", "muted", 1.2)
    f.text(88, 182, "Wikipedia run with overlap", 20, weight="bold")
    f.path("M335 321l-42 -33H88", "muted", 1.2)
    f.text(88, 255, "Halftime retest", 20, weight="bold")
    times = [r["generation_seconds"] for r in RUNS[HALFTIME]]
    f.text(88, 278, f"{min(times):.1f} to {max(times):.1f} seconds", 18, "muted")
    for count in (11999, 23991):
        seconds = median(r["generation_seconds"] for r in RUNS["wiki-context"] if r["prompt_tokens"] == count)
        a, b = x(count), y(seconds)
        dx, dy, anchor = (24, 20, "start") if count == 11999 else (6, 112, "end")
        f.text(a + dx, b + dy, f"{seconds:.1f} s", 30, weight="bold", anchor=anchor)
        f.text(a + dx, b + dy + 22, f"median at {count:,} tokens", 17, "muted", anchor=anchor)


if __name__ == "__main__":
    verify()
    for name, height, title, draw in [
        ("cover", 271, "Lost in the Middle", cover),
        ("one-page-three-places", 574, "Qwen missed Lady Gaga only in the middle", pages),
        ("every-answer", 770, "All eight misses came from two questions", every_answer),
        ("name-masking", 453, "Masking Richberg changed only the middle answer", masking),
        ("reading-cost", 552, "Request time rose with prompt length", cost),
    ]:
        render(ROOT / "assets", name, 960, height, title, draw)
