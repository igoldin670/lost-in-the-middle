"""Run local Lost in the Middle experiments."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import UUID

POSITIONS = ("start", "middle", "end")
INSTRUCTION = "Return only the value for key "
LENGTHS = (40, 60)
CONTEXT_MARGIN = 128
PASSAGE_DATA = Path(__file__).with_name("data") / "passages.json"
PASSAGE_DISTRACTORS = PASSAGE_DATA.with_name("passage-distractors.json")
WIKIPEDIA_LENGTHS = ("short", "long")
SETTINGS = {
    "temperature": 0,
    "max_tokens": 48,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}


def uuid_pairs(rng, count, existing=()):
    ids = dict.fromkeys(value for pair in existing for value in pair)
    offset = len(ids)
    while len(ids) < offset + 2 * count:
        ids[str(UUID(int=rng.getrandbits(128), version=4))] = None
    values = list(ids)[offset:]
    return list(zip(values[::2], values[1::2]))


def key_value_cases(cases, count, seed):
    rng = random.Random(seed)
    for case in range(1, cases + 1):
        pairs = uuid_pairs(rng, count)
        target, *distractors = pairs
        # Keep the original RNG sequence so the published pilot can be reconstructed.
        order = list(POSITIONS)
        rng.shuffle(order)
        yield case, target, distractors, order


def place_target(target, distractors, position):
    count = len(distractors) + 1
    index = dict(zip(POSITIONS, (0, count // 2, count - 1)))[position]
    return distractors[:index] + [target] + distractors[index:]


def trials(cases, count, seed):
    for case, target, distractors, order in key_value_cases(cases, count, seed):
        for position in order:
            yield case, position, target, place_target(target, distractors, position)


def matched_trials(cases, seed):
    short, long = LENGTHS
    for case, target, distractors, _ in key_value_cases(cases, short, seed):
        extra = random.Random(f"distractors:{seed}:{case}")
        extended = distractors + uuid_pairs(extra, long - short, [target, *distractors])
        by_length = {short: distractors, long: extended}
        order = [(length, position) for length in LENGTHS for position in POSITIONS]
        random.Random(f"length-order:{seed}:{case}").shuffle(order)
        for length, position in order:
            yield case, position, target, place_target(target, by_length[length], position)


def passage_requests(cases, seed, *, long=False):
    data = json.loads(PASSAGE_DATA.read_text(encoding="utf-8"))
    if cases > len(data["questions"]):
        raise ValueError(f"The passage fixture supports at most {len(data['questions'])} cases.")
    extra = json.loads(PASSAGE_DISTRACTORS.read_text(encoding="utf-8")) if long else []
    for case, question in enumerate(data["questions"][:cases], start=1):
        target = data["passages"][question["target"]]
        distractors = [text for name, text in data["passages"].items() if name != question["target"]]
        # Insert new notices in the middle, preserving the original notices and their order.
        midpoint = len(distractors) // 2
        distractors[midpoint:midpoint] = extra
        order = list(POSITIONS)
        random.Random(f"passage-order:{seed}:{case}").shuffle(order)
        for position in order:
            arranged = place_target(target, distractors, position)
            context = "\n\n".join(f"Passage:\n{text}" for text in arranged)
            content = f"{context}\n\n{question['question']}\nAnswer using only the passages. Return the short answer only."
            fields = {
                "study": "long_passages" if long else "passages",
                "case": case,
                "position": position,
                "passage_count": len(arranged),
                "target_passage": question["target"],
                "question": question["question"],
            }
            yield fields, question["answer"], content


def wikipedia_prompt(documents, question, length):
    context = "\n\n".join(f"Passage: {doc['title']}\n{doc[length]}" for doc in documents)
    return f"{context}\n\n{question}\nAnswer using only the passages. Return the short answer only."


def wikipedia_requests(fixture, cases, seed):
    rows = json.loads(fixture.read_text(encoding="utf-8"))
    if cases > len(rows):
        raise ValueError(f"The Wikipedia fixture supports at most {len(rows)} cases.")
    for case, row in enumerate(rows[:cases], start=1):
        target, *distractors = row["documents"]
        order = [(length, position) for length in WIKIPEDIA_LENGTHS for position in POSITIONS]
        random.Random(f"wikipedia-order:{seed}:{case}").shuffle(order)
        for length, position in order:
            arranged = place_target(target, distractors, position)
            fields = {
                "study": "wikipedia", "case": case, "position": position, "length": length,
                "passage_count": len(arranged), "target_passage": target["title"],
                "source_row": row["source_row"], "question": row["question"],
            }
            content = wikipedia_prompt(arranged, row["question"], length)
            yield fields, row["answer"], content


def prompt(key, pairs):
    # Python preserves insertion order when serializing the JSON object.
    data = json.dumps(dict(pairs))
    return f"{data}\n\n{INSTRUCTION}{key}."


def chat_client(base_url, *, timeout=180):
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1", "localhost")
        or url.username or url.password or url.query or url.fragment
    ):
        raise ValueError("Use a loopback endpoint such as http://127.0.0.1:9931/v1")
    # Bypass proxy settings so synthetic prompts go straight to the local server.
    opener = build_opener(ProxyHandler({}))
    base = base_url.rstrip("/")

    def post(payload=None, *, native_route=None):
        endpoint = base + "/chat/completions"
        if native_route is not None:
            endpoint = base.removesuffix("/v1") + native_route
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(endpoint, data, {"Content-Type": "application/json"})
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)

    return post


def mock_client(payload):
    data, question = payload["messages"][0]["content"].split("\n\n")
    key = question.removeprefix(INSTRUCTION).removesuffix(".")
    return mock_reply(json.loads(data)[key])


def mock_reply(answer):
    return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}


def requests_for(args):
    if args.passages:
        yield from passage_requests(args.cases, args.seed, long=args.passages == "long")
        return
    if args.wikipedia:
        yield from wikipedia_requests(args.wikipedia, args.cases, args.seed)
        return
    samples = (
        matched_trials(args.cases, args.seed)
        if args.compare_lengths
        else trials(args.cases, args.pairs, args.seed)
    )
    for case, position, (key, expected), pairs in samples:
        fields = {"case": case, "position": position, "pair_count": len(pairs), "target_key": key}
        if args.compare_lengths:
            fields["study"] = "matched_lengths"
        yield fields, expected, prompt(key, pairs)


def payload_for(model, content):
    return {"model": model, "messages": [{"role": "user", "content": content}], **SETTINGS}


def render_prompt(client, payload):
    template_input = {name: payload[name] for name in ("messages", "chat_template_kwargs")}
    return client(template_input, native_route="/apply-template")["prompt"]


def count_tokens(client, text):
    return len(client({"content": text, "add_special": True}, native_route="/tokenize")["tokens"])


def preflight(client, requests):
    context = client(native_route="/props")["default_generation_settings"]["n_ctx"]
    largest = 0
    budget = SETTINGS["max_tokens"] + CONTEXT_MARGIN
    for fields, _, payload in requests:
        count = count_tokens(client, render_prompt(client, payload))
        if count + budget > context:
            size = fields.get("pair_count", fields.get("passage_count"))
            raise ValueError(
                f"Case {fields['case']} with {size} entries at {fields['position']} needs "
                f"{count} prompt tokens plus {budget} reserved tokens. The server allows {context}."
            )
        largest = max(largest, count)
    print(f"Context check passed. Largest prompt is {largest} tokens out of {context}.")


def score(answer, expected, passages):
    if passages:
        answer, expected = (" ".join(text.casefold().split()) for text in (answer, expected))
    return expected in answer, answer.strip() == expected


def run(args):
    client = mock_client if args.mock else chat_client(args.base_url)
    model = "mock" if args.mock else args.model
    passage_study = bool(args.passages or args.wikipedia)
    requests = ((fields, expected, payload_for(model, content)) for fields, expected, content in requests_for(args))
    if args.compare_lengths or passage_study:
        requests = list(requests)
        if not args.mock:
            preflight(client, requests)
    if args.compare_lengths:
        sizes, group_field, unit = LENGTHS, "pair_count", " pairs"
    elif args.wikipedia:
        sizes, group_field, unit = WIKIPEDIA_LENGTHS, "length", ""
    else:
        sizes, group_field, unit = (None,), None, ""
    total = {(size, position): [0, 0, 0] for size in sizes for position in POSITIONS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previous runs. Flush each line so a timeout keeps completed trials.
    with args.output.open("x", encoding="utf-8") as output:
        for fields, expected, payload in requests:
            started = perf_counter()
            response = mock_reply(expected) if args.mock and passage_study else client(payload)
            seconds = round(perf_counter() - started, 3)
            choice = response["choices"][0]
            answer = choice["message"]["content"]
            if not isinstance(answer, str):
                raise ValueError("The endpoint returned no text answer.")
            contains, exact = score(answer, expected, passage_study)
            row = {
                "mode": "mock" if args.mock else "local",
                **fields,
                "seed": args.seed,
                "expected_value": expected,
                "response": answer,
                "contains_value": contains,
                "exact_match": exact,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "generation_seconds": seconds,
                "model": model,
                "quantization": None if args.mock else args.quantization,
                "settings": SETTINGS,
            }
            print(json.dumps(row), file=output, flush=True)
            size = fields.get(group_field)
            position = fields["position"]
            counters = total[size, position]
            counters[0] += contains
            counters[1] += exact
            counters[2] += 1
            result = "correct" if contains else "miss"
            length = f" {size}{unit}" if size is not None else ""
            print(f"Case {fields['case']}{length} {position}: {result} ({seconds:.2f}s)", flush=True)
    print(f"\n{model} results ({args.output})")
    for (size, position), (correct, exact, count) in total.items():
        label = f"{size}{unit} {position}" if size is not None else position
        print(f"{label:6} value present {correct}/{count}, exact match {exact}/{count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9931/v1")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--quantization", default="UD-IQ2_XS")
    parser.add_argument("--cases", type=int, default=5)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--pairs", type=int, default=40, help="number of pairs in the single-length pilot")
    study.add_argument("--compare-lengths", action="store_true", help="compare matched cases at 40 and 60 pairs")
    study.add_argument("--passages", nargs="?", const="short", choices=("short", "long"),
                       help="move an answer-bearing passage through the prompt (default: short)")
    study.add_argument("--wikipedia", type=Path, metavar="FIXTURE", help="compare matched short and long Wikipedia passages")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="check the runner without a model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cases < 1 or args.pairs < 3:
        parser.error("Use at least one case and three key-value pairs.")
    try:
        run(args)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f"Pilot stopped: {error}\n")


if __name__ == "__main__":
    main()
