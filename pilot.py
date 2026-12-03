"""Run a small local key-value retrieval pilot."""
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
SETTINGS = {
    "temperature": 0,
    "max_tokens": 48,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}


def trials(cases, count, seed):
    rng = random.Random(seed)
    for case in range(1, cases + 1):
        ids = {}
        while len(ids) < 2 * count:
            ids[str(UUID(int=rng.getrandbits(128), version=4))] = None
        values = list(ids)
        pairs = list(zip(values[::2], values[1::2]))
        target, *distractors = pairs
        # Move the target pair and preserve the order of every distractor.
        placements = dict(zip(POSITIONS, (0, count // 2, count - 1)))
        order = list(POSITIONS)
        rng.shuffle(order)
        for position in order:
            index = placements[position]
            arranged = distractors[:index] + [target] + distractors[index:]
            yield case, position, target, arranged


def prompt(key, pairs):
    # Python preserves insertion order when serializing the JSON object.
    data = json.dumps(dict(pairs))
    return f"{data}\n\n{INSTRUCTION}{key}."


def chat_client(base_url):
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1", "localhost")
        or url.username or url.password or url.query or url.fragment
    ):
        raise ValueError("Use a loopback endpoint such as http://127.0.0.1:9931/v1")
    # Bypass proxy settings so synthetic prompts go straight to the local server.
    opener = build_opener(ProxyHandler({}))
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def post(payload):
        request = Request(endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with opener.open(request, timeout=180) as response:
            return json.load(response)

    return post


def mock_client(payload):
    data, question = payload["messages"][0]["content"].split("\n\n")
    key = question.removeprefix(INSTRUCTION).removesuffix(".")
    return {"choices": [{"message": {"content": json.loads(data)[key]}, "finish_reason": "stop"}]}


def run(args):
    client = mock_client if args.mock else chat_client(args.base_url)
    model = "mock" if args.mock else args.model
    total = {position: [0, 0, 0] for position in POSITIONS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previous runs. Flush each line so a timeout keeps completed trials.
    with args.output.open("x", encoding="utf-8") as output:
        for case, position, (key, expected), pairs in trials(args.cases, args.pairs, args.seed):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt(key, pairs)}],
                **SETTINGS,
            }
            started = perf_counter()
            response = client(payload)
            seconds = round(perf_counter() - started, 3)
            choice = response["choices"][0]
            answer = choice["message"]["content"]
            if not isinstance(answer, str):
                raise ValueError("The endpoint returned no text answer.")
            row = {
                "mode": "mock" if args.mock else "local",
                "case": case,
                "position": position,
                "pair_count": args.pairs,
                "seed": args.seed,
                "target_key": key,
                "expected_value": expected,
                "response": answer,
                "contains_value": expected in answer,
                "exact_match": answer.strip() == expected,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "generation_seconds": seconds,
                "model": model,
                "quantization": None if args.mock else args.quantization,
                "settings": SETTINGS,
            }
            print(json.dumps(row), file=output, flush=True)
            counters = total[position]
            counters[0] += row["contains_value"]
            counters[1] += row["exact_match"]
            counters[2] += 1
            result = "correct" if row["contains_value"] else "miss"
            print(f"Case {case} {position}: {result} ({seconds:.2f}s)", flush=True)
    print(f"\n{model} results ({args.output})")
    for position, (correct, exact, count) in total.items():
        print(f"{position:6} value present {correct}/{count}, exact match {exact}/{count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9931/v1")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--quantization", default="UD-IQ2_XS")
    parser.add_argument("--cases", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=40)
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
