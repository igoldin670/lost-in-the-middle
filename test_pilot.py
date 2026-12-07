import json
import re
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch
from urllib.parse import urlsplit

from pilot import (
    PASSAGE_DATA, chat_client, matched_trials, mock_client, mock_reply,
    passage_requests, prompt, run, score, trials, wikipedia_requests,
)
from prepare_wikipedia import Paragraphs, expand
from wikipedia_context import build_request, calibrate
from wikipedia_distractor import halftime_prompt, long_middle_rows, match_distractor, prepare_pairs, prompt_for, token_count


class PilotTests(unittest.TestCase):
    def test_only_target_position_changes(self):
        runs = list(trials(2, 40, 42))
        self.assertEqual(runs, list(trials(2, 40, 42)))
        self.assertEqual(len(runs), 6)
        self.assertNotEqual(runs[0][2], runs[3][2])
        for offset in (0, 3):
            group = runs[offset:offset + 3]
            self.assertEqual({row[1] for row in group}, {"start", "middle", "end"})
            distractors = None
            for _, position, target, pairs in group:
                self.assertEqual(pairs.index(target), {"start": 0, "middle": 20, "end": 39}[position])
                self.assertEqual(len(set(key for key, _ in pairs)), 40)
                self.assertEqual(len(set(value for _, value in pairs)), 40)
                rest = [pair for pair in pairs if pair != target]
                if distractors is None:
                    distractors = rest
                self.assertEqual(rest, distractors)
                message = prompt(target[0], pairs)
                self.assertEqual(message.count(target[1]), 1)
                answer = mock_client({"messages": [{"content": message}]})
                self.assertEqual(answer["choices"][0]["message"]["content"], target[1])

    def test_endpoint_must_be_local(self):
        with self.assertRaises(ValueError):
            chat_client("https://example.com/v1")

    def test_matched_cases_extend_published_pilot(self):
        original = list(trials(5, 40, 42))
        published = Path(__file__).with_name("results") / "laptop.jsonl"
        rows = [json.loads(line) for line in published.read_text().splitlines()]
        self.assertEqual(
            [(case, position, *target) for case, position, target, _ in original],
            [(row["case"], row["position"], row["target_key"], row["expected_value"]) for row in rows],
        )
        original_pairs = {(case, position): pairs for case, position, _, pairs in original}
        matched = list(matched_trials(5, 42))
        self.assertEqual(matched, list(matched_trials(5, 42)))
        self.assertEqual(len({(case, len(pairs), position) for case, position, _, pairs in matched}), 30)
        for case, position, target, pairs in matched:
            short = original_pairs[case, position]
            self.assertIn(target, short)
            self.assertEqual(pairs.index(target), {"start": 0, "middle": len(pairs) // 2, "end": len(pairs) - 1}[position])
            self.assertEqual(len({value for pair in pairs for value in pair}), 2 * len(pairs))
            if len(pairs) == 40:
                self.assertEqual(pairs, short)
            else:
                self.assertEqual(len(pairs), 60)
                short_distractors = [pair for pair in short if pair != target]
                long_distractors = [pair for pair in pairs if pair != target]
                self.assertEqual(long_distractors[:39], short_distractors)

    def test_only_answer_passage_moves(self):
        data = json.loads(PASSAGE_DATA.read_text())
        requests = list(passage_requests(5, 42))
        self.assertEqual(len({(row["case"], row["position"]) for row, _, _ in requests}), 15)
        for row, answer, content in requests:
            passages = content.split("\n\n")[:-1]
            target = data["passages"][row["target_passage"]]
            relevant = [i for i, passage in enumerate(passages) if answer.casefold() in passage.casefold()]
            self.assertEqual(len(passages), 11)
            self.assertEqual(relevant, [{"start": 0, "middle": 5, "end": 10}[row["position"]]])
            self.assertEqual(passages[relevant[0]], f"Passage:\n{target}")
            self.assertEqual(
                [passage for i, passage in enumerate(passages) if i != relevant[0]],
                [f"Passage:\n{text}" for identifier, text in data["passages"].items() if identifier != row["target_passage"]],
            )
        self.assertEqual(score("  cedar   ROOM ", "Cedar Room", True), (True, True))
        self.assertEqual(score("Go to Cedar Room.", "Cedar Room", True), (True, False))
        self.assertEqual(score("Alder Room", "Cedar Room", True), (False, False))

    def test_long_passages_preserve_baseline(self):
        short = list(passage_requests(5, 42))
        long = list(passage_requests(5, 42, long=True))
        self.assertEqual(len(short), len(long))
        distractors = {}
        for (before, old_answer, earlier), (after, answer, expanded) in zip(short, long):
            for field in ("case", "position", "target_passage", "question"):
                self.assertEqual(before[field], after[field])
            self.assertEqual(old_answer, answer)
            *old_notices, old_question = earlier.split("\n\n")
            *notices, question = expanded.split("\n\n")
            self.assertEqual(question, old_question)
            self.assertEqual(len(notices), 65)
            self.assertEqual(len(set(notices)), 65)
            self.assertEqual([notice for notice in notices if notice in old_notices], old_notices)
            relevant = [i for i, notice in enumerate(notices) if answer.casefold() in notice.casefold()]
            self.assertEqual(relevant, [{"start": 0, "middle": 32, "end": 64}[after["position"]]])
            rest = [notice for i, notice in enumerate(notices) if i != relevant[0]]
            self.assertEqual(rest, distractors.setdefault(after["case"], rest))

    def test_preflight_blocks_an_over_budget_prompt_before_generation(self):
        replies = [
            {"default_generation_settings": {"n_ctx": 256}},
            {"prompt": "rendered prompt"},
            {"tokens": list(range(81))},
        ]
        client = Mock(side_effect=replies)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.jsonl"
            args = SimpleNamespace(
                mock=False, base_url="http://127.0.0.1:9931/v1", model="test",
                quantization="test", cases=1, pairs=40, seed=42, compare_lengths=True,
                passages=False, wikipedia=None, output=path,
            )
            with patch("pilot.chat_client", return_value=client):
                with self.assertRaisesRegex(ValueError, "81 prompt tokens plus 176 reserved tokens"):
                    run(args)
            self.assertFalse(path.exists())
        client.assert_has_calls([
            call(native_route="/props"),
            call({"messages": ANY, "chat_template_kwargs": {"enable_thinking": False}},
                 native_route="/apply-template"),
            call({"content": "rendered prompt", "add_special": True}, native_route="/tokenize"),
        ])
        self.assertEqual(client.call_count, 3)

    def test_passage_run_checks_llama_routes_before_generation(self):
        routes = []

        def respond(request, timeout):
            route = urlsplit(request.full_url).path
            routes.append(route)
            if route == "/props":
                self.assertEqual(request.get_method(), "GET")
                response = {"default_generation_settings": {"n_ctx": 5120}}
            else:
                payload = json.loads(request.data)
                if route == "/apply-template":
                    self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
                    response = {"prompt": payload["messages"][0]["content"]}
                elif route == "/tokenize":
                    self.assertTrue(payload["add_special"])
                    response = {"tokens": [1] * 600}
                else:
                    self.assertEqual(route, "/v1/chat/completions")
                    self.assertEqual(payload["max_tokens"], 48)
                    response = {**mock_reply("Cedar Room"), "usage": {"prompt_tokens": 600}}
            return BytesIO(json.dumps(response).encode())

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.jsonl"
            args = SimpleNamespace(
                mock=False, base_url="http://127.0.0.1:9931/v1", model="test",
                quantization="test", cases=1, pairs=40, seed=42, compare_lengths=False,
                passages=True, wikipedia=None, output=path,
            )
            opener = Mock()
            opener.open.side_effect = respond
            with patch("pilot.build_opener", return_value=opener), patch("builtins.print"):
                run(args)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(routes, ["/props"] + ["/apply-template", "/tokenize"] * 3 + ["/v1/chat/completions"] * 3)
        self.assertTrue(all(row["mode"] == "local" and row["prompt_tokens"] == 600 and row["exact_match"]
                            for row in rows))

    def test_follow_up_mock_commands(self):
        script = Path(__file__).with_name("pilot.py")
        with tempfile.TemporaryDirectory() as folder:
            for flags, label, count in (
                (["--compare-lengths"], "matched_lengths", 30),
                (["--passages"], "passages", 15),
                (["--passages", "long"], "long_passages", 15),
            ):
                path = Path(folder) / f"{label}.jsonl"
                subprocess.run([sys.executable, str(script), *flags, "--mock", "--output", str(path)],
                               check=True, capture_output=True)
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), count)
                self.assertTrue(all(row["study"] == label and row["mode"] == "mock" and row["exact_match"]
                                    for row in rows))

    def test_wikipedia_lengths_preserve_documents(self):
        titles = ["Gold", "First distractor", "Second distractor"]
        documents = [{"title": title, "short": f"{title} base", "long": f"{title} base\n\nExtra text"}
                     for title in titles]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wiki.json"
            path.write_text(json.dumps([{"source_row": 42, "question": "Question?", "answer": "Gold base",
                                         "documents": documents}]))
            rows = list(wikipedia_requests(path, 1, 42))
            output = path.with_name("mock.jsonl")
            subprocess.run([sys.executable, str(Path(__file__).with_name("pilot.py")), "--cases", "1",
                            "--wikipedia", str(path), "--mock", "--output", str(output)],
                           check=True, capture_output=True)
            self.assertEqual(sum(json.loads(line)["exact_match"] for line in output.read_text().splitlines()), 6)
        self.assertEqual({(row["length"], row["position"]) for row, _, _ in rows},
                         {(length, position) for length in ("short", "long") for position in ("start", "middle", "end")})
        for row, answer, content in rows:
            order = re.findall(r"^Passage: (.+)$", content, re.M)
            self.assertEqual(answer, "Gold base")
            self.assertEqual(order.index("Gold"), {"start": 0, "middle": 1, "end": 2}[row["position"]])
            self.assertEqual([title for title in order if title != "Gold"], titles[1:])
            self.assertEqual(content.count("Extra text"), 3 if row["length"] == "long" else 0)

    def test_wikipedia_expansion_skips_overlap_and_answer(self):
        original = "a b c d e f g h i j k l m n o p q r s t u"
        extra = "a paragraph with twenty more words about an unrelated event at the community center last summer when the roof was painted"
        parser = Paragraphs()
        parser.feed(f"<p>{original}</p><p>{extra}<sup>[7]</sup></p><p>{extra} Gold base</p>")
        self.assertEqual(expand(original, "Gold base", parser.paragraphs), extra)
        self.assertEqual(expand(original, "Gold base", parser.paragraphs, word_limit=5), "a paragraph with twenty more")

    def test_context_calibration_keeps_nested_source_prefixes(self):
        row = {"documents": [{"title": "Target", "short": "The answer is room 5."},
                              {"title": "Other", "short": "Another notice."}], "question": "Which room?"}
        additions = [[f"background{index}" for index in range(2000)] for _ in row["documents"]]

        def client(payload, *, native_route):
            if native_route == "/apply-template":
                return {"prompt": payload["messages"][0]["content"]}
            self.assertEqual(native_route, "/tokenize")
            return {"tokens": payload["content"].split()}

        short_words = calibrate(client, row, additions, 1500)
        long_words = calibrate(client, row, additions, 2500)
        self.assertLess(short_words, long_words)
        short_request, short_docs = build_request(row, additions, short_words, "start")
        long_request, long_docs = build_request(row, additions, long_words, "end")
        self.assertLessEqual(len(short_request["messages"][0]["content"].split()), 1500)
        self.assertLessEqual(len(long_request["messages"][0]["content"].split()), 2500)
        for short, long in zip(short_docs, long_docs):
            self.assertTrue(long["long"].startswith(short["long"] + " "))
        self.assertTrue(long_request["messages"][0]["content"].startswith("Passage: Other"))

    def test_distractor_mask_preserves_token_count_and_other_text(self):
        row = {
            "source_row": 1, "question": "Who led the team?", "foil_index": 1,
            "foil_names": ["Alex Morgan", "Morgan"],
            "documents": [{"title": "Target", "long": "Lee Park led the team."},
                          {"title": "Alex Morgan", "long": "Alex Morgan kept the minutes.\n\nAlex Morgan recorded the vote."},
                          {"title": "Other", "long": "The vote was on Tuesday."}],
        }

        def client(payload, *, native_route):
            if native_route == "/apply-template":
                return {"prompt": payload["messages"][0]["content"]}
            self.assertEqual(native_route, "/tokenize")
            return {"tokens": payload["content"].split()}

        target = token_count(client, row, "start")
        changed, _, _ = match_distractor(client, row, target)
        self.assertEqual(changed, "Alex Morgan kept the minutes.\n\nthe contributor recorded the vote.")
        for position in ("start", "middle", "end"):
            original = prompt_for(row, position)["messages"][0]["content"]
            masked = prompt_for(row, position, changed)["messages"][0]["content"]
            self.assertEqual(original.replace("\n\nAlex Morgan recorded", "\n\nthe contributor recorded"), masked)
            self.assertEqual(token_count(client, row, position, changed), target)

    def test_long_distractor_pair_keeps_answer_at_same_middle_offset(self):
        row = {
            "source_row": 1, "question": "Who led the team?", "foil_index": 1,
            "answer": "Lee Park", "answer_aliases": [], "foil_names": ["Alex Morgan"],
            "documents": [{"title": "Target", "long": "Lee Park led the team."},
                          {"title": "Alex Morgan", "long": "Alex Morgan took notes.\n\nAlex Morgan recorded the vote."},
                          {"title": "Other", "long": "The vote was on Tuesday."}],
        }

        def client(payload=None, *, native_route):
            if native_route == "/props":
                return {"default_generation_settings": {"n_ctx": 512}}
            if native_route == "/apply-template":
                return {"prompt": payload["messages"][0]["content"]}
            self.assertEqual(native_route, "/tokenize")
            return {"tokens": payload["content"].split()}

        article = ["rocks " * 100, "Alex Morgan " * 20]
        with tempfile.TemporaryDirectory() as folder, patch("wikipedia_distractor.LONG_PROMPT_TOKENS", 160), \
                patch("wikipedia_distractor.paragraphs", return_value=article):
            longer = list(long_middle_rows(client, [row], Path(folder)))
            _, tokens, _, offset, requests = next(prepare_pairs(client, longer, ("middle",)))
        self.assertEqual({condition for condition, _, _ in requests}, {"named", "masked"})
        self.assertTrue(159 <= tokens <= 160)
        self.assertTrue(0.35 <= offset / tokens <= 0.65)
        self.assertNotIn("Alex Morgan", longer[0]["background"][0]["long"])
        self.assertEqual(longer[0]["documents"], row["documents"])

    def test_halftime_positions_keep_middle_prompt_and_distractor_order(self):
        distractors = ["Basalt", *[f"Distractor {i}" for i in range(1, 8)], "Granite"]
        row = {
            "question": "Who performed?",
            "documents": [{"title": title, "long": f"Text for {title}."}
                          for title in ["Target", *distractors[1:-1]]],
            "background": [{"title": title, "long": f"Text for {title}."} for title in ("Basalt", "Granite")],
        }
        self.assertEqual(halftime_prompt(row, "middle"), prompt_for(row, "middle"))
        for position, index in (("start", 0), ("middle", 5), ("end", 9)):
            text = halftime_prompt(row, position)["messages"][0]["content"]
            titles = re.findall(r"^Passage: (.+)$", text, re.M)
            self.assertEqual(titles.pop(index), "Target")
            self.assertEqual(titles, distractors)

    def test_mock_cli_keeps_existing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "pilot.jsonl"
            script = Path(__file__).with_name("pilot.py")
            command = [sys.executable, str(script), "--mock", "--output", str(output)]
            subprocess.run(command, check=True, capture_output=True)
            original = output.read_text()
            rows = [json.loads(line) for line in original.splitlines()]
            self.assertEqual(len(rows), 15)
            self.assertTrue(all(row["mode"] == "mock" and row["exact_match"] for row in rows))
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), original)


if __name__ == "__main__":
    unittest.main()
