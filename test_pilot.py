import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pilot import chat_client, mock_client, prompt, trials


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
