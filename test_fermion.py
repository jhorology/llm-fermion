import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import llm
from pydantic import ValidationError

from llm_fermion import Fermion, read_output


class FermionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.exe = Path(directory.name) / "fermion"
        env = patch.dict(os.environ, PATH=directory.name, FERMION_CHAT_LOCAL="0")
        env.start()
        self.addCleanup(env.stop)
        self.model = Fermion()

    def fake(self, script):
        self.exe.write_text("#!/bin/sh\nset -eu\n" + script)
        self.exe.chmod(0o755)

    def test_local_per_turn(self):
        self.fake('test "$FERMION_CHAT_LOCAL" = 1\necho $$')
        first = self.model.prompt("one").text()
        second = self.model.prompt("two", stream=False).text()
        self.assertTrue(first.isdigit())
        self.assertNotEqual(first, second)
        self.assertEqual(os.environ["FERMION_CHAT_LOCAL"], "0")

    def test_arguments(self):
        self.fake('echo diagnostic >&2\nprintf "%s\\n" "$@"')
        text = "--help\n日本語 ' $(echo hello)"
        result = self.model.prompt(text, max_tokens=30, temperature=0.2, effort="low")
        self.assertEqual(
            result.text(),
            "generate\n--max-new\n30\n--temperature\n0.2\n--effort\nlow\n--\nneutrino-2\n"
            + text,
        )

    def test_history(self):
        self.fake('echo "${10}"')
        chat = self.model.conversation()
        first = chat.prompt("hello", system="be brief").text()
        self.assertEqual(first, "System: be brief\n\nhello")
        second = chat.prompt("again").text()
        self.assertIn("Assistant: " + first + "\n</conversation_history>", second)

        self.assertTrue(second.endswith("again"))

    def test_split_utf8(self):
        blocks = iter(bytes([b]) for b in "東京\n\n".encode())

        class Pipe:
            def read1(self, size):
                return next(blocks, b"")

        self.assertEqual("".join(read_output(Pipe())), "東京\n")

    def test_failure(self):
        self.fake("echo failure >&2; exit 7")
        with self.assertRaisesRegex(llm.ModelError, "status 7: failure"):
            self.model.prompt("test").text()

    def test_missing(self):
        with self.assertRaisesRegex(llm.ModelError, "PATH"):
            self.model.prompt("test").text()

    def test_invalid_options(self):
        for args in (dict(max_tokens=0), dict(temperature=-1), dict(effort="bad")):
            with self.assertRaises(ValidationError):
                Fermion.Options(**args)
