"""Run with PYTHONPATH=src python -m unittest discover -s tests."""
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import ModuleType
from unittest.mock import Mock, patch

from anime_library_index import cli


class CliTest(unittest.TestCase):
    def test_help(self):
        for args in ([], ["-h"], ["--help"]):
            with self.subTest(args=args):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with patch.object(sys, "argv", ["anime-library-index", *args]):
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        self.assertEqual(cli.main(), 0)

                self.assertIn("usage: anime-library-index <command>", stdout.getvalue())
                self.assertEqual(stderr.getvalue(), "")

    def test_unknown_command(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(cli.main(["bogus"]), 2)

        self.assertIn("unknown command: bogus", stderr.getvalue())
        self.assertIn("usage: anime-library-index <command>", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_dispatches_to_subcommands(self):
        commands = {
            "label": "label",
            "summarize": "summarize",
            "build-tagvec": "build_tagvec",
            "search": "tagsearch",
        }
        args = ["--example", "two words", "--", "-x"]
        for command, expected_module in commands.items():
            with self.subTest(command=command):
                modules = {}
                for module in commands.values():
                    name = f"anime_library_index.{module}"
                    stub = ModuleType(name)
                    stub.main = Mock(name=f"{name}.main")
                    modules[name] = stub

                with patch.dict(sys.modules, modules):
                    self.assertEqual(cli.main([command, *args]), 0)

                for name, stub in modules.items():
                    if name == f"anime_library_index.{expected_module}":
                        stub.main.assert_called_once_with(args)
                    else:
                        stub.main.assert_not_called()
