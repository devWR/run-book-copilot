"""Tests for the secrets hook. They run the script as Claude Code does: JSON on stdin."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "block-secret-files.py"
BLOCKED = 2
ALLOWED = 0


def run_hook(stdin_text):
    result = subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode


def call(**tool_input):
    return json.dumps({"tool_input": tool_input})


class BlockSecretFilesTest(unittest.TestCase):
    def test_blocks_secret_paths(self):
        secret_paths = [
            "/p/.env",
            "/p/.ENV",
            "/p/.env.local",
            "/p/a/.env.production",
            "/p/server.pem",
            "/p/A.PEM",
            "/p/id.key",
            "/p/.key",
            "/p/cert.pfx",
            "/p/cert.p12",
            "/p/prod.tfvars",
            "/p/prod.tfvars.json",
            "/p/secrets/token.txt",
            "C:\\proj\\.env",
        ]
        for path in secret_paths:
            with self.subTest(path=path):
                result = run_hook(call(file_path=path))

                self.assertEqual(result, BLOCKED)

    def test_blocks_other_path_keys(self):
        for key in ("notebook_path", "path"):
            with self.subTest(key=key):
                result = run_hook(call(**{key: "/p/.env"}))

                self.assertEqual(result, BLOCKED)

    def test_blocks_globs_that_name_secret_files(self):
        for glob in (".env*", "**/*.pem", "secrets/**"):
            with self.subTest(glob=glob):
                result = run_hook(call(path="/p", glob=glob))

                self.assertEqual(result, BLOCKED)

    def test_allows_normal_files_and_the_template(self):
        normal_paths = [
            "/p/.env.example",
            "/p/.ENV.EXAMPLE",
            "/p/src/keys.py",
            "/p/.envrc",
            "/p/key.pub",
            "/p/environment.py",
            "/p/README.md",
        ]
        for path in normal_paths:
            with self.subTest(path=path):
                result = run_hook(call(file_path=path))

                self.assertEqual(result, ALLOWED)

    def test_allows_a_call_without_paths(self):
        result = run_hook(call(command="ls"))

        self.assertEqual(result, ALLOWED)

    def test_blocks_a_symlink_that_points_to_a_secret_file(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            secret = Path(folder) / ".env"
            secret.write_text("x")
            link = Path(folder) / "notes.txt"
            link.symlink_to(secret)

            result = run_hook(call(file_path=str(link)))

        self.assertEqual(result, BLOCKED)

    def test_fails_closed_on_bad_input(self):
        bad_inputs = ["garbage", "", "[]", '{"tool_input": null}', '{"tool_input": "x"}', "{}"]
        for text in bad_inputs:
            with self.subTest(stdin=text):
                result = run_hook(text)

                self.assertEqual(result, BLOCKED)


if __name__ == "__main__":
    unittest.main()
