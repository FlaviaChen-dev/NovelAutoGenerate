""".env 自动加载测试：解析、查找与写入环境变量（全部用临时目录与独立 environ，不碰真实环境）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from novelautogenerate.env import (
    ENV_FILENAME,
    find_env_file,
    load_env_file,
    load_project_env,
    parse_env_file,
)


class ParseEnvFileTestCase(unittest.TestCase):
    def test_basic_pairs_comments_and_blank_lines(self) -> None:
        text = (
            "# 注释行\n"
            "\n"
            "LLM_API_KEY=sk-test\n"
            "LLM_MODEL = deepseek-flash \n"
            "LLM_BASE_URL=https://api.deepseek.com\n"
        )

        values = parse_env_file(text)

        self.assertEqual(
            values,
            {
                "LLM_API_KEY": "sk-test",
                "LLM_MODEL": "deepseek-flash",
                "LLM_BASE_URL": "https://api.deepseek.com",
            },
        )

    def test_export_prefix_is_supported(self) -> None:
        values = parse_env_file("export LLM_MODEL=deepseek-flash\n")

        self.assertEqual(values, {"LLM_MODEL": "deepseek-flash"})

    def test_quotes_are_removed_only_when_paired(self) -> None:
        text = "\n".join(['A="hello world"', "B='single'", 'C="unclosed', "D=''"])

        values = parse_env_file(text)

        self.assertEqual(
            values,
            {
                "A": "hello world",
                "B": "single",
                "C": '"unclosed',
                "D": "",
            },
        )

    def test_value_may_contain_equals_and_hash(self) -> None:
        values = parse_env_file("URL=https://example.com/v1?x=1#frag\nTOKEN=abc#def\n")

        self.assertEqual(
            values,
            {"URL": "https://example.com/v1?x=1#frag", "TOKEN": "abc#def"},
        )

    def test_empty_value_is_kept(self) -> None:
        self.assertEqual(parse_env_file("LLM_WRITER_ENABLED=\n"), {"LLM_WRITER_ENABLED": ""})

    def test_malformed_lines_are_ignored(self) -> None:
        text = "not a pair\n=value\n1ABC=x\nA B=x\nLLM_OK=1\n"

        self.assertEqual(parse_env_file(text), {"LLM_OK": "1"})


class FindEnvFileTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        (self.root / "pyproject.toml").write_text(
            '[project]\nname = "demo"\n', encoding="utf-8"
        )
        self.nested = self.root / "src" / "pkg"
        self.nested.mkdir(parents=True)

    def test_finds_env_upwards_from_nested_directory(self) -> None:
        env_path = self.root / ENV_FILENAME
        env_path.write_text("LLM_API_KEY=sk-test\n", encoding="utf-8")

        self.assertEqual(find_env_file(self.nested), env_path)

    def test_nearest_env_wins(self) -> None:
        (self.root / ENV_FILENAME).write_text("LLM_API_KEY=root\n", encoding="utf-8")
        near_env = self.root / "src" / ENV_FILENAME
        near_env.write_text("LLM_API_KEY=near\n", encoding="utf-8")

        self.assertEqual(find_env_file(self.nested), near_env)

    def test_returns_none_when_no_env_in_project(self) -> None:
        self.assertIsNone(find_env_file(self.nested))

    def test_stops_at_project_root(self) -> None:
        # 上层目录有 .env，但项目根（含 pyproject.toml）之下没有，不应越界取上层
        (self.root / ENV_FILENAME).write_text("LLM_API_KEY=outer\n", encoding="utf-8")
        project = self.root / "inner"
        (project / "sub").mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

        self.assertIsNone(find_env_file(project / "sub"))


class LoadEnvFileTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.env_path = self.root / ENV_FILENAME

    def test_missing_file_returns_empty(self) -> None:
        environ: dict[str, str] = {}

        self.assertEqual(load_env_file(self.env_path, environ=environ), {})
        self.assertEqual(environ, {})

    def test_directory_path_returns_empty(self) -> None:
        environ: dict[str, str] = {}

        self.assertEqual(load_env_file(self.root, environ=environ), {})
        self.assertEqual(environ, {})

    def test_values_are_written_into_environ(self) -> None:
        self.env_path.write_text(
            "LLM_API_KEY=sk-test\nLLM_MODEL=deepseek-flash\n", encoding="utf-8"
        )
        environ: dict[str, str] = {}

        applied = load_env_file(self.env_path, environ=environ)

        self.assertEqual(applied, {"LLM_API_KEY": "sk-test", "LLM_MODEL": "deepseek-flash"})
        self.assertEqual(environ, {"LLM_API_KEY": "sk-test", "LLM_MODEL": "deepseek-flash"})

    def test_existing_environment_wins_by_default(self) -> None:
        self.env_path.write_text(
            "LLM_API_KEY=from-file\nLLM_MODEL=from-file\n", encoding="utf-8"
        )
        environ = {"LLM_API_KEY": "from-shell"}

        applied = load_env_file(self.env_path, environ=environ)

        self.assertEqual(applied, {"LLM_MODEL": "from-file"})
        self.assertEqual(environ, {"LLM_API_KEY": "from-shell", "LLM_MODEL": "from-file"})

    def test_override_replaces_existing_values(self) -> None:
        self.env_path.write_text("LLM_API_KEY=from-file\n", encoding="utf-8")
        environ = {"LLM_API_KEY": "from-shell"}

        applied = load_env_file(self.env_path, environ=environ, override=True)

        self.assertEqual(applied, {"LLM_API_KEY": "from-file"})
        self.assertEqual(environ["LLM_API_KEY"], "from-file")

    def test_bom_is_tolerated(self) -> None:
        self.env_path.write_bytes("\ufeffLLM_MODEL=deepseek-flash\n".encode("utf-8"))
        environ: dict[str, str] = {}

        applied = load_env_file(self.env_path, environ=environ)

        self.assertEqual(applied, {"LLM_MODEL": "deepseek-flash"})


class LoadProjectEnvTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        (self.root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        self.nested = self.root / "src" / "pkg"
        self.nested.mkdir(parents=True)

    def test_loads_env_found_upwards(self) -> None:
        env_path = self.root / ENV_FILENAME
        env_path.write_text("LLM_API_KEY=sk-test\n", encoding="utf-8")
        environ: dict[str, str] = {}

        found = load_project_env(self.nested, environ=environ)

        self.assertEqual(found, env_path)
        self.assertEqual(environ, {"LLM_API_KEY": "sk-test"})

    def test_returns_none_and_keeps_environ_when_missing(self) -> None:
        environ = {"LLM_API_KEY": "from-shell"}

        self.assertIsNone(load_project_env(self.nested, environ=environ))
        self.assertEqual(environ, {"LLM_API_KEY": "from-shell"})

    def test_shell_value_takes_precedence(self) -> None:
        (self.root / ENV_FILENAME).write_text("LLM_API_KEY=from-file\n", encoding="utf-8")
        environ = {"LLM_API_KEY": "from-shell"}

        self.assertIsNotNone(load_project_env(self.nested, environ=environ))
        self.assertEqual(environ["LLM_API_KEY"], "from-shell")


if __name__ == "__main__":
    unittest.main()
