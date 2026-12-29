"""包公开 API 与入口冒烟测试（不调用模型、不打开窗口）。"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import novelautogenerate
from novelautogenerate import exporter, pipeline, schema

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PublicApiTestCase(unittest.TestCase):
    def test_dunder_all_resolves_to_expected_objects(self) -> None:
        expected = {
            "Chapter": schema.Chapter,
            "ChapterFailure": pipeline.ChapterFailure,
            "ExportDependencyError": exporter.ExportDependencyError,
            "ExportError": exporter.ExportError,
            "NovelOutline": schema.NovelOutline,
            "PipelineError": pipeline.PipelineError,
            "PipelineResult": pipeline.PipelineResult,
            "SUPPORTED_FORMATS": pipeline.SUPPORTED_FORMATS,
            "expand_chapter": pipeline.expand_chapter,
            "export_docx": exporter.export_docx,
            "export_markdown": exporter.export_markdown,
            "generate_novel": pipeline.generate_novel,
            "generate_outline": pipeline.generate_outline,
        }

        self.assertEqual(set(novelautogenerate.__all__), set(expected))
        for name, obj in expected.items():
            with self.subTest(name=name):
                self.assertIs(getattr(novelautogenerate, name), obj)


class EntrypointSmokeTestCase(unittest.TestCase):
    def _run_help(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *args, "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_python_dash_m_prints_help(self) -> None:
        result = self._run_help("-m", "novelautogenerate")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--gui", result.stdout)

    def test_main_py_prints_help(self) -> None:
        result = self._run_help("main.py")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--gui", result.stdout)


if __name__ == "__main__":
    unittest.main()
