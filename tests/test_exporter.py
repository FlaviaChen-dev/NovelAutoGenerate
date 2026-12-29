"""exporter 测试：Markdown / Word 导出、目录自动创建、未写完拦截与 python-docx 延迟导入。"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from novelautogenerate.exporter import (
    DEFAULT_OUTPUT_DIR,
    ExportDependencyError,
    ExportError,
    export_docx,
    export_markdown,
    render_markdown,
)
from novelautogenerate.schema import Chapter, NovelOutline

DOCX_AVAILABLE = importlib.util.find_spec("docx") is not None


def make_written_novel(title: str = "雾港纪事") -> NovelOutline:
    """各章正文已填好的小说。"""
    return NovelOutline(
        title=title,
        theme="记忆与身份的代价",
        summary="一名档案员发现城市的历史被系统性篡改。",
        chapters=[
            Chapter(
                index=1,
                title="潮声",
                content="雨落在档案库的铁皮屋顶上。\n\n他翻开了第一本档案。",
            ),
            Chapter(index=2, title="旧港", content="灯塔在雾里明灭。"),
        ],
    )


def make_unwritten_novel() -> NovelOutline:
    """第 1 章已写、第 2 章未写的小说。"""
    return NovelOutline(
        title="雾港纪事",
        theme="记忆与身份的代价",
        summary="一名档案员发现城市的历史被系统性篡改。",
        chapters=[
            Chapter(index=1, title="潮声", content="雨落在档案库的铁皮屋顶上。"),
            Chapter(index=2, title="旧港"),
        ],
    )


class MarkdownExportTestCase(unittest.TestCase):
    def test_default_output_dir_is_output(self) -> None:
        self.assertEqual(DEFAULT_OUTPUT_DIR, Path("output"))

    def test_render_markdown_structure(self) -> None:
        expected = (
            "# 雾港纪事\n\n"
            "## 梗概\n\n"
            "一名档案员发现城市的历史被系统性篡改。\n\n"
            "## 潮声\n\n"
            "雨落在档案库的铁皮屋顶上。\n\n他翻开了第一本档案。\n\n"
            "## 旧港\n\n"
            "灯塔在雾里明灭。\n"
        )
        self.assertEqual(render_markdown(make_written_novel()), expected)

    def test_export_markdown_creates_missing_output_dir(self) -> None:
        novel = make_written_novel()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "nested" / "output"
            self.assertFalse(output_dir.exists())

            path = export_markdown(novel, output_dir)

            self.assertEqual(path, output_dir / "雾港纪事.md")
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"), render_markdown(novel))

    def test_export_markdown_sanitizes_filename(self) -> None:
        novel = make_written_novel(title="雾港:纪事/上*?")
        with tempfile.TemporaryDirectory() as tmp:
            path = export_markdown(novel, tmp)

            self.assertEqual(path.name, "雾港_纪事_上__.md")
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8").splitlines()[0], "# 雾港:纪事/上*?")

    def test_render_markdown_strips_field_whitespace(self) -> None:
        novel = NovelOutline(
            title="  雾港纪事  ",
            theme="t",
            summary="  城市的历史被篡改。  ",
            chapters=[
                Chapter(index=1, title="  潮声  ", content="  第一段。\n\n第二段。  "),
            ],
        )
        expected = (
            "# 雾港纪事\n\n"
            "## 梗概\n\n"
            "城市的历史被篡改。\n\n"
            "## 潮声\n\n"
            "第一段。\n\n第二段。\n"
        )
        self.assertEqual(render_markdown(novel), expected)

    def test_export_markdown_falls_back_to_novel_filename_when_title_unusable(self) -> None:
        for title in ("...", " . "):
            with self.subTest(title=title), tempfile.TemporaryDirectory() as tmp:
                path = export_markdown(make_written_novel(title=title), tmp)

                self.assertEqual(path.name, "novel.md")
                self.assertTrue(path.is_file())

    def test_export_markdown_trims_leading_and_trailing_dots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = export_markdown(make_written_novel(title=" ..雾港.. "), tmp)

            self.assertEqual(path.name, "雾港.md")
            self.assertTrue(path.is_file())


class ExportGuardTestCase(unittest.TestCase):
    def test_render_markdown_rejects_unwritten_chapters(self) -> None:
        with self.assertRaises(ExportError) as context:
            render_markdown(make_unwritten_novel())
        self.assertIn("2", str(context.exception))

    def test_export_markdown_rejects_unwritten_without_creating_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with self.assertRaises(ExportError):
                export_markdown(make_unwritten_novel(), output_dir)
            self.assertFalse(output_dir.exists())

    def test_export_docx_rejects_unwritten_without_creating_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with self.assertRaises(ExportError):
                export_docx(make_unwritten_novel(), output_dir)
            self.assertFalse(output_dir.exists())

    def test_render_markdown_rejects_blank_content_chapter(self) -> None:
        novel = NovelOutline(
            title="雾港纪事",
            theme="t",
            summary="s",
            chapters=[
                Chapter(index=1, title="潮声", content="正文。"),
                Chapter(index=2, title="旧港", content=" \n\t "),
            ],
        )
        with self.assertRaises(ExportError) as context:
            render_markdown(novel)
        self.assertIn("2", str(context.exception))

    def test_export_docx_requires_complete_before_importing_docx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with (
                mock.patch.dict(sys.modules, {"docx": None}),
                self.assertRaises(ExportError) as context,
            ):
                export_docx(make_unwritten_novel(), output_dir)
            self.assertNotIsInstance(context.exception, ExportDependencyError)
            self.assertIn("尚未写完", str(context.exception))
            self.assertFalse(output_dir.exists())


class LazyImportTestCase(unittest.TestCase):
    def test_importing_module_does_not_import_docx(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        code = "import sys; import novelautogenerate.exporter; print('docx' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")

    def test_markdown_export_works_without_docx(self) -> None:
        novel = make_written_novel()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"docx": None}):
                path = export_markdown(novel, tmp)
            self.assertTrue(path.is_file())

    def test_docx_export_without_docx_raises_dependency_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with (
                mock.patch.dict(sys.modules, {"docx": None}),
                self.assertRaises(ExportDependencyError) as context,
            ):
                export_docx(make_written_novel(), output_dir)
            self.assertIn("python-docx", str(context.exception))
            self.assertFalse(output_dir.exists())


@unittest.skipUnless(DOCX_AVAILABLE, "未安装 python-docx（uv sync --extra docx）")
class DocxExportTestCase(unittest.TestCase):
    def test_export_docx_layout_and_page_break(self) -> None:
        from docx import Document

        novel = make_written_novel()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "nested" / "output"
            path = export_docx(novel, output_dir)

            self.assertEqual(path, output_dir / "雾港纪事.docx")
            self.assertTrue(path.is_file())
            document = Document(str(path))
            paragraphs = document.paragraphs
            self.assertEqual(
                [paragraph.text for paragraph in paragraphs],
                [
                    "雾港纪事",
                    "梗概",
                    novel.summary,
                    "潮声",
                    "雨落在档案库的铁皮屋顶上。",
                    "他翻开了第一本档案。",
                    "旧港",
                    "灯塔在雾里明灭。",
                ],
            )
            self.assertEqual(paragraphs[0].style.name, "Title")
            headings = {
                paragraph.text: paragraph
                for paragraph in paragraphs
                if paragraph.text in {"潮声", "旧港"}
            }
            self.assertEqual(set(headings), {"潮声", "旧港"})
            for paragraph in headings.values():
                self.assertEqual(paragraph.style.name, "Heading 1")
                self.assertTrue(paragraph.paragraph_format.page_break_before)

    def test_export_docx_sanitizes_filename(self) -> None:
        from docx import Document

        novel = make_written_novel(title="雾港:纪事/上*?")
        with tempfile.TemporaryDirectory() as tmp:
            path = export_docx(novel, tmp)

            self.assertEqual(path.name, "雾港_纪事_上__.docx")
            self.assertTrue(path.is_file())
            self.assertEqual(Document(str(path)).paragraphs[0].text, "雾港:纪事/上*?")

    def test_export_docx_splits_multiline_summary_and_skips_blank_lines(self) -> None:
        from docx import Document

        novel = NovelOutline(
            title="雾港纪事",
            theme="t",
            summary="  梗概第一段。\n\n梗概第二段。  ",
            chapters=[
                Chapter(
                    index=1,
                    title="潮声",
                    content="  第一段。  \n\n\n  第二段。\n \n",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = export_docx(novel, tmp)

            document = Document(str(path))
            self.assertEqual(
                [paragraph.text for paragraph in document.paragraphs],
                [
                    "雾港纪事",
                    "梗概",
                    "梗概第一段。",
                    "梗概第二段。",
                    "潮声",
                    "第一段。",
                    "第二段。",
                ],
            )


if __name__ == "__main__":
    unittest.main()
