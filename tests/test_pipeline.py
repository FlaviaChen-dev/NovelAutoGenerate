"""pipeline 测试：大纲降温重试、单章扩写、主流程衔接与单章失败重试（无真实网络）。"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from novelautogenerate import pipeline as pipeline_module
from novelautogenerate import prompts
from novelautogenerate.llm_client import LLMCallError, LLMClient
from novelautogenerate.pipeline import (
    ENDING_SNIPPET_LENGTH,
    OUTLINE_RETRY_TEMPERATURE,
    ChapterFailure,
    ChapterWriteError,
    OutlineGenerationError,
    PipelineResult,
    ending_snippet,
    expand_chapter,
    generate_novel,
    generate_outline,
)
from novelautogenerate.schema import NovelOutline

DOCX_AVAILABLE = importlib.util.find_spec("docx") is not None

THEME = "记忆与身份的代价"
OUTLINE_DATA = {
    "title": "雾港纪事",
    "theme": THEME,
    "summary": "一名档案员发现城市的历史被系统性篡改。",
    "chapters": [
        {"index": 1, "title": "第1章 潮声", "outline": "主角登场，发现异常档案。", "clues": []},
        {
            "index": 2,
            "title": "第2章 旧港",
            "outline": "追踪线索，与灯塔看守人交锋。",
            "clues": ["灯塔看守人的口供"],
        },
        {"index": 3, "title": "第3章 雾散", "outline": "真相揭开。", "clues": []},
    ],
}
OUTLINE_TEXT = json.dumps(OUTLINE_DATA, ensure_ascii=False)


def make_outline() -> NovelOutline:
    return NovelOutline.model_validate(OUTLINE_DATA)


class ScriptedClient(LLMClient):
    """脚本化响应替代真实网络：_send 按序返回文本或抛异常，记录消息与当时的温度。"""

    def __init__(self, responses, **kwargs) -> None:
        kwargs.setdefault("api_key", "test-key")
        kwargs.setdefault("model", "test-model")
        kwargs.setdefault("temperature", 0.7)
        kwargs.setdefault("sleep", lambda _: None)
        super().__init__(**kwargs)
        self.responses = list(responses)
        self.received: list[tuple[list[dict[str, str]], float | None]] = []

    def _send(self, messages, *, response_format=None):
        self.received.append((messages, self.temperature))
        if not self.responses:
            raise AssertionError("脚本化响应已用尽")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def temperatures(self) -> list[float | None]:
        return [temperature for _, temperature in self.received]


class GenerateOutlineTestCase(unittest.TestCase):
    def test_returns_validated_outline_and_sends_prompts(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT])
        outline = generate_outline(client, THEME, 3)

        self.assertEqual(outline.title, "雾港纪事")
        self.assertEqual([chapter.index for chapter in outline.chapters], [1, 2, 3])
        messages, temperature = client.received[0]
        self.assertEqual(messages[0], {"role": "system", "content": prompts.OUTLINE_SYSTEM})
        self.assertEqual(messages[1]["content"], prompts.outline_user(THEME, 3))
        self.assertEqual(temperature, 0.7)

    def test_invalid_outline_retries_once_with_lower_temperature(self) -> None:
        invalid = {**OUTLINE_DATA, "chapters": [{"index": 2, "title": "b"}, {"index": 1, "title": "a"}]}
        client = ScriptedClient(
            [json.dumps(invalid, ensure_ascii=False), OUTLINE_TEXT]
        )
        with contextlib.redirect_stdout(io.StringIO()) as output:
            outline = generate_outline(client, THEME, 3)

        self.assertEqual(outline.title, "雾港纪事")
        self.assertEqual(client.temperatures, [0.7, OUTLINE_RETRY_TEMPERATURE])
        self.assertEqual(client.received[0][0], client.received[1][0])
        self.assertEqual(client.temperature, 0.7)
        self.assertIn("降温后重试一次", output.getvalue())

    def test_two_invalid_outlines_raise_outline_generation_error(self) -> None:
        bad = json.dumps(
            {"title": "t", "theme": "t", "summary": "s", "chapters": [{"index": 0, "title": "a"}]},
            ensure_ascii=False,
        )
        client = ScriptedClient([bad, bad])
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(OutlineGenerationError) as ctx,
        ):
            generate_outline(client, THEME, 1)

        self.assertIsInstance(ctx.exception.__cause__, ValidationError)
        self.assertEqual(client.temperatures, [0.7, OUTLINE_RETRY_TEMPERATURE])
        self.assertEqual(client.temperature, 0.7)

    def test_retry_call_error_propagates_and_restores_temperature(self) -> None:
        bad = json.dumps(
            {"title": "t", "theme": "t", "summary": "s", "chapters": [{"index": 0, "title": "a"}]},
            ensure_ascii=False,
        )
        client = ScriptedClient([bad, LLMCallError("重试时网络失败")])
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(LLMCallError),
        ):
            generate_outline(client, THEME, 1)

        self.assertEqual(client.temperatures, [0.7, OUTLINE_RETRY_TEMPERATURE])
        self.assertEqual(client.temperature, 0.7)

    def test_first_call_error_is_not_retried(self) -> None:
        client = ScriptedClient([LLMCallError("首次网络失败")])
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            self.assertRaises(LLMCallError),
        ):
            generate_outline(client, THEME, 3)

        self.assertEqual(client.temperatures, [0.7])
        self.assertEqual(client.temperature, 0.7)
        self.assertNotIn("降温后重试一次", output.getvalue())

    def test_json_parse_error_also_triggers_lower_temperature_retry(self) -> None:
        # chat_json 解析失败会自修复一次（再发一次），两次都失败才轮到 pipeline 降温重试
        client = ScriptedClient(["不是 JSON", "也不是 JSON", OUTLINE_TEXT])
        with contextlib.redirect_stdout(io.StringIO()):
            outline = generate_outline(client, THEME, 3)

        self.assertEqual(outline.title, "雾港纪事")
        self.assertEqual(client.temperatures, [0.7, 0.7, OUTLINE_RETRY_TEMPERATURE])


class ExpandChapterTestCase(unittest.TestCase):
    def test_sends_book_summary_outline_and_prev_ending(self) -> None:
        novel = make_outline()
        chapter = novel.chapters[1]
        client = ScriptedClient(["  灯塔在雾里明灭。  "])

        written = expand_chapter(client, novel, chapter, "上一章的结尾。")

        self.assertEqual(written.content, "灯塔在雾里明灭。")
        self.assertEqual(written.title, chapter.title)
        self.assertEqual(written.outline, chapter.outline)
        self.assertEqual(written.clues, chapter.clues)
        self.assertEqual(chapter.content, "")
        messages, _ = client.received[0]
        self.assertEqual(messages[0], {"role": "system", "content": prompts.CHAPTER_SYSTEM})
        expected_user = prompts.chapter_user(
            novel.title,
            novel.summary,
            chapter.title,
            chapter.outline,
            chapter.clues,
            "上一章的结尾。",
        )
        self.assertEqual(messages[1]["content"], expected_user)
        for part in (novel.title, novel.summary, chapter.outline, "上一章的结尾。"):
            self.assertIn(part, messages[1]["content"])

    def test_first_chapter_without_prev_ending(self) -> None:
        novel = make_outline()
        client = ScriptedClient(["开篇正文。"])
        expand_chapter(client, novel, novel.chapters[0])
        user_content = client.received[0][0][1]["content"]
        self.assertNotIn("【上一章结尾】", user_content)

    def test_blank_response_raises_chapter_write_error(self) -> None:
        novel = make_outline()
        client = ScriptedClient(["  \n\t "])
        with self.assertRaises(ChapterWriteError):
            expand_chapter(client, novel, novel.chapters[0])


class EndingSnippetTestCase(unittest.TestCase):
    def test_short_text_is_stripped(self) -> None:
        self.assertEqual(ending_snippet("  结尾最后一句。 \n"), "结尾最后一句。")

    def test_long_text_truncated_to_tail(self) -> None:
        content = "开头" + "正" * 20 + "结尾"
        self.assertEqual(ending_snippet(content, max_chars=6), "正正正正结尾")

    def test_default_length_limit(self) -> None:
        content = "甲" * (ENDING_SNIPPET_LENGTH + 50)
        self.assertEqual(ending_snippet(content), content[-ENDING_SNIPPET_LENGTH:])

    def test_non_positive_limit_returns_empty(self) -> None:
        self.assertEqual(ending_snippet("正文", max_chars=0), "")


class GenerateNovelTestCase(unittest.TestCase):
    def test_full_run_writes_all_chapters_and_exports(self) -> None:
        client = ScriptedClient(
            [OUTLINE_TEXT, "第一章正文。结尾一。", "第二章正文。结尾二。", "第三章正文。"]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

            self.assertEqual(result.failures, ())
            self.assertTrue(result.is_complete)
            self.assertEqual(
                [chapter.content for chapter in result.outline.chapters],
                ["第一章正文。结尾一。", "第二章正文。结尾二。", "第三章正文。"],
            )
            self.assertEqual(result.markdown_path, Path(tmp) / "雾港纪事.md")
            self.assertTrue(result.markdown_path.is_file())
            if DOCX_AVAILABLE:
                self.assertEqual(result.docx_path, Path(tmp) / "雾港纪事.docx")
                self.assertTrue(result.docx_path.is_file())
            else:
                self.assertIsNone(result.docx_path)

        # 上一章结尾被带进下一章的用户消息，第一节没有【上一章结尾】
        self.assertNotIn("【上一章结尾】", client.received[1][0][1]["content"])
        self.assertIn("第一章正文。结尾一。", client.received[2][0][1]["content"])
        self.assertIn("第二章正文。结尾二。", client.received[3][0][1]["content"])
        progress = output.getvalue()
        for keyword in ("开始规划大纲", "大纲完成", "[1/3] 正在扩写", "[3/3] 完成", "Markdown 已导出"):
            self.assertIn(keyword, progress)

    def test_full_run_writes_chapter_contents_into_exported_files(self) -> None:
        bodies = ("第一章正文：雾起。", "第二章正文：灯灭。", "第三章正文：潮落。")
        client = ScriptedClient([OUTLINE_TEXT, *bodies])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

            self.assertEqual(result.failures, ())
            self.assertIsNotNone(result.markdown_path)
            markdown_text = result.markdown_path.read_text(encoding="utf-8")
            self.assertIn("# 雾港纪事", markdown_text)
            self.assertIn("## 梗概", markdown_text)
            for chapter, body in zip(result.outline.chapters, bodies, strict=True):
                self.assertEqual(chapter.content, body)
                self.assertIn(f"## {chapter.title}", markdown_text)
                self.assertIn(body, markdown_text)
            positions = [markdown_text.index(body) for body in bodies]
            self.assertEqual(positions, sorted(positions))

            if DOCX_AVAILABLE:
                from docx import Document

                self.assertIsNotNone(result.docx_path)
                document = Document(str(result.docx_path))
                paragraphs = [paragraph.text for paragraph in document.paragraphs]
                headings = [
                    paragraph.text
                    for paragraph in document.paragraphs
                    if paragraph.style.name == "Heading 1"
                ]
                for body, chapter in zip(bodies, result.outline.chapters, strict=True):
                    self.assertIn(body, paragraphs)
                    self.assertIn(chapter.title, headings)
            else:
                self.assertIsNone(result.docx_path)

    def test_long_chapter_ending_is_truncated_when_passed_to_next_chapter(self) -> None:
        long_body = "开头标记" + "甲" * 400 + "结尾标记"
        client = ScriptedClient([OUTLINE_TEXT, long_body, "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

        self.assertEqual(result.outline.chapters[0].content, long_body)
        next_user_content = client.received[2][0][1]["content"]
        self.assertIn(ending_snippet(long_body), next_user_content)
        self.assertEqual(len(ending_snippet(long_body)), ENDING_SNIPPET_LENGTH)
        self.assertIn("结尾标记", next_user_content)
        self.assertNotIn("开头标记", next_user_content)

    def test_chapter_failure_retries_once_then_succeeds(self) -> None:
        client = ScriptedClient(
            [OUTLINE_TEXT, "第一章正文。", LLMCallError("网络炸了"), "第二章正文。", "第三章正文。"]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

            self.assertEqual(result.failures, ())
            self.assertTrue(result.is_complete)
            self.assertEqual(result.outline.chapters[1].content, "第二章正文。")
            self.assertTrue(result.markdown_path and result.markdown_path.is_file())

        retry_requests = [client.received[2][0], client.received[3][0]]
        self.assertEqual(retry_requests[0], retry_requests[1])
        self.assertIn("写作失败，重试一次", output.getvalue())

    def test_blank_chapter_content_retries_then_succeeds(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "   ", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

        self.assertEqual(result.failures, ())
        self.assertEqual(result.outline.chapters[1].content, "第二章正文。")

    def test_chapter_failure_twice_is_recorded_and_export_skipped(self) -> None:
        client = ScriptedClient(
            [
                OUTLINE_TEXT,
                "第一章正文。",
                LLMCallError("第一次炸了"),
                LLMCallError("第二次也炸了"),
                "第三章正文。",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

            self.assertFalse(result.is_complete)
            self.assertEqual(len(result.failures), 1)
            failure = result.failures[0]
            self.assertEqual(failure.index, 2)
            self.assertEqual(failure.title, "第2章 旧港")
            self.assertIn("第二次也炸了", failure.reason)
            self.assertEqual(result.outline.chapters[1].content, "")
            self.assertEqual(result.outline.chapters[2].content, "第三章正文。")
            self.assertIsNone(result.markdown_path)
            self.assertIsNone(result.docx_path)
            self.assertEqual(list(Path(tmp).iterdir()), [])

        progress = output.getvalue()
        self.assertIn("重试仍失败", progress)
        self.assertIn("已跳过导出", progress)
        self.assertIn("第 2 章", progress)

    def test_failed_chapter_keeps_prev_ending_for_next_chapter(self) -> None:
        client = ScriptedClient(
            [
                OUTLINE_TEXT,
                "第一章正文。结尾一。",
                LLMCallError("炸了"),
                LLMCallError("又炸了"),
                "第三章正文。",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

        self.assertEqual(len(result.failures), 1)
        # 第 3 章仍收到第 1 章的结尾片段（失败章不覆盖 prev_ending）
        self.assertIn("第一章正文。结尾一。", client.received[4][0][1]["content"])

    def test_outline_failure_stops_before_writing_and_export(self) -> None:
        bad = json.dumps(
            {"title": "t", "theme": "t", "summary": "s", "chapters": [{"index": 0, "title": "a"}]},
            ensure_ascii=False,
        )
        client = ScriptedClient([bad, bad])
        with tempfile.TemporaryDirectory() as tmp:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(OutlineGenerationError),
            ):
                generate_novel(THEME, 1, client=client, output_dir=tmp)

            self.assertEqual(len(client.received), 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_formats_are_deduplicated_and_exported_in_fixed_order(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        calls: list[str] = []

        def fake_markdown(novel, output_dir):
            calls.append("markdown")
            return Path(output_dir) / "雾港纪事.md"

        def fake_docx(novel, output_dir):
            calls.append("docx")
            return Path(output_dir) / "雾港纪事.docx"

        with tempfile.TemporaryDirectory() as tmp:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(
                    pipeline_module, "export_markdown", side_effect=fake_markdown
                ),
                mock.patch.object(pipeline_module, "export_docx", side_effect=fake_docx),
            ):
                result = generate_novel(
                    THEME,
                    3,
                    client=client,
                    output_dir=tmp,
                    formats=("docx", "markdown", "docx"),
                )

            self.assertEqual(calls, ["markdown", "docx"])
            self.assertEqual(result.markdown_path, Path(tmp) / "雾港纪事.md")
            self.assertEqual(result.docx_path, Path(tmp) / "雾港纪事.docx")

    def test_client_none_builds_default_client_from_env(self) -> None:
        scripted = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(
                pipeline_module, "LLMClient", return_value=scripted
            ) as client_cls,
            # 写作侧本地模型开关交给本用例控制，避免受开发机环境变量影响
            mock.patch.object(pipeline_module, "build_writer_client_from_env", return_value=None),
        ):
            result = generate_novel(THEME, 3, output_dir=tmp, formats=("markdown",))

        client_cls.assert_called_once_with()
        self.assertTrue(result.is_complete)
        self.assertEqual(result.outline.chapters[0].content, "第一章正文。")

    def test_chapters_written_back_by_index_not_position(self) -> None:
        outline_data = {
            **OUTLINE_DATA,
            "chapters": [
                {**OUTLINE_DATA["chapters"][0], "index": 2, "title": "第2章 潮声"},
                {**OUTLINE_DATA["chapters"][1], "index": 5, "title": "第5章 旧港"},
                {**OUTLINE_DATA["chapters"][2], "index": 8, "title": "第8章 雾散"},
            ],
        }
        client = ScriptedClient(
            [
                json.dumps(outline_data, ensure_ascii=False),
                "正文二。",
                "正文五。",
                "正文八。",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = generate_novel(
                THEME, 3, client=client, output_dir=tmp, formats=("markdown",)
            )

        self.assertEqual([chapter.index for chapter in result.outline.chapters], [2, 5, 8])
        self.assertEqual(
            [chapter.content for chapter in result.outline.chapters],
            ["正文二。", "正文五。", "正文八。"],
        )

    def test_missing_docx_skips_word_and_still_exports_markdown(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(sys.modules, {"docx": None}),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                result = generate_novel(THEME, 3, client=client, output_dir=tmp)
            self.assertTrue(result.markdown_path and result.markdown_path.is_file())
            self.assertIsNone(result.docx_path)
        self.assertIn("跳过 Word 导出", output.getvalue())

    def test_markdown_only_format_skips_docx(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(
                THEME, 3, client=client, output_dir=tmp, formats=("markdown",)
            )

            self.assertEqual(result.markdown_path, Path(tmp) / "雾港纪事.md")
            self.assertTrue(result.markdown_path.is_file())
            self.assertIsNone(result.docx_path)
            self.assertFalse((Path(tmp) / "雾港纪事.docx").exists())
        self.assertNotIn("Word", output.getvalue())

    def test_docx_only_format_skips_markdown(self) -> None:
        if not DOCX_AVAILABLE:
            self.skipTest("未安装 python-docx")
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp, formats=["docx"])

            self.assertIsNone(result.markdown_path)
            self.assertFalse((Path(tmp) / "雾港纪事.md").exists())
            self.assertEqual(result.docx_path, Path(tmp) / "雾港纪事.docx")
            self.assertTrue(result.docx_path.is_file())

    def test_invalid_formats_rejected_before_generating(self) -> None:
        for formats in (("pdf",), (), "markdown"):
            with self.subTest(formats=formats), self.assertRaises(ValueError):
                generate_novel(THEME, 1, client=ScriptedClient([]), formats=formats)

    def test_non_positive_chapter_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_novel(THEME, 0, client=ScriptedClient([]))


class PipelineResultTestCase(unittest.TestCase):
    def test_is_complete_requires_all_chapters_written(self) -> None:
        result = PipelineResult(outline=make_outline())
        self.assertFalse(result.is_complete)

    def test_is_complete_false_when_failures_recorded(self) -> None:
        outline = make_outline()
        chapters = [
            chapter.model_copy(update={"content": f"第{chapter.index}章正文。"})
            for chapter in outline.chapters
        ]
        written = outline.model_copy(update={"chapters": chapters})

        self.assertTrue(PipelineResult(outline=written).is_complete)
        result = PipelineResult(
            outline=written,
            failures=(ChapterFailure(1, "第1章 潮声", "炸了"),),
        )
        self.assertFalse(result.is_complete)


class WriterClientTestCase(unittest.TestCase):
    """规划与写作分用两个客户端：大纲走规划客户端，逐章正文走写作客户端。"""

    def test_writer_client_writes_chapters_while_planner_gets_outline(self) -> None:
        planner = ScriptedClient([OUTLINE_TEXT])
        writer = ScriptedClient(["第一章正文。", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(
                THEME, 3, client=planner, writer_client=writer, output_dir=tmp
            )

        self.assertTrue(result.is_complete)
        # 规划客户端只收到大纲请求，写作客户端只收到逐章请求
        self.assertEqual(len(planner.received), 1)
        self.assertEqual(len(writer.received), 3)
        self.assertEqual(
            [chapter.content for chapter in result.outline.chapters],
            ["第一章正文。", "第二章正文。", "第三章正文。"],
        )
        progress = output.getvalue()
        self.assertIn("规划模型：test-model", progress)
        self.assertIn("写作模型：test-model（与规划不同）", progress)

    def test_writer_client_absent_reuses_injected_client(self) -> None:
        client = ScriptedClient([OUTLINE_TEXT, "第一章正文。", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(THEME, 3, client=client, output_dir=tmp)

        self.assertTrue(result.is_complete)
        # 只传 client 时写作复用同一个客户端：1 次大纲 + 3 次正文
        self.assertEqual(len(client.received), 4)
        self.assertIn("写作模型：test-model（与规划相同）", output.getvalue())

    def test_env_writer_client_used_when_no_client_injected(self) -> None:
        planner = ScriptedClient([OUTLINE_TEXT])
        writer = ScriptedClient(["第一章正文。", "第二章正文。", "第三章正文。"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
            mock.patch.object(pipeline_module, "LLMClient", return_value=planner),
            mock.patch.object(
                pipeline_module, "build_writer_client_from_env", return_value=writer
            ) as builder,
        ):
            result = generate_novel(THEME, 3, output_dir=tmp, formats=("markdown",))

        builder.assert_called_once_with()
        self.assertTrue(result.is_complete)
        self.assertEqual(len(planner.received), 1)
        self.assertEqual(len(writer.received), 3)
        self.assertIn("（与规划不同）", output.getvalue())

    def test_writer_failure_retried_once_then_recorded(self) -> None:
        planner = ScriptedClient([OUTLINE_TEXT])
        writer = ScriptedClient(
            [
                "第一章正文。",
                LLMCallError("本地模型挂了"),
                LLMCallError("本地模型挂了"),
                "第三章正文。",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            result = generate_novel(
                THEME, 3, client=planner, writer_client=writer, output_dir=tmp
            )

        self.assertEqual([failure.index for failure in result.failures], [2])
        self.assertEqual(
            [chapter.content for chapter in result.outline.chapters],
            ["第一章正文。", "", "第三章正文。"],
        )
        # 第 2 章失败两次（首次 + pipeline 重试一次），其余章节各一次
        self.assertEqual(len(writer.received), 4)
        self.assertEqual(len(planner.received), 1)
        self.assertIn("重试仍失败", output.getvalue())


if __name__ == "__main__":
    unittest.main()
