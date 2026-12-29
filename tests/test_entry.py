"""entry 测试：输入校验与一句人话报错（不开界面、不联网）。"""

from __future__ import annotations

import unittest

from novelautogenerate.entry import (
    MAX_CHAPTER_COUNT,
    GenerationRequest,
    InputError,
    brief,
    build_request,
    describe_error,
)
from novelautogenerate.exporter import ExportDependencyError, ExportError
from novelautogenerate.llm_client import LLMConfigError, LLMCallError
from novelautogenerate.pipeline import ChapterWriteError, OutlineGenerationError

THEME = "记忆与身份的代价"


class BuildRequestTestCase(unittest.TestCase):
    def test_valid_input_is_cleaned_and_mapped(self) -> None:
        request = build_request(f"  {THEME}  ", " 5 ", "docx", "out/books")

        self.assertEqual(
            request,
            GenerationRequest(theme=THEME, chapters=5, formats=("docx",), output_dir="out/books"),
        )

    def test_theme_whitespace_collapsed_to_single_line(self) -> None:
        request = build_request("记忆\n  与\t身份的代价", 3)

        self.assertEqual(request.theme, "记忆 与 身份的代价")

    def test_format_choices(self) -> None:
        self.assertEqual(build_request(THEME, 3, "markdown").formats, ("markdown",))
        self.assertEqual(build_request(THEME, 3, "docx").formats, ("docx",))
        self.assertEqual(build_request(THEME, 3, "both").formats, ("markdown", "docx"))

    def test_format_choice_case_insensitive_and_default_both(self) -> None:
        self.assertEqual(build_request(THEME, 3, " BOTH ").formats, ("markdown", "docx"))
        self.assertEqual(build_request(THEME, 3).formats, ("markdown", "docx"))

    def test_blank_output_dir_falls_back_to_default(self) -> None:
        self.assertEqual(build_request(THEME, 3, "both", "").output_dir, "output")
        self.assertEqual(build_request(THEME, 3, "both", "   ").output_dir, "output")
        self.assertEqual(build_request(THEME, 3, "both", None).output_dir, "output")

    def test_missing_theme_rejected(self) -> None:
        for theme in ("", "   ", None):
            with self.subTest(theme=theme), self.assertRaises(InputError) as ctx:
                build_request(theme, 3)
            self.assertIn("主题", str(ctx.exception))

    def test_non_integer_chapters_rejected(self) -> None:
        with self.assertRaises(InputError) as ctx:
            build_request(THEME, "三")

        self.assertIn("整数", str(ctx.exception))

    def test_missing_chapters_rejected(self) -> None:
        for chapters in ("", "  ", None):
            with self.subTest(chapters=chapters), self.assertRaises(InputError) as ctx:
                build_request(THEME, chapters)
            self.assertIn("章节数", str(ctx.exception))

    def test_chapter_count_bounds(self) -> None:
        with self.assertRaises(InputError) as ctx:
            build_request(THEME, 0)
        self.assertIn("至少为 1", str(ctx.exception))

        with self.assertRaises(InputError) as ctx:
            build_request(THEME, MAX_CHAPTER_COUNT + 1)
        self.assertIn("最多", str(ctx.exception))

        self.assertEqual(build_request(THEME, MAX_CHAPTER_COUNT).chapters, MAX_CHAPTER_COUNT)

    def test_unknown_format_rejected(self) -> None:
        with self.assertRaises(InputError) as ctx:
            build_request(THEME, 3, "pdf")

        self.assertIn("不支持的导出格式", str(ctx.exception))


class DescribeErrorTestCase(unittest.TestCase):
    def test_input_error_message_passes_through(self) -> None:
        self.assertEqual(describe_error(InputError("请填写小说主题")), "请填写小说主题")

    def test_value_error_message_passes_through(self) -> None:
        self.assertEqual(describe_error(ValueError("章节数至少为 1")), "章节数至少为 1")

    def test_llm_config_error_mentions_env_vars(self) -> None:
        message = describe_error(
            LLMConfigError("缺少 LLM API key：请传入 api_key 或设置环境变量 LLM_API_KEY")
        )

        self.assertIn("还没有配置好模型接口", message)
        self.assertIn("LLM_API_KEY", message)
        self.assertIn("LLM_MODEL", message)

    def test_llm_call_error_is_human_readable(self) -> None:
        message = describe_error(LLMCallError("LLM 调用失败：连接超时"))

        self.assertIn("调用模型失败", message)
        self.assertIn("连接超时", message)

    def test_outline_generation_error_is_human_readable(self) -> None:
        message = describe_error(OutlineGenerationError("大纲两次都不合法：章节的 index 必须唯一"))

        self.assertIn("大纲", message)
        self.assertIn("换个主题", message)

    def test_chapter_write_error_falls_under_pipeline_error(self) -> None:
        message = describe_error(ChapterWriteError("第 2 章模型返回了空正文"))

        self.assertIn("生成失败", message)
        self.assertIn("第 2 章", message)

    def test_export_dependency_error_mentions_python_docx(self) -> None:
        message = describe_error(
            ExportDependencyError("未安装 python-docx，请先执行 `uv sync --extra docx`")
        )

        self.assertIn("python-docx", message)

    def test_export_error_is_human_readable(self) -> None:
        message = describe_error(ExportError("以下章节尚未写完，无法导出：第 2 章"))

        self.assertIn("导出失败", message)
        self.assertIn("第 2 章", message)

    def test_os_error_mentions_output_dir(self) -> None:
        message = describe_error(PermissionError("拒绝访问。"))

        self.assertIn("输出目录", message)

    def test_keyboard_interrupt(self) -> None:
        self.assertEqual(describe_error(KeyboardInterrupt()), "已取消生成")

    def test_unknown_error_keeps_type_name_and_flattens_lines(self) -> None:
        message = describe_error(RuntimeError("第一行\n第二行\n" + "长" * 500))

        self.assertIn("RuntimeError", message)
        self.assertNotIn("\n", message)
        self.assertTrue(message.endswith("…"))

    def test_messages_never_contain_traceback(self) -> None:
        for exc in (
            InputError("x"),
            LLMConfigError("x"),
            LLMCallError("x"),
            OutlineGenerationError("x"),
            ExportDependencyError("x"),
            ExportError("x"),
            OSError("x"),
            RuntimeError("x"),
        ):
            with self.subTest(exc=type(exc).__name__):
                self.assertNotIn("Traceback", describe_error(exc))


class BriefTestCase(unittest.TestCase):
    def test_collapses_whitespace(self) -> None:
        self.assertEqual(brief("  第一行\n  第二行\t结束 "), "第一行 第二行 结束")

    def test_truncates_with_ellipsis(self) -> None:
        result = brief("长" * 30, limit=10)

        self.assertEqual(result, "长" * 10 + "…")

    def test_short_text_unchanged(self) -> None:
        self.assertEqual(brief("短消息"), "短消息")


if __name__ == "__main__":
    unittest.main()
