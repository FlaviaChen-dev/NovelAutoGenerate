"""cli 测试：参数映射、退出码与一句人话报错（mock 掉 generate_novel，不联网、不开窗口）。"""

from __future__ import annotations

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from novelautogenerate import cli
from novelautogenerate.llm_client import LLMConfigError, LLMCallError
from novelautogenerate.pipeline import ChapterFailure, OutlineGenerationError, PipelineResult
from novelautogenerate.schema import NovelOutline

THEME = "记忆与身份的代价"
OUTLINE_DATA = {
    "title": "雾港纪事",
    "theme": THEME,
    "summary": "一名档案员发现城市的历史被系统性篡改。",
    "chapters": [
        {"index": 1, "title": "第1章 潮声", "outline": "主角登场。", "clues": []},
        {"index": 2, "title": "第2章 旧港", "outline": "追踪线索。", "clues": []},
        {"index": 3, "title": "第3章 雾散", "outline": "真相揭开。", "clues": []},
    ],
}


def make_result(**kwargs) -> PipelineResult:
    outline = NovelOutline.model_validate(OUTLINE_DATA)
    return PipelineResult(outline=outline, **kwargs)


def run_cli(argv: list[str], *, result: PipelineResult | None = None, error: BaseException | None = None):
    """跑 cli.main，返回 (退出码, stdout, stderr)，并暴露 generate_novel 的 mock。"""
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(cli, "load_project_env"),
        mock.patch.object(cli, "generate_novel") as generate_mock,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        if error is not None:
            generate_mock.side_effect = error
        else:
            generate_mock.return_value = result if result is not None else make_result()
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue(), generate_mock


class MainArgumentTestCase(unittest.TestCase):
    def test_arguments_are_forwarded_to_pipeline(self) -> None:
        result = make_result(docx_path=Path("out/雾港纪事.docx"))

        code, stdout, stderr, generate_mock = run_cli(
            [THEME, "-n", "2", "-f", "docx", "-o", "out"], result=result
        )

        self.assertEqual(code, cli.EXIT_OK)
        generate_mock.assert_called_once_with(THEME, 2, output_dir="out", formats=("docx",))
        self.assertIn("完成：《雾港纪事》", stdout)
        self.assertIn("Word：", stdout)
        self.assertEqual(stderr, "")

    def test_defaults_are_three_chapters_both_formats_output_dir(self) -> None:
        result = make_result(
            markdown_path=Path("output/雾港纪事.md"), docx_path=Path("output/雾港纪事.docx")
        )

        code, _, _, generate_mock = run_cli([THEME], result=result)

        self.assertEqual(code, cli.EXIT_OK)
        generate_mock.assert_called_once_with(
            THEME, 3, output_dir="output", formats=("markdown", "docx")
        )

    def test_markdown_only_maps_to_markdown_format(self) -> None:
        result = make_result(markdown_path=Path("output/雾港纪事.md"))

        code, stdout, _, generate_mock = run_cli([THEME, "-f", "markdown"], result=result)

        self.assertEqual(code, cli.EXIT_OK)
        generate_mock.assert_called_once_with(
            THEME, 3, output_dir="output", formats=("markdown",)
        )
        self.assertIn("Markdown：", stdout)

    def test_unknown_format_is_rejected_by_argparse(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch.object(cli, "load_project_env"),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as ctx,
        ):
            cli.main([THEME, "-f", "pdf"])

        self.assertEqual(ctx.exception.code, cli.EXIT_USAGE)
        self.assertIn("pdf", stderr.getvalue())


class InputErrorTestCase(unittest.TestCase):
    def test_blank_theme_returns_usage_error_without_calling_pipeline(self) -> None:
        code, _, stderr, generate_mock = run_cli(["   "])

        self.assertEqual(code, cli.EXIT_USAGE)
        generate_mock.assert_not_called()
        self.assertIn("请填写小说主题", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_zero_chapters_returns_usage_error(self) -> None:
        code, _, stderr, generate_mock = run_cli([THEME, "-n", "0"])

        self.assertEqual(code, cli.EXIT_USAGE)
        generate_mock.assert_not_called()
        self.assertIn("章节数至少为 1", stderr)

    def test_non_integer_chapters_returns_usage_error(self) -> None:
        code, _, stderr, _ = run_cli([THEME, "-n", "三"])

        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("整数", stderr)


class PipelineErrorTestCase(unittest.TestCase):
    def test_config_error_gives_human_message(self) -> None:
        code, stdout, stderr, _ = run_cli(
            [THEME], error=LLMConfigError("缺少 LLM API key：请传入 api_key 或设置环境变量 LLM_API_KEY")
        )

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertEqual(stdout, "")
        self.assertIn("还没有配置好模型接口", stderr)
        self.assertIn("LLM_API_KEY", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_outline_error_gives_human_message(self) -> None:
        code, _, stderr, _ = run_cli([THEME], error=OutlineGenerationError("大纲两次都不合法：x"))

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("大纲", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_call_error_gives_human_message(self) -> None:
        code, _, stderr, _ = run_cli([THEME], error=LLMCallError("LLM 调用失败：连接超时"))

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("调用模型失败", stderr)

    def test_debug_flag_prints_traceback(self) -> None:
        code, _, stderr, _ = run_cli([THEME, "--debug"], error=LLMCallError("连接超时"))

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("Traceback", stderr)
        self.assertIn("错误：", stderr)

    def test_keyboard_interrupt_returns_cancelled_code(self) -> None:
        code, _, stderr, _ = run_cli([THEME], error=KeyboardInterrupt())

        self.assertEqual(code, cli.EXIT_CANCELLED)
        self.assertIn("已取消生成", stderr)


class ResultReportingTestCase(unittest.TestCase):
    def test_failed_chapters_return_failure_and_list_details(self) -> None:
        result = make_result(failures=(ChapterFailure(2, "第2章 旧港", "LLM 调用失败"),))

        code, _, stderr, _ = run_cli([THEME], result=result)

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("1 章没写成", stderr)
        self.assertIn("第 2 章", stderr)
        self.assertIn("第2章 旧港", stderr)
        self.assertIn("已跳过导出", stderr)

    def test_docx_only_without_docx_returns_failure(self) -> None:
        result = make_result()

        code, _, stderr, _ = run_cli([THEME, "-f", "docx"], result=result)

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("python-docx", stderr)
        self.assertIn("uv sync --extra docx", stderr)

    def test_both_without_docx_returns_ok_with_hint(self) -> None:
        result = make_result(markdown_path=Path("output/雾港纪事.md"))

        code, stdout, stderr, _ = run_cli([THEME], result=result)

        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("Markdown：", stdout)
        self.assertIn("提示：", stderr)
        self.assertIn("python-docx", stderr)


class RunGuiTestCase(unittest.TestCase):
    def test_missing_gui_dependency_returns_failure(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"novelautogenerate.gui": None}),
            contextlib.redirect_stderr(stderr),
        ):
            code = cli._run_gui()

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("customtkinter", stderr.getvalue())

    def test_gui_startup_error_returns_failure_without_traceback(self) -> None:
        stderr = io.StringIO()
        fake_gui = types.SimpleNamespace(
            launch_gui=mock.Mock(side_effect=RuntimeError("窗口初始化失败"))
        )
        with (
            mock.patch.dict(sys.modules, {"novelautogenerate.gui": fake_gui}),
            contextlib.redirect_stderr(stderr),
        ):
            code = cli._run_gui()

        self.assertEqual(code, cli.EXIT_FAILURE)
        self.assertIn("窗口初始化失败", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())


class GuiDispatchTestCase(unittest.TestCase):
    def test_no_arguments_launches_gui(self) -> None:
        with (
            mock.patch.object(cli, "load_project_env"),
            mock.patch.object(cli, "_run_gui", return_value=0) as gui_mock,
        ):
            code = cli.main([])

        self.assertEqual(code, 0)
        gui_mock.assert_called_once_with()

    def test_gui_flag_launches_gui_even_with_other_arguments(self) -> None:
        with (
            mock.patch.object(cli, "load_project_env"),
            mock.patch.object(cli, "_run_gui", return_value=0) as gui_mock,
        ):
            code = cli.main([THEME, "--gui"])

        self.assertEqual(code, 0)
        gui_mock.assert_called_once_with()

    def test_gui_option_in_help_output(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch.object(cli, "load_project_env"),
            contextlib.redirect_stdout(stdout),
            self.assertRaises(SystemExit),
        ):
            cli.main(["--help"])

        text = stdout.getvalue()
        for keyword in ("--gui", "--debug", "--format", "--output"):
            self.assertIn(keyword, text)


class EnvLoadingTestCase(unittest.TestCase):
    def test_main_loads_project_env_once(self) -> None:
        with (
            mock.patch.object(cli, "load_project_env") as env_mock,
            mock.patch.object(cli, "generate_novel", return_value=make_result()),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            cli.main([THEME])

        env_mock.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
