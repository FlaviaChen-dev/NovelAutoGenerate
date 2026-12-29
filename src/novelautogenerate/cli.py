"""命令行入口：解析参数、调用编排模块，并把结果与错误转成一句人话。

- 启动时先加载当前目录向上最近的 ``.env``（已存在的环境变量优先，见 :mod:`novelautogenerate.env`）。
- 不带参数运行（或加 ``--gui``）打开图形界面；带参数则走命令行。
- 主题、章节数、导出格式、输出目录经 :func:`novelautogenerate.entry.build_request` 校验后
  交给 :func:`novelautogenerate.pipeline.generate_novel`。
- 出错只打印一句中文提示（``--debug`` 时额外打印完整堆栈），并返回退出码：
  0 成功、1 失败、2 输入不合法、130 已取消。
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Sequence

from novelautogenerate.entry import (
    FORMAT_CHOICES,
    GenerationRequest,
    InputError,
    build_request,
    describe_error,
)
from novelautogenerate.env import load_project_env
from novelautogenerate.exporter import DEFAULT_OUTPUT_DIR
from novelautogenerate.pipeline import PipelineResult, generate_novel

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_CANCELLED = 130


def build_parser() -> argparse.ArgumentParser:
    """组装命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="novelautogenerate",
        description="小说自动生成：根据主题规划大纲、逐章扩写并导出成稿。不带参数运行会打开图形界面。",
    )
    parser.add_argument("theme", nargs="?", help="小说主题（必填）；省略时打开图形界面")
    parser.add_argument(
        "-n",
        "--chapters",
        default="3",
        metavar="N",
        help="要写几章，默认 3",
    )
    parser.add_argument(
        "-f",
        "--format",
        dest="format_choice",
        choices=tuple(FORMAT_CHOICES),
        default="both",
        help="导出格式：markdown（Markdown）/ docx（Word）/ both（都要），默认 both",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
        metavar="DIR",
        help=f"输出目录，默认 {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument("--gui", action="store_true", help="打开图形界面")
    parser.add_argument("--debug", action="store_true", help="出错时额外打印完整堆栈，便于排查")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口；返回退出码。启动时先加载 ``.env``（已存在的环境变量优先）。"""
    load_project_env()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_args)

    if args.gui or not raw_args:
        return _run_gui()

    try:
        request = build_request(args.theme, args.chapters, args.format_choice, args.output)
    except InputError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        result = generate_novel(
            request.theme,
            request.chapters,
            output_dir=request.output_dir,
            formats=request.formats,
        )
    except KeyboardInterrupt:
        print("已取消生成。", file=sys.stderr)
        return EXIT_CANCELLED
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        print(f"错误：{describe_error(exc)}", file=sys.stderr)
        return EXIT_FAILURE

    return _report_result(request, result)


def _report_result(request: GenerationRequest, result: PipelineResult) -> int:
    """把生成结果讲给用户听，并给出退出码。"""
    if result.failures:
        print(f"这次有 {len(result.failures)} 章没写成，已跳过导出：", file=sys.stderr)
        for failure in result.failures:
            print(
                f"  - 第 {failure.index} 章「{failure.title}」：{failure.reason}",
                file=sys.stderr,
            )
        return EXIT_FAILURE

    print(f"完成：《{result.outline.title}》，共 {len(result.outline.chapters)} 章")
    if result.markdown_path is not None:
        print(f"  Markdown：{result.markdown_path}")
    if result.docx_path is not None:
        print(f"  Word：{result.docx_path}")

    if "docx" in request.formats and result.docx_path is None:
        message = "Word 没有导出：缺少 python-docx，请先执行 `uv sync --extra docx`"
        if request.formats == ("docx",):
            print(f"错误：{message}", file=sys.stderr)
            return EXIT_FAILURE
        # 默认/都要时 Markdown 已产出，只提示 Word 被跳过
        print(f"提示：{message}", file=sys.stderr)
    return EXIT_OK


def _run_gui() -> int:
    """启动图形界面；依赖缺失时给出一句中文提示。"""
    try:
        from novelautogenerate.gui import launch_gui
    except ImportError:
        print(
            "错误：打开图形界面需要 customtkinter 和 tkinter，请先执行 `uv sync` 安装依赖。",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    try:
        return launch_gui()
    except Exception as exc:
        print(f"错误：{describe_error(exc)}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
