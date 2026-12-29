"""入口层共用：把用户输入整理成生成请求，并把异常翻译成一句人话。

命令行（``cli.py``）与图形界面（``gui.py``）共用本模块，保证两边的输入校验口径与报错话术一致：

- :class:`GenerationRequest`：一次生成需要的四项（主题、章节数、导出格式、输出目录）。
- :func:`build_request`：校验并整理用户输入，不合法抛 :class:`InputError`。
- :func:`describe_error`：把异常翻译成用户看得懂的一句话（不输出 traceback）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from novelautogenerate.exporter import DEFAULT_OUTPUT_DIR, ExportDependencyError, ExportError
from novelautogenerate.llm_client import LLMConfigError, LLMCallError
from novelautogenerate.pipeline import OutlineGenerationError, PipelineError

#: 章节数默认值与允许范围（上限用于避免一次生成太久）
DEFAULT_CHAPTER_COUNT = 3
MIN_CHAPTER_COUNT = 1
MAX_CHAPTER_COUNT = 200
#: 报错信息压成单行的长度上限
BRIEF_LIMIT = 200

#: 入口侧的导出格式选项：markdown / docx / both（都要）
FORMAT_CHOICES: dict[str, tuple[str, ...]] = {
    "markdown": ("markdown",),
    "docx": ("docx",),
    "both": ("markdown", "docx"),
}


class InputError(ValueError):
    """用户输入不合法：消息可直接展示给用户。"""


@dataclass(frozen=True)
class GenerationRequest:
    """一次生成请求：主题、章节数、导出格式与输出目录。"""

    theme: str
    chapters: int
    formats: tuple[str, ...] = FORMAT_CHOICES["both"]
    output_dir: str = str(DEFAULT_OUTPUT_DIR)


def brief(text: str, limit: int = BRIEF_LIMIT) -> str:
    """把多行文本压成单行短文本（超长截断加省略号），便于放进一句话报错。"""
    line = " ".join(text.split())
    return line if len(line) <= limit else line[:limit] + "…"


def build_request(
    theme: str | None,
    chapters: int | str | None,
    format_choice: str = "both",
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
) -> GenerationRequest:
    """校验并整理用户输入，返回 :class:`GenerationRequest`。

    不合法时抛 :class:`InputError`，消息可直接展示给用户：
    主题为空、章节数不是整数或超出 1~200、导出格式不在 ``FORMAT_CHOICES`` 里。
    主题会去掉多余空白，输出目录留空时回落到默认 ``output``。
    """
    cleaned_theme = " ".join(str(theme or "").split())
    if not cleaned_theme:
        raise InputError("请填写小说主题")

    raw_chapters = "" if chapters is None else str(chapters).strip()
    if not raw_chapters:
        raise InputError("请填写章节数")
    try:
        count = int(raw_chapters)
    except ValueError:
        raise InputError(f"章节数要填整数（比如 3），收到的是「{raw_chapters}」") from None
    if count < MIN_CHAPTER_COUNT:
        raise InputError("章节数至少为 1")
    if count > MAX_CHAPTER_COUNT:
        raise InputError(f"章节数最多 {MAX_CHAPTER_COUNT} 章，一次写太多会等很久")

    choice = str(format_choice or "").strip().lower()
    if choice not in FORMAT_CHOICES:
        options = "、".join(FORMAT_CHOICES)
        raise InputError(f"不支持的导出格式「{format_choice}」，可选：{options}")

    directory = str(output_dir or "").strip() or str(DEFAULT_OUTPUT_DIR)
    return GenerationRequest(
        theme=cleaned_theme,
        chapters=count,
        formats=FORMAT_CHOICES[choice],
        output_dir=directory,
    )


def describe_error(exc: BaseException) -> str:
    """把异常翻译成一句给用户看的人话；不暴露 traceback。"""
    if isinstance(exc, InputError):
        return str(exc)
    if isinstance(exc, LLMConfigError):
        return (
            f"还没有配置好模型接口：{brief(str(exc))}。"
            "请在项目根目录复制 .env.example 为 .env 并填写，或设置模型相关环境变量"
            "（LLM_API_KEY / LLM_MODEL；启用本地写作模型还需 LLM_WRITER_*）后重试"
        )
    if isinstance(exc, LLMCallError):
        return f"调用模型失败，请检查网络、API key 和额度后重试：{brief(str(exc))}"
    if isinstance(exc, OutlineGenerationError):
        return f"模型两次都没能给出可用的大纲，请换个主题再试：{brief(str(exc))}"
    if isinstance(exc, ExportDependencyError):
        return f"导出 Word 需要先安装 python-docx：{brief(str(exc))}"
    if isinstance(exc, ExportError):
        return f"导出失败：{brief(str(exc))}"
    if isinstance(exc, PipelineError):
        return f"生成失败：{brief(str(exc))}"
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, OSError):
        return f"读写文件失败，请检查输出目录是否存在且可写：{brief(str(exc))}"
    if isinstance(exc, KeyboardInterrupt):
        return "已取消生成"
    return f"出错了（{type(exc).__name__}）：{brief(str(exc)) or '未知错误'}"
