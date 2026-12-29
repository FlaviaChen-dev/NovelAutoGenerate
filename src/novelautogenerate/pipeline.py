"""编排模块：把规划、写作、导出串成一条完整流程。

- :func:`generate_outline`：调 LLM 拿结构化大纲并用 pydantic 校验；不合法时降温重试一次。
- :func:`expand_chapter`：调 LLM 扩写单章，带上全书标题/梗概、本章大纲与上一章结尾。
- :func:`generate_novel`：对外主入口，接收主题、章节数与导出格式（``formats``），依次规划、逐章扩写、导出成书。
  单章失败先在 pipeline 层重试一次，仍失败则记录下来继续下一章，最后统一报告，不让整本书崩掉。

规划与扩写都是普通函数，流程状态通过 ``NovelOutline`` 与参数传递，不建流程类。

规划与写作可以分别用两个模型：规划用 ``client``，逐章写作可用 ``writer_client``；
``writer_client`` 不传时先看环境变量里的本地模型配置（见 :mod:`novelautogenerate.config`），
仍未启用则复用规划客户端。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from novelautogenerate import prompts
from novelautogenerate.config import build_writer_client_from_env
from novelautogenerate.exporter import (
    DEFAULT_OUTPUT_DIR,
    ExportDependencyError,
    export_docx,
    export_markdown,
)
from novelautogenerate.llm_client import LLMCallError, LLMClient, LLMJSONError
from novelautogenerate.schema import Chapter, NovelOutline

#: 留给下一章衔接的"上一章结尾"片段长度
ENDING_SNIPPET_LENGTH = 300
#: 大纲校验失败后重试使用的温度
OUTLINE_RETRY_TEMPERATURE = 0.0
#: 单章写作失败后在 pipeline 层的重试次数
CHAPTER_MAX_RETRIES = 1
#: 支持的导出格式，同时也是默认导出的全部格式
SUPPORTED_FORMATS: tuple[str, ...] = ("markdown", "docx")


# ============================================================
# 异常
# ============================================================


class PipelineError(Exception):
    """编排相关错误的基类。"""


class OutlineGenerationError(PipelineError):
    """两次都没能拿到合法的大纲（JSON 解析失败或 schema 校验失败）。"""


class ChapterWriteError(PipelineError):
    """单章扩写失败：模型返回了空正文。"""


# ============================================================
# 结果数据
# ============================================================


@dataclass(frozen=True)
class ChapterFailure:
    """一条章节写作失败记录。"""

    index: int
    title: str
    reason: str


@dataclass(frozen=True)
class PipelineResult:
    """一次完整生成的结果。"""

    outline: NovelOutline
    failures: tuple[ChapterFailure, ...] = ()
    markdown_path: Path | None = None
    docx_path: Path | None = None

    @property
    def is_complete(self) -> bool:
        """全部章节是否都写好且没有失败记录。"""
        return not self.failures and self.outline.is_complete


def _brief(text: str, limit: int = 200) -> str:
    """把错误信息压成单行短文本，便于进度输出。"""
    line = " ".join(text.split())
    return line if len(line) <= limit else line[:limit] + "…"


def _resolve_clients(
    client: LLMClient | None, writer_client: LLMClient | None
) -> tuple[LLMClient, LLMClient]:
    """确定规划与写作各用哪个客户端，返回 ``(规划, 写作)``。

    1. ``writer_client`` 显式传入 → 直接用；
    2. 只传了 ``client``（注入式调用 / 测试）→ 写作复用 ``client``；
    3. 都没传 → 规划用环境变量构造的 ``LLMClient()``，写作先看环境变量里的本地模型配置，
       未启用（默认）时同样复用规划客户端。
    """
    planner = client or LLMClient()
    if writer_client is not None:
        return planner, writer_client
    if client is not None:
        return planner, planner
    return planner, build_writer_client_from_env() or planner


def _describe_model(client: LLMClient) -> str:
    """把客户端描述成"模型名（接口地址）"，便于在进度里确认模型配置。"""
    return f"{client.model}（{client.base_url}）" if client.base_url else client.model


def _normalize_formats(formats: Collection[str]) -> tuple[str, ...]:
    """校验导出格式并去重排序；未知格式、空集合或把字符串当集合传入时抛 ``ValueError``。"""
    if isinstance(formats, str):
        raise ValueError('导出格式需写成集合，例如 ("markdown", "docx")，不能直接传字符串')
    unknown = sorted({name for name in formats if name not in SUPPORTED_FORMATS})
    if unknown:
        options = "、".join(SUPPORTED_FORMATS)
        raise ValueError(f"不支持的导出格式：{'、'.join(unknown)}（可选：{options}）")
    if not formats:
        raise ValueError("至少选择一种导出格式")
    # 按固定顺序返回，保证导出顺序与进度输出稳定
    return tuple(name for name in SUPPORTED_FORMATS if name in formats)


# ============================================================
# 规划阶段：生成大纲
# ============================================================


def _outline_messages(theme: str, chapter_count: int) -> list[dict[str, str]]:
    """组装大纲请求消息。"""
    return [
        {"role": "system", "content": prompts.OUTLINE_SYSTEM},
        {"role": "user", "content": prompts.outline_user(theme, chapter_count)},
    ]


def _parse_outline(client: LLMClient, messages: list[dict[str, str]]) -> NovelOutline:
    """请求一次大纲并校验；解析失败抛 ``LLMJSONError``，校验失败抛 ``ValidationError``。"""
    data = client.chat_json(messages)
    return NovelOutline.model_validate(data)


def generate_outline(client: LLMClient, theme: str, chapter_count: int) -> NovelOutline:
    """调 LLM 生成并按 schema 校验全书大纲；不合法时降温重试一次。

    首次解析失败或校验失败时，把 ``client.temperature`` 临时降到
    ``OUTLINE_RETRY_TEMPERATURE`` 重发同一组消息再试一次，结束后恢复原温度；
    第二次仍不合法抛 :class:`OutlineGenerationError`。``LLMCallError`` 等调用失败直接向上抛。
    """
    messages = _outline_messages(theme, chapter_count)
    try:
        return _parse_outline(client, messages)
    except (LLMJSONError, ValidationError) as first_error:
        print(f"大纲不合法，降温后重试一次：{_brief(str(first_error))}")

    original_temperature = client.temperature
    client.temperature = OUTLINE_RETRY_TEMPERATURE
    try:
        try:
            return _parse_outline(client, messages)
        except (LLMJSONError, ValidationError) as second_error:
            raise OutlineGenerationError(
                f"大纲两次都不合法：{_brief(str(second_error))}"
            ) from second_error
    finally:
        client.temperature = original_temperature


# ============================================================
# 写作阶段：扩写单章
# ============================================================


def ending_snippet(content: str, max_chars: int = ENDING_SNIPPET_LENGTH) -> str:
    """取正文结尾片段（去首尾空白后截取最后 ``max_chars`` 个字符），供下一章衔接。"""
    text = content.strip()
    if max_chars <= 0:
        return ""
    return text[-max_chars:]


def expand_chapter(
    client: LLMClient,
    novel: NovelOutline,
    chapter: Chapter,
    prev_ending: str = "",
) -> Chapter:
    """扩写单章：把全书标题/梗概、本章大纲/线索与上一章结尾一起发给模型。

    返回带新正文的章节副本（不改动入参）；模型返回空正文时抛 :class:`ChapterWriteError`。
    """
    messages = [
        {"role": "system", "content": prompts.CHAPTER_SYSTEM},
        {
            "role": "user",
            "content": prompts.chapter_user(
                novel.title,
                novel.summary,
                chapter.title,
                chapter.outline,
                chapter.clues,
                prev_ending,
            ),
        },
    ]
    content = client.chat(messages).strip()
    if not content:
        raise ChapterWriteError(f"第 {chapter.index} 章模型返回了空正文")
    return chapter.model_copy(update={"content": content})


# ============================================================
# 主流程
# ============================================================


def generate_novel(
    theme: str,
    chapter_count: int,
    *,
    client: LLMClient | None = None,
    writer_client: LLMClient | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    formats: Collection[str] = SUPPORTED_FORMATS,
) -> PipelineResult:
    """对外主入口：规划大纲 -> 逐章扩写 -> 导出成书。

    - ``client`` 是规划阶段用的客户端（大纲 / 主题 / 梗概），不传时用环境变量构造
      :class:`LLMClient`；``writer_client`` 是逐章写作客户端，不传时按环境变量里的本地模型
      配置构造（见 :mod:`novelautogenerate.config`），未启用本地模型则与 ``client`` 相同。
    - 单章失败在 pipeline 层再重试一次（``CHAPTER_MAX_RETRIES``）；仍失败则记入
      ``PipelineResult.failures`` 并继续下一章，最后统一报告，不影响其余章节。
    - 有失败章节时跳过导出（导出要求全部章节写完）；无失败时按 ``formats`` 导出，
      默认 Markdown 与 Word 都要，缺 python-docx 时只跳过 Word。过程统一用 ``print`` 提示进度。
    - ``formats`` 取 ``"markdown"`` / ``"docx"`` 的集合，未知格式或空集合抛 ``ValueError``。
    """
    if chapter_count < 1:
        raise ValueError("章节数至少为 1")
    selected_formats = _normalize_formats(formats)
    client, writer_client = _resolve_clients(client, writer_client)
    print(f"开始规划大纲：主题「{theme}」，章节数 {chapter_count}")
    print(f"规划模型：{_describe_model(client)}")
    same_model = "（与规划相同）" if writer_client is client else "（与规划不同）"
    print(f"写作模型：{_describe_model(writer_client)}{same_model}")
    novel = generate_outline(client, theme, chapter_count)
    total = len(novel.chapters)
    print(f"大纲完成：《{novel.title}》，共 {total} 章")

    failures: list[ChapterFailure] = []
    prev_ending = ""
    for position, chapter in enumerate(novel.chapters, start=1):
        print(f"[{position}/{total}] 正在扩写：{chapter.title}")
        written: Chapter | None = None
        for attempt in range(CHAPTER_MAX_RETRIES + 1):
            try:
                written = expand_chapter(writer_client, novel, chapter, prev_ending)
                break
            except (LLMCallError, ChapterWriteError) as exc:
                if attempt < CHAPTER_MAX_RETRIES:
                    print(f"[{position}/{total}] 写作失败，重试一次：{_brief(str(exc))}")
                else:
                    failures.append(ChapterFailure(chapter.index, chapter.title, str(exc)))
                    print(f"[{position}/{total}] 重试仍失败，已记录：{_brief(str(exc))}")
        if written is None:
            # 失败章节不写回，prev_ending 保持上一章成功时的值
            continue
        novel = novel.model_copy(
            update={
                "chapters": [
                    written if item.index == chapter.index else item
                    for item in novel.chapters
                ]
            }
        )
        prev_ending = ending_snippet(written.content)
        print(f"[{position}/{total}] 完成：{chapter.title}（{len(written.content)} 字）")

    if failures:
        print(f"本次有 {len(failures)} 章写作失败，已跳过导出：")
        for failure in failures:
            print(f"  - 第 {failure.index} 章「{failure.title}」：{_brief(failure.reason)}")
        return PipelineResult(outline=novel, failures=tuple(failures))

    print("全部章节已写完，开始导出。")
    markdown_path: Path | None = None
    if "markdown" in selected_formats:
        markdown_path = export_markdown(novel, output_dir)
        print(f"Markdown 已导出：{markdown_path}")
    docx_path: Path | None = None
    if "docx" in selected_formats:
        try:
            docx_path = export_docx(novel, output_dir)
        except ExportDependencyError as exc:
            print(f"跳过 Word 导出：{exc}")
        else:
            print(f"Word 已导出：{docx_path}")
    print(f"全书完成：《{novel.title}》，共 {total} 章")
    return PipelineResult(
        outline=novel,
        markdown_path=markdown_path,
        docx_path=docx_path,
    )
