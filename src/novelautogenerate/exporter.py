"""导出模块：把各章正文已填好的整本小说写成 Markdown / Word 文件。

- :func:`export_markdown`：书名做大标题，下面是梗概与各章（章节标题 + 正文），拼成一个 ``.md``。
- :func:`export_docx`：书名、梗概，每章一个标题并按章分页（标题段落 ``page_break_before``）。

输出目录默认 ``output/``，不存在时自动创建。导出前统一校验全部章节已写完，未写完抛
:class:`ExportError`。

``python-docx`` 采用延迟导入：导入本模块、调用 :func:`export_markdown` 都不需要安装它，
只有调用 :func:`export_docx` 真正生成 Word 时才导入；未安装时抛 :class:`ExportDependencyError`。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from novelautogenerate.schema import NovelOutline

DEFAULT_OUTPUT_DIR = Path("output")
MARKDOWN_SUFFIX = ".md"
DOCX_SUFFIX = ".docx"
FALLBACK_FILENAME = "novel"

#: Windows 文件名非法字符与 ASCII 控制字符
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# ============================================================
# 异常
# ============================================================


class ExportError(Exception):
    """导出相关错误的基类。"""


class ExportDependencyError(ExportError):
    """导出依赖缺失：例如未安装生成 Word 所需的 python-docx。"""


# ============================================================
# 通用辅助
# ============================================================


def _require_complete(novel: NovelOutline) -> None:
    """校验全部章节都已写完；有未写章节时列出序号并抛 :class:`ExportError`。"""
    unwritten = novel.unwritten_chapters
    if unwritten:
        indexes = "、".join(str(chapter.index) for chapter in unwritten)
        raise ExportError(f"以下章节尚未写完，无法导出：第 {indexes} 章")


def _safe_filename(title: str) -> str:
    """把书名转成跨平台可用的文件名：替换非法字符，去掉首尾空白与首尾点号。"""
    name = _INVALID_FILENAME_RE.sub("_", title).strip().strip(". ")
    return name or FALLBACK_FILENAME


def _ensure_output_dir(output_dir: str | Path) -> Path:
    """确保输出目录存在（含多级父目录），返回该目录的 ``Path``。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _content_paragraphs(content: str) -> list[str]:
    """把章节正文拆成段落：逐行去空白、跳过空行，一行一段。"""
    return [line.strip() for line in content.splitlines() if line.strip()]


def _import_document() -> Any:
    """延迟导入 python-docx 的 ``Document``；未安装时给出明确的依赖错误。"""
    try:
        from docx import Document
    except ImportError as exc:
        raise ExportDependencyError(
            "未安装 python-docx，请先执行 `uv sync --extra docx`（或 `uv add python-docx`）"
        ) from exc
    return Document


# ============================================================
# Markdown
# ============================================================


def render_markdown(novel: NovelOutline) -> str:
    """把整本小说渲染为 Markdown 文本（不落盘）。

    结构：``# 书名`` -> ``## 梗概`` + 梗概 -> 每章 ``## 章节标题`` + 正文；
    各块之间空一行，末尾恰好一个换行。未写完的章节会被 :func:`_require_complete` 拦下。
    """
    _require_complete(novel)
    sections = [
        f"# {novel.title.strip()}",
        f"## 梗概\n\n{novel.summary.strip()}",
        *(
            f"## {chapter.title.strip()}\n\n{chapter.content.strip()}"
            for chapter in novel.chapters
        ),
    ]
    return "\n\n".join(sections) + "\n"


def export_markdown(novel: NovelOutline, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    """把整本小说写成 ``<output_dir>/<书名>.md``，返回写入的文件路径。"""
    # 先渲染再建目录：未写完等校验失败时不会留下空目录
    text = render_markdown(novel)
    directory = _ensure_output_dir(output_dir)
    path = directory / f"{_safe_filename(novel.title)}{MARKDOWN_SUFFIX}"
    path.write_text(text, encoding="utf-8")
    return path


# ============================================================
# Word
# ============================================================


def export_docx(novel: NovelOutline, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    """把整本小说写成 ``<output_dir>/<书名>.docx``，返回写入的文件路径。

    书名用 Title 样式，梗概用 Heading 1；每章一个 Heading 1 并设置标题段落
    ``page_break_before=True`` 实现按章分页，正文一行一段。
    ``python-docx`` 在本函数被调用时才导入。
    """
    _require_complete(novel)
    document_class = _import_document()
    document = document_class()

    document.add_heading(novel.title.strip(), level=0)
    document.add_heading("梗概", level=1)
    for paragraph in _content_paragraphs(novel.summary):
        document.add_paragraph(paragraph)
    for chapter in novel.chapters:
        heading = document.add_heading(chapter.title.strip(), level=1)
        heading.paragraph_format.page_break_before = True
        for paragraph in _content_paragraphs(chapter.content):
            document.add_paragraph(paragraph)

    directory = _ensure_output_dir(output_dir)
    path = directory / f"{_safe_filename(novel.title)}{DOCX_SUFFIX}"
    document.save(str(path))
    return path
