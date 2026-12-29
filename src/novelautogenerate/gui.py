"""图形化入口：customtkinter 简约风格窗口，收集输入后交给编排模块并实时显示进度。

- 表单只有四项：小说主题、章节数、导出格式（Markdown / Word / 都要）、输出目录。
- 生成在后台线程跑，``pipeline`` 的 ``print`` 进度经队列转到日志框，界面不卡死。
- 出错只弹一句人话（``entry.describe_error``），不向用户展示 traceback。
- ``customtkinter`` 在模块顶层导入：``cli._run_gui`` 会捕获 ``ImportError`` 并提示安装依赖。
- 启动时加载当前目录向上最近的 ``.env``（与 CLI 一致；经 ``cli.main`` 启动时已加载过，重复调用无副作用）。
"""

from __future__ import annotations

import contextlib
import io
import queue
import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from novelautogenerate.entry import (
    DEFAULT_CHAPTER_COUNT,
    GenerationRequest,
    InputError,
    build_request,
    describe_error,
)
from novelautogenerate.env import load_project_env
from novelautogenerate.exporter import DEFAULT_OUTPUT_DIR
from novelautogenerate.pipeline import PipelineResult, generate_novel

APP_TITLE = "小说自动生成"
WINDOW_SIZE = "760x640"
MIN_WINDOW_SIZE = (640, 540)
#: 界面上的格式标签 -> 入口层的格式选项
FORMAT_LABELS: dict[str, str] = {"Markdown": "markdown", "Word": "docx", "都要": "both"}
DEFAULT_FORMAT_LABEL = "都要"
#: 主线程轮询后台消息的间隔（毫秒）
POLL_INTERVAL_MS = 100


def _font(size: int, weight: str = "normal") -> ctk.CTkFont:
    """按平台挑一个带中文字形的字体；找不到时交给 Tk 回退默认字体。"""
    if sys.platform.startswith("win"):
        family = "Microsoft YaHei UI"
    elif sys.platform == "darwin":
        family = "PingFang SC"
    else:
        family = None
    kwargs: dict[str, Any] = {"size": size, "weight": weight}
    if family:
        kwargs["family"] = family
    return ctk.CTkFont(**kwargs)


class _QueueWriter(io.TextIOBase):
    """把 ``print`` 的输出按行放进队列，由主线程刷到日志框。"""

    def __init__(self, events: queue.Queue[tuple[str, Any]]) -> None:
        self._events = events
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._events.put(("log", line.rstrip()))
        return len(text)

    def flush(self) -> None:
        if self._buffer.strip():
            self._events.put(("log", self._buffer.rstrip()))
        self._buffer = ""


class NovelGeneratorApp:
    """主窗口：四项输入 + 一个日志框，生成在后台线程进行。"""

    def __init__(self, root: ctk.CTk) -> None:
        self.root = root
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._request: GenerationRequest | None = None
        self._poll_job: str | None = None
        self._closing = False
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_events()

    # ---- 界面搭建 ----

    def _build(self) -> None:
        self.root.title(APP_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.minsize(*MIN_WINDOW_SIZE)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(2, weight=1)

        self._build_header()
        self._build_form()
        self._build_log_area()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self.root, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 6))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text=APP_TITLE, font=_font(22, "bold"), anchor="w"
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            text="填好下面几项，点「开始生成」即可",
            font=_font(13),
            text_color=("gray40", "gray60"),
            anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

    def _build_form(self) -> None:
        form = ctk.CTkFrame(self.root, corner_radius=12)
        form.grid(row=1, column=0, sticky="ew", padx=24, pady=(6, 12))
        form.grid_columnconfigure(1, weight=1)

        # 小说主题（必填）
        ctk.CTkLabel(form, text="小说主题", font=_font(13), width=76, anchor="w").grid(
            row=0, column=0, sticky="w", padx=(16, 8), pady=(14, 6)
        )
        self.theme_entry = ctk.CTkEntry(
            form, placeholder_text="例如：记忆与身份的代价", font=_font(13)
        )
        self.theme_entry.grid(row=0, column=1, sticky="ew", padx=(0, 16), pady=(14, 6))

        # 章节数
        ctk.CTkLabel(form, text="章节数", font=_font(13), width=76, anchor="w").grid(
            row=1, column=0, sticky="w", padx=(16, 8), pady=6
        )
        self.chapters_entry = ctk.CTkEntry(form, width=90, font=_font(13))
        self.chapters_entry.insert(0, str(DEFAULT_CHAPTER_COUNT))
        self.chapters_entry.grid(row=1, column=1, sticky="w", padx=(0, 16), pady=6)

        # 导出格式
        ctk.CTkLabel(form, text="导出格式", font=_font(13), width=76, anchor="w").grid(
            row=2, column=0, sticky="w", padx=(16, 8), pady=6
        )
        self.format_selector = ctk.CTkSegmentedButton(
            form, values=list(FORMAT_LABELS), font=_font(13)
        )
        self.format_selector.set(DEFAULT_FORMAT_LABEL)
        self.format_selector.grid(row=2, column=1, sticky="w", padx=(0, 16), pady=6)

        # 输出目录
        ctk.CTkLabel(form, text="输出目录", font=_font(13), width=76, anchor="w").grid(
            row=3, column=0, sticky="w", padx=(16, 8), pady=6
        )
        output_row = ctk.CTkFrame(form, fg_color="transparent")
        output_row.grid(row=3, column=1, sticky="ew", padx=(0, 16), pady=6)
        output_row.grid_columnconfigure(0, weight=1)
        self.output_entry = ctk.CTkEntry(output_row, font=_font(13))
        self.output_entry.insert(0, str(DEFAULT_OUTPUT_DIR))
        self.output_entry.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            output_row, text="浏览…", width=72, font=_font(13), command=self._choose_output_dir
        ).grid(row=0, column=1, padx=(8, 0))

        # 开始按钮
        action_row = ctk.CTkFrame(form, fg_color="transparent")
        action_row.grid(row=4, column=0, columnspan=2, sticky="ew", padx=16, pady=(10, 14))
        action_row.grid_columnconfigure(0, weight=1)
        self.start_button = ctk.CTkButton(
            action_row,
            text="开始生成",
            height=36,
            width=120,
            font=_font(14, "bold"),
            command=self._start,
        )
        self.start_button.grid(row=0, column=1, sticky="e")

    def _build_log_area(self) -> None:
        self.log_box = ctk.CTkTextbox(
            self.root, corner_radius=12, wrap="word", font=_font(12)
        )
        self.log_box.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 8))
        self.log_box.configure(state="disabled")

        self.status_label = ctk.CTkLabel(
            self.root,
            text="就绪",
            font=_font(12),
            text_color=("gray40", "gray60"),
            anchor="w",
        )
        self.status_label.grid(row=3, column=0, sticky="ew", padx=28, pady=(0, 14))

    # ---- 交互 ----

    def _choose_output_dir(self) -> None:
        initial = self.output_entry.get().strip()
        selected = filedialog.askdirectory(
            title="选择输出目录",
            initialdir=initial if initial and Path(initial).is_dir() else ".",
            parent=self.root,
        )
        if selected:
            self.output_entry.delete(0, "end")
            self.output_entry.insert(0, selected)

    def _start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        try:
            request = build_request(
                self.theme_entry.get(),
                self.chapters_entry.get(),
                FORMAT_LABELS.get(self.format_selector.get(), "both"),
                self.output_entry.get(),
            )
        except InputError as exc:
            self._clear_log()
            self._append_log(f"输入有问题：{exc}\n")
            self._set_status("请先修正输入")
            messagebox.showwarning(APP_TITLE, str(exc), parent=self.root)
            return

        self._request = request
        self._clear_log()
        self._append_log(
            f"开始生成：主题「{request.theme}」，{request.chapters} 章，"
            f"格式 {self.format_selector.get()}\n\n"
        )
        self._set_busy(True)
        self._worker = threading.Thread(target=self._run_worker, args=(request,), daemon=True)
        self._worker.start()

    # ---- 后台线程 ----

    def _run_worker(self, request: GenerationRequest) -> None:
        writer = _QueueWriter(self._events)
        try:
            with contextlib.redirect_stdout(writer):
                result = generate_novel(
                    request.theme,
                    request.chapters,
                    output_dir=request.output_dir,
                    formats=request.formats,
                )
        except BaseException as exc:  # noqa: BLE001 - 统一转成界面提示，不向用户抛堆栈
            writer.flush()
            self._events.put(("error", exc))
        else:
            writer.flush()
            self._events.put(("done", result))

    # ---- 主线程消息处理 ----

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "log":
                    self._append_log(f"{payload}\n")
                elif kind == "done":
                    self._handle_done(payload)
                elif kind == "error":
                    self._handle_error(payload)
        except queue.Empty:
            pass
        if not self._closing:
            self._poll_job = self.root.after(POLL_INTERVAL_MS, self._poll_events)

    def _handle_done(self, result: PipelineResult) -> None:
        self._set_busy(False)
        if result.failures:
            self._append_log("\n有章节没写成，已跳过导出：\n")
            for failure in result.failures:
                self._append_log(
                    f"  - 第 {failure.index} 章「{failure.title}」：{failure.reason}\n"
                )
            self._set_status("部分章节失败，未导出")
            messagebox.showwarning(
                APP_TITLE,
                f"有 {len(result.failures)} 章没写成，已跳过导出，详情见日志。",
                parent=self.root,
            )
            return

        lines: list[str] = []
        if result.markdown_path is not None:
            lines.append(f"Markdown：{result.markdown_path}")
        if result.docx_path is not None:
            lines.append(f"Word：{result.docx_path}")
        if self._request is not None and "docx" in self._request.formats and result.docx_path is None:
            lines.append("Word：未导出（缺少 python-docx，可执行 `uv sync --extra docx` 后重试）")

        self._append_log("\n生成完成：\n" + "\n".join(f"  {line}" for line in lines) + "\n")
        self._set_status(f"完成：《{result.outline.title}》，共 {len(result.outline.chapters)} 章")
        messagebox.showinfo(APP_TITLE, "生成完成：\n" + "\n".join(lines), parent=self.root)

    def _handle_error(self, exc: BaseException) -> None:
        self._set_busy(False)
        message = describe_error(exc)
        self._append_log(f"\n出错：{message}\n")
        self._set_status("出错，详见日志")
        messagebox.showerror(APP_TITLE, message, parent=self.root)

    # ---- 小工具 ----

    def _set_busy(self, busy: bool) -> None:
        self.start_button.configure(
            state="disabled" if busy else "normal",
            text="生成中…" if busy else "开始生成",
        )
        self._set_status("正在生成，请稍候…" if busy else "就绪")

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _on_close(self) -> None:
        self._closing = True
        if self._poll_job is not None:
            with contextlib.suppress(Exception):
                self.root.after_cancel(self._poll_job)
            self._poll_job = None
        self.root.destroy()


def launch_gui() -> int:
    """打开简约风格主窗口，关闭后返回 0；启动时先加载 ``.env``（重复调用无副作用）。"""
    load_project_env()
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    NovelGeneratorApp(root)
    root.mainloop()
    return 0
