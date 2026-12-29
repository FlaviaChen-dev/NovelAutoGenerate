"""gui 测试：格式标签映射、日志队列，以及不进入 mainloop 的窗口冒烟测试。"""

from __future__ import annotations

import queue
import unittest
from unittest import mock

from novelautogenerate import gui
from novelautogenerate.entry import DEFAULT_CHAPTER_COUNT, FORMAT_CHOICES
from novelautogenerate.exporter import DEFAULT_OUTPUT_DIR
from novelautogenerate.pipeline import PipelineResult
from novelautogenerate.schema import NovelOutline

OUTLINE_DATA = {
    "title": "雾港纪事",
    "theme": "记忆与身份的代价",
    "summary": "一名档案员发现城市的历史被系统性篡改。",
    "chapters": [
        {"index": 1, "title": "第1章 潮声", "outline": "主角登场。", "clues": []},
    ],
}


class FormatLabelsTestCase(unittest.TestCase):
    def test_labels_cover_all_entry_choices(self) -> None:
        self.assertEqual(set(gui.FORMAT_LABELS.values()), set(FORMAT_CHOICES))
        self.assertEqual(gui.FORMAT_LABELS[gui.DEFAULT_FORMAT_LABEL], "both")

    def test_labels_are_chinese_friendly(self) -> None:
        self.assertEqual(set(gui.FORMAT_LABELS), {"Markdown", "Word", "都要"})


class QueueWriterTestCase(unittest.TestCase):
    def test_lines_are_queued_and_blank_lines_dropped(self) -> None:
        events: queue.Queue[tuple[str, object]] = queue.Queue()
        writer = gui._QueueWriter(events)

        writer.write("第一行\n第二")
        writer.write("行\n\n")
        writer.flush()

        collected = []
        while not events.empty():
            kind, payload = events.get_nowait()
            self.assertEqual(kind, "log")
            collected.append(payload)
        self.assertEqual(collected, ["第一行", "第二行"])

    def test_flush_keeps_trailing_partial_line_once(self) -> None:
        events: queue.Queue[tuple[str, object]] = queue.Queue()
        writer = gui._QueueWriter(events)

        writer.write("没有换行")
        writer.flush()
        self.assertEqual(events.get_nowait(), ("log", "没有换行"))

        writer.flush()
        self.assertTrue(events.empty())


class GuiSmokeTestCase(unittest.TestCase):
    """创建真实窗口但收起不显示；无法初始化 Tk（无显示环境）时跳过。"""

    def setUp(self) -> None:
        try:
            root = gui.ctk.CTk()
        except Exception as exc:  # noqa: BLE001 - 无显示环境等
            self.skipTest(f"无法创建窗口：{exc}")
        root.withdraw()
        self.root = root
        self.app = gui.NovelGeneratorApp(root)

    def tearDown(self) -> None:
        self.app._closing = True
        # 先取消挂起的 after 回调（轮询、CTk 内部刷新），避免销毁后刷出 Tcl 报错噪音
        try:
            for job in self.root.tk.call("after", "info"):
                self.root.after_cancel(job)
        except Exception:  # noqa: BLE001 - 已销毁时忽略
            pass
        try:
            self.root.destroy()
        except Exception:  # noqa: BLE001 - 已销毁时忽略
            pass

    def test_default_form_values(self) -> None:
        self.assertEqual(self.app.chapters_entry.get(), str(DEFAULT_CHAPTER_COUNT))
        self.assertEqual(self.app.format_selector.get(), gui.DEFAULT_FORMAT_LABEL)
        self.assertEqual(self.app.output_entry.get(), str(DEFAULT_OUTPUT_DIR))
        self.assertEqual(self.app.start_button.cget("text"), "开始生成")
        self.assertEqual(self.app.status_label.cget("text"), "就绪")

    def test_successful_run_updates_log_and_status(self) -> None:
        outline = NovelOutline.model_validate(OUTLINE_DATA)
        result = PipelineResult(
            outline=outline,
            markdown_path=None,
            docx_path=None,
        )
        self.app.theme_entry.insert(0, "记忆与身份的代价")

        with (
            mock.patch.object(gui, "generate_novel", return_value=result) as generate_mock,
            mock.patch.object(gui.messagebox, "showinfo") as showinfo_mock,
        ):
            self.app._start()
            assert self.app._worker is not None
            self.app._worker.join(timeout=5)
            self.app._poll_events()

        generate_mock.assert_called_once_with(
            "记忆与身份的代价",
            3,
            output_dir="output",
            formats=("markdown", "docx"),
        )
        showinfo_mock.assert_called_once()
        log_text = self.app.log_box.get("1.0", "end")
        self.assertIn("开始生成", log_text)
        self.assertIn("生成完成", log_text)
        self.assertIn("Word：未导出", log_text)
        self.assertEqual(self.app.start_button.cget("state"), "normal")
        self.assertIn("完成：《雾港纪事》", self.app.status_label.cget("text"))

    def test_error_shows_human_message_without_traceback(self) -> None:
        self.app.theme_entry.insert(0, "记忆与身份的代价")

        with (
            mock.patch.object(gui, "generate_novel", side_effect=RuntimeError("炸了")),
            mock.patch.object(gui.messagebox, "showerror") as showerror_mock,
        ):
            self.app._start()
            assert self.app._worker is not None
            self.app._worker.join(timeout=5)
            self.app._poll_events()

        showerror_mock.assert_called_once()
        shown_message = showerror_mock.call_args.args[1]
        self.assertIn("RuntimeError", shown_message)
        self.assertNotIn("Traceback", shown_message)
        self.assertEqual(self.app.start_button.cget("state"), "normal")


if __name__ == "__main__":
    unittest.main()
