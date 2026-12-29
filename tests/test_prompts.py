"""prompts 测试：提示词模板拼接（纯字符串，不调用模型）。"""

from __future__ import annotations

import unittest

from novelautogenerate import prompts


class OutlineUserTestCase(unittest.TestCase):
    def test_contains_theme_chapter_count_and_json_instruction(self) -> None:
        text = prompts.outline_user("记忆与身份的代价", 5)

        self.assertIn("主题：记忆与身份的代价", text)
        self.assertIn("章节数量：5", text)
        self.assertIn("只输出 JSON 本身", text)


class ChapterUserTestCase(unittest.TestCase):
    def test_contains_all_book_and_chapter_fields(self) -> None:
        text = prompts.chapter_user(
            "雾港纪事",
            "一名档案员发现历史被篡改。",
            "第2章 旧港",
            "追踪线索。",
            ["口供", "潮汐表"],
            "上一章结尾。",
        )

        for part in (
            "【全书标题】雾港纪事",
            "【全书梗概】一名档案员发现历史被篡改。",
            "【本章标题】第2章 旧港",
            "【本章大纲】追踪线索。",
            "【本章线索】口供；潮汐表",
            "【上一章结尾】……上一章结尾。",
            "请扩写本章正文。",
        ):
            self.assertIn(part, text)

    def test_empty_clues_become_none(self) -> None:
        text = prompts.chapter_user("书名", "梗概", "标题", "大纲", [])

        self.assertIn("【本章线索】无", text)

    def test_prev_ending_section_only_when_given(self) -> None:
        with_prev = prompts.chapter_user("书名", "梗概", "标题", "大纲", [], "结尾。")
        without_prev = prompts.chapter_user("书名", "梗概", "标题", "大纲", [])

        self.assertIn("【上一章结尾】……结尾。", with_prev)
        self.assertIn("请衔接上一章结尾，保持连贯", with_prev)
        self.assertNotIn("【上一章结尾】", without_prev)
        self.assertTrue(with_prev.endswith("请扩写本章正文。"))
        self.assertTrue(without_prev.endswith("请扩写本章正文。"))


if __name__ == "__main__":
    unittest.main()
