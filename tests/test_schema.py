"""schema 模型测试：规划 -> 逐章写作 -> 导出 的主流程与校验规则。"""

import unittest

from pydantic import ValidationError

from novelautogenerate.schema import Chapter, NovelOutline


def make_novel() -> NovelOutline:
    return NovelOutline(
        title="雾港纪事",
        theme="记忆与身份的代价",
        summary="一名档案员发现城市的历史被系统性篡改。",
        chapters=[
            Chapter(index=1, title="潮声", outline="主角登场，发现异常档案。"),
            Chapter(
                index=2,
                title="旧港",
                outline="追踪线索，与灯塔看守人交锋。",
                clues=["灯塔看守人的口供"],
            ),
            Chapter(index=3, title="雾散", outline="真相揭开。"),
        ],
    )


class ChapterTestCase(unittest.TestCase):
    def test_defaults(self) -> None:
        chapter = Chapter(index=1, title="潮声")
        self.assertEqual(chapter.outline, "")
        self.assertEqual(chapter.clues, [])
        self.assertEqual(chapter.content, "")
        self.assertFalse(chapter.is_written)

    def test_blank_content_is_not_written(self) -> None:
        self.assertFalse(Chapter(index=1, title="潮声", content=" \n\t").is_written)

    def test_invalid_fields(self) -> None:
        invalid_cases = [
            {"index": 0, "title": "潮声"},
            {"index": 1, "title": ""},
            {"index": 1, "title": "潮声", "unknown": 1},
            {"index": 1, "title": "潮声", "outline": ["要点一", "要点二"]},
        ]
        for payload in invalid_cases:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                Chapter(**payload)


class NovelOutlineTestCase(unittest.TestCase):
    def test_planning_stage_all_unwritten(self) -> None:
        novel = make_novel()
        self.assertFalse(novel.is_complete)
        self.assertEqual(len(novel.unwritten_chapters), 3)
        self.assertIsNotNone(novel.next_chapter)
        self.assertEqual(novel.next_chapter.index if novel.next_chapter else None, 1)
        self.assertTrue(all(chapter.content == "" for chapter in novel.chapters))

    def test_writing_stage_fills_chapter_by_chapter(self) -> None:
        novel = make_novel()
        first = novel.chapters[0].model_copy(
            update={"content": "第一章 潮声\n\n雨落在档案库的铁皮屋顶上。"}
        )
        novel = novel.model_copy(update={"chapters": [first, *novel.chapters[1:]]})

        self.assertTrue(novel.chapters[0].is_written)
        self.assertFalse(novel.chapters[1].is_written)
        self.assertIsNotNone(novel.next_chapter)
        self.assertEqual(novel.next_chapter.index if novel.next_chapter else None, 2)

    def test_export_stage_all_written(self) -> None:
        novel = make_novel()
        chapters = [
            chapter.model_copy(update={"content": f"第{chapter.index}章正文"})
            for chapter in novel.chapters
        ]
        full = novel.model_copy(update={"chapters": chapters})

        self.assertTrue(full.is_complete)
        self.assertEqual(full.unwritten_chapters, [])
        self.assertIsNone(full.next_chapter)

    def test_duplicate_index_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            NovelOutline(
                title="t",
                theme="t",
                summary="s",
                chapters=[Chapter(index=1, title="a"), Chapter(index=1, title="b")],
            )

    def test_unordered_chapters_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            NovelOutline(
                title="t",
                theme="t",
                summary="s",
                chapters=[Chapter(index=2, title="a"), Chapter(index=1, title="b")],
            )

    def test_missing_required_fields(self) -> None:
        with self.assertRaises(ValidationError):
            NovelOutline(title="t", theme="t")

    def test_json_schema_generation(self) -> None:
        novel_schema = NovelOutline.model_json_schema()
        chapter_schema = Chapter.model_json_schema()

        self.assertIn("chapters", novel_schema["properties"])
        self.assertEqual(chapter_schema["properties"]["outline"]["type"], "string")
        self.assertEqual(chapter_schema["properties"]["content"]["default"], "")


if __name__ == "__main__":
    unittest.main()
