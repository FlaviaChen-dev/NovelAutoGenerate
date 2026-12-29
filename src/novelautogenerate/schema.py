"""小说系统的数据结构。

规划阶段生成 :class:`NovelOutline`（章节 ``content`` 为空），写作阶段逐章把 ``content`` 填满，
最后整体交给导出。章节始终是同一个 :class:`Chapter` 模型，不为"已写完的章节"单独建类。
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Chapter(BaseModel):
    """单章：大纲信息 + 正文。``content`` 从空字符串逐步变成完整正文。"""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1, description="章节序号，从1开始")
    title: str = Field(min_length=1, description="本章标题")
    outline: str = Field(default="", description="本章要写的情节要点，3~5 句话")
    clues: list[str] = Field(default_factory=list, description="可选的线索")
    content: str = Field(default="", description="本章正文；规划阶段为空字符串，写作阶段填入")

    @property
    def is_written(self) -> bool:
        """正文是否已有实质内容（只含空白字符视为未写）。"""
        return bool(self.content.strip())


class NovelOutline(BaseModel):
    """一本小说的大纲：标题、主题、全书梗概以及按顺序排列的章节。"""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, description="书名")
    theme: str = Field(min_length=1, description="全书主题")
    summary: str = Field(min_length=1, description="全书梗概")
    chapters: list[Chapter] = Field(default_factory=list, description="章节列表，需按 index 升序排列")

    @model_validator(mode="after")
    def _validate_chapters(self) -> "NovelOutline":
        indexes = [chapter.index for chapter in self.chapters]
        if len(indexes) != len(set(indexes)):
            raise ValueError("章节的 index 必须唯一")
        if indexes != sorted(indexes):
            raise ValueError("chapters 必须按 index 升序排列")
        return self

    @property
    def unwritten_chapters(self) -> list[Chapter]:
        """写作阶段的待写队列。"""
        return [chapter for chapter in self.chapters if not chapter.is_written]

    @property
    def next_chapter(self) -> Chapter | None:
        """逐章写作时下一章要写的章节；全部写完时为 None。"""
        return next((chapter for chapter in self.chapters if not chapter.is_written), None)

    @property
    def is_complete(self) -> bool:
        """全部章节是否都已写完。"""
        return all(chapter.is_written for chapter in self.chapters)
