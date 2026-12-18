from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class RewrittenQuestion:
    original: str
    text: str
    time_context: str


class QuestionRewriter:
    """Inject generic date context so the model resolves relative time itself."""

    TIME_CONTEXT_TEMPLATE = (
        "当前日期：{today}。\n"
        "时间解释规则：问题中的相对时间（例如去年、上月、近三年、同期、今年以来等）"
        "一律按当前日期计算；不要以检索文档中出现的年份作为‘今年’重新锚定，"
        "也不要把文档里的‘比上年’自动等同于用户问题里的‘去年’。"
    )

    def __init__(self, today: Optional[date] = None):
        self.today = today or date.today()

    def rewrite(self, question: str) -> RewrittenQuestion:
        context = self.TIME_CONTEXT_TEMPLATE.format(today=self.today.isoformat())
        return RewrittenQuestion(
            original=question,
            text=f"{question}\n{context}",
            time_context=context,
        )
