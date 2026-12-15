from typing import Annotated

from pydantic import BaseModel, Field, field_validator

Cell = Annotated[str, Field(max_length=300)]
Row = Annotated[list[Cell], Field(max_length=30)]


class AnswerRequest(BaseModel):
    pre_text: str = Field(default="", max_length=20_000)
    table: list[Row] = Field(max_length=500)
    post_text: str = Field(default="", max_length=20_000)
    question: str = Field(min_length=1, max_length=2_000)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class StepOut(BaseModel):
    op: str
    args: list[str]
    result: float | str


class AnswerResponse(BaseModel):
    program: str | None
    steps: list[StepOut]
    answer: float | str | None
    error: str | None
    latency_ms: float
    trimmed: bool
