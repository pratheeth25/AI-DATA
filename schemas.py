from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class Answer(BaseModel):
    answer: str = Field(min_length=1)


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operation: Literal["fill_median","fill_mode","deduplicate","normalize","trim","convert_numeric","standardize_date","recalculate","quarantine","flag"]
    column: str
    explanation: str = Field(min_length=1, max_length=300)
    risk: Literal["low","medium","high"]


class Plan(BaseModel):
    recommendations: list[Recommendation] = Field(min_length=1, max_length=12)
