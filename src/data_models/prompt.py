from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class Prompt(BaseModel):
    """
    Represent a single user prompt from the input file.

    extra="forbid" is the important setting: without it, an entry with
    a typo or wrong key ({"text": "hi"} instead of {"prompt": "hi"})
    would silently load with all-empty fields and produce a garbage
    output entry. With it, the entry is rejected and reported.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(default="")
    name: str = Field(default="")
    parameters: dict[str, Any] = Field(default_factory=dict)
