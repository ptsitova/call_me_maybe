from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class Prompt(BaseModel):
    """Represent a single user prompt and its function-calling state.

    Holds the raw prompt text and the selected function name (if any)
    and extracted parameters, and builds the chat-formatted
    system/user prompts sent to the LLM at each stage.

    Attributes:
        prompt (str): The raw user prompt text
        name (str): Name of the function selected for this prompt
        parameters (dict[str, Any]): Extracted parameters for the function
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(default="")
    name: str = Field(default="")
    parameters: dict[str, Any] = Field(default_factory=dict)
