from typing import Any
from pydantic import BaseModel


class FunctionCallResult(BaseModel):
    """Represents a generated function call"""

    prompt: str
    name: str
    parameters: dict[str, Any]
