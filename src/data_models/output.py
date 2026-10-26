from typing import Any
from pydantic import BaseModel


class FunctionCallResult(BaseModel):
    """
    One generated function call, as written to the output file.

    The output schema is fixed by the subject: prompt, function name,
    parameters.
    """

    prompt: str
    name: str
    parameters: dict[str, Any]
