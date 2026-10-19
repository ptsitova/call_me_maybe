from pydantic import BaseModel


class Parameter(BaseModel):
    """Represents a function parameter"""

    type: str
