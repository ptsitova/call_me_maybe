from src.data_models.parameter import Parameter
from pydantic import BaseModel


class FunctionDefinition(BaseModel):
    """Represents a valid function that the LLM can call"""

    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: Parameter
