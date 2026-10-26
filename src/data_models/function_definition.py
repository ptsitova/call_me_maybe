from pydantic import BaseModel
from src.data_models.parameter import Parameter


class FunctionDefinition(BaseModel):
    """
    Represents a valid function that the LLM can call.

    One entry from the functions definition file, validated on
    construction: pydantic rejects a missing name/description/
    parameters/returns, or a parameters value that is not a mapping
    of names to Parameter models, before the pipeline ever runs.
    """

    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: Parameter
