from pydantic import BaseModel


class Parameter(BaseModel):
    """
    Represents a function parameter (or return value) declaration.

    Attributes:
        type: The JSON-schema type this value must have. Only
            "number", "integer", "string" and "boolean" are
            supported: each has a validator in schema_validator.py,
            and anything else is rejected at load time by
            validate_function_definitions.
    """

    type: str
