from dataclasses import dataclass
from enum import Enum
from typing import Optional


class SchemaState(str, Enum):
    """Represents the current position in a function-call JSON object"""

    # ---------------------- The states in the order the JSON skeleton is built
    ROOT = "root"
    EXPECTING_NAME = "expecting_name"
    EXPECTING_FUNCTION_NAME = "expecting_function_name"
    EXPECTING_PARAMETERS_KEY = "expecting_parameters_key"
    EXPECTING_PARAMETERS_OBJECT = "expecting_parameters_object"
    EXPECTING_PARAMETER_NAME = "expecting_parameter_name"
    EXPECTING_PARAMETER_VALUE = "expecting_parameter_value"
    EXPECTING_PARAMETER_SEPARATOR = "expecting_parameter_separator"
    EXPECTING_FUNCTION_CALL_END = "expecting_function_call_end"
    COMPLETE = "complete"
    INVALID = "invalid"


@dataclass
class SchemaContext:
    """
    Stores information about the current function-call schema state.

    Carries the state plus what has been decided so far, so callers
    never re-parse the text themselves: once the function name is
    known, it is attached to every later state; likewise the current
    parameter name once generation moves inside its value.
    """

    state: SchemaState
    function_name: Optional[str] = None
    parameter_name: Optional[str] = None
