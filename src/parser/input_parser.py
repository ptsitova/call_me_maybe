import json
from pathlib import Path
from pydantic import ValidationError
from src.exceptions import CustomParseError
from src.data_models.function_definition import FunctionDefinition
from src.data_models.prompt import Prompt


# ----------------------------------- Types that the state machine can validate
# ------------ Anything else is rejected at load time, before running the model
ACCEPTED_TYPES = {"string",
                  "number",
                  "integer",
                  "boolean",
                  }


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """
    Load and validate function definitions from a JSON file.

    Args:
        path: Path to the functions definition JSON file.

    Returns:
        The validated list of function definitions.

    Raises:
        CustomParseError: On any load or validation failure.
    """

    data = load_json_file(path)

    # ------ Checks if the input file contains an array of function definitions
    if not isinstance(data, list):
        raise CustomParseError(
            "Function definitions must be stored as a JSON array."
        )
    # ------------------------- Validate every entry through the pydantic model
    try:
        return [FunctionDefinition.model_validate(function)
                for function in data]
    except ValidationError as e:
        raise CustomParseError("Invalid function definition.") from e


def load_prompts(path: Path) -> list[Prompt]:
    """
    Load prompts from a JSON file.

    Args:
        path: Path to the input prompts JSON file.

    Returns:
        The validated list of prompts.

    Raises:
        CustomParseError: On any load or validation failure.
    """

    data = load_json_file(path)

    # ------------------- Checks if the input file contains an array of prompts
    if not isinstance(data, list):
        raise CustomParseError(
            "Function calling tests (prompts) must be stored as a JSON array."
        )

    # ------------------------- Validate every entry through the pydantic model
    try:
        return [Prompt.model_validate(prompt)
                for prompt in data]
    except ValidationError as e:
        raise CustomParseError("Invalid prompt definition.") from e


def load_json_file(path: Path) -> object:
    """
    Read and parse a JSON file into a list.

    Args:
        path: Path to the JSON file to read.

    Returns:
        The parsed JSON content.

    Raises:
        CustomParseError: If the file is missing, unreadable, is not
            valid JSON, or is not a JSON array.
    """

    data = 0

    if not path.exists():
        raise CustomParseError(f"File not found: {path}")

    if path.stat().st_size == 0:
        raise CustomParseError(f"File contains no data: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except PermissionError:
        raise CustomParseError(f"Permission denied: {path}")

    except json.JSONDecodeError as e:
        raise CustomParseError(f"Invalid JSON in file: {path}") from e

    return data


def validate_type(value_type: str, context: str) -> None:
    """
    Validate that a type is supported.

    Args:
        value_type: The type to check.
        context: What the type describes, used in the error message
            (e.g. "parameter 'a'" or "return").

    Raises:
        CustomParseError: If the type is not in ACCEPTED_TYPES.
    """

    if value_type not in ACCEPTED_TYPES:
        raise CustomParseError(f"Unsupported {context} type: {value_type}")


def validate_function_definition(function: FunctionDefinition) -> None:
    """
    Validate that function names are unique.

    Args:
        functions: Loaded function definitions.

    Raises:
        CustomParseError: If any name appears twice.
    """

    # --------------- Check every declared parameter type, then the return type
    for parameter_name, parameter in function.parameters.items():
        validate_type(parameter.type, f"parameter '{parameter_name}'")

    validate_type(function.returns.type, "return")


def validate_unique_function_names(
        functions: list[FunctionDefinition]
        ) -> None:
    """
    Validate that function names are unique.

    Args:
        functions: Loaded function definitions.

    Raises:
        CustomParseError: If any name appears twice.
    """

    # --------------- A set drops duplicates,and length mismatch finds them all
    names = [function.name for function in functions]

    if len(names) != len(set(names)):
        raise CustomParseError("Function names must be unique.")


def validate_function_definitions(functions: list[FunctionDefinition]) -> None:
    """
    Validate all provided function definitions.

    Runs the full set of checks: unique names, and supported parameter/return
    types for every function. Called once from main() right after loading,
    so all schema problems surface before any LLM time is spent.

    Args:
        functions: Loaded function definitions.

    Raises:
        CustomParseError: If any check fails.
    """

    # ----------------------- Whole-file checks first, then per-function checks
    validate_unique_function_names(functions)

    for function in functions:
        validate_function_definition(function)
