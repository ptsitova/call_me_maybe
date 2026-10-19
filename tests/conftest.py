import json
import pytest
from pathlib import Path
from src.data_models.function_definition import FunctionDefinition
from src.data_models.parameter import Parameter


@pytest.fixture
def add_function() -> FunctionDefinition:
    """A function with two numeric parameters."""
    return FunctionDefinition(
        name="fn_add_numbers",
        description="Add two numbers together.",
        parameters={
            "a": Parameter(type="number"),
            "b": Parameter(type="number"),
        },
        returns=Parameter(type="number"),
    )


@pytest.fixture
def no_param_function() -> FunctionDefinition:
    """A function with zero parameters."""
    return FunctionDefinition(
        name="fn_get_time",
        description="Return the current time.",
        parameters={},
        returns=Parameter(type="string"),
    )


@pytest.fixture
def bool_function() -> FunctionDefinition:
    """A function with boolean and string parameters."""
    return FunctionDefinition(
        name="fn_set_flag",
        description="Set a flag with a message.",
        parameters={
            "enabled": Parameter(type="boolean"),
            "message": Parameter(type="string"),
        },
        returns=Parameter(type="string"),
    )


@pytest.fixture
def functions(add_function, no_param_function, bool_function) -> list:
    """All test function definitions."""
    return [add_function, no_param_function, bool_function]


@pytest.fixture
def write_json(tmp_path: Path):
    """Factory fixture: write data to a temp JSON file, return its path."""
    def _write(data, name: str = "data.json") -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path
    return _write


@pytest.fixture
def write_raw(tmp_path: Path):
    """Factory fixture: write raw text to a temp file, return its path."""
    def _write(text: str, name: str = "data.json") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path
    return _write
