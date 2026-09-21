import json
from typing import Any
from src.data_models.function_definition import FunctionDefinition
from src.decoder.constrained_decoder import is_valid_json_prefix


def is_valid_function_call_prefix(text: str,
                                  functions: list[FunctionDefinition]) -> bool:
    """Return True if text can become a valid function call"""
    if not is_valid_json_prefix(text):
        return False

    if not text:
        return True

    try:
        data = json.loads(text)

    except json.JSONDecodeError:
        return _is_valid_incomplete_call(text, functions)

    return _is_valid_complete_call(data, functions)


def _is_valid_complete_call(data: Any,
                            functions: list[FunctionDefinition]) -> bool:
    """Validate a complete generated function call"""
    if not isinstance(data, dict):
        return False

    if set(data.keys()) != {"name", "parameters"}:
        return False

    function = _find_function(data["name"], functions)
    parameters = data["parameters"]

    if function is None or not isinstance(parameters, dict):
        return False
    # if not isinstance(parameters, dict):
    #     return False

    expected_parameters = function.parameters

    if set(parameters.keys()) != set(expected_parameters.keys()):
        return False

    for parameter_name, parameter_definition in expected_parameters.items():
        value = parameters[parameter_name]

        if not _matches_type(value, parameter_definition.type):
            return False

    return True


def _find_function(name: Any,
                   functions: list[FunctionDefinition]) -> FunctionDefinition | None:
    """Find a function definition by name"""
    if not isinstance(name, str):
        return None

    for function in functions:
        if function.name == name:
            return function

    return None


def _matches_type(value: Any, expected_type: str) -> bool:
    """Return True if a value matches the expected parameter type"""
    if expected_type == "string":
        return isinstance(value, str)

    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)

    if expected_type == "boolean":
        return isinstance(value, bool)

    return False


def _is_valid_incomplete_call(text: str,
                              functions: list[FunctionDefinition]) -> bool:
    """Validate the schema of an incomplete function call"""
    if not text.startswith("{"):
        return False

    if '"name"' not in text:
        return _valid_name_prefix(text)

    name = _extract_complete_name(text)

    if name is None:
        return _valid_name_prefix(text)

    function = _find_function(name, functions)

    if function is None:
        return False

    if '"parameters"' not in text:
        return _valid_parameters_key_prefix(text)

    return _valid_parameters_prefix(text, function)


def _valid_name_prefix(text: str) -> bool:
    """Return True if the beginning of the name field is valid"""
    allowed_prefixes = (
        "{",
        '{"',
        '{"n',
        '{"na',
        '{"nam',
        '{"name',
        '{"name"',
        '{"name":',
        '{"name":"',
    )

    if text in allowed_prefixes:
        return True

    if text.startswith('{"name":"'):
        return True

    return False


def _extract_complete_name(text: str) -> str | None:
    """Extract a completed function name from the generated JSON"""
    marker = '"name":"'

    if marker not in text:
        return None

    start = text.find(marker) + len(marker)
    end = text.find('"', start)

    if end == -1:
        return None

    return text[start:end]


def _valid_parameters_key_prefix(text: str) -> bool:
    """Return True if the parameters key is being generated"""
    name_end = text.find('","parameters')

    if name_end != -1:
        return True

    return text.endswith(",")


def _valid_parameters_prefix(text: str,
                             function: FunctionDefinition) -> bool:
    """Validate the parameters section of an incomplete call"""
    try:
        parameters_start = text.index('"parameters":')
    except ValueError:
        return False

    parameters_text = text[parameters_start + len('"parameters":'):]

    if parameters_text in ("", "{"):
        return True

    if not parameters_text.startswith("{"):
        return False

    # Once we have a complete JSON object, validate its contents
    try:
        parameters = json.loads(parameters_text)
    except json.JSONDecodeError:
        return _valid_partial_parameters(parameters_text, function)

    if not isinstance(parameters, dict):
        return False

    expected = function.parameters

    if set(parameters.keys()) != set(expected.keys()):
        return False

    for name, definition in expected.items():
        if not _matches_type(parameters[name], definition.type):
            return False

    return True


def _valid_partial_parameters(text: str,
                              function: FunctionDefinition) -> bool:
    """Validate an incomplete parameters object"""
    if text == "{":
        return True

    content = text[1:]

    if not content:
        return True

    expected_names = list(function.parameters.keys())

    for index, parameter_name in enumerate(expected_names):
        key_prefix = f'"{parameter_name}"'

        if content.startswith(key_prefix):
            after_key = content[len(key_prefix):]

            if after_key == "":
                return True

            if after_key == ":":
                return True

            if after_key.startswith(":"):
                value_text = after_key[1:]

                if value_text == "":
                    return True

                if index == 0:
                    return _valid_parameter_value_prefix(
                        value_text,
                        function.parameters[parameter_name].type,
                    )

                return _valid_parameter_value_prefix(
                    value_text,
                    function.parameters[parameter_name].type,
                )

    return _valid_parameter_name_prefix(
        content,
        expected_names,
    )


def _valid_parameter_name_prefix(content: str,
                                 expected_names: list[str]) -> bool:
    """Validate a partial parameter name"""
    if not content.startswith('"'):
        return False

    partial = content[1:]

    for name in expected_names:
        if name.startswith(partial):
            return True

    return False


def _valid_parameter_value_prefix(value_text: str,
                                  expected_type: str) -> bool:
    """Validate a partial parameter value"""
    if expected_type == "string":
        return value_text.startswith('"')

    if expected_type in {"number", "integer"}:
        return (
            value_text[0].isdigit()
            or value_text[0] in "-."
        )

    if expected_type == "boolean":
        return value_text.startswith(("t", "f"))

    return False
