import json
from typing import Any, Optional
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_state import SchemaContext, SchemaState
from src.decoder.constrained_decoder import is_valid_json_prefix


def _function_name_state(prefix: str,
                         functions: list[FunctionDefinition]) -> SchemaContext:
    """Validate a partial function name"""
    if any(function.name.startswith(prefix) for function in functions):
        return SchemaContext(SchemaState.EXPECTING_FUNCTION_NAME)

    return SchemaContext(SchemaState.INVALID)


def _function_exists(name: str,
                     functions: list[FunctionDefinition]) -> bool:
    """Return whether a function with the given name exists"""
    return any(function.name == name for function in functions)


def get_schema_state(text: str,
                       functions: list[FunctionDefinition]) -> SchemaContext:
    """Determine the current state of a function-call JSON prefix"""
    if not text:
        return SchemaContext(SchemaState.ROOT)

    if text == "{":
        return SchemaContext(SchemaState.EXPECTING_NAME)

    name_prefix = '{"name"'

    if text.startswith(name_prefix):
        remainder = text[len(name_prefix):]

        if remainder == "":
            return SchemaContext(SchemaState.EXPECTING_FUNCTION_NAME)

    # We need to determine whether we are currently inside the function name string
    if text.startswith('{"name":"'):
        function_name_prefix = text[len('{"name":"'):]

        if '"' not in function_name_prefix:
            return _function_name_state(function_name_prefix, functions)

        function_name = function_name_prefix.split('"', 1)[0]

        if not _function_exists(function_name, functions):
            return SchemaContext(SchemaState.INVALID)

        after_name = function_name_prefix[len(function_name):]

        if after_name == '"':
            return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                 function_name=function_name)

        if after_name.startswith('",'):
            remainder = after_name[2:]

            if remainder == "":
                return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                     function_name=function_name)

    if text.startswith('{"name":"'):
        function_name_prefix = text[len('{"name":"'):]

        if '"' not in function_name_prefix:
            return _function_name_state(function_name_prefix, functions)

        function_name, remainder = function_name_prefix.split('"', 1)

        if not _function_exists(function_name, functions):
            return SchemaContext(SchemaState.INVALID)

        if remainder == "":
            return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                 function_name=function_name)

        if remainder == ',"':
            return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                 function_name=function_name)

        if remainder.startswith(',"'):
            key_prefix = remainder[2:]

            if key_prefix == "parameters":
                return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                     function_name=function_name)

            if "parameters".startswith(key_prefix):
                return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                     function_name=function_name)

        if remainder.startswith(',"parameters"'):
            after_key = remainder[len(',"parameters"'):]

            if after_key == "":
                return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                     function_name=function_name)

            if after_key == ":":
                return SchemaContext(SchemaState.EXPECTING_PARAMETERS_OBJECT,
                                     function_name=function_name)

            if after_key == ":{":
                return SchemaContext(SchemaState.EXPECTING_PARAMETER_NAME,
                                     function_name=function_name)

    return SchemaContext(SchemaState.INVALID)


def get_function_name_prefix(text: str,
                             functions: list[FunctionDefinition]) -> Optional[str]:
    """Return the partial function name if the text matches one"""
    prefix = text[len('{"name":"'):]

    for function in functions:
        if function.name.startswith(prefix):
            return prefix

    return None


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
    name_prefix = '{"name":"'

    if not text.startswith(name_prefix):
        return False

    name_text = text[len(name_prefix):]

    # The function name is still being generated
    if '"' not in name_text:
        return _valid_name_prefix(text, functions)

    name, remainder = name_text.split('"', 1)

    function = _find_function(name, functions)

    if function is None:
        return False

    # Function name is complete
    # The next part must begin with ,"parameters"
    if remainder == "":
        return True

    if remainder == ",":
        return True

    parameter_key_prefix = ',"parameters"'

    if parameter_key_prefix.startswith(remainder):
        return True

    if remainder.startswith(parameter_key_prefix):
        return _valid_parameters_key_prefix(text)

    return False


def _valid_name_prefix(text: str,
                       functions: list[FunctionDefinition]) -> bool:
    """Return True if the partial function name matches a known function"""
    prefix = '{"name":"'

    if not text.startswith(prefix):
        return False

    partial_name = text[len(prefix):]

    for function in functions:
        if function.name.startswith(partial_name):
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

    # The value has not started yet
    if parameters_text == "":
        return True

    # The parameters value must be a JSON object
    if not parameters_text.startswith("{"):
        return False

    if parameters_text == "{":
        return True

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
            value_text[0] in "0123456789"
            or value_text[0] in "-."
        )

    if expected_type == "boolean":
        return value_text.startswith(("t", "f"))

    return False
