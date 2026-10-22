import json
from typing import Optional
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_state import SchemaContext, SchemaState


def _get_function(
        name: str,
        functions: list[FunctionDefinition]
        ) -> Optional[FunctionDefinition]:
    """
    Return a function definition by name.

    Args:
        name: Function name to find.
        functions: Available function definitions.

    Returns:
        The matching function definition, or None if not found.
    """

    for function in functions:
        if function.name == name:
            return function

    return None


def _function_name_state(prefix: str,
                         functions: list[FunctionDefinition]) -> SchemaContext:
    """
    Determine the state of a partial function name.

    Args:
        prefix: Partial function name.
        functions: Available function definitions.

    Returns:
        Schema context describing whether the prefix is still valid.
    """

    if any(function.name.startswith(prefix) for function in functions):
        return SchemaContext(SchemaState.EXPECTING_FUNCTION_NAME)

    return SchemaContext(SchemaState.INVALID)


def _parameter_name_state(prefix: str,
                          function: FunctionDefinition,
                          seen_parameters: set[str]) -> SchemaContext:
    """
    Determine the state of a partial parameter name.

    Args:
        prefix: Partial parameter name.
        function: Function whose parameters are being generated.
        seen_parameters: Parameters already generated in the object.

    Returns:
        Schema context describing whether the parameter name is valid.
    """

    # ------------- Parameter must not be generated already, rejects duplicates
    if any(
            name.startswith(prefix) and name not in seen_parameters
            for name in function.parameters
            ):
        return SchemaContext(SchemaState.EXPECTING_PARAMETER_NAME)

    return SchemaContext(SchemaState.INVALID)


def _is_complete_value(value: str,
                       parameter_type: str) -> bool:
    """
    Return whether a value is a complete JSON value.

    Args:
        value: JSON value text.
        parameter_type: Expected schema type.

    Returns:
        True if the value is complete and has the expected type.
    """

    if not value:
        return False

    # ------------- Using Python's own JSON parser to do the final syntax check
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False

    # --------------------------------------------------- Type check per schema
    if parameter_type == "number":
        return (isinstance(parsed, (int, float))
                and not isinstance(parsed, bool))

    if parameter_type == "integer":
        return isinstance(parsed, int) and not isinstance(parsed, bool)

    if parameter_type == "boolean":
        return isinstance(parsed, bool)

    if parameter_type == "string":
        return isinstance(parsed, str)

    return False


def _is_valid_integer_prefix(value: str) -> bool:
    """
    Check whether text can become a valid JSON integer.

    Args:
        value: Partial integer value.

    Returns:
        True if the value can still become a valid integer.
    """

    if not value:
        return True

    if value == "-":
        return True

    if value.startswith("-"):
        value = value[1:]

    if not value:
        return True

    if not value.isdigit():
        return False

    # ------------------------------- JSON forbids leading zeros. 01 is invalid
    if len(value) > 1 and value.startswith("0"):
        return False

    return True


def _is_valid_number_prefix(value: str) -> bool:
    """
    Check whether text can become a valid JSON number.

    Handles the full JSON number (float) grammar: optional minus, integer part,
    optional fraction, optional exponent (which may carry its own sign)

    Args:
        value: Partial number value.

    Returns:
        True if the value can still become a valid number.
    """

    if not value:
        return True

    if value == "-":
        return True

    if value.startswith("-"):
        value = value[1:]

    if not value:
        return True

    # -------- Leading zero is fine for floats, but should be followed by '.eE'
    if value.startswith("0") and len(value) > 1:
        if value[1] not in ".eE":
            return False

    # ------------------- Double check. Now the first character must be a digit
    if not value[0].isdigit():
        return False
    # ------------------------------------------------- I am not strong in math
    # ------------------- The edge case I found when accepting exponent markers
    exponent_index: Optional[int] = None

    for index, character in enumerate(value):
        if character in "eE":
            if exponent_index is not None:
                return False

            exponent_index = index

    mantissa = value if exponent_index is None else value[:exponent_index]

    if not mantissa:
        return False

    if "." in mantissa:
        before_decimal, after_decimal = mantissa.split(".", 1)

        if not before_decimal.isdigit():
            return False

        if after_decimal and not after_decimal.isdigit():
            return False
    elif not mantissa.isdigit():
        return False

    if exponent_index is None:
        return True

    exponent = value[exponent_index + 1:]

    if exponent in {"", "+", "-"}:
        return True

    if exponent[0] in "+-":
        return exponent[1:].isdigit()

    return exponent.isdigit()
    # return value.isdigit()


def _is_valid_boolean_prefix(value: str) -> bool:
    """
    Check whether text can become a JSON boolean.

    Args:
        value: Partial boolean value.

    Returns:
        True if the value can still become true or false.
    """

    return "true".startswith(value) or "false".startswith(value)


def _is_valid_string_prefix(value: str) -> bool:
    """
    Check whether text can become a JSON string.

    Args:
        value: Partial JSON string.

    Returns:
        True if the value can still become a valid JSON string.
    """

    # --------------------------------------- Must start with the opening quote
    if not value.startswith('"'):
        return False

    # ------------------------------------- Track if previous character was '\'
    escaped = False
    # -------------------- Check characters after \\, should be allowed by JSON
    for character in value[1:]:
        if escaped:
            if character not in '"\\/bfnrtu':
                return False
            escaped = False
            continue

        if character == "\\":
            escaped = True
            continue

        # ------------ Closing quote not after \\, string is complete and valid
        if character == '"':
            return True

    return True


def _is_valid_value_prefix(value: str,
                           parameter_type: str) -> bool:
    """
    Check whether a value can become the expected type.

    Args:
        value: Partial JSON value.
        parameter_type: Expected parameter type.

    Returns:
        True if the value is a valid prefix for the expected type.
    """

    if parameter_type == "string":
        return _is_valid_string_prefix(value)

    if parameter_type == "number":
        return _is_valid_number_prefix(value)

    if parameter_type == "integer":
        return _is_valid_integer_prefix(value)

    if parameter_type == "boolean":
        return _is_valid_boolean_prefix(value)

    return False


def _read_string(text: str,
                 start: int) -> tuple[Optional[str], Optional[int]]:
    """
    Read a JSON string from text.

    Args:
        text: Text containing the string.
        start: Position of the opening quote.

    Returns:
        A tuple containing the string contents and the position after
        the closing quote. If the string is incomplete, returns the
        partial contents and None.
    """

    # --------- Check text & start arguments, must point us at an opening quote
    if start >= len(text) or text[start] != '"':
        return None, None

    characters: list[str] = []
    escaped = False

    for position in range(start + 1, len(text)):
        character = text[position]

        if escaped:
            characters.append(character)
            escaped = False
            continue

        if character == "\\":
            characters.append(character)
            escaped = True
            continue

        if character == '"':
            return "".join(characters), position + 1

        characters.append(character)

    return "".join(characters), None


def _read_value_end(text: str,
                    start: int,
                    parameter_type: str) -> tuple[bool, bool, int]:
    """
    Read a parameter value prefix.

    Args:
        text: Complete generated prefix.
        start: Position where the value begins.
        parameter_type: Expected parameter type.

    Returns:
        A tuple of:
        - whether the value is valid,
        - whether the value is complete,
        - the position after the value.
    """

    value_text = text[start:]
    # ------------------------------------- STRING. Looking for the closing '"'
    if parameter_type == "string":
        if not value_text.startswith('"'):
            return False, False, start

        escaped = False

        for offset, character in enumerate(value_text[1:], start=1):
            if escaped:
                escaped = False
                continue

            if character == "\\":
                escaped = True
                continue

            if character == '"':
                end = start + offset + 1
                value = text[start:end]

                return (_is_valid_value_prefix(value, parameter_type),
                        True,
                        end)

        return (_is_valid_value_prefix(value_text, parameter_type),
                False,
                len(text))
    # ------------------------ NUMBER, INTEGER or BOOLEAN. Looking for the ',}'
    if parameter_type in {"number", "integer", "boolean"}:
        end = start

        while end < len(text) and text[end] not in ",}":
            end += 1

        value = text[start:end]

        if not _is_valid_value_prefix(value, parameter_type):
            return False, False, end

        complete = _is_complete_value(value, parameter_type)

        return True, complete, end
    # ------------------------------------- Unknown parameter type: never valid
    return False, False, start


def _parse_parameters_prefix(text: str,
                             function: FunctionDefinition,
                             function_name: str) -> SchemaContext:
    """
    Determine the schema state inside the parameters object.

    Walks the "parameters" JSON object character by character: each parameter
    name, colon, value, and separator is validated against the function's
    declared schema. Every exit point returns a SchemaContext telling decoder
    what kind of token may come next, or INVALID if the text has wandered off
    the only allowed path.

    Args:
        text: Text beginning with the opening parameter-object brace.
        function: Selected function definition.
        function_name: Selected function name.

    Returns:
        Current schema context.
    """
    # ------- In case of the only '{' character, function or expects parameters
    if text == "{":
        if function.parameters:
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_NAME,
                                 function_name=function_name)
        # --------------------------------------- or expects closing the object
        return SchemaContext(SchemaState.EXPECTING_FUNCTION_CALL_END,
                             function_name=function_name)

    # --------------------------------------------- Check if it starts with '{'
    if not text.startswith("{"):
        return SchemaContext(SchemaState.INVALID)

    position = 1
    seen_parameters: set[str] = set()

    # --------------------------- Each iteration consumes one "name":value pair
    while True:
        # ------------------- Text ends here: waiting for parameter name or '}'
        if position >= len(text):
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_NAME,
                                 function_name=function_name)
        # ======================================================= OPTION 1: '}'
        if text[position] == "}":
            # --------------- Every declared parameter must have been generated
            if seen_parameters != set(function.parameters):
                return SchemaContext(SchemaState.INVALID)

            position += 1
            # ------------------------------ End of text: expect the last brace
            if position == len(text):
                return SchemaContext(SchemaState.EXPECTING_FUNCTION_CALL_END,
                                     function_name=function_name)

            if text[position] == "}":
                position += 1

                if position == len(text):
                    return SchemaContext(SchemaState.COMPLETE,
                                         function_name=function_name)

            return SchemaContext(SchemaState.INVALID)

        # ============================================ OPTION 2: parameter name
        if text[position] != '"':
            return SchemaContext(SchemaState.INVALID)

        # --------- Read the name, key_end is None while the string is not over
        parameter_name, key_end = _read_string(text, position)

        if key_end is None:
            if parameter_name is None:
                return SchemaContext(SchemaState.INVALID)
            # --------------------------------- Parameter name is still partial
            return _parameter_name_state(parameter_name,
                                         function,
                                         seen_parameters)

        if parameter_name is None:
            return SchemaContext(SchemaState.INVALID)

        if parameter_name not in function.parameters:
            return SchemaContext(SchemaState.INVALID)

        if parameter_name in seen_parameters:
            return SchemaContext(SchemaState.INVALID)

        position = key_end

        # -------------- Text ends right after the name: a colon must come next
        if position == len(text):
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_VALUE,
                                 function_name=function_name,
                                 parameter_name=parameter_name)

        if text[position] != ":":
            return SchemaContext(SchemaState.INVALID)

        position += 1

        # ---------------- Text ends after the colon: the value must start next
        if position == len(text):
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_VALUE,
                                 function_name=function_name,
                                 parameter_name=parameter_name)

        # ----------------------------------------- Get declared parameter type
        parameter_type = function.parameters[parameter_name].type

        # --------------------------------------------- Validate parameter type
        valid, complete, value_end = _read_value_end(text,
                                                     position,
                                                     parameter_type)

        if not valid:
            return SchemaContext(SchemaState.INVALID)

        if not complete:
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_VALUE,
                                 function_name=function_name,
                                 parameter_name=parameter_name)
        # --------------- Value complete: record the parameter and move past it
        seen_parameters.add(parameter_name)
        position = value_end

        if position == len(text):
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_SEPARATOR,
                                 function_name=function_name,
                                 parameter_name=parameter_name)

        if text[position] == "}":
            if seen_parameters != set(function.parameters):
                return SchemaContext(SchemaState.INVALID)

            position += 1

            if position == len(text):
                return SchemaContext(SchemaState.EXPECTING_FUNCTION_CALL_END,
                                     function_name=function_name)

            if text[position] == "}":
                position += 1

                if position == len(text):
                    return SchemaContext(SchemaState.COMPLETE,
                                         function_name=function_name)

            return SchemaContext(SchemaState.INVALID)

        # ------------------------- After a value only ',' character is allowed
        if text[position] != ",":
            return SchemaContext(SchemaState.INVALID)

        position += 1

        # ------------- Text ends after the comma: a new parameter name follows
        if position == len(text):
            return SchemaContext(SchemaState.EXPECTING_PARAMETER_NAME,
                                 function_name=function_name)

        if text[position] == "}":
            return SchemaContext(SchemaState.INVALID)

        # --- All checks passed: loop back and parse the next "name":value pair
        continue


def get_schema_state(text: str,
                     functions: list[FunctionDefinition]) -> SchemaContext:
    """
    Determine the current state of a function-call JSON prefix.

    This is the entry point of the state machine: it validates the fixed
    skeleton of the call (name, parameters) and delegates the inside of the
    parameters object to _parse_parameters_prefix.

    Args:
        text: Generated JSON prefix.
        functions: Available function definitions.

    Returns:
        The schema context for the current prefix.
    """
    # ================================== Nothing generated yet, waiting for '{'
    if not text:
        return SchemaContext(SchemaState.ROOT)

    if not text.startswith("{"):
        return SchemaContext(SchemaState.INVALID)

    if text == "{":
        return SchemaContext(SchemaState.EXPECTING_NAME)

    name_key = '"name"'

    # --------------------------------------- Is it a valid part of the 'name'?
    if len(text) < 1 + len(name_key):
        partial = text[1:]

        if name_key.startswith(partial):
            return SchemaContext(SchemaState.EXPECTING_NAME)

        return SchemaContext(SchemaState.INVALID)

    if text[1:1 + len(name_key)] != name_key:
        return SchemaContext(SchemaState.INVALID)

    position = 1 + len(name_key)

    # ------------------------------ Key 'name' is done: next must be the colon
    if position == len(text):
        return SchemaContext(SchemaState.EXPECTING_FUNCTION_NAME)

    if text[position] != ":":
        return SchemaContext(SchemaState.INVALID)

    position += 1

    # -------------------- Text ends after the colon: the function name is next
    if position == len(text):
        return SchemaContext(SchemaState.EXPECTING_FUNCTION_NAME)

    # ========================== THE FUNCTION NAME: must match a known function
    if text[position] != '"':
        return SchemaContext(SchemaState.INVALID)

    name_start = position
    function_name, name_end = _read_string(text, name_start)

    if name_end is None:
        if function_name is None:
            return SchemaContext(SchemaState.INVALID)

        return _function_name_state(function_name, functions)

    if function_name is None:
        return SchemaContext(SchemaState.INVALID)

    # ------------------- Name complete: must exactly match a declared function
    function = _get_function(function_name, functions)

    if function is None:
        return SchemaContext(SchemaState.INVALID)

    if name_end == len(text):
        return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                             function_name=function_name)

    # ======== The "parameters" key, validated the same way as the 'name' above
    remainder = text[name_end:]

    parameters_key = ',"parameters"'

    if len(remainder) <= len(parameters_key):
        if parameters_key.startswith(remainder):
            return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                                 function_name=function_name)

        return SchemaContext(SchemaState.INVALID)

    if not remainder.startswith(parameters_key):
        return SchemaContext(SchemaState.INVALID)

    position = name_end + len(parameters_key)

    if position == len(text):
        return SchemaContext(SchemaState.EXPECTING_PARAMETERS_KEY,
                             function_name=function_name)

    if text[position] != ":":
        return SchemaContext(SchemaState.INVALID)

    position += 1

    if position == len(text):
        return SchemaContext(SchemaState.EXPECTING_PARAMETERS_OBJECT,
                             function_name=function_name)

    parameters_text = text[position:]

    # ========= THE PARAMETERS OBJECT: dedicated parser, which knows the schema
    if not parameters_text.startswith("{"):
        return SchemaContext(SchemaState.INVALID)

    return _parse_parameters_prefix(parameters_text,
                                    function,
                                    function_name)


def is_valid_function_call_prefix(text: str,
                                  functions: list[FunctionDefinition]) -> bool:
    """
    Return whether text can become a schema-valid function call.

    This is the boolean interface over the state machine, used by the
    decoder's token filter: a candidate token is acceptable exactly
    when its text keeps the prefix out of the INVALID state.

    Args:
        text: Generated JSON prefix.
        functions: Available function definitions.

    Returns:
        True if the prefix can still become a valid function call.
    """

    context = get_schema_state(text, functions)

    return context.state != SchemaState.INVALID
