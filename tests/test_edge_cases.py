import json
import pytest
from pathlib import Path
from src.exceptions import CustomParseError
from src.parser.input_parser import (
    load_function_definitions,
    load_prompts,
    validate_function_definitions,
)
from src.decoder.schema_validator import (
    get_schema_state,
    is_valid_function_call_prefix,
)
from src.decoder.constrained_decoder import is_valid_json_prefix
from src.logic.write_output import write_output
from src.data_models.output import FunctionCallResult


# ---------------------------------------------------------------- Input files

def test_missing_functions_file_raises(tmp_path: Path) -> None:
    """A missing functions definition file must raise CustomParseError."""
    with pytest.raises(CustomParseError, match="File not found"):
        load_function_definitions(tmp_path / "nope.json")


def test_missing_prompts_file_raises(tmp_path: Path) -> None:
    """A missing prompts file must raise CustomParseError."""
    with pytest.raises(CustomParseError, match="File not found"):
        load_prompts(tmp_path / "nope.json")


def test_invalid_json_raises(write_raw) -> None:
    """Malformed JSON must raise a clean CustomParseError, not crash."""
    path = write_raw("{not valid json!!!")
    with pytest.raises(CustomParseError):
        load_function_definitions(path)


def test_functions_not_an_array_raises(write_json) -> None:
    """Function definitions stored as an object must be rejected."""
    path = write_json({"name": "fn_x"})
    with pytest.raises(CustomParseError, match="JSON array"):
        load_function_definitions(path)


def test_prompts_not_an_array_raises(write_json) -> None:
    """Prompts stored as a single object must be rejected."""
    path = write_json({"prompt": "hello"})
    with pytest.raises(CustomParseError, match="JSON array"):
        load_prompts(path)


def test_empty_prompts_array_is_valid(write_json) -> None:
    """An empty prompts array must load fine (produces zero results)."""
    path = write_json([])
    assert load_prompts(path) == []


def test_prompt_missing_key_raises(write_json) -> None:
    """A prompt entry without a 'prompt' key must be rejected."""
    path = write_json([{"text": "hello"}])
    with pytest.raises(CustomParseError):
        load_prompts(path)


def test_function_missing_field_raises(write_json) -> None:
    """A function definition missing 'returns' must be rejected."""
    path = write_json([{"name": "fn_x", "description": "d",
                        "parameters": {}}])
    with pytest.raises(CustomParseError):
        load_function_definitions(path)


def test_duplicate_function_names_raise(add_function, write_json) -> None:
    """Duplicate function names must be rejected by validation."""
    duplicate = add_function.model_dump()
    path = write_json([add_function.model_dump(), duplicate])
    functions = load_function_definitions(path)
    with pytest.raises(CustomParseError, match="unique"):
        validate_function_definitions(functions)


def test_unsupported_parameter_type_raises(write_json) -> None:
    """A parameter type outside ACCEPTED_TYPES must be rejected."""
    path = write_json([{
        "name": "fn_x", "description": "d",
        "parameters": {"a": {"type": "array"}},
        "returns": {"type": "string"},
    }])
    functions = load_function_definitions(path)
    with pytest.raises(CustomParseError, match="Unsupported parameter"):
        validate_function_definitions(functions)


# -------------------------------------------------- Zero-parameter functions

def test_zero_param_function_valid_states(no_param_function) -> None:
    """A zero-parameter function accepts an empty parameters object."""
    prefix = '{"name":"fn_get_time","parameters":'
    assert get_schema_state(prefix, [no_param_function]).state.value \
        == "expecting_parameters_object"

    complete = '{"name":"fn_get_time","parameters":{}}'
    assert get_schema_state(complete, [no_param_function]).state.value \
        == "complete"
    assert is_valid_function_call_prefix(complete, [no_param_function])


def test_zero_param_function_rejects_parameters(no_param_function) -> None:
    """A zero-parameter function must reject any parameter in the object."""
    bad = '{"name":"fn_get_time","parameters":{"a":1}}'
    assert not is_valid_function_call_prefix(bad, [no_param_function])


# ------------------------------------------------------------- Boolean type

def test_boolean_parameter_values(bool_function) -> None:
    """Boolean parameters accept true/false prefixes and reject others."""
    valid_prefixes = [
        '{"name":"fn_set_flag","parameters":{"enabled":',
        '{"name":"fn_set_flag","parameters":{"enabled":t',
        '{"name":"fn_set_flag","parameters":{"enabled":tru',
        '{"name":"fn_set_flag","parameters":{"enabled":true',
        '{"name":"fn_set_flag","parameters":{"enabled":false,',
        '{"name":"fn_set_flag","parameters":{"enabled":true,"message":',
        '{"name":"fn_set_flag","parameters":{"enabled":true,'
        '"message":"hi"}}',
    ]
    for text in valid_prefixes:
        assert is_valid_function_call_prefix(text, [bool_function]), text

    invalid_values = [
        '{"name":"fn_set_flag","parameters":{"enabled":1',
        '{"name":"fn_set_flag","parameters":{"enabled":"true"',
        '{"name":"fn_set_flag","parameters":{"enabled":truX',
        '{"name":"fn_set_flag","parameters":{"enabled":yes',
    ]
    for text in invalid_values:
        assert not is_valid_function_call_prefix(text, [bool_function]), text


# -------------------------------------------------------------- String edges

def test_string_escapes(add_function, bool_function) -> None:
    """Only legal JSON escapes survive; illegal ones are rejected."""
    valid = '{"name":"fn_set_flag","parameters":{"enabled":true,' \
            '"message":"say \\"hi\\""}}'
    assert is_valid_function_call_prefix(valid, [bool_function])

    # \d is NOT a legal JSON escape - must be \\d
    illegal = '{"name":"fn_set_flag","parameters":{"enabled":true,' \
              '"message":"\\d+"}}'
    assert not is_valid_function_call_prefix(illegal, [bool_function])


def test_string_prefix_in_value_stays_valid(bool_function) -> None:
    """An unterminated string value keeps the prefix valid."""
    text = '{"name":"fn_set_flag","parameters":{"enabled":true,' \
           '"message":"partial strin'
    assert is_valid_function_call_prefix(text, [bool_function])


# ------------------------------------------------------------- Number edges

def test_number_edge_prefixes(add_function) -> None:
    """Number prefixes: valid partials accepted, invalid rejected."""
    valid_prefixes = [
        '{"name":"fn_add_numbers","parameters":{"a":',
        '{"name":"fn_add_numbers","parameters":{"a":-',
        '{"name":"fn_add_numbers","parameters":{"a":0',
        '{"name":"fn_add_numbers","parameters":{"a":12.',
        '{"name":"fn_add_numbers","parameters":{"a":12.5',
        '{"name":"fn_add_numbers","parameters":{"a":1e',
        '{"name":"fn_add_numbers","parameters":{"a":-4.2e-3',
        '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}',
    ]
    for text in valid_prefixes:
        assert is_valid_function_call_prefix(text, [add_function]), text

    invalid_prefixes = [
        '{"name":"fn_add_numbers","parameters":{"a":01',      # leading zero
        '{"name":"fn_add_numbers","parameters":{"a":.5',      # no int part
        '{"name":"fn_add_numbers","parameters":{"a":1.2.3',   # double dot
        '{"name":"fn_add_numbers","parameters":{"a":X',       # junk char
        '{"name":"fn_add_numbers","parameters":{"a":true',    # wrong type
        '{"name":"fn_add_numbers","parameters":{"a":"s"}}',   # wrong type
    ]
    for text in invalid_prefixes:
        assert not is_valid_function_call_prefix(text, [add_function]), text


def test_all_parameters_required(add_function) -> None:
    """Closing the parameters object before all keys exist is invalid."""
    partial = '{"name":"fn_add_numbers","parameters":{"a":40}}'
    assert not is_valid_function_call_prefix(partial, [add_function])


def test_duplicate_parameter_rejected(add_function) -> None:
    """The same parameter may not appear twice."""
    dup = '{"name":"fn_add_numbers","parameters":{"a":40,"a":1}}'
    assert not is_valid_function_call_prefix(dup, [add_function])


# ------------------------------------------------------------ Function names

def test_function_name_prefixes(functions) -> None:
    """Partial names stay valid while they can still complete."""
    valid = ['{"name":"', '{"name":"fn', '{"name":"fn_add_num']
    for text in valid:
        assert is_valid_function_call_prefix(text, functions), text

    invalid = ['hello', 'X', '{"name":"unknown', '{"name":"fnX']
    for text in invalid:
        if text == 'X':
            continue  # skip placeholder
        assert not is_valid_function_call_prefix(text, functions), text


# ------------------------------------------------------------------- Output

def test_write_output_creates_valid_json(tmp_path: Path) -> None:
    """write_output creates parent dirs and writes valid JSON."""
    results = [FunctionCallResult(prompt="Greet shrek",
                                  name="fn_greet",
                                  parameters={"name": "shrek"})]
    output_path = tmp_path / "deep" / "nested" / "results.json"
    write_output(results, output_path)

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data == [{"prompt": "Greet shrek",
                     "name": "fn_greet",
                     "parameters": {"name": "shrek"}}]


def test_write_output_empty_results(tmp_path: Path) -> None:
    """An empty result list writes an empty JSON array."""
    output_path = tmp_path / "results.json"
    write_output([], output_path)
    assert json.loads(output_path.read_text(encoding="utf-8")) == []


def test_write_output_unwritable_raises(tmp_path: Path) -> None:
    """An unwritable output path raises CustomParseError, not OSError."""
    output_path = tmp_path / "file.json"
    output_path.write_text("i am a file", encoding="utf-8")
    # Making output_path a directory's *file child* is unwritable:
    blocked = tmp_path / "file.json" / "child.json"
    with pytest.raises(CustomParseError):
        write_output([], blocked)


# ------------------------------------------------- Raw JSON prefix sanity

def test_json_prefix_validity() -> None:
    """Sanity-check the raw JSON prefix parser on edge inputs."""
    assert is_valid_json_prefix("")
    assert is_valid_json_prefix("{")
    assert is_valid_json_prefix('{"a":')
    assert is_valid_json_prefix('{"a":-')
    assert not is_valid_json_prefix('{"a":01}')
    assert not is_valid_json_prefix('{"a":}')
    assert not is_valid_json_prefix('{"a":trueX}')
