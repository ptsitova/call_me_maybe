from src.decoder.constrained_decoder import is_valid_json_prefix
from src.decoder.schema_validator import is_valid_function_call_prefix
from src.decoder.token_filter import get_valid_token_ids
from src.decoder.schema_validator import get_schema_state
from src.parser.input_parser import load_function_definitions
from src.data_models.function_definition import FunctionDefinition
from llm_sdk import Small_LLM_Model
from src.decoder.vocabulary import load_vocabulary
from src.decoder.generator import generate_function_call

from pathlib import Path


def test_schema_states() -> None:
    """Test schema-aware state detection"""
    functions = load_function_definitions(
        Path("data/input/functions_definition.json")
    )

    tests = [
        "",
	    "{",
	    '{"name":"',
	    '{"name":"fn_add',
	    '{"name":"fn_add_numbers"',
	    '{"name":"fn_add_numbers",',
	    '{"name":"fn_add_numbers","parameters"',
	    '{"name":"fn_add_numbers","parameters":',
	    '{"name":"fn_add_numbers","parameters":{',
	    '{"name":"fn_add_numbers","parameters":{"a"',
	    '{"name":"fn_add_numbers","parameters":{"a":',
	    '{"name":"fn_add_numbers","parameters":{"a":40',
	    '{"name":"fn_add_numbers","parameters":{"a":40,',
	    '{"name":"fn_add_numbers","parameters":{"a":40,"b"',
	    '{"name":"fn_add_numbers","parameters":{"a":40,"b":',
	    '{"name":"fn_add_numbers","parameters":{"a":40,"b":2',
	    '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}',
	    '{"name":"fn_add_numbers","parameters":{"a":0',
		'{"name":"fn_add_numbers","parameters":{"a":-',
		'{"name":"fn_add_numbers","parameters":{"a":12',
		'{"name":"fn_add_numbers","parameters":{"a":12.',
		'{"name":"fn_add_numbers","parameters":{"a":12.3',
		'{"name":"fn_add_numbers","parameters":{"a":01',
		'{"name":"fn_add_numbers","parameters":{"a":.5',
		'{"name":"fn_add_numbers","parameters":{"a":1.2.3',
    ]

    print("\nSchema state tests:")

    for text in tests:
        context = get_schema_state(text, functions)

        print(
            f"{context.state.value:>35} | "
            f"{text!r}"
        )


def test_function_name_prefixes(functions: list[FunctionDefinition]) -> None:
    """Test that function name prefixes are constrained"""
    valid_prefixes = [
        '{"name":"',
        '{"name":"fn',
        '{"name":"fn_add',
        '{"name":"fn_greet',
    ]

    invalid_prefixes = [
        '{"name":"hello',
        '{"name":"unknown',
        '{"name":"",',
        '{"name":",',
        '{"name":"Please',
    ]

    for text in valid_prefixes:
        result = is_valid_function_call_prefix(text, functions)
        print(result, "|", repr(text))

    for text in invalid_prefixes:
        result = is_valid_function_call_prefix(text, functions)
        print(result, "|", repr(text))


def test_generation(model: Small_LLM_Model) -> None:
    """Test constrained generation for one prompt."""
    vocab_path = Path(model.get_path_to_vocab_file())
    vocabulary = load_vocabulary(vocab_path)
    functions_path = Path("data/input/functions_definition.json")
    functions = load_function_definitions(functions_path)
    prompts = [
        "What is the sum of 40 and 2?",
        "Greet shrek",
        "Reverse the string 'hello'",
        "Calculate the square root of 16.",
        ]

    print("\nGeneration tests:")

    for prompt in prompts:
        print(f"\nPrompt: {prompt}")

        try:
            result = generate_function_call(model=model,
                							prompt=prompt,
                							vocabulary=vocabulary,
                							functions=functions)
        except ValueError as e:
            print(f"Generation Error: {e}")
            continue

        print("\nFinal generated function call:")
        print(result)


def test_token_filter(model: Small_LLM_Model) -> None:
    """Test vocabulary token filtering"""
    # model = Small_LLM_Model()

    vocab_path = Path(model.get_path_to_vocab_file())
    vocabulary = load_vocabulary(vocab_path)

    functions_path = Path("data/input/functions_definition.json")

    functions = load_function_definitions(functions_path)

    test_function_name_prefixes(functions)

    current_text = ('{"name":"fn_add_numbers","parameters":')

    valid_token_ids = get_valid_token_ids(
        model,
        current_text,
        vocabulary,
        functions,
    )

    print("\nValid next tokens:")
    print(f"Number of valid tokens: {len(valid_token_ids)}")

    for token_id in valid_token_ids[:50]:
        print(f"ID={token_id:>6} token={vocabulary[token_id]!r}")


def test_schema_validation() -> None:
    """Test function-call schema validation."""
    functions = load_function_definitions(
        Path("data/input/functions_definition.json")
    )

    tests = [
        # Complete valid/invalid calls
        '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}',
        '{"name":"fn_greet","parameters":{"name":"shrek"}}',
        '{"name":"unknown_function","parameters":{}}',
        '{"name":"fn_add_numbers","parameters":{"a":"hello"}}',
        '{"name":"fn_greet","parameters":{"name":42}}',

        # Valid function-name / parameters prefixes
        '{"name":"fn_add_numbers"',
        '{"name":"fn_add_numbers",',
        '{"name":"fn_add_numbers","',
        '{"name":"fn_add_numbers","p',
        '{"name":"fn_add_numbers","parameters"',
        '{"name":"fn_add_numbers","parameters":',
        '{"name":"fn_add_numbers","parameters":{',

        # Invalid function-name / property prefixes
        '{"name":"fn_add_numbers","hello"',
        '{"name":"fn_add_numbers","wrong":',
        '{"name":"fn_add_numbers","parametersX":',

        # Invalid function-name prefixes
        '{"name":"hello',
        '{"name":"unknown',
        '{"name":"",',
        '{"name":",',
        '{"name":"Please',
    ]

    print("\nSchema validation tests:")

    for text in tests:
        result = is_valid_function_call_prefix(text, functions)
        print(f"{result!s:>5} | {text!r}")


def test_json_prefixes() -> None:
    """Test JSON prefix validation."""
    tests = [
    # Valid prefixes
    "",
    "{",
    '{"',
    '{"name"',
    '{"name":',
    '{"name":"',
    '{"name":"fn',
    '{"name":"fn_add_numbers"',
    '{"name":"fn_add_numbers",',
    '{"name":"fn_add_numbers","parameters":',
    '{"name":"fn_add_numbers","parameters":{',
    '{"name":"fn_add_numbers","parameters":{"a":',
    '{"name":"fn_add_numbers","parameters":{"a":40',
    '{"name":"fn_add_numbers","parameters":{"a":40,',
    '{"name":"fn_add_numbers","parameters":{"a":40,"b":',
    '{"name":"fn_add_numbers","parameters":{"a":40,"b":2',
    '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}',

    # Valid primitive prefixes
    '{"a":-',
    '{"a":0',
    '{"a":12',
    '{"a":12.',
    '{"a":12.3',
    '{"a":1e',
    '{"a":1e+',
    '{"a":true',
    '{"a":f',
    '{"a":fal',
    '{"a":"hello',

    # Invalid JSON
    '{"name":???',
    '{"name"???',
    '{"a":}',
    '{"a":,}',
    '{"a":hello}',
    '{"a":01}',
    '{"a":.5}',
    '{"a":1.2.3}',
    '{"a":trueX}',

    # Schema-invalid JSON that is nevertheless valid JSON syntax
	'{"name":"unknown_function","parameters":{}}',
	'{"name":"fn_add_numbers","parameters":{"a":"hello"}}',
	'{"name":"fn_greet","parameters":{"name":42}}',
]

    print("\nJSON prefix tests:")

    for text in tests:
        result = is_valid_json_prefix(text)
        print(f"{result!s:>5} | {text!r}")
