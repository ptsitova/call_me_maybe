from pathlib import Path
# from src.exceptions import CustomParseError
from src.parser.input_parser import load_function_definitions, load_prompts, validate_function_definitions
from llm_sdk import Small_LLM_Model
import json
from src.decoder.constrained_decoder import is_valid_json_prefix
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_validator import is_valid_function_call_prefix
from src.decoder.token_filter import get_valid_token_ids
from src.decoder.generator import generate_function_call
from src.decoder.vocabulary import load_vocabulary
from torch import FunctionSchema
from src.decoder.schema_validator import get_schema_state


def test_schema_states() -> None:
    """Test schema-aware state detection"""
    functions = load_function_definitions(
        Path("data/input/functions_definition.json")
    )

    tests = [
        "",
        "{",
        '{"name":"',
        '{"name":"fn',
        '{"name":"fn_add',
        '{"name":"fn_add_numbers"',
        '{"name":"fn_add_numbers",',
        '{"name":"fn_add_numbers","parameters"',
        '{"name":"fn_add_numbers","parameters":',
        '{"name":"fn_add_numbers","parameters":{',
        '{"name":"fn_add_numbers","parameters":{"a":',
        '{"name":"fn_add_numbers","parameters":{"a":40',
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
    # model = Small_LLM_Model()
    vocab_path = Path(model.get_path_to_vocab_file())
    vocabulary = load_vocabulary(vocab_path)
    functions_path = Path("data/input/functions_definition.json")
    functions = load_function_definitions(functions_path)
    prompt = "What is the sum of 40 and 2?"
    result = generate_function_call(model=model,
        							prompt=prompt,
        							vocabulary=vocabulary,
        							functions=functions)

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


def main() -> None:
    """Starts the whole program"""
    # try:
    #     functions_path = Path("data/input/functions_definition.json")
    #     prompts_path = Path("data/input/function_calling_tests.json")

    #     functions = load_function_definitions(functions_path)
    #     validate_function_definitions(functions)

    #     prompts = load_prompts(prompts_path)

    #     print(f"Loaded {len(functions)} function definitions.")
    #     print(f"Loaded {len(prompts)} prompts.")
    # except CustomParseError as e:
    # 	print(f"Parsing Error. {e}")

    model = Small_LLM_Model()

    # vocabulary = load_vocabulary(model)
    # print(f"Vocabulary size: {len(vocabulary)}")

    # json_call = '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}'

    # print("JSON we want to generate:")
    # print(json_call)

    # encoded = model.encode(json_call)

    # The SDK returns a 2-D tensor: [[token_id, token_id, ...]]
    # token_ids = encoded.tolist()[0]

    # print(f"\nNumber of tokens: {len(token_ids)}")
    # print("\nToken sequence:")
    # for position, token_id in enumerate(token_ids):
    # 	token_text = model.decode([token_id])
    # 	print(f"{position:>3}: ID={token_id:>6} token={token_text!r}")

    # decoded = model.decode(token_ids)
    # print("\nDecoded result: ")
    # print(decoded)

    # print("\nMatches original:", decoded == json_call)

    test_json_prefixes()
    test_schema_validation()
    test_token_filter(model)
    # test_generation(model)
    test_schema_states()


if __name__ == "__main__":
	main()
