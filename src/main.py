from pathlib import Path
# from src.exceptions import CustomParseError
from src.parser.input_parser import load_function_definitions, load_prompts, validate_function_definitions
from llm_sdk import Small_LLM_Model
import json
from src.decoder.constrained_decoder import is_valid_json_prefix
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_validator import is_valid_function_call_prefix



def test_schema_validation() -> None:
    """Test function-call schema validation."""
    functions = load_function_definitions(
        Path("data/input/functions_definition.json")
    )

    tests = [
        '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}',
        '{"name":"fn_greet","parameters":{"name":"shrek"}}',
        '{"name":"unknown_function","parameters":{}}',
        '{"name":"fn_add_numbers","parameters":{"a":"hello"}}',
        '{"name":"fn_greet","parameters":{"name":42}}',
    ]

    print("\nSchema validation tests:")

    for text in tests:
        result = is_valid_function_call_prefix(text, functions)
        print(f"{result!s:>5} | {text!r}")


def load_vocabulary(model: Small_LLM_Model) -> dict[str, int]:
	"""Load the model vocabulary from its JSON file"""
	vocab_path = Path(model.get_path_to_vocab_file())

	with vocab_path.open("r", encoding="utf-8") as file:
		vocabulary: dict[str, int] = json.load(file)

	return vocabulary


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

    vocabulary = load_vocabulary(model)
    print(f"Vocabulary size: {len(vocabulary)}")

    json_call = '{"name":"fn_add_numbers","parameters":{"a":40,"b":2}}'

    print("JSON we want to generate:")
    print(json_call)

    encoded = model.encode(json_call)

    # The SDK returns a 2-D tensor: [[token_id, token_id, ...]]
    token_ids = encoded.tolist()[0]

    print(f"\nNumber of tokens: {len(token_ids)}")
    print("\nToken sequence:")
    for position, token_id in enumerate(token_ids):
    	token_text = model.decode([token_id])
    	print(f"{position:>3}: ID={token_id:>6} token={token_text!r}")

    decoded = model.decode(token_ids)
    print("\nDecoded result: ")
    print(decoded)

    print("\nMatches original:", decoded == json_call)

    test_json_prefixes()
    test_schema_validation()


if __name__ == "__main__":
	main()
