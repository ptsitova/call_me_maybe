from pathlib import Path
from src.exceptions import CustomParseError
from src.parser.input_parser import load_function_definitions, load_prompts, validate_function_definitions
from llm_sdk import Small_LLM_Model
import json


def load_vocabulary(model: Small_LLM_Model) -> dict[str, int]:
	"""Load the model vocabulary from its JSON file"""
	vocab_path = Path(model.get_path_to_vocab_file())

	with vocab_path.open("r", encoding="utf-8") as file:
		vocabulary: dict[str, int] = json.load(file)

	return vocabulary


def main() -> None:
    """Starts the whole program"""
    try:
        functions_path = Path("data/input/functions_definition.json")
        prompts_path = Path("data/input/function_calling_tests.json")

        functions = load_function_definitions(functions_path)
        validate_function_definitions(functions)

        prompts = load_prompts(prompts_path)

        print(f"Loaded {len(functions)} function definitions.")
        print(f"Loaded {len(prompts)} prompts.")
    except CustomParseError as e:
	    print(f"Parsing Error. {e}")

	model = Small_LLM_Model()

    vocabulary = load_vocabulary(model)
    print(f"Vocabulary size: {len(vocabulary)}")

    print("\nFirst 20 entries:")
    for token, token_id in list(vocabulary.items())[:20]:
        print(f"{token_id:>6} -> {token!r}")

    interesting_tokens = [
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        '"',
        "a",
        "b",
        "name",
        " ",
        " hello",
        "Hello",
    ]

    print("\nInteresting tokens:")
    for token in interesting_tokens:
        token_id = vocabulary.get(token)
        print(f"{token!r:>12} -> {token_id}")



if __name__ == "__main__":
	main()
