from pathlib import Path
from src.exceptions import CustomParseError
from src.parser.input_parser import load_function_definitions, load_prompts, validate_function_definitions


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



if __name__ == "__main__":
	main()
