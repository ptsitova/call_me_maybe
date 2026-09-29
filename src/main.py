from pathlib import Path
import argparse
from llm_sdk import Small_LLM_Model
from src.tests.test_main import (
	test_json_prefixes,
	test_schema_states,
	test_schema_validation,
	test_token_filter,
	)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Function calling tool for LLMs"
    )

    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Path to the functions definition JSON file",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="Path to the input prompts JSON file",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calling_results.json"),
        help="Path to the output JSON file",
    )

    return parser.parse_args()


def main() -> None:
    """Starts the whole program"""
    model = Small_LLM_Model()

    test_json_prefixes()
    test_schema_validation()
    test_token_filter(model)
    test_schema_states()
    # test_generation(model)


if __name__ == "__main__":
	main()
