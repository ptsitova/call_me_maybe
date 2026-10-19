import sys
import json
from pathlib import Path
from typing import Any
import argparse
from llm_sdk import Small_LLM_Model
from src.decoder.vocabulary import load_vocabulary
from src.decoder.generator import generate_function_call
from src.data_models.output import FunctionCallResult
from src.logic.write_output import write_output
from src.exceptions import CustomParseError
from src.parser.input_parser import load_function_definitions, validate_function_definitions, load_prompts
from src.tests.test_main import (
	test_json_prefixes,
	test_schema_states,
	test_schema_validation,
	test_token_filter,
	test_generation,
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


def parse_generated_call(text: str,
                         prompt_text: str) -> FunctionCallResult:
    """Convert generated JSON text into a validated result"""
    try:
        data = json.loads(text)
        return FunctionCallResult(prompt=prompt_text,
                                  name=data["name"],
                                  parameters=data["parameters"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        raise CustomParseError(
        	f"Invalid generated function call: {text!r}"
        	) from e


def main() -> None:
    """Run the function calling pipeline"""
    args = parse_args()

    try:
        # ---------------------------------------------------- Load input files
        functions = load_function_definitions(args.functions_definition)
        prompts = load_prompts(args.input)

        validate_function_definitions(functions)

        # ------------------------------------------------------ Initialize LLM
        model = Small_LLM_Model()
        vocabulary_path = Path(model.get_path_to_vocab_file())
        vocabulary = load_vocabulary(vocabulary_path)

        # ------------------------------------------------- Process each prompt
        results: list[FunctionCallResult] = []
        for prompt in prompts:
            try:
                generated_text = generate_function_call(
                    model=model,
                    prompt=prompt.prompt,
                    vocabulary=vocabulary,
                    functions=functions
                    )
                result = parse_generated_call(generated_text, prompt.prompt)
                results.append(result)
            except (ValueError, CustomParseError) as e:
                print(f"Warning: skipping prompt {prompt.prompt!r}: {e}",
                      file=sys.stderr)
                continue

        # -------------------------------------------------------- Write output
        write_output(results, args.output)
        print(f"Wrote {len(results)} results to {args.output}")

    except CustomParseError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # test_json_prefixes()
    # test_schema_validation()
    # test_token_filter(model)
    # test_schema_states()
    # test_generation(model)


if __name__ == "__main__":
	main()


# type number should be float and in is int 
