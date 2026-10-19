import sys
import json
from typing import Any
from pathlib import Path
import argparse
from llm_sdk import Small_LLM_Model
from src.decoder.vocabulary import load_vocabulary
from src.decoder.generator import generate_function_call
from src.data_models.output import FunctionCallResult
from src.data_models.function_definition import FunctionDefinition
from src.logic.write_output import write_output
from src.exceptions import CustomParseError
from src.parser.input_parser import (load_function_definitions,
                                     validate_function_definitions,
                                     load_prompts)


def _match_parameter_types(parameters: dict[str, Any],
                           function: FunctionDefinition) -> dict[str, Any]:
    """Convert generated values to the types declared by the function"""
    matched: dict[str, Any] = {}

    for name, value in parameters.items():
        parameter = function.parameters.get(name)

        if parameter is not None and parameter.type == "number" \
                and isinstance(value, int) and not isinstance(value, bool):
            matched[name] = float(value)
        else:
            matched[name] = value

    return matched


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
                         functions: list[FunctionDefinition],
                         prompt_text: str) -> FunctionCallResult:
    """Convert generated JSON text into a validated result"""
    try:
        data = json.loads(text)

        function = next((f for f in functions if f.name == data["name"]), None)

        if function is None:
            raise ValueError(f"Unknown function name: {data['name']}")

        parameters = _match_parameter_types(data["parameters"], function)

        return FunctionCallResult(prompt=prompt_text,
                                  name=data["name"],
                                  parameters=parameters)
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
                result = parse_generated_call(generated_text,
                                              functions,
                                              prompt.prompt)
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


if __name__ == "__main__":
    main()
