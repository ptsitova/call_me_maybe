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


def parse_args() -> argparse.Namespace:
    """
    Parse the command-line arguments.

    Returns:
        Namespace holding the input/output file paths.
    """

    # ------------------- Set up the CLI: 3 flags, each with a default location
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
    # ------------------- Read argv, fill in defaults for anything not provided
    return parser.parse_args()


def _match_parameter_types(parameters: dict[str, Any],
                           function: FunctionDefinition) -> dict[str, Any]:
    """
    Convert generated values to the types declared by the function.

    The model may emit a number as an integer literal (3) where the
    function definition declares a float type (3.0). This step aligns
    the generated values with the declared parameter types.

    Args:
        parameters: Generated parameter values, keyed by name.
        function: Definition declaring the expected parameter types.

    Returns:
        The parameters with values converted to their declared types.
    """

    matched: dict[str, Any] = {}

    # ------ Loops through generated parameters, compares it to its declaration
    for name, value in parameters.items():
        parameter = function.parameters.get(name)

        # ---------- The bool check is needed because bool is a subclass of int
        if parameter is not None and parameter.type == "number" \
                and isinstance(value, int) and not isinstance(value, bool):
            # ------------------------------------ Cast integer values to float
            matched[name] = float(value)
        else:
            matched[name] = value

    return matched


def parse_generated_call(text: str,
                         functions: list[FunctionDefinition],
                         prompt_text: str) -> FunctionCallResult:
    """
    Convert generated JSON text into a validated result.

    Args:
        text: JSON function call text produced by the generator.
        functions: All known function definitions.
        prompt_text: The user prompt that produced this call.

    Returns:
        A validated result with parameter types matched to the schema.

    Raises:
        CustomParseError: If the text is not valid JSON, names an
            unknown function, or has an unexpected structure.
    """
    try:
        # -------------------------- Turn the generated text into a Python dict
        # ------------------- Find the definition of the function the LLM chose
        data = json.loads(text)
        function = next((f for f in functions if f.name == data["name"]), None)

        # --------------------------------------------------------------- Guard
        if function is None:
            raise ValueError(f"Unknown function name: {data['name']}")

        parameters = _match_parameter_types(data["parameters"], function)

        # ------------------------ Build the typed result object for the prompt
        return FunctionCallResult(prompt=prompt_text,
                                  name=data["name"],
                                  parameters=parameters)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        raise CustomParseError(
            f"Invalid generated function call: {text!r}"
            ) from e


def main() -> None:
    """
    Run the function calling pipeline.

    Loads and validates the input files, processes every prompt through
    the constrained-decoding generator, and writes the results to the
    output file. Individual prompts that fail are skipped with a
    warning; structural input errors abort the run.

    Exits with status 1 if the input files cannot be loaded or parsed.
    """

    args = parse_args()

    try:
        # --------------------------------------- Load and validate input files
        functions = load_function_definitions(args.functions_definition)
        prompts = load_prompts(args.input)

        validate_function_definitions(functions)

        # ----------------------- Initialize LLM, read its tokenizer vocabulary
        model = Small_LLM_Model()
        vocabulary_path = Path(model.get_path_to_vocab_file())
        # -- Vocab maps token IDs to text. Constr decoder uses it for filtering
        vocabulary = load_vocabulary(vocabulary_path)

        # ------------------------------------------------- Process each prompt
        results: list[FunctionCallResult] = []
        for prompt in prompts:
            try:
                # ------------------- Token by token generation by generator.py
                generated_text = generate_function_call(
                    model=model,
                    prompt=prompt.prompt,
                    vocabulary=vocabulary,
                    functions=functions
                    )
                # ---------- Parse the JSON and match value types to the schema
                result = parse_generated_call(generated_text,
                                              functions,
                                              prompt.prompt)
                results.append(result)
            except (ValueError, CustomParseError) as e:
                print(f"Warning: skipping prompt {prompt.prompt!r}: {e}",
                      file=sys.stderr)
                continue

        # ---------------------------- Write generated calls to the output file
        write_output(results, args.output)
        print(f"Wrote {len(results)} results to {args.output}")

    except CustomParseError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
