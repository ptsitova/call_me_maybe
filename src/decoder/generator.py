# import math
import time
import numpy as np
import json
from llm_sdk import Small_LLM_Model
# from pydantic import model_validator
from src.data_models.function_definition import FunctionDefinition
from src.decoder.token_filter import get_best_valid_token_id
from src.decoder.schema_state import SchemaState, SchemaContext
# from src.decoder.schema_validator import get_schema_state


def _get_function_by_name(name: str,
                          functions: list[FunctionDefinition]) -> FunctionDefinition:
    """Return the function definition matching the given name"""
    for function in functions:
        if function.name == name:
            return function

    raise ValueError(f"Unknown function name: {name}")


def _build_selection_prompt(functions: list[FunctionDefinition],
                            prompt: str) -> str:
    """Build a compact prompt listing names and descriptions only"""
    function_list = "\n".join(
        f"- {function.name}: {function.description}"
        for function in functions
    )

    return ("Choose the function that best matches the user's request.\n"
            "Answer with the function name only.\n\n"
            f"Functions:\n{function_list}\n\n"
            f"User request: {prompt}\n"
            "Function name: ")


def select_function(model: Small_LLM_Model,
                    prompt: str,
                    vocabulary: dict[int, str],
                    functions: list[FunctionDefinition],
                    max_tokens: int = 20) -> FunctionDefinition:
    """Select the function to call using the LLM, constrained to valid names"""
    model_input = _build_selection_prompt(functions, prompt)

    encoded = model.encode(model_input)
    input_ids = encoded.tolist()[0]

    name_text = ""
    names = [function.name for function in functions]

    for _ in range(max_tokens):
        logits = np.asarray(model.get_logits_from_input_ids(input_ids))

        chosen_token_id: int | None = None

        for token_id_value in np.argsort(logits)[::-1]:
            token_id = int(token_id_value)

            if token_id not in vocabulary:
                continue

            token_text = model.decode([token_id])

            if not token_text:
                continue

            candidate = name_text + token_text

            if candidate in names:
                return _get_function_by_name(candidate, functions)

            if any(name.startswith(candidate) for name in names):
                chosen_token_id = token_id
                name_text = candidate
                break

        if chosen_token_id is None:
            raise ValueError("No valid function-name token remains.")

        input_ids.append(chosen_token_id)

    raise ValueError("Function selection reached the max number of tokens.")


def generate_function_call(model: Small_LLM_Model,
                           prompt: str,
                           vocabulary: dict[int, str],
                           functions: list[FunctionDefinition],
                           max_tokens: int = 100) -> str:
    """Generate a schema-valid function call token by token"""
    selected_function = select_function(model=model,
                                        prompt=prompt,
                                        vocabulary=vocabulary,
                                        functions=functions)

    function_definitions = [selected_function.model_dump(exclude={"returns"})]

    model_input = ("Extract the parameter values from the user's request.\n"
                   "Preserve all numbers exactly as in prompt.\n"
                   "Preserve exact string content.\n"
                   "Return only the JSON function call.\n"
                   "Function:\n"
                   f"{json.dumps(function_definitions, ensure_ascii=False, separators=(',', ':'))}\n\n"
                   f"User request: {prompt}\n")

    encoded = model.encode(model_input)
    input_ids = encoded.tolist()[0]
    generated_text = ""
    completed = False

    logits_time = 0.0
    filter_time = 0.0
    logits_calls = 0

    last_two_tokens: list[int] = []

    for _ in range(max_tokens):
        # ------------ Forbid a token only if it would repeat 3+ times in a row
        forbidden: set[int] = set()

        if len(last_two_tokens) == 2 and last_two_tokens[0] == last_two_tokens[1]:
            forbidden = {last_two_tokens[0]}

        (token_id, context, token_logits_time, token_filter_time) = select_next_token(
            model=model,
            input_ids=input_ids,
            current_text=generated_text,
            vocabulary=vocabulary,
            functions=[selected_function],
            forbidden_ids=forbidden
            )
        logits_calls += 1

        logits_time += token_logits_time
        filter_time += token_filter_time

        token_text = model.decode([token_id])
        generated_text += token_text
        input_ids.append(token_id)

        last_two_tokens.append(token_id)
        if len(last_two_tokens) > 2:
            last_two_tokens.pop(0)

        # print(
        #     f"Token ID={token_id:>6} "
        #     f"token={token_text!r}"
        # )
        # print(f"Current output: {generated_text!r}")

        # context = get_schema_state(generated_text, functions)

        if context.state == SchemaState.COMPLETE:
            print(f"Current output: {generated_text!r}")
            completed = True
            break

    print(
        f"Prompt: {prompt!r}\n"
        f"  logits: {logits_time:.2f}s\n"
        f"  filter: {filter_time:.2f}s\n"
        f"logits calls: {logits_calls}\n"
        f"  tokens: {len(input_ids) - len(encoded.tolist()[0])}\n"
    )

    if not completed:
        print(f"FAILED output: {generated_text!r}")
        raise ValueError("Generation reached the max number of tokens "
                         "without producing a complete function call.")

    return generated_text


def select_next_token(model: Small_LLM_Model,
                      input_ids: list[int],
                      current_text: str,
                      vocabulary: dict[int, str],
                      functions: list[FunctionDefinition],
                      forbidden_ids: set[int] | None = None) -> tuple[int, SchemaContext, float, float]:
    """Select the highest-logit token that keeps the output valid"""
    logits_start = time.perf_counter()
    logits = model.get_logits_from_input_ids(input_ids)
    logits_time = time.perf_counter() - logits_start

    filter_start = time.perf_counter()

    token_id, context = get_best_valid_token_id(
        model=model,
        current_text=current_text,
        vocabulary=vocabulary,
        functions=functions,
        logits=logits,
        forbidden_ids=forbidden_ids
    )

    filter_time = time.perf_counter() - filter_start

    return token_id, context, logits_time, filter_time

    # return get_best_valid_token_id(model=model,
    #                                current_text=current_text,
    #                                vocabulary=vocabulary,
    #                                functions=functions,
    #                                logits=logits)
