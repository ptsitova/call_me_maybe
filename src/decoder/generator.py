# import math
import time
import json
from llm_sdk import Small_LLM_Model
# from pydantic import model_validator
from src.data_models.function_definition import FunctionDefinition
from src.decoder.token_filter import get_best_valid_token_id
from src.decoder.schema_state import SchemaState, SchemaContext
# from src.decoder.schema_validator import get_schema_state


def generate_function_call(model: Small_LLM_Model,
                           prompt: str,
                           vocabulary: dict[int, str],
                           functions: list[FunctionDefinition],
                           max_tokens: int = 100) -> str:
    """Generate a schema-valid function call token by token"""
    function_definitions = [function.model_dump() for function in functions]

    model_input = ("You are a function calling assistant.\n"
                   "Choose the function that best matches the user's request\n"
                   "from the functions listed below.\n"
                   "Extract all required parameters from the user's request.\n"
                   "If the user puts quotation marks around a string, do not "
                   "include those surrounding quotation marks in the string "
                   "value. Return only the JSON function call.\n\n"
                   "Available functions:\n"
                   f"{json.dumps(function_definitions, ensure_ascii=False)}\n\n"
                   f"User request: {prompt}\n")

    encoded = model.encode(model_input)
    input_ids = encoded.tolist()[0]
    generated_text = ""
    completed = False

    logits_time = 0.0
    filter_time = 0.0

    for _ in range(max_tokens):
        (token_id, context, token_logits_time, token_filter_time) = select_next_token(
            model=model,
            input_ids=input_ids,
            current_text=generated_text,
            vocabulary=vocabulary,
            functions=functions
            )

        logits_time += token_logits_time
        filter_time += token_filter_time

        token_text = model.decode([token_id])
        generated_text += token_text
        input_ids.append(token_id)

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
        f"  tokens: {len(input_ids) - len(encoded.tolist()[0])}\n"
    )

    if not completed:
        raise ValueError("Generation reached the max number of tokens "
                         "without producing a complete function call.")

    return generated_text


def select_next_token(model: Small_LLM_Model,
                      input_ids: list[int],
                      current_text: str,
                      vocabulary: dict[int, str],
                      functions: list[FunctionDefinition]) -> tuple[int, SchemaContext, float, float]:
    """Select the highest-logit token that keeps the output valid"""
    logits_start = time.perf_counter()
    logits = model.get_logits_from_input_ids(input_ids)
    logits_time = time.perf_counter() - logits_start

    # valid_token_ids = get_valid_token_ids(model,
    #                                       current_text,
    #                                       vocabulary,
    #                                       functions)

    # if not valid_token_ids:
    #     raise ValueError("No valid tokens remain for the current JSON prefix.")

    # best_token_id = valid_token_ids[0]
    # best_logit = -math.inf

    # for token_id in valid_token_ids:
    #     logit = logits[token_id]

    #     if logit > best_logit:
    #         best_logit = logit
    #         best_token_id = token_id

    # return best_token_id

    filter_start = time.perf_counter()
    token_id, context = get_best_valid_token_id(
        model=model,
        current_text=current_text,
        vocabulary=vocabulary,
        functions=functions,
        logits=logits,
    )
    filter_time = time.perf_counter() - filter_start

    return token_id, context, logits_time, filter_time

    # return get_best_valid_token_id(model=model,
    #                                current_text=current_text,
    #                                vocabulary=vocabulary,
    #                                functions=functions,
    #                                logits=logits)
