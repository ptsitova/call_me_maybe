import time
import numpy as np
import json
from llm_sdk import Small_LLM_Model
from src.data_models.function_definition import FunctionDefinition
from src.decoder.token_filter import get_best_valid_token_id
from src.decoder.schema_state import SchemaState, SchemaContext


def _get_function_by_name(
        name: str,
        functions: list[FunctionDefinition]
        ) -> FunctionDefinition:
    """
    Return the function definition matching the given name.

    Args:
        name: Function name to look up.
        functions: Available function definitions.

    Returns:
        The definition whose name matches.

    Raises:
        ValueError: If no function has this name.
    """

    for function in functions:
        if function.name == name:
            return function

    raise ValueError(f"Unknown function name: {name}")


def _build_selection_prompt(functions: list[FunctionDefinition],
                            prompt: str) -> str:
    """
    Build the compact prompt for function selection.

    Lists only names and descriptions. Parameter schemas are left out
    to keep the prompt short, so the forward pass per token stays cheap.

    Args:
        functions: Functions the model may choose from.
        prompt: The user request.

    Returns:
        The full text prompt for function selection.
    """

    # ----------------------- One compact line per function: name + description
    function_list = "\n".join(
        f"- {function.name}: {function.description}"
        for function in functions
    )

    # ---------------------------- Instructions, the function list, the request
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
    """
    Select the function to call using the LLM.

    Generates the function name token by token. At every step only tokens that
    keep the text a prefix of a known function name are accepted, so an unknown
    function can never be produced. Generation ends as soon as the accumulated
    text equals a full function name.

    Args:
        model: The small LLM used for generation.
        prompt: The user request.
        vocabulary: Mapping of token IDs to token text.
        functions: Functions the model may choose from.
        max_tokens: Upper limit on selection steps.

    Returns:
        The definition of the selected function.

    Raises:
        ValueError: If no valid token remains, the name never
            completes, or an unknown name somehow matches.
    """

    model_input = _build_selection_prompt(functions, prompt)

    # -------- Tokenize prompt, encode() turns the prompt text into list of IDs
    encoded = model.encode(model_input)
    input_ids = encoded.tolist()[0]

    current_name = ""
    names = [function.name for function in functions]

    # ------------------------------- Generation loop: at most max_tokens steps
    # ------------- the limit exists so a broken generation cannot spin forever
    for _ in range(max_tokens):
        # -------------------------- Returns logits for all tokens in the vocab
        logits = np.asarray(model.get_logits_from_input_ids(input_ids))

        chosen_token_id: int | None = None

        # ----- Sort logits, try from highest to lowest; accept the first valid
        for token_id_value in np.argsort(logits)[::-1]:
            token_id = int(token_id_value)

            if token_id not in vocabulary:
                continue
            # -------------------- decode() turns a token ID back into its text
            token_text = model.decode([token_id])

            if not token_text:
                continue

            name_candidate = current_name + token_text

            # === OPTION 1: exact match. The candidate = complete function name
            if name_candidate in names:
                return _get_function_by_name(name_candidate, functions)

            # ===== OPTION 2: partial match. The candidate < complete func name
            if any(name.startswith(name_candidate) for name in names):
                # -------------- Accept current token and generate the next one
                chosen_token_id = token_id
                current_name = name_candidate
                break

        # ---------------------------- If every token in the vocab was rejected
        if chosen_token_id is None:
            raise ValueError("No valid function-name token remains.")

        input_ids.append(chosen_token_id)

    raise ValueError("Function selection reached the max number of tokens.")


def generate_function_call(model: Small_LLM_Model,
                           prompt: str,
                           vocabulary: dict[int, str],
                           functions: list[FunctionDefinition],
                           max_tokens: int = 100) -> str:
    """
    Generate a schema-valid function call token by token.

    Two-stage pipeline. Stage one selects the function. Stage two generates the
    full JSON call with constrained decoding, using a prompt that contains only
    the selected function's schema so each forward pass stays fast.
    Every emitted token is validated against the schema,
    and a repetition guard prevents greedy loops.

    Args:
        model: The small LLM used for generation.
        prompt: The user request.
        vocabulary: Mapping of token IDs to token text.
        functions: Available function definitions.
        max_tokens: Upper limit on generation steps.

    Returns:
        The generated JSON function call text.

    Raises:
        ValueError: If function selection fails or generation does not complete
        within max_tokens steps.
    """

    # ============================================= STAGE 1: FUNCTION SELECTION
    selected_function = select_function(model=model,
                                        prompt=prompt,
                                        vocabulary=vocabulary,
                                        functions=functions)

    # ============================================== STAGE 2: OUTPUT GENERATION
    # ------------------------- Get info for prompt. Build the stage-two prompt
    function_definitions = [selected_function.model_dump(exclude={"returns"})]

    # ---------------------------------------------------- Instructions for LLM
    model_input = ("Extract the parameter values from the user's request.\n"
                   "Preserve all numbers exactly as in prompt.\n"
                   "Preserve exact string content.\n"
                   "Return only the JSON function call.\n"
                   "Function:\n"
                   f"{json.dumps(function_definitions,
                                 ensure_ascii=False,
                                 separators=(',', ':'))}\n\n"
                   f"User request: {prompt}\n")

    # ------------------------------------------ Text in, list of token IDs out
    encoded = model.encode(model_input)
    input_ids = encoded.tolist()[0]
    generated_text = ""
    completed = False
    # ----------------------------------------------- Timers for the run report
    logits_time = 0.0
    filter_time = 0.0
    # logits_calls = 0

    # ------------------ last two tokens are used by the REPETITION GUARD below
    last_two_tokens: list[int] = []

    for _ in range(max_tokens):
        forbidden: set[int] = set()

        # ------------ Forbid a token only if it would repeat 3+ times in a row
        if (len(last_two_tokens) == 2
                and last_two_tokens[0] == last_two_tokens[1]):
            forbidden = {last_two_tokens[0]}

        (token_id,
            context,
            token_logits_time,
            token_filter_time) = select_next_token(
                model=model,
                input_ids=input_ids,
                current_text=generated_text,
                vocabulary=vocabulary,
                functions=[selected_function],
                forbidden_ids=forbidden,
                )

        # logits_calls += 1
        logits_time += token_logits_time
        filter_time += token_filter_time

        # ---------------------------- Accepted token: convert IDs back to text
        token_text = model.decode([token_id])
        generated_text += token_text
        input_ids.append(token_id)

        # -------- Update the repitition guard variable. If > 2 drop the oldest
        last_two_tokens.append(token_id)
        if len(last_two_tokens) > 2:
            last_two_tokens.pop(0)

        # -------- success condition! The schema state machine reports COMPLETE
        if context.state == SchemaState.COMPLETE:
            print(f"Current output: {generated_text!r}")
            completed = True
            break
    # ------------------------------------------ Personal Report. Time tracking
    print(
        f"Prompt: {prompt!r}\n"
        f"  logits: {logits_time:.2f}s\n"
        f"  validation filter: {filter_time:.2f}s\n"
        # f"  logits calls: {logits_calls}\n"
        # f"  tokens: {len(input_ids) - len(encoded.tolist()[0])}\n"
    )

    # --------- Generator exhausted max_tokens and Schema State is not COMPLETE
    if not completed:
        print(f"FAILED output: {generated_text!r}")
        raise ValueError("Generation reached the max number of tokens "
                         "without producing a complete function call.")

    return generated_text


def select_next_token(
        model: Small_LLM_Model,
        input_ids: list[int],
        current_text: str,
        vocabulary: dict[int, str],
        functions: list[FunctionDefinition],
        forbidden_ids: set[int] | None = None
        ) -> tuple[int, SchemaContext, float, float]:
    """
    Select the highest-logit token that keeps the output valid.

    Runs one forward pass to get the logits, delegates get_best_valid_token_id
    to pick the best token that keeps current_text a valid schema prefix.
    Also measures the time spent in each phase for the personal timing report.

    Args:
        model: The small LLM used for generation.
        input_ids: Full token sequence (prompt + generated tokens).
        current_text: JSON call text generated so far.
        vocabulary: Mapping of token IDs to token text.
        functions: Functions used for schema validation.
        forbidden_ids: Token IDs that must not be chosen.

    Returns:
        A tuple of the chosen token ID, the resulting schema
        context, the forward-pass time, and the filtering time.
    """

    # -------------------------- LLM scores tokens in the vocab (assign logits)
    logits_start = time.perf_counter()
    logits = model.get_logits_from_input_ids(input_ids)
    logits_time = time.perf_counter() - logits_start

    # ---------------------------------------------------- Vocabulary filtering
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
