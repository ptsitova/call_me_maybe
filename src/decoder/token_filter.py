import numpy as np
from llm_sdk import Small_LLM_Model
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_state import SchemaContext, SchemaState
from src.decoder.schema_validator import get_schema_state


def get_best_valid_token_id(
        model: Small_LLM_Model,
        current_text: str,
        vocabulary: dict[int, str],
        functions: list[FunctionDefinition],
        logits: list[float],
        forbidden_ids: set[int] | None = None
        ) -> tuple[int, SchemaContext]:
    """
    Token filter. Return highest-logit token that preserves schema validity.

    This is the filter the generation loop calls once per token.
    Key idea: greedy decoding only ever needs the TOP few tokens by
    score — in practice the best valid token is almost always among
    the top 50. So instead of validating all ~50,000 tokens, we check
    the top 50 first and only widen the window if none of them was
    acceptable. This is the difference between milliseconds and
    seconds per generated token.

    Args:
        model: The small LLM, used to decode token IDs to text.
        current_text: JSON call text generated so far.
        vocabulary: Mapping of token IDs to token text.
        functions: Available function definitions.
        logits: One score per token, from the latest forward pass.
        forbidden_ids: Token IDs blocked by the repetition guard.

    Returns:
        The best valid token ID and the schema context it leads to.

    Raises:
        ValueError: If no token in the whole vocabulary is valid.
    """

    scores = np.asarray(logits)
    total_tokens = len(scores)

    if total_tokens == 0:
        raise ValueError("The model returned no token logits.")

    # ------------------- Created a set to memorize which tokens were validated
    checked_token_ids: set[int] = set()
    # ------------------ 50 tokens validated quickly, widening is rarely needed
    batch_size = min(50, total_tokens)

    # ------------------ Validate current batch; double the batch and try again
    while True:
        start = total_tokens - batch_size
        # ------------------------------------------------ Finds the batch_size
        candidates = np.argpartition(scores, start)[start:]
        # ----------------------------------------------------- Sorts the batch
        ranked_tokens = candidates[np.argsort(scores[candidates])[::-1]]

        # ----------------------------- Try candidates from best score downward
        for token_id_value in ranked_tokens:
            token_id = int(token_id_value)

            if token_id in checked_token_ids:
                continue

            checked_token_ids.add(token_id)

            if forbidden_ids and token_id in forbidden_ids:
                continue

            if token_id not in vocabulary:
                continue

            # ---------------------------------------- Decode the IDs into text
            token_text = model.decode([token_id])

            if not token_text:
                continue

            candidate_text = current_text + token_text
            context = get_schema_state(candidate_text, functions)

            if context.state != SchemaState.INVALID:
                return token_id, context

        # -------------------------------- If reached the end of the vocabulary
        if batch_size == total_tokens:
            break

        # ----------------------------------- Widen the batch size and go again
        batch_size = min(batch_size * 2, total_tokens)

    raise ValueError("No valid tokens remain for the current JSON prefix.")
