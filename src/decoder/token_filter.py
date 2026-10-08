# from operator import is_

import numpy as np
from llm_sdk import Small_LLM_Model
from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_state import SchemaContext, SchemaState
from src.decoder.schema_validator import get_schema_state, is_valid_function_call_prefix


def get_valid_token_ids(model: Small_LLM_Model,
                        current_text: str,
                        vocabulary: dict[int, str],
                        functions: list[FunctionDefinition]) -> list[int]:
    """Return token IDs that keep the generated text valid"""
    valid_token_ids: list[int] = []

    for token_id in vocabulary:
        token_text = model.decode([token_id])

        if not token_text:
            continue

        candidate_text = current_text + token_text

        if is_valid_function_call_prefix(candidate_text, functions):
            valid_token_ids.append(token_id)

    return valid_token_ids


# -------------------------------------------- Speed buddy. Optimized via NumPy
# def get_best_valid_token_id(model: Small_LLM_Model,
#                             current_text: str,
#                             vocabulary: dict[int, str],
#                             functions: list[FunctionDefinition],
#                             logits: list[float]) -> int:
#     """Return the highest-logit token that preserves schema validity"""
#     token_ids = np.argsort(np.asarray(logits))[::-1]

#     for token_id_value in token_ids:
#         token_id = int(token_id_value)

#         if token_id not in vocabulary:
#             continue

#         token_text = model.decode([token_id])

#         if not token_text:
#             continue

#         candidate_text = current_text + token_text

#         if is_valid_function_call_prefix(candidate_text, functions):
#             return token_id

#     raise ValueError("No valid tokens remain for the current JSON prefix.")


def get_best_valid_token_id(model: Small_LLM_Model,
                            current_text: str,
                            vocabulary: dict[int, str],
                            functions: list[FunctionDefinition],
                            logits: list[float],
                            forbidden_ids: set[int] | None = None) -> tuple[int, SchemaContext]:
    """Return the highest-logit token that preserves schema validity."""
    scores = np.asarray(logits)
    total_tokens = len(scores)

    if total_tokens == 0:
        raise ValueError("The model returned no token logits.")

    checked_token_ids: set[int] = set()
    batch_size = min(50, total_tokens)

    while True:
        start = total_tokens - batch_size
        candidate_indices = np.argpartition(scores, start)[start:]
        ranked_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

        for token_id_value in ranked_indices:
            token_id = int(token_id_value)

            if token_id in checked_token_ids:
                continue

            checked_token_ids.add(token_id)

            if forbidden_ids and token_id in forbidden_ids:
                continue

            if token_id not in vocabulary:
                continue

            token_text = model.decode([token_id])

            if not token_text:
                continue

            candidate_text = current_text + token_text
            context = get_schema_state(candidate_text, functions)

            if context.state != SchemaState.INVALID:
                return token_id, context

        if batch_size == total_tokens:
            break

        batch_size = min(batch_size * 2, total_tokens)

    raise ValueError("No valid tokens remain for the current JSON prefix.")
