from src.data_models.function_definition import FunctionDefinition
from src.decoder.schema_validator import is_valid_function_call_prefix


def get_valid_token_ids(current_text: str,
                        vocabulary: dict[int, str],
                        functions: list[FunctionDefinition]) -> list[int]:
    """Return token IDs that keep the generated text valid"""
    valid_token_ids: list[int] = []

    for token_id, token_text in vocabulary.items():
        candidate_text = current_text + token_text

        if is_valid_function_call_prefix(
            candidate_text,
            functions,
        ):
            valid_token_ids.append(token_id)

    return valid_token_ids
