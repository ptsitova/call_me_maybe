import json
from pathlib import Path


def load_vocabulary(path: Path) -> dict[int, str]:
    """
    Load the tokenizer vocabulary and invert it to token ID -> text.

    Used for encoding. Generation needs the opposite direction,
    so the mapping is inverted here once at startup,
    and the decoder can look tokens up by ID in O(1) for the whole run.

    Args:
        path: Path to the tokenizer vocabulary JSON file.

    Returns:
        A mapping of token IDs to their text.
    """

    with path.open("r", encoding="utf-8") as file:
        # ----------------------------------- Direction: token text -> token ID
        vocabulary = json.load(file)

    # --------------------------------------- Direction: token ID -> token text
    return {
        int(token_id): token
        for token, token_id in vocabulary.items()
    }
