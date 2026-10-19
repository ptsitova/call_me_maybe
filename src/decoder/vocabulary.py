import json
from pathlib import Path


def load_vocabulary(path: Path) -> dict[int, str]:
    """Load the tokenizer vocabulary and invert it to token ID -> text"""

    with path.open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    return {
        int(token_id): token
        for token, token_id in vocabulary.items()
    }
