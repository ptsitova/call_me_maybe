import json
from pathlib import Path
from src.data_models.output import FunctionCallResult
from src.exceptions import CustomParseError


def write_output(results: list[FunctionCallResult],
                 output_path: Path) -> None:
    """Write function call results to a JSON file.

    Args:
        results: List of generated function call results.
        output_path: Path of the output JSON file.

    Raises:
        CustomParseError: If the file cannot be written.
    """

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump([result.model_dump() for result in results],
                      file,
                      indent=2,
                      ensure_ascii=False)
    except OSError as e:
        raise CustomParseError(
            f"Cannot write output file: {output_path}"
            ) from e
