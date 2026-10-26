import json
from pathlib import Path
from src.data_models.output import FunctionCallResult
from src.exceptions import CustomParseError


def write_output(results: list[FunctionCallResult],
                 output_path: Path) -> None:
    """
    Write the generated results to the output JSON file.

    Args:
        results: Generated function calls, one per prompt.
        output_path: Destination file path.

    Raises:
        CustomParseError: If the file cannot be written.
    """

    # ----- Model_dump() gives plain dicts with the prompt/name/parameters keys
    data = [result.model_dump() for result in results]

    try:
        # --------- Create output directory with every missing parent directory
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # ------------------------------- Write the data out, if errors - catch
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    except OSError as e:
        raise CustomParseError(
            f"Cannot write output file: {output_path}"
            ) from e
