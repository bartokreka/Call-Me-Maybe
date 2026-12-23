import re
import json
from pathlib import Path
from typing import Any


def load_file(path: str) -> str | None:
    """Load and return the contents of a text file.

    Args:
        path: Path to the file to load.

    Returns:
        The file contents as a string, or None if the file does not exist.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print(f"Input file does not exist: {path}")
        return None


def create_result_file(output_path: Path, result_json: dict[str, Any]) -> None:  # noqa: E501
    """Append a result to a JSON output file.

    Creates the output directory and file if they do not exist. Existing
    results are preserved and the new result is appended.

    Args:
        output_path: Path to the output JSON file.
        result_json: Result data to append to the file.

    Returns:
        None.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
        if isinstance(results, dict):
            results = [results]
    results.append(result_json)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def load_function_definitions() -> Any:
    """Load function definitions from the default JSON file.

    Returns:
        The parsed function definitions, or None if the file does not exist
        or contains invalid JSON.
    """
    path = Path("data/input/functions_definition.json")
    try:
        with path.open("r", encoding="utf-8") as f:
            func_def = json.load(f)
    except FileNotFoundError:
        print(f"Input file does not exist: {path}")
        return None
    except json.JSONDecodeError:
        print(f"Input file is not valid JSON: {path}")
        return None
    return func_def


def get_prompt_tokens(input_file: Path, model: Any) -> dict[str, list[int]] | None:  # noqa: E501
    """Load prompts from a JSON file and encode them into tokens.

    Args:
        input_file: Path to the JSON file containing the prompts.
        model: Language model used to encode each prompt.

    Returns:
        A mapping of prompts to their token ID sequences, or None if the
        input file does not exist or contains invalid JSON.
    """
    try:
        with input_file.open("r", encoding="utf-8") as f:
            prompts = json.load(f)
    except FileNotFoundError:
        print(f"Input file does not exist: {input_file}")
        return None
    except json.JSONDecodeError:
        print(f"Input file is not valid JSON: {input_file}")
        return None
    prompt_tokens = {}
    for prompt in prompts:
        prompt_tokens[prompt["prompt"]] = model.encode(prompt["prompt"])[0].tolist()  # noqa: E501
    return prompt_tokens


def repair_json_backslashes(value: str) -> str:
    """Escape backslashes that do not start valid JSON escape sequences.

    Args:
        value: JSON string that may contain invalid backslashes.

    Returns:
        The string with invalid backslashes escaped.
    """
    return re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', value)


def load_json_with_repair(value: str) -> Any:
    """Parse a JSON string, repairing invalid backslashes if necessary.

    Attempts to parse the value directly first. If parsing fails, invalid
    backslashes are repaired before parsing is attempted again.

    Args:
        value: JSON string to parse.

    Returns:
        The parsed JSON value.

    Raises:
        JSONDecodeError: If the value is still invalid JSON after repair.
    """
    try:
        return json.loads(value)
    except ValueError:
        repaired = repair_json_backslashes(value)
        return json.loads(repaired)
