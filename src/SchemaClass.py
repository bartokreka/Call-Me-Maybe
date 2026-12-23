from pydantic import BaseModel, Field
from enum import Enum


def get_parameters_schema(fn_name: str, function_definitions: list[dict]) -> dict[str, str | None]:  # noqa: E501
    """Get the parameter schema for a function.

    Args:
        fn_name: Name of the function whose parameter schema is requested.
        function_definitions: Available function definitions containing
            parameter information.

    Returns:
        A mapping of parameter names to their types. Returns a placeholder
        schema for an unknown function or an empty dictionary if the function
        cannot be found.
    """
    if fn_name == "Unknown function":
        return {"no_param": None}

    for function in function_definitions:

        if function["name"] == fn_name:

            return {
                name: definition["type"]
                for name, definition
                in function["parameters"].items()
            }

    return {}


class StringState(str, Enum):
    """Represent the states of JSON string value generation."""
    NOT_STARTED = "not_started"
    CONTENT = "string_content"
    DONE = "done"


class NumberState(str, Enum):
    """Represent the states of JSON number value generation."""
    NOT_STARTED = "not_started"
    SIGN = "sign"
    INTEGER = "integer"
    DECIMAL_POINT = "decimal_point"
    FRACTION = "fraction"
    EXPONENT = "exponent"
    EXPONENT_SIGN = "exponent_sign"
    EXPONENT_DIGITS = "exponent_digits"
    DONE = "done"


class JsonState(str, Enum):
    """Represent the states of constrained JSON generation."""
    OBJECT_START = "object_start"
    KEY = "key"
    COLON = "colon"
    VALUE = "value"
    COMMA_OR_END = "comma_or_end"
    DONE = "done"


class TokenCache(BaseModel):
    """Store reusable vocabulary token groups."""

    string_tokens: list[tuple[int, str]] | None = None
    digit_tokens: list[int] | None = None


class DecoderContext(BaseModel):
    """Store the state and data used during constrained JSON decoding.
    Tracks the current JSON generation state, function schema, generated
    fields and tokens, value-specific states, and generation progress.
    """
    state: JsonState
    function_schema: dict
    current_field: str | None = None
    field_type: str | None = None
    current_key_token_index: int = 0
    completed_fields: list[str] = Field(default_factory=list)
    generated_token_ids: list[int] = Field(default_factory=list)
    generated_json_text: str = ""
    value_state: str | None = None
    string_state: StringState = StringState.NOT_STARTED
    string_content: str = ""
    source_text: str = ""
    number_state: NumberState = NumberState.NOT_STARTED
    loading_state: int = 0
