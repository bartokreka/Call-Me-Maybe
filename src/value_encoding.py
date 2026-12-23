from typing import Any
from .SchemaClass import DecoderContext, StringState, TokenCache
from .string_encoding import get_allowed_string_tokens
from .number_encoding import get_allowed_number_tokens, number_can_end
from .boolean_encoding import get_allowed_boolean_tokens


def value_is_complete(context: DecoderContext) -> bool:
    """Check whether the current JSON value is completely generated.

    Args:
        context: Current decoder context containing the field type and
            value generation state.

    Returns:
        True if the current value is complete, otherwise False.
    """
    if context.current_field is None:
        return False
    value = get_current_value(context)
    if context.field_type == "string":
        return bool(context.string_state == StringState.DONE)
    if context.field_type in ("number", "integer"):
        # numbers end when the model emits the separator, not before
        return False
    if context.field_type == "boolean":
        return value in ("true", "false")
    return False


def get_allowed_value_tokens(context: DecoderContext, model: Any, token_cache: TokenCache) -> list[int]:  # noqa: E501
    """Get token IDs allowed for the current JSON value.

    Determines the valid tokens based on the current field type and value
    generation state.

    Args:
        context: Current decoder context containing field and value state.
        model: Language model used for token encoding.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        Token IDs that may be generated for the current value.
    """
    from .functions import encode_single_token
    if context.field_type == "string":
        return list(get_allowed_string_tokens(context, model, token_cache))
    if context.field_type in ("number", "integer"):
        tokens = list(get_allowed_number_tokens(model, context, token_cache))
        if context.field_type == "integer":
            # no fraction or exponent for integers
            banned = {encode_single_token(model, char) for char in ".eE"}
            tokens = [token for token in tokens if token not in banned]
        if number_can_end(context):
            more_fields = len(context.completed_fields) + 1 < len(context.function_schema)  # noqa: E501
            tokens.append(encode_single_token(model, "," if more_fields else "}"))  # noqa: E501
        return tokens
    if context.field_type == "boolean":
        return list(get_allowed_boolean_tokens(context, model))
    return []


def get_current_value(context: DecoderContext) -> str:
    """Get the generated value of the current JSON field.

    Args:
        context: Current decoder context containing the generated JSON text.

    Returns:
        The generated value of the current field, or an empty string if no
        current field or value is available.
    """
    if context.current_field is None:
        return ""
    prefix = f'"{context.current_field}":'
    if prefix not in context.generated_json_text:
        return ""
    return str(context.generated_json_text.split(prefix, 1)[1].strip())
