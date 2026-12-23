from typing import Any
from .SchemaClass import DecoderContext


def key_is_complete(context: DecoderContext, model: Any) -> bool:
    """Check whether all tokens of the current JSON key were generated.

    Args:
        context: Current decoder context.
        model: Language model used to encode the expected key.

    Returns:
        True if the current key is complete, otherwise False.
    """
    if context.current_field is None:
        return False
    expected = model.encode(f'"{context.current_field}"')[0].tolist()
    return bool(context.current_key_token_index >= len(expected))


def get_allowed_key_tokens(context: DecoderContext, model: Any) -> list[int]:
    """Get the next allowed token for the current JSON key.

    Args:
        context: Current decoder context.
        model: Language model used to encode the expected key.

    Returns:
        A list containing the next allowed token ID, or an empty list if
        there is no current field or the key is already complete.
    """
    if context.current_field is None:
        return []
    expected = model.encode(f'"{context.current_field}"')[0].tolist()
    if context.current_key_token_index >= len(expected):
        return []
    return [expected[context.current_key_token_index]]


def get_current_key_tokens(context: DecoderContext, model: Any) -> list[int]:
    """Get the generated token IDs belonging to the current JSON key.

    Searches the generated tokens in reverse until the opening quote of the
    current key is reached.

    Args:
        context: Current decoder context containing generated token IDs.
        model: Language model used to decode token IDs.

    Returns:
        Token IDs belonging to the current JSON key.
    """
    from .functions import get_token_text
    tokens = context.generated_token_ids
    if not tokens:
        return []
    key_tokens: list[int] = []
    for token_id in reversed(tokens):
        token_text = get_token_text(model, token_id)
        if token_text == '"':
            break
        key_tokens.insert(0, token_id)
    return key_tokens
