import json
from typing import Any
from .SchemaClass import DecoderContext, NumberState, TokenCache


def update_number_type(context: DecoderContext, token_text: str) -> None:
    """Update the number generation state with a generated token.

    Advances the number state according to the structure of a valid JSON
    number, including fractions and exponents.

    Args:
        context: Decoder context whose number state is updated.
        token_text: Text representation of the generated token.

    Returns:
        None.
    """
    state = context.number_state

    if state == NumberState.NOT_STARTED:
        if token_text == "-":
            context.number_state = NumberState.SIGN
        elif token_text == "0":
            context.number_state = NumberState.INTEGER
        elif token_text.isdigit():
            context.number_state = NumberState.INTEGER

    elif state == NumberState.SIGN:
        if token_text == "0":
            context.number_state = NumberState.INTEGER
        elif token_text.isdigit():
            context.number_state = NumberState.INTEGER

    elif state == NumberState.INTEGER:
        if token_text.isdigit():
            context.number_state = NumberState.INTEGER
        elif token_text == ".":
            context.number_state = NumberState.DECIMAL_POINT
        elif token_text in ("e", "E"):
            context.number_state = NumberState.EXPONENT

    elif state == NumberState.DECIMAL_POINT:
        if token_text.isdigit():
            context.number_state = NumberState.FRACTION

    elif state == NumberState.FRACTION:
        if token_text.isdigit():
            context.number_state = NumberState.FRACTION
        elif token_text in ("e", "E"):
            context.number_state = NumberState.EXPONENT

    elif state == NumberState.EXPONENT:
        if token_text in ("+", "-"):
            context.number_state = NumberState.EXPONENT_SIGN
        elif token_text.isdigit():
            context.number_state = NumberState.EXPONENT_DIGITS

    elif state == NumberState.EXPONENT_SIGN:
        if token_text.isdigit():
            context.number_state = NumberState.EXPONENT_DIGITS

    elif state == NumberState.EXPONENT_DIGITS:
        if token_text.isdigit():
            context.number_state = NumberState.EXPONENT_DIGITS


def get_allowed_number_tokens(model: Any, context: DecoderContext, token_cache: TokenCache) -> list[int]:  # noqa: E501
    """Get token IDs allowed for the current number state.

    Args:
        context: Current decoder context containing the number state.
        model: Language model used for token encoding.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        Token IDs that may continue the current numeric value.
    """
    from .functions import encode_single_token

    state = context.number_state

    if state == NumberState.NOT_STARTED:
        return get_number_start_tokens(model, token_cache)

    if state == NumberState.SIGN:
        return get_number_digit_tokens(model, token_cache)

    if state == NumberState.INTEGER:
        return (
            get_number_digit_tokens(model, token_cache)
            + [encode_single_token(model, ".")]
            + [
                encode_single_token(model, "e"),
                encode_single_token(model, "E"),
            ]
        )

    if state == NumberState.DECIMAL_POINT:
        return get_number_digit_tokens(model, token_cache)

    if state == NumberState.FRACTION:
        return (
            get_number_digit_tokens(model, token_cache)
            + [
                encode_single_token(model, "e"),
                encode_single_token(model, "E"),
            ]
        )

    if state == NumberState.EXPONENT:
        return (
            get_number_digit_tokens(model, token_cache)
            + [
                encode_single_token(model, "+"),
                encode_single_token(model, "-"),
            ]
        )

    if state == NumberState.EXPONENT_SIGN:
        return get_number_digit_tokens(model, token_cache)

    if state == NumberState.EXPONENT_DIGITS:
        return get_number_digit_tokens(model, token_cache)

    return []


def number_can_end(context: DecoderContext) -> bool:
    """Check whether the current number is in a valid ending state.

    Args:
        context: Current decoder context containing the number state.

    Returns:
        True if the current number can end, otherwise False.
    """
    return context.number_state in (
        NumberState.INTEGER,
        NumberState.FRACTION,
        NumberState.EXPONENT_DIGITS,
    )


def get_number_digit_tokens(model: Any, token_cache: TokenCache) -> list[int]:
    """Get vocabulary token IDs containing only numeric digits.

    Uses the cached digit tokens if they have already been generated.
    Otherwise, scans the model vocabulary and stores the result in the cache.

    Args:
        model: Language model whose vocabulary is inspected.
        token_cache: Cache used to store and reuse valid digit tokens.

    Returns:
        Token IDs whose decoded text contains only numeric digits.
    """

    if token_cache.digit_tokens is not None:
        return list(token_cache.digit_tokens)
    from .functions import get_token_text

    vocab_path = model.get_path_to_vocab_file()

    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    allowed = []

    for token_id in range(len(vocab)):
        token_text = get_token_text(model, token_id)

        if is_valid_number_digit_token(token_text):
            allowed.append(token_id)

    token_cache.digit_tokens = allowed
    return allowed


def is_valid_number_digit_token(token_text: str) -> bool:
    """Check whether token text contains only decimal digits.

    Args:
        token_text: Decoded token text to validate.

    Returns:
        True if the token is non-empty and contains only digits, otherwise
        False.
    """
    return bool(token_text) and all(
        char in "0123456789"
        for char in token_text
    )


def get_number_start_tokens(model: Any, token_cache: TokenCache) -> list[int]:
    """Get token IDs that may start a JSON number.

    Args:
        model: Language model used for token encoding.
        token_cache: Cache containing reusable model vocabulary tokens.

    Returns:
        Token IDs representing a minus sign or numeric digits.
    """
    from .functions import encode_single_token

    tokens = [
        encode_single_token(model, "-"),
    ]

    tokens.extend(get_number_digit_tokens(model, token_cache))

    return tokens
