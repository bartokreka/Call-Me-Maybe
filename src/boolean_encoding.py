import json
from typing import Any
from .SchemaClass import DecoderContext


def get_allowed_boolean_tokens(context: DecoderContext, model: Any) -> list[int]:  # noqa: E501
    """Get token IDs allowed for the current boolean value.

    Checks the model vocabulary and allows tokens that keep the generated
    value a valid prefix of a JSON boolean.

    Args:
        context: Current decoder context containing the generated value.
        model: Language model whose vocabulary is inspected.

    Returns:
        Token IDs that may continue the current boolean value.
    """
    from .functions import get_token_text
    from .value_encoding import get_current_value

    value = get_current_value(context)

    vocab_path = model.get_path_to_vocab_file()

    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    allowed = []

    for token_id in range(len(vocab)):
        token_text = get_token_text(model, token_id)

        candidate = value + token_text

        if boolean_prefix_is_valid(candidate):
            allowed.append(token_id)

    return allowed


def boolean_prefix_is_valid(value: str) -> bool:
    """Check whether a value is a valid prefix of a JSON boolean.

    Args:
        value: Boolean value prefix to validate.

    Returns:
        True if the value is a prefix of "true" or "false", otherwise False.
    """
    return (
        "true".startswith(value)
        or "false".startswith(value)
    )
