from typing import Any
from .SchemaClass import JsonState, DecoderContext, StringState, NumberState, TokenCache  # noqa: E501
from .string_encoding import update_string_type
from .number_encoding import update_number_type, number_can_end
from .key_encoding import get_allowed_key_tokens, key_is_complete
from .value_encoding import get_allowed_value_tokens, value_is_complete
from .loader import update_loading_state


def build_function_prompt(prompt: str, functions: list[dict]) -> str:
    """Build a prompt containing available functions and selection examples.

    Args:
        prompt: User request for which a function should be selected.
        functions: Available function definitions.

    Returns:
        A formatted prompt for function selection.
    """
    text = "Available functions:\n"

    for function in functions:
        text += f"{function['name']}: "
        text += f"{function['description']}\n"
    text += "Unknown function: the request is empty, gibberish, or not covered by any function above.\n"  # noqa: E501
    examples = [
        (f"{functions[0]['description']}", functions[0]['name']),
        ("asdkj qwe zzx", "Unknown function"),
        (f"{functions[-1]['description']}", functions[-1]['name']),
        ("", "Unknown function")
    ]
    for request, answer in examples:
        text += f"\nRequest: {request}\nFunction: {answer}\n"
    text += f"\nRequest: {prompt}\n"
    text += "Function:"
    return text


def get_function_tokens(model: Any, functions: list[dict]) -> dict[str, list[int]]:  # noqa: E501
    """Encode available function names into token sequences.

    Args:
        model: Language model used to encode function names.
        functions: Available function definitions.

    Returns:
        A mapping of function names to their token ID sequences.
    """
    function_tokens = {}
    for fd in functions:
        # the prompt ends with "Function:", so names follow a space
        function_tokens[fd["name"]] = model.encode(" " + fd["name"])[0].tolist()  # noqa: E501
    function_tokens["Unknown function"] = model.encode(" Unknown function")[0].tolist()  # noqa: E501
    return function_tokens


def get_allowed_tokens(context: DecoderContext, model: Any, token_cache: TokenCache) -> list[int]:  # noqa: E501
    """Get token IDs allowed by the current JSON decoder state.

    Args:
        context: Current decoder state and function schema.
        model: Language model used for token encoding.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        Token IDs that may be generated in the current state.
    """
    if context.state == JsonState.OBJECT_START:
        return [encode_single_token(model, "{")]
    if context.state == JsonState.KEY:
        return list(get_allowed_key_tokens(context, model))
    if context.state == JsonState.COLON:
        return [encode_single_token(model, ":")]
    if context.state == JsonState.VALUE:
        return list(get_allowed_value_tokens(context, model, token_cache))
    if context.state == JsonState.COMMA_OR_END:
        return get_allowed_separator_tokens(context, model)
    return []


def update_state(context: DecoderContext, token_text: str, model: Any) -> None:
    """Update the decoder state after generating a token.

    Advances the JSON decoding state based on the generated token and tracks
    completed fields, value states, and loading progress.

    Args:
        context: Decoder context to update.
        token_text: Text representation of the generated token.
        model: Language model used for token-related operations.

    Returns:
        None.
    """
    if context.state == JsonState.OBJECT_START:
        if token_text == "{":
            context.state = JsonState.KEY
            context.current_field = get_next_field(context)
            context.loading_state = 20
    elif context.state == JsonState.KEY:
        context.current_key_token_index += 1
        if key_is_complete(context, model):
            context.state = JsonState.COLON
            context.current_key_token_index = 0
            update_loading_state(context, 0.33)
    elif context.state == JsonState.COLON:
        if token_text == ":":
            context.state = JsonState.VALUE
            context.field_type = (context.function_schema[context.current_field])  # noqa: E501
            update_loading_state(context, 0.66)
        if context.field_type == "string":
            context.string_state = StringState.NOT_STARTED
        context.number_state = NumberState.NOT_STARTED
    elif context.state == JsonState.VALUE:
        if context.field_type == "string":
            update_string_type(context, token_text)
        elif context.field_type in ("number", "integer"):
            if token_text in (",", "}") and number_can_end(context):
                # the separator ends the number: close the field, then let
                # the separator be handled as the next json token
                context.completed_fields.append(str(context.current_field))
                context.current_field = None
                update_loading_state(context, 0.0)
                context.state = JsonState.COMMA_OR_END
                update_state(context, token_text, model)
                return
            update_number_type(context, token_text)
        if value_is_complete(context):
            context.completed_fields.append(context.current_field)
            context.current_field = None
            update_loading_state(context, 0.0)
            context.state = JsonState.COMMA_OR_END
    elif context.state == JsonState.COMMA_OR_END:
        if token_text == ",":
            context.current_field = get_next_field(context)
            context.current_key_token_index = 0
            context.state = JsonState.KEY
        elif token_text == "}":
            context.loading_state = 100
            context.state = JsonState.DONE


def get_next_field(context: DecoderContext) -> str | None:
    """Get the next field that has not yet been generated.

    Args:
        context: Current decoder context.

    Returns:
        The next field name, or None if all fields are complete.
    """
    generated_fields = get_generated_fields(context)
    for field in context.function_schema:
        if field not in generated_fields:
            return str(field)
    return None


def get_generated_fields(context: DecoderContext) -> list[str]:
    """Return the fields that have already been generated.

    Args:
        context: Current decoder context.

    Returns:
        A list of completed field names.
    """
    return list(context.completed_fields)


def get_allowed_separator_tokens(context: DecoderContext, model: Any) -> list[int]:  # noqa: E501
    """Get the allowed JSON separator token.

    Args:
        context: Current decoder context.
        model: Language model used for token encoding.

    Returns:
        A list containing the token ID for a comma or closing brace.
    """
    if all_fields_completed(context):
        allowed = encode_single_token(model, "}")
    else:
        allowed = encode_single_token(model, ",")
    return [allowed]


def all_fields_completed(context: DecoderContext) -> bool:
    """Check whether all fields in the function schema are complete.

    Args:
        context: Current decoder context.

    Returns:
        True if all fields are complete, otherwise False.
    """
    return len(context.completed_fields) == len(context.function_schema)


def encode_single_token(model: Any, text: str) -> int:
    """Encode text that is expected to correspond to exactly one token.

    Args:
        model: Language model used for encoding.
        text: Text to encode.

    Returns:
        The token ID corresponding to the text.

    Raises:
        ValueError: If the text does not encode to exactly one token.
    """
    ids = model.encode(text)[0].tolist()
    if len(ids) != 1:
        raise ValueError("Cannot find corresponding token in vocabulary")
    return int(ids[0])


def get_token_text(model: Any, token_id: int) -> str:
    """Decode a token ID into its text representation.

    Args:
        model: Language model used for decoding.
        token_id: Token ID to decode.

    Returns:
        The decoded token text.
    """
    return str(model.decode([token_id]))
