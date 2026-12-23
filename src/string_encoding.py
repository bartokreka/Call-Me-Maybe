import json
from typing import Any
from .SchemaClass import DecoderContext, StringState, TokenCache


def find_unescaped_quote(text: str) -> int | None:
    """Find the first unescaped double quote in a string.

    Args:
        text: Text to search for an unescaped quote.

    Returns:
        The index of the first unescaped quote, or None if none is found.
    """
    backslashes = 0
    for i, char in enumerate(text):
        if char == '"' and backslashes % 2 == 0:
            return i
        backslashes = backslashes + 1 if char == "\\" else 0
    return None


def unescape_json_string(raw: str) -> str:
    """Decode supported JSON escape sequences in a string.

    Invalid escape sequences preserve their backslash, while a trailing
    backslash is ignored because its escape sequence is incomplete.

    Args:
        raw: String containing JSON escape sequences.

    Returns:
        The string with supported JSON escape sequences decoded.
    """
    simple = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    out = []
    i = 0
    while i < len(raw):
        char = raw[i]
        if char != "\\":
            out.append(char)
            i += 1
        elif i + 1 >= len(raw):
            break
        elif raw[i + 1] in '"\\/':
            out.append(raw[i + 1])
            i += 2
        elif raw[i + 1] in simple:
            out.append(simple[raw[i + 1]])
            i += 2
        else:
            out.append("\\")
            i += 1
    return "".join(out)


def quote_is_literal(source: str, value: str) -> bool:
    """Check whether a quote following a value is part of its content.

    Args:
        source: Original source text containing the value.
        value: String value whose following quote should be checked.

    Returns:
        True if a following quote belongs to the value content, otherwise
        False.
    """
    start = source.find(value)
    while start != -1:
        end = start + len(value)
        opened = start > 0 and source[start - 1] == '"'
        if source[end:end + 1] == '"' and not opened:
            return True
        start = source.find(value, start + 1)
    return False


def update_string_type(context: DecoderContext, token_text: str) -> None:
    """Update the string generation state with a generated token.

    Tracks the start, content, and completion of a JSON string value while
    accounting for escaped double quotes.

    Args:
        context: Decoder context whose string state and content are updated.
        token_text: Text representation of the generated token.

    Returns:
        None.
    """
    if context.string_state == StringState.NOT_STARTED:
        if token_text == '"':
            context.string_state = StringState.CONTENT
            context.string_content = ""
    elif context.string_state == StringState.CONTENT:
        if token_text == '"':
            # a quote preceded by an odd number of backslashes is escaped
            before = context.string_content
            backslashes = len(before) - len(before.rstrip("\\"))
            if backslashes % 2 == 0:
                context.string_state = StringState.DONE
                return
        context.string_content += token_text


def get_allowed_string_tokens(context: DecoderContext, model: Any, token_cache: TokenCache) -> list[int]:  # noqa: E501
    """Get token IDs allowed for the current string value.

    Restricts generated string content to text present in the original
    source while handling JSON string delimiters and escape sequences.

    Args:
        context: Current decoder context containing string and source state.
        model: Language model used for token encoding.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        Token IDs that may be generated for the current string value.
    """
    from .functions import encode_single_token
    if context.string_state == StringState.NOT_STARTED:
        return [encode_single_token(model, '"')]
    if context.string_state == StringState.CONTENT:
        raw = context.string_content
        source = context.source_text
        at_start = raw == ""
        tokens = []
        for token_id, text in get_string_content_tokens(model, token_cache):
            if at_start:
                # the model likes a leading space here, which is dropped
                text = text.lstrip(" ")
                if not text:
                    continue
            # only allow text the user actually wrote in the prompt
            if unescape_json_string(raw + text) in source:
                tokens.append(token_id)
        return tokens + [encode_single_token(model, '"')]

    return []


def get_string_content_tokens(model: Any, token_cache: TokenCache) -> Any:  # noqa: E501
    """Get vocabulary tokens that are valid inside a JSON string.

    Scans the model vocabulary for valid string content tokens and caches
    the result in the token cache.

    Args:
        model: Language model whose vocabulary is inspected.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        A list of valid token IDs and their decoded text.
    """
    if token_cache.string_tokens is not None:
        return token_cache.string_tokens

    from .functions import get_token_text

    vocab_path = model.get_path_to_vocab_file()

    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    allowed = []

    for token_id in range(len(vocab)):
        token_text = get_token_text(model, token_id)

        if is_valid_string_token(token_text):
            allowed.append((token_id, token_text))

    token_cache.string_tokens = allowed

    return allowed


def is_valid_string_token(token_text: str) -> bool:
    """Check whether token text is valid inside a JSON string.

    Rejects empty tokens, tokens containing unescaped double quotes, and
    tokens containing control characters.

    Args:
        token_text: Decoded token text to validate.

    Returns:
        True if the token can appear inside a JSON string, otherwise False.
    """
    if not token_text:
        return False

    # an escaped quote (\") is fine inside a string, a bare one is not
    if find_unescaped_quote(token_text) is not None:
        return False

    if any(ord(char) < 32 for char in token_text):
        return False

    return True
