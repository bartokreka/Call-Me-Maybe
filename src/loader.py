from .SchemaClass import DecoderContext


def update_loading_state(context: DecoderContext, stage: float) -> None:
    """Update the loading progress based on parameter generation progress.

    Args:
        context: Decoder context containing the current loading state,
            schema, and completed fields.
        stage: Progress within the current field, represented as a value
            between 0.0 and 1.0.

    Returns:
        None.
    """
    total_fields = len(context.function_schema)
    completed = len(context.completed_fields)
    field_size = 80 / total_fields
    context.loading_state = int(20 + (completed + stage) * field_size)


def loader(context: DecoderContext) -> str:
    """Create a text-based progress bar for the current loading state.

    Args:
        context: Decoder context containing the current loading percentage.

    Returns:
        A formatted progress bar showing the current loading percentage.
    """
    bar_length = 20
    filled = int(bar_length * context.loading_state / 100)

    bar = "#" * filled + "-" * (bar_length - filled)

    return (f"\r[{bar}] {context.loading_state}%")
