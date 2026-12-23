import argparse
from pathlib import Path
from typing import Any
import llm_sdk
from .loader import loader
from .string_encoding import find_unescaped_quote, unescape_json_string, quote_is_literal  # noqa: E501
from .functions import get_function_tokens, get_allowed_tokens, update_state, build_function_prompt, encode_single_token  # noqa: E501
from .file_helpers import get_prompt_tokens, create_result_file, load_function_definitions, load_file, load_json_with_repair  # noqa: E501
from .SchemaClass import get_parameters_schema, DecoderContext, JsonState, StringState, TokenCache  # noqa: E501


def select_function(model: Any, input_ids: list[int], functions: Any) -> Any | None:  # noqa: E501
    """Select the most likely function using constrained token generation.

    Generates a function name token by token while restricting the model's
    output to tokens belonging to valid function names.

    Args:
        model: Language model used to generate token logits.
        input_ids: Token IDs representing the current model input.
        functions: Available functions from which a function is selected.

    Returns:
        The name of the selected function, or "Unknown function" if no valid
        function can be determined.
    """
    function_tokens = get_function_tokens(model, functions)
    generated: list[int] = []
    selected_function = None
    max_function_name = max(len(tokens) for tokens in function_tokens.values())
    for _ in range(max_function_name):
        logits = model.get_logits_from_input_ids(input_ids + generated)
        masked_logits = [float("-inf")] * len(logits)

        if selected_function is None:
            valid_candidates = []
            for name, tokens in function_tokens.items():
                if tokens[:len(generated)] == generated:
                    valid_candidates.append(name)
            if not valid_candidates:
                return "Unknown function"

            valid_tokens = set()
            for name in valid_candidates:
                tokens = function_tokens[name]
                if len(tokens) > len(generated):
                    valid_tokens.add(tokens[len(generated)])

            if len(valid_candidates) == 1:
                selected_function = valid_candidates[0]
                break

            for token in valid_tokens:
                masked_logits[token] = logits[token]

            next_token = masked_logits.index(max(masked_logits))
            generated.append(next_token)

            for name, tokens in function_tokens.items():
                if generated == tokens:
                    selected_function = name
                    break
        if len(generated) > max_function_name:
            selected_function = "Unknown function"
            break
    return selected_function


def apply_mask(logits: list[float], valid_tokens: list[int]) -> list[float]:
    """Mask logits to allow only valid token IDs.

    Sets the logits of invalid tokens to negative infinity while preserving
    the original logits for valid tokens.

    Args:
        logits: Logit values produced by the model for each token.
        valid_tokens: Token IDs that are allowed to remain unmasked.

    Returns:
        A list of logits where invalid tokens are set to negative infinity.
    """
    masked = [float("-inf")] * len(logits)

    for token_id in valid_tokens:
        masked[token_id] = logits[token_id]

    return masked


def decode_parameters(model: Any, input_ids: list[int], context: DecoderContext, token_cache: TokenCache) -> Any:  # noqa: E501
    """Generate function parameters using constrained JSON decoding.

    Generates parameter tokens while restricting the model output to tokens
    allowed by the current decoder state. Updates the decoder context until
    JSON generation is complete.

    Args:
        model: Language model used to generate and decode tokens.
        input_ids: Token IDs representing the current model input.
        context: Decoder context containing the JSON generation state,
            function schema, and generated content.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        The generated JSON parameters as a string, or None if no valid token
        can be generated.
    """
    while context.state != JsonState.DONE:
        valid_tokens = get_allowed_tokens(context, model, token_cache)
        if not valid_tokens:
            return
        if len(valid_tokens) == 1:
            chosen = [valid_tokens[0]]
        else:
            logits = model.get_logits_from_input_ids(input_ids)
            masked_logits = apply_mask(logits, valid_tokens)
            chosen = [max(range(len(masked_logits)), key=lambda token_id: masked_logits[token_id])]  # noqa: E501
            if context.string_state == StringState.CONTENT and context.field_type == "string":  # noqa: E501
                chosen_text = model.decode(chosen)
                if context.string_content == "" and chosen_text.startswith(" "):  # noqa: E501
                    # drop the leading space the model puts after the quote
                    chosen = model.encode(chosen_text.lstrip(" "))[0].tolist()
                # the model wants a token that contains a quote (e.g. `!"`):
                # emit the text before it, then either an escaped quote
                # (part of the value) or the closing quote
                best = max(range(len(logits)), key=lambda token_id: logits[token_id])  # noqa: E501
                best_text = model.decode([best])
                quote_at = find_unescaped_quote(best_text)
                if quote_at is not None:
                    prefix = best_text[:quote_at]
                    value = unescape_json_string(context.string_content + prefix)  # noqa: E501
                    if value in context.source_text and (prefix or context.string_content):  # noqa: E501
                        chosen = model.encode(prefix)[0].tolist() if prefix else []  # noqa: E501
                        if quote_is_literal(context.source_text, value):
                            chosen += model.encode('\\"')[0].tolist()
                        else:
                            chosen.append(encode_single_token(model, '"'))
        for next_token in chosen:
            input_ids.append(next_token)
            context.generated_token_ids.append(next_token)
            token_text = model.decode([next_token])
            context.generated_json_text += token_text
            print(loader(context))
            update_state(context, token_text, model)
    print(loader(context))
    return str(context.generated_json_text)


def parse_arguments() -> Any:
    """Parse command-line arguments for the application.

    Returns:
        Parsed command-line arguments containing the input, output, and
        function definition paths.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=False)
    parser.add_argument("--output", type=Path, required=False)
    parser.add_argument("--functions_definition", type=Path, required=False)
    return parser.parse_args()


def make_the_llm_work(model: Any, prompt: str, functions: Any, output_path: Path, token_cache: TokenCache,) -> None:  # noqa: E501
    """Generate and store a function call for the given prompt.

    Uses the language model to select an appropriate function, generates its
    parameters using constrained decoding, validates the generated JSON, and
    writes the resulting function call to the output file.

    Args:
        model: Language model used for function selection and parameter
            generation.
        prompt: User prompt from which the function call is generated.
        functions: Available function definitions and their parameter schemas.
        output_path: Path to the file where the generated result is stored.
        token_cache: Cache of vocabulary token groups reused across calls.

    Returns:
        None.
    """
    if prompt.strip() == "":
        create_result_file(output_path, {"prompt": prompt, "name": "Unknown function", "parameters": {}})  # noqa: E501
        return
    function_prompt = build_function_prompt(prompt, functions)
    input_ids = model.encode(function_prompt)[0].tolist()
    # let the llm select the function used for the prompt
    selected_function = select_function(model, input_ids, functions)
    if selected_function == "Unknown function":
        create_result_file(output_path, {"prompt": prompt, "name": "Unknown function", "parameters": {}})  # noqa: E501
        return
    # get the parameters for the given function
    schema = get_parameters_schema(selected_function, functions)
    # tell the model which function was chosen so the parameters are
    # generated for the right request
    input_ids += model.encode(f" {selected_function}\nParameters as JSON, copying string values exactly from the request and escaping double quotes as \\\":\n")[0].tolist()  # noqa: E501
    # initialize context
    decoder = DecoderContext(
        state=JsonState.OBJECT_START,
        function_schema=schema,
        source_text=prompt
    )
    # let llm generate parameters based on contraint decoding
    parameters_str = decode_parameters(model, input_ids, decoder, token_cache)
    try:
        parameters = load_json_with_repair(parameters_str)
    except ValueError:
        print(f"Not valid json {parameters_str}")
        return

    # "number" parameters must be floats (3 -> 3.0)
    for name, param_type in schema.items():
        if param_type == "number" and name in parameters:
            parameters[name] = float(parameters[name])

    output = {
            "prompt": prompt,
            "name": selected_function,
            "parameters": parameters
        }
    create_result_file(output_path, output)


def main() -> None:
    """Run the function-calling application."""
    args = parse_arguments()
    input_path = args.input
    if not input_path:
        try:
            input_path = Path("data/input/function_calling_tests.json")
        except ValueError:
            print("No such file or directory.")
            return
    output_path = args.output
    if not output_path:
        try:
            output_path = Path("data/output/function_calling_results.json")
        except ValueError:
            print("error")
            return
    model = llm_sdk.Small_LLM_Model()
    token_cache = TokenCache()
    if input_path.suffix.lower() == ".json":
        prompt_tokens = get_prompt_tokens(input_path, model)
        if prompt_tokens is None:
            return
        prompts = list(prompt_tokens.keys())
    else:
        text = load_file(input_path)
        if text is None:
            return
        prompts = [text.strip()]
    functions = load_function_definitions()
    if functions is None:
        return
    for prompt in prompts:
        make_the_llm_work(model, prompt, functions, output_path, token_cache)


if __name__ == "__main__":
    main()
