.SILENT:

install:
	uv sync

run:
	uv run python -m src \
	--functions_definition data/input/functions_definition.json \
	--input data/input/function_calling_tests.json \
	--output data/output/function_calls.json

debug:
	uv run python -m pdb -m src \
	--functions_definition data/input/functions_definition.json \
	--input data/input/function_calling_tests.json \
	--output data/output/function_calls.json

clean:
	find . -type d \( -name "__pycache__" -o -name ".mypy_cache" \) -exec rm -r {} +

lint:
	uv run python -m flake8 .
	uv run python -m mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs