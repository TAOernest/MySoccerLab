# Makefile for the soccer-event-lab project

.PHONY: setup test demo

setup:
	@echo "Installing dependencies..."
	uv sync

test:
	@echo "Running tests..."
	uv run -m pytest tests/

demo:
	@echo "Running demo (placeholder)..."
	# This target is reserved for running examples/demo.py in the future.
	@echo "No demo script yet."
