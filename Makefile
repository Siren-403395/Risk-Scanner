.PHONY: install test build-index run-gradio

install:
	pip install -r requirements.txt

test:
	pytest

build-index:
	python scripts/build_index.py --config configs/dev.yaml

run-gradio:
	python scripts/run_gradio.py --config configs/dev.yaml

