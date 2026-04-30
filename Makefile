PYTHON ?= python3

.PHONY: setup run clean clean-artifacts

setup:
	$(PYTHON) -m pip install -r requirements.txt

run:
	./run.sh

clean:
	rm -rf __pycache__ src/gpu_fft_image_pipeline/__pycache__ .pytest_cache

clean-artifacts:
	rm -rf input output logs
