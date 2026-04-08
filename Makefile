PYTHON ?= python3
CONFIG ?= configs/default.yaml

.PHONY: demo
demo:
	$(PYTHON) demo/run_demo.py --config $(CONFIG)

