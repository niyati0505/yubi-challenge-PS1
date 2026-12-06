.PHONY: run test bench docker lint

PYTHON ?= python3
PYTHONPATH := src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bond_engine.cli demo --out-dir ./out

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest tests -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) benchmarks/run_bench.py --out-dir ./out

lint:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mypy src
	$(PYTHON) -m ruff check src tests benchmarks

docker:
	docker build -t yubi-bond-engine:latest .
	docker run --rm yubi-bond-engine:latest
