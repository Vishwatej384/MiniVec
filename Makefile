.PHONY: install test lint run bench
install:
	python -m pip install -e '.[dev]'
test:
	python -m pytest --cov=minivec --cov-fail-under=80
lint:
	ruff check .
	ruff format --check .
	mypy src
run:
	uvicorn minivec.api.main:create_app --factory
bench:
	python -m pip install -e '.[bench]'
	set -e; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; for d in sift glove; do for i in HNSW IVF Flat hnswlib FAISS; do python -m benchmarks.run_benchmark $$d $$i; done; done
	python -m benchmarks.plots
