# MiniVec

[![MiniVec checks](https://github.com/Vishwatej384/MiniVec/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishwatej384/MiniVec/actions/workflows/ci.yml)

A single-process vector search engine implemented in Python and NumPy. Compare exact scans, an inverted file index trained with k-means++, and a multilayer HNSW graph. Store vectors and metadata locally, query through FastAPI, and recover logged mutations after a restart. FAISS and hnswlib are optional benchmark baselines.

**Start here** · [Architecture](docs/architecture.md) · [File format](docs/file-format.md) · [Benchmark report](docs/benchmark-report.md)

On 100,000 SIFT vectors, probing 16 IVF lists returned **99.2% Recall@10** at **3.43 ms median** across 200 queries. MiniVec Flat took 16.68 ms. FAISS Flat achieved exact recall with a lower p95 than that IVF setting. These are warm in-process measurements. See the full comparison below.

![Recall versus median latency on SIFT and GloVe](benchmarks/results/recall.png)

## Run locally

Use Linux or WSL, Python 3.11+ and Make. Python 3.11 and 3.12 are tested in CI.

```bash
git clone https://github.com/Vishwatej384/MiniVec.git
cd MiniVec
python3 -m venv .venv
source .venv/bin/activate
make install
make lint test
python examples/quickstart.py
make run
```

Alternatively run `docker compose up --build`. Visit [interactive API docs](http://127.0.0.1:8000/docs). Use one server process per storage directory. The local service has no authentication. Keep it bound to loopback. The default local directory is data/ and can be changed with MINIVEC_HOME. Compose uses a named volume.

## First search

In a second terminal, use a fresh collection name. Smaller scores are closer. L2 returns squared distance, cosine returns one minus cosine similarity and dot returns the negative inner product.

```bash
api=http://127.0.0.1:8000/collections
curl "$api" --json '{"name":"notes","dim":2,"metric":"cosine","index":"hnsw"}'
curl "$api/notes/vectors" --json '[{"id":"storage","vector":[1,0]},{"id":"graph","vector":[0,1]}]'
curl "$api/notes/search" --json '{"vector":[0.9,0.1],"k":1}'
curl -X POST "$api/notes/compact"
```

The search returns storage at distance approximately 0.006116. POST accepts one record or a list. GET, PUT and DELETE address a record by appending its ID to the vectors URL. PUT replaces the entire record. GET /collections lists names. DELETE /collections/{name} removes that collection. GET /collections/{name}/stats reports counts and sequence. GET /health checks liveness.

Use `flat`, `ivf` or `hnsw`. Query `effort` sets IVF probes or HNSW search width. Supply `"where":{"category":"book"}` for equality filtering on metadata. Default `pre` scores matching rows exactly. With `"strategy":"post"` the engine filters up to 4k candidates and can return fewer than k.

## Explore search decisions

Open [docs/explorer.html](docs/explorer.html) locally in a browser after cloning. Six recorded queries show examined rows, missed neighbors and graph expansions on a small 2D dataset. Regenerate with `python examples/explorer.py`.

Run local semantic retrieval on a text file or a text-based PDF. The first run downloads the [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and tokenizer to .data/ and verifies their hashes. ONNX Runtime runs the encoder locally. Documents stay local. This demo retrieves ranked passages without generating an answer.

```bash
python -m pip install -e '.[demo]'
python examples/rag_demo.py "How does crash recovery work?" docs/file-format.md docs/architecture.md
```

## Tradeoffs

Mutations invalidate cached geometry. Batch inserts, warm the index with a query, then compact to persist its geometry. Otherwise the first query can pay full reconstruction cost. Periodic checkpoints run every 100 transactions. Records are memory-resident. Writes take a global exclusive lock. There is no replication, worker coordination or production access control.

## Reproduce the benchmarks

Run `make bench` on Linux with a C++ compiler and about 1 GB for both datasets plus space for dependencies. Each benchmark runs in a separate process. For offline data generation after dependency installation, use `python -m benchmarks.run_benchmark synthetic IVF --n 10000 --queries 100`. Synthetic output is labeled separately. Add `--output /tmp/minivec-trial` to any individual benchmark command to preserve the published CSVs when experimenting. Run `python -m benchmarks.plots` after all real runs to regenerate figures and [tables](benchmarks/results/tables.md).

Effort means lists probed for IVF and search width for the graphs. Zero marks exact indexes. Peak memory is process RSS including ground truth and input. The tables below record the published run.

![Serial throughput by effort](benchmarks/results/qps.png)

### SIFT  •  squared L2

|Index|Effort|Recall@10|QPS|p50 ms|p95 ms|Build s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|Flat|0|1.0|55.98|16.6845|24.2787|0.019|201.5|
|IVF|1|0.494|3926.64|0.1932|0.4825|3.828|204.1|
|IVF|4|0.853|1368.64|0.6838|1.163|3.828|204.1|
|IVF|16|0.992|231.02|3.4276|11.2942|3.828|204.1|
|IVF|64|1.0|67.79|12.1825|26.3178|3.828|221.6|
|HNSW|16|0.7285|860.9|1.0166|2.2499|160.181|192.5|
|HNSW|48|0.8685|512.54|1.7359|4.0858|160.181|192.5|
|HNSW|128|0.922|288.1|2.9484|5.9484|160.181|192.5|
|hnswlib|16|0.819|9701.42|0.0611|0.3038|9.064|190.5|
|hnswlib|48|0.956|11240.45|0.0794|0.1683|9.064|190.5|
|hnswlib|128|0.989|5863.76|0.1605|0.2779|9.064|190.5|
|FAISS|0|1.0|215.87|3.7065|6.3543|0.101|190.7|

### GloVe  •  cosine

|Index|Effort|Recall@10|QPS|p50 ms|p95 ms|Build s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|Flat|0|1.0|403.31|2.1771|4.4699|0.034|166.6|
|IVF|1|0.4845|6498.03|0.1435|0.2349|2.84|169.7|
|IVF|4|0.7195|1786.49|0.4409|1.384|2.84|169.7|
|IVF|16|0.8865|511.64|1.7408|3.1692|2.84|169.7|
|IVF|64|0.99|129.95|7.0034|10.3907|2.84|169.7|
|HNSW|16|0.4555|2059.01|0.4394|0.7028|131.574|166.9|
|HNSW|48|0.6315|859.82|1.0334|2.1416|131.574|166.9|
|HNSW|128|0.7625|405.5|2.2705|3.56|131.574|166.9|
|hnswlib|16|0.533|8258.31|0.0636|0.1563|12.361|197.5|
|hnswlib|48|0.738|7046.03|0.1214|0.2581|12.361|197.5|
|hnswlib|128|0.8425|3526.32|0.247|0.4616|12.361|197.5|
|FAISS|0|1.0|362.29|2.5311|3.8324|0.055|184.6|
