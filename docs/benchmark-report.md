# Search evaluation

The Linux host reported AMD EPYC 7763, Python 3.12.14, NumPy 2.5.5, faiss-cpu 1.16.1 and hnswlib 0.8.0. This is one sequential run in a shared cloud environment. Scheduler noise affects tail latencies and means. Repeat on dedicated hardware for capacity planning.

## Procedure

1. Read the first 100,000 training rows and 200 test queries of [SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5) and [GloVe](https://ann-benchmarks.com/glove-100-angular.hdf5) from ANN-Benchmarks. Use squared L2 for SIFT and normalized cosine ranking for GloVe.
2. For each index run a new process with OPENBLAS_NUM_THREADS and OMP_NUM_THREADS set to 1. Compute subset top-ten ID sets with MiniVec Flat. Use seed 42 where applicable. The measured order per dataset was HNSW, IVF, Flat, hnswlib, FAISS.
3. Measure constructor wall time including vector preparation. Warm up with the first five queries for each parameter. Time each of the 200 queries individually with perf_counter. Exclude ground truth, recall calculation, HTTP, serialization and storage. The hnswlib wrapper sets ef on each query.
4. Report mean top-ten overlap divided by ten, 1 / mean seconds as QPS, and p50 and p95 of query milliseconds. Peak RSS is the Linux process high-water mark in MiB including input, imports and ground truth. It can remain elevated across settings. Build time is shared across settings of the same index.

FAISS uses exact IndexFlatL2 or IndexFlatIP. hnswlib uses M=12, ef_construction=48, one thread and inner product on normalized GloVe vectors. MiniVec uses those graph parameters but simpler pruning. IVF uses 128 clusters, ten Lloyd iterations and k-means++ seeding. Effort zero denotes an exact scan. Other efforts are nprobe or graph search width.

## Findings

IVF at 16 probes reached 0.992 SIFT recall but only 0.8865 on GloVe. At 64 GloVe probes the median was 7.0034 ms, slower than the exact 2.1771 ms NumPy scan. Gathering many scattered candidates can cost more than scoring one contiguous matrix. On SIFT the custom HNSW build took 160.181 seconds against 9.064 for hnswlib. A Python loop, heap operations and small array allocations are likely contributors. A profiler would be needed to quantify each. The graphs do not implement identical pruning.

The 200 queries are a small fixed sample. These measurements do not establish a universal speedup, semantic relevance or a service-level objective. See [all measurements](../benchmarks/results/tables.md) and the CSVs beside them.
