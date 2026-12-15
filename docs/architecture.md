# How MiniVec executes a request

```mermaid
flowchart TD
 A[HTTP request] --> B[FastAPI and Pydantic]
 B --> C[Engine reader/writer lock]
 C --> D[Collection]
 D -->|write| W[Validate full batch]
 W --> L[Append and fsync WAL]
 L --> M[Apply records and invalidate index]
 M -->|every 100 transactions| S[Atomic checkpoint]
 D -->|read| F{Metadata prefilter?}
 F -->|yes| X[Exact rank over matching rows]
 F -->|no| I[Flat / IVF / HNSW]
 I --> R[Exact candidate scores and optional postfilter]
 X --> O[ID, distance, metadata]
 R --> O
 S --> T[Snapshot and WAL replay on restart]
 T --> D
```

One Engine owns one local POSIX directory. One process only. A writer excludes every reader across collections. Waiting writers take precedence. Concurrent searches can share a warm index. A per-collection mutex serializes first construction. Returning copies protects mutable state after the read lock is released.

A write invalidates cached geometry. Bulk load first, then search once to build and call compact to persist the trained geometry. Automatic checkpoints after mutations contain live vectors and configuration, since the cache has just been invalidated. Reading an index with no saved geometry trains it in the foreground. Even prefiltering first obtains the index. This simplifies consistency but makes mixed writes and cold searches expensive.

Flat scans all rows. IVF trains Euclidean k-means even for dot product, then chooses lists using centroid scores. Its dot-product routing is heuristic. HNSW uses random exponentially distributed levels and nearest-neighbor pruning. It lacks the diversity heuristic of mature implementations. Edges can become asymmetric when capped. Both approximate indexes may return fewer than k records. Ties have no stable ordering.

The write path is synchronous and single-node. There is no replication, cross-process coordination, tenant isolation, authentication, or network encryption. Bind to loopback. Never share the volume across workers. Use trusted local files and inputs.
