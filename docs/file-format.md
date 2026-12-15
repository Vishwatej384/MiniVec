# MV01 format and recovery

Each collection owns a directory under MINIVEC_HOME. A snapshot and an append-only wal are authoritative. Files below hidden temporary directories are ignored at startup.

| Offset | Width | Contents |
|---|---:|---|
| 0 | 4 | ASCII MV01 |
| 4 | 8 | Little-endian unsigned metadata byte count N |
| 12 | 4 | Little-endian CRC32 of metadata followed by the vector block |
| 16 | N | UTF-8 JSON array of config, sequence and ordered ID/metadata pairs |
| 16 + N | 4 × count × dim | Row-major little-endian float32 vectors |

Config contains dim, metric and index. Optional geometry holds IVF centers and posting lists or HNSW layers and entry. Graph keys are converted back to integers on load. Row numbers refer to the ordered ID list. The loader checks CRC, memory maps the vector block and materializes Python records. The service is memory-resident.

Each WAL line contains eight lowercase hexadecimal CRC32 digits, a space, compact JSON bytes and LF. The checksum covers just JSON. An event contains seq, put and delete. A batch is one event. A missing final LF is treated as a torn tail and truncated. A complete line with a failed checksum stops startup. CRC detects accidental damage and provides no authentication.

The writer syncs the log before applying the mutation. At checkpoint it writes and syncs snapshot.tmp, renames it over snapshot, syncs the directory, then truncates and syncs the log. On restart, sequence numbers at or below the snapshot sequence are skipped. A forward gap fails recovery. A synced transaction may survive even if the caller never saw success. A client retry should inspect the ID first. The crash tests model process death on Linux, with no claim of recovery from lost hardware or arbitrary filesystem failure.
