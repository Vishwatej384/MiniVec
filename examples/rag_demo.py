"""Local retrieval stage for text or PDF files. No generation or remote API."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from minivec.engine import Engine


def chunks(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
    else:
        pages = [path.read_text()]
    for page, text in enumerate(pages, 1):
        words = text.split()
        for start in range(0, len(words), 80):
            yield {
                "file": path.name,
                "page": page,
                "text": " ".join(words[start : start + 100]),
            }
            if start + 100 >= len(words):
                break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    docs = [d for path in a.files for d in chunks(path)]
    if not docs:
        p.error("No extractable text")
    vectors = model.encode([d["text"] for d in docs] + [a.query])
    with TemporaryDirectory() as folder:
        e = Engine(Path(folder))
        e.create("docs", vectors.shape[1])
        e.call(
            "docs",
            "put",
            [
                {"id": str(i), "metadata": d, "vector": vectors[i]}
                for i, d in enumerate(docs)
            ],
        )
        for match in e.call("docs", "search", vectors[-1].tolist(), 3):
            print(match)


if __name__ == "__main__":
    main()
