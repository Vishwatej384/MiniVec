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


def encode(texts):
    import hashlib
    from urllib.request import urlretrieve

    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    def fetch(name, digest):
        path = Path(".data") / Path(name).name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urlretrieve(
                "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
                + name,
                path,
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model file {path}. Check upstream version.")
        return str(path)

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(
        fetch(
            "onnx/model.onnx",
            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        ),
        options,
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_file(
        fetch(
            "tokenizer.json",
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        )
    )
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    batches = []
    for start in range(0, len(texts), 16):
        enc = tokenizer.encode_batch(texts[start : start + 16])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        tokens = model.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        batches.append((tokens * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True))
    return np.vstack(batches)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    docs = [d for path in a.files for d in chunks(path)]
    if not docs:
        p.error("No extractable text")
    vectors = encode([d["text"] for d in docs] + [a.query])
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
