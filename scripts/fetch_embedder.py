from __future__ import annotations

import hashlib
import urllib.request

from ragov.packs.embedding import DEFAULT_MODEL

SOURCE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
FILES = {  # local name -> (path at the source, SHA-256 of the copy used for the calibration)
    "model.onnx": ("onnx/model_quint8_avx2.onnx",
                   "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "tokenizer.json": ("tokenizer.json",
                       "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


def main() -> None:
    """Download the local text-embedding model (about 23 MB) and check that it is the same file."""
    DEFAULT_MODEL.mkdir(parents=True, exist_ok=True)
    for name, (path, expected) in FILES.items():
        target = DEFAULT_MODEL / name
        if not target.exists():
            data = urllib.request.urlopen(SOURCE + path, timeout=120).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise SystemExit(f"{name} differs from the calibrated version; not saved")
            target.write_bytes(data)
        elif hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{target} differs from the calibrated version")
        print(f"{target} ok")


if __name__ == "__main__":
    main()
