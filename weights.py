"""Pinned ONNX and tokenizer files for reproducible offline evaluation."""
import os
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.getenv("MODEL_DIR", ROOT / ".cache"))
MODEL = "Xenova/all-MiniLM-L6-v2"
REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"
CHECKSUM = "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"


def model():
    CACHE.mkdir(exist_ok=True)
    for filename in ("tokenizer.json", "onnx/model_quantized.onnx"):
        target = CACHE / Path(filename).name
        if not target.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}"
            with urlopen(url, timeout=180) as res:
                raw = res.read()
            if filename.endswith(".onnx") and sha256(raw).hexdigest() != CHECKSUM:
                raise ValueError("Unexpected model checksum")
            target.write_bytes(raw)
    if sha256(target.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError(f"Check cached weights in {CACHE}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    return session, tok
