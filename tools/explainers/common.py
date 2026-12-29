"""Shared helpers for the explainer exporters. Run with a Python that has PyTorch installed."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "public" / "explainers-data"


TYPES = {np.float32: "f32", np.uint8: "u8", np.uint16: "u16"}


def write_pack(folder: str, name: str, arrays: dict, meta: dict) -> None:
    """Write <name>.bin (arrays back to back, 4-byte aligned) and <name>.json (its index plus `meta`).

    float32 arrays are stored as they are. uint8 and uint16 arrays may carry `lo`/`hi` in a (array, lo, hi) tuple:
    value = lo + stored / (255 or 65535) * (hi - lo).
    """
    out = OUT / folder
    out.mkdir(parents=True, exist_ok=True)
    blob, index = bytearray(), {}
    for key, value in arrays.items():
        entry = {}
        if isinstance(value, tuple):
            value, entry["lo"], entry["hi"] = value[0], float(value[1]), float(value[2])
        value = np.ascontiguousarray(value)
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        assert value.dtype.type in TYPES, (key, value.dtype)
        blob += b"\0" * (-len(blob) % 4)
        entry.update(offset=len(blob), shape=list(value.shape), type=TYPES[value.dtype.type])
        blob += value.tobytes()
        index[key] = entry
    (out / f"{name}.bin").write_bytes(blob)
    (out / f"{name}.json").write_text(json.dumps({"arrays": index, "meta": meta}, separators=(",", ":")))
    print(f"{folder}/{name}: {len(blob) / 1024:.0f} KB, {len(index)} arrays")


def quantize(a: np.ndarray, symmetric: bool = False, bits: int = 8) -> tuple:
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    if symmetric:
        hi = max(abs(lo), abs(hi))
        lo = -hi
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    top = 2**bits - 1
    a = a.astype(np.float64)
    return np.round((a - lo) / (hi - lo) * top).clip(0, top).astype(np.uint8 if bits == 8 else np.uint16), lo, hi
