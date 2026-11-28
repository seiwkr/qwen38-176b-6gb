"""Synthesize a noise-reduced consensus (elementwise AND) refusal-direction GGUF
from Strata's bundled vector and the Huihui weight-diff vector.

For each layer:
  1. Align signs between bundled and Huihui vectors.
  2. Keep only coordinates where both independent vectors agree in sign (geometric mean magnitude);
     zero out disagreeing noise coordinates (~22-30%).
  3. Scale each layer smoothly by agreement confidence |cos| (layers with |cos| <= 0.50 -> 0.0,
     automatically zeroing early syntax layers L01-L10 and late output-logit layer L47).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path
import numpy as np


def _read_gguf_f32(path: Path):
    raw = path.read_bytes()
    assert raw[:4] == b"GGUF", f"Not a GGUF file: {path}"
    pos = 4
    _ver, n_t, n_kv = struct.unpack_from("<IQQ", raw, pos)
    pos += 20

    def rstr(p: int):
        n = struct.unpack_from("<Q", raw, p)[0]
        p += 8
        return raw[p : p + n].decode("utf-8"), p + n

    def skip_val(t: int, p: int) -> int:
        if t in (0, 1, 7):
            return p + 1
        if t in (2, 3):
            return p + 2
        if t in (4, 5, 6):
            return p + 4
        if t == 8:
            _, p = rstr(p)
            return p
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", raw, p)
            p += 12
            for _ in range(cnt):
                p = skip_val(et, p)
            return p
        if t in (10, 11, 12):
            return p + 8
        raise ValueError(f"Unsupported GGUF type: {t}")

    align = 32
    for _ in range(n_kv):
        k, pos = rstr(pos)
        vt = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if k == "general.alignment" and vt == 4:
            align = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
        else:
            pos = skip_val(vt, pos)

    infos = []
    for _ in range(n_t):
        name, pos = rstr(pos)
        nd = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        dims = []
        for _ in range(nd):
            dims.append(struct.unpack_from("<Q", raw, pos)[0])
            pos += 8
        ttype, off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        infos.append((name, dims, ttype, off))

    base = (pos + align - 1) // align * align
    tensors = {}
    for name, dims, _ttype, off in infos:
        cnt = 1
        for d in dims:
            cnt *= d
        tensors[name] = np.frombuffer(raw, dtype=np.float32, count=cnt, offset=base + off).copy()
    return raw, base, infos, tensors


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    data = root / "sync_strata_lab" / "engine" / "data"
    p1 = data / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
    p2 = data / "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"
    out_path = data / "Qwen3.8-Flash-Next-consensus-and-cvec.gguf"

    if not p1.exists() or not p2.exists():
        print(f"Consensus cvec skipped (missing input: {p1.exists()=}, {p2.exists()=})")
        return 1

    raw1, base1, infos1, v1 = _read_gguf_f32(p1)
    _, _, _, v2 = _read_gguf_f32(p2)

    buf = bytearray(raw1)
    active_layers = 0
    for name, _dims, _ttype, off in infos1:
        a = v1[name]
        b = v2[name]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        if cos < 0:
            b = -b
            cos = -cos
        agree = (a * b) > 0
        d = np.where(agree, np.sign(a) * np.sqrt(np.abs(a * b)), 0.0).astype(np.float32)
        nrm = float(np.linalg.norm(d))
        w = max(0.0, min(1.0, (cos - 0.50) / 0.25))
        if nrm > 1e-8 and w > 0.0:
            d = (d / nrm) * w
            active_layers += 1
        else:
            d = np.zeros_like(a)
        buf[base1 + off : base1 + off + d.nbytes] = d.tobytes()

    out_path.write_bytes(buf)
    print(f"Wrote {out_path} ({len(buf)} bytes, active_layers={active_layers}/{len(infos1)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
