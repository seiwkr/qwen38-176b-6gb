"""pack_decode.py - decode the Sync-XS SB pack's experts (QuantLab bih3 R1Q2, per-expert K) to float weights in Python (research H1).

Spec (engine_src/src/kernels/cpu/tq_cpu.cpp rows_scalar_r1_t, tq_states.hpp, native_expert.cpp ql_r1q2_fmt / r1q2_scales,
tq_cpu.cpp fill_table_bih3, iq_kernels.cu hadamard_rows_kernel):
  expert blob (experts.v2.bin, experts of a layer contiguous in experts_k.txt order, each padded to 256 B):
    codes: gate rows (640 x gu_row), up rows (640 x gu_row), down rows (2560 x d_row);  gu_row = 20*4*Kg bytes, d_row = 5*4*Kd bytes
    scales at sc_off = ceil16(codes), per matrix m (0 gate, 1 up, 2 down): rowbase fp16[rows], colscale fp16[nb], q 2-bit [rows][ceil(nb/4)]
  block (128 weights) = 4K code bytes = 32 states of 15 bits (K != 8: circular bitstream, state t from bit (31-t)*K, LSB first;
    K == 8: ((qs[(t+31)&31] << 8) | qs[t]) & 0x7fff);  state t gives columns 4t..4t+3 with value (b1+b2+b3-384)/128 from four hashes
  W_rot[r, 128 i + 4 t + c] = rowbase[r] * colscale[i] * 2^(lo + q(r,i)*step) * table[state][c]      (r1q2.txt gives lo, step per layer/matrix)
  The experts see the input rotated per 128-block:  x' = Hn (signs * x)  (Hn = Sylvester butterfly / sqrt(128)); hence
  W_orig = signs * (Hn W_rot) per block (Hn is symmetric and orthogonal).  signs: hadamard.txt, width 2560 (gate/up inputs), 640 (down input).
"""
import os, numpy as np

PACK = r".\sync_strata_lab\models\sync-xs-sb"
H, FF, NE = 2560, 640, 512
_mm = None


def mm():
    global _mm
    if _mm is None:
        _mm = np.memmap(PACK + r"\experts.v2.bin", dtype=np.uint8, mode="r")
    return _mm


def load_tables():
    ks = {}
    for ln in open(PACK + r"\experts_k.txt"):
        if ln.startswith("#"): continue
        l, e, g, d = map(int, ln.split()); ks[(l, e)] = (g - 180, d - 180)
    offs = {}
    for ln in open(PACK + r"\native_experts.txt"):
        if ln.startswith("#"): continue
        p = ln.split(); offs[int(p[0])] = int(p[3])
    r1 = {}
    for ln in open(PACK + r"\r1q2.txt"):
        if ln.startswith("#"): continue
        p = ln.split(); r1[int(p[0])] = [float(x) for x in p[1:7]]
    signs = {}
    for ln in open(PACK + r"\hadamard.txt"):
        p = ln.split()
        if p and p[0] == "signs": signs[int(p[1])] = np.array([float(x) for x in p[2:]], np.float32)
    return ks, offs, r1, signs


KS, OFFS, R1, SIGNS = load_tables()


def blob_layout(kg, kd):
    nbe, nbf = H // 128, FF // 128
    gu_row, d_row = nbe * 4 * kg, nbf * 4 * kd
    up_off = gu_row * FF; down_off = 2 * up_off
    codes = down_off + d_row * H
    sc_off = (codes + 15) // 16 * 16
    qge, qdf = (nbe + 3) // 4, (nbf + 3) // 4
    g = FF * 2 + nbe * 2 + FF * qge
    scale_bytes = 2 * g + H * 2 + nbf * 2 + H * qdf
    size = (sc_off + scale_bytes + 255) // 256 * 256
    return dict(gu_row=gu_row, d_row=d_row, up_off=up_off, down_off=down_off, sc_off=sc_off, g=g, size=size)


def expert_offset(layer, e):
    o = OFFS[layer]
    for j in range(e):
        kg, kd = KS[(layer, j)]; o += blob_layout(kg, kd)["size"]
    return o


_table = None
def state_table():
    global _table
    if _table is None:
        s = np.arange(32768, dtype=np.uint32)
        def by(x, k): return ((x >> np.uint32(8 * k)) & np.uint32(255)).astype(np.int32)
        x0 = s * np.uint32(0x9E3779B1); x1 = s * np.uint32(0x85EBCA6B); x2 = s * np.uint32(0xC2B2AE35); x3 = s * np.uint32(0x27D4EB2F)
        t0 = [by(x0, 1), by(x0, 2), by(x0, 3), by(x1, 1)]
        t1 = [by(x1, 2), by(x1, 3), by(x2, 1), by(x2, 2)]
        t2 = [by(x2, 3), by(x3, 1), by(x3, 2), by(x3, 3)]
        _table = np.stack([(t0[j] + t1[j] + t2[j] - 384) for j in range(4)], axis=1).astype(np.float32) / 128.0
    return _table


def states(codes, K):
    """codes: uint8 [..., 4K] -> states int [..., 32]"""
    NB = 4 * K
    if K == 8:
        t = np.arange(32)
        return (((codes[..., (t + 31) & 31].astype(np.uint32) << 8) | codes[..., t].astype(np.uint32)) & 0x7FFF).astype(np.int64)
    ext = np.concatenate([codes, codes[..., :4]], axis=-1).astype(np.uint64)
    out = np.empty(codes.shape[:-1] + (32,), np.int64)
    for t in range(32):
        off = (31 - t) * K; b = off >> 3
        v = ext[..., b] | (ext[..., b + 1] << np.uint64(8)) | (ext[..., b + 2] << np.uint64(16)) | (ext[..., b + 3] << np.uint64(24))
        out[..., t] = ((v >> np.uint64(off & 7)) & np.uint64(0x7FFF)).astype(np.int64)
    return out


def decode_matrix(blob, codes_off, row_bytes, rows, ncols, K, sc_matrix_off, lo, step):
    nb = ncols // 128
    codes = np.asarray(blob[codes_off:codes_off + rows * row_bytes]).reshape(rows, nb, 4 * K)
    st = states(codes, K)                                            # [rows, nb, 32]
    vals = state_table()[st]                                         # [rows, nb, 32, 4]
    p = sc_matrix_off
    rowbase = np.asarray(blob[p:p + rows * 2]).view(np.float16).astype(np.float32)
    colscale = np.asarray(blob[p + rows * 2:p + rows * 2 + nb * 2]).view(np.float16).astype(np.float32)
    qb = (nb + 3) // 4
    q = np.asarray(blob[p + rows * 2 + nb * 2:p + rows * 2 + nb * 2 + rows * qb]).reshape(rows, qb)
    qq = (q[:, np.arange(nb) >> 2] >> (2 * (np.arange(nb) & 3))) & 3  # [rows, nb]
    p2 = 2.0 ** (lo + np.arange(4) * step)
    scale = rowbase[:, None, None, None] * colscale[None, :, None, None] * p2[qq][:, :, None, None]
    return (vals * scale).reshape(rows, ncols).astype(np.float32)    # W_rot


def hn(w, signs, width):
    """per-128-block  signs * (Hn w)  along the last axis (w: [rows, width]); Hn symmetric orthogonal"""
    x = w.reshape(w.shape[0], width // 128, 128).copy()
    h = 1
    while h < 128:
        x = x.reshape(x.shape[0], x.shape[1], 128 // (2 * h), 2, h)
        a, b = x[..., 0, :].copy(), x[..., 1, :].copy()
        x[..., 0, :], x[..., 1, :] = a + b, a - b
        h *= 2
    x = x.reshape(w.shape[0], width) / np.sqrt(128.0)
    return x * signs[None, :]


def decode_expert(layer, e, orig_basis=True):
    kg, kd = KS[(layer, e)]
    lay = blob_layout(kg, kd)
    off = expert_offset(layer, e)
    blob = mm()[off:off + lay["size"]]
    lo = R1[layer]
    g = decode_matrix(blob, 0, lay["gu_row"], FF, H, kg, lay["sc_off"], lo[0], lo[1])
    u = decode_matrix(blob, lay["up_off"], lay["gu_row"], FF, H, kg, lay["sc_off"] + lay["g"], lo[2], lo[3])
    d = decode_matrix(blob, lay["down_off"], lay["d_row"], H, FF, kd, lay["sc_off"] + 2 * lay["g"], lo[4], lo[5])
    if orig_basis:
        g, u = hn(g, SIGNS[2560], H), hn(u, SIGNS[2560], H)
        d = hn(d, SIGNS[640], FF)
    return g, u, d


if __name__ == "__main__":
    # layer offsets consistency: layer l+1 offset == layer l offset + sum of blob sizes
    for l in (0, 1, 2):
        tot = sum(blob_layout(*KS[(l, e)])["size"] for e in range(NE))
        print(f"layer {l}: sum of blob sizes {tot}  vs next offset - this offset {OFFS[l+1]-OFFS[l]}")
