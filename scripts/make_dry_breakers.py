"""Generate dry_breakers.bin (1 byte per vocab token: 1 = sequence breaker, 0 = normal).

Used by Strata's DRY sampler (STRATA_DRY_BREAKERS) so repeating n-gram matches reset at
sentence/punctuation/Markdown boundaries (\n, 。, 、, :, *, etc.) — preventing DRY from
ever penalizing normal Japanese sentence endings or formatting while strongly blocking
in-sentence and paragraph repetition loops.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Match llama.cpp's minimal DRY sequence breakers (never break on Japanese 、/。/（）/「」,
# otherwise Japanese sentences reset mlen every 3-5 tokens and DRY cannot stop paragraph loops).
BREAKER_CHARS = set("\r\n:：*\"#")


def _bpe_decode_table() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    lab = root / "sync_strata_lab"
    vocab_path = lab / "models" / "sync-shared" / "tokenizer" / "vocab.json"
    out_path = lab / "engine" / "data" / "dry_breakers.bin"
    if not vocab_path.exists():
        print(f"vocab.json not found: {vocab_path}", file=sys.stderr)
        return 1

    vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
    n_vocab = max(vocab.values()) + 1
    u2b = _bpe_decode_table()

    flags = bytearray(n_vocab)
    n_breakers = 0
    for tok_str, tid in vocab.items():
        if tid < 0 or tid >= n_vocab:
            continue
        raw = bytes(u2b[ch] for ch in tok_str if ch in u2b)
        text = raw.decode("utf-8", errors="ignore")
        if not text:
            continue
        if any(ch in BREAKER_CHARS for ch in text) or text.strip() == "":
            flags[tid] = 1
            n_breakers += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(flags)
    print(f"Wrote {out_path} ({n_vocab} tokens, {n_breakers} sequence breakers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
