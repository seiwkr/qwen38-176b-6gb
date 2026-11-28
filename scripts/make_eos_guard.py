"""Build the STRATA_EOS_GUARD table: one byte per vocabulary token, 1 = no EOS may follow this token.
A token allows EOS only if its text ends a sentence/line/block (terminal punctuation, closing bracket or quote,
whitespace/newline) or is a special token; everything else (a word piece, a letter, digit, kana, kanji, a comma)
forbids EOS, so EOS is never emitted mid-word (research note 9-6)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "strata_pack_meta"))
import strata_tokenizer as ST

tokdir = ROOT / "sync_strata_lab" / "models" / "sync-shared" / "tokenizer"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sync_strata_lab" / "engine" / "data" / "eos_guard.bin"
out.parent.mkdir(parents=True, exist_ok=True)
vocab = json.load(open(tokdir / "vocab.json", encoding="utf-8"))
u2b = {c: b for b, c in ST.bytes_to_unicode().items()}
by_id = {i: t for t, i in vocab.items()}
class _Tok:
    def token_bytes(self, i):
        return bytes(u2b[c] for c in by_id[i])
tok = _Tok()
n = 248320
# GitHub fix (Strata #5097 / SGLang Qwen3.8-Flash-Next / llama.cpp #19513):
# Do NOT allow EOS after single inline backticks (`) or trailing spaces/tabs (mid-sentence cutoffs);
# triple-backtick code fences (```) are still allowed below.
TERM = set("。．.!?！？」』）)]】}>;\n\r”\"'’…")
forbid = bytearray(n)
stats = {"allow": 0, "forbid": 0}
for i in range(n):
    try:
        b = tok.token_bytes(i)
    except Exception:
        stats["allow"] += 1; continue
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        forbid[i] = 1; stats["forbid"] += 1; continue      # a piece of a multi-byte character
    if not t or t[-1] in TERM or t.endswith("```") or (t.startswith("<|") and t.endswith("|>")):
        stats["allow"] += 1
    else:
        forbid[i] = 1; stats["forbid"] += 1
out.write_bytes(bytes(forbid)); print(out, stats)
