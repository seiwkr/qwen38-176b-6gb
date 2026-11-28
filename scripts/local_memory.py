"""Lightweight zero-VRAM local conversation memory (SQLite + CJK/ASCII n-gram RAG).

Works identically for Japanese, Chinese, and English without any embedding model or GPU VRAM.
- Trigger save:   "覚えて: ...", "覚えておいて ...", "記憶して ...", "メモして ...", "remember: ..."
- Trigger forget: "忘れて: ...", "記憶を消して ...", "forget: ..."
- Auto recall:    On every normal user turn, injects top-3 matching memories into the *last* user
                  message (preserving 100% of the system prompt & prefix KV cache).

CLI usage:
    python scripts/local_memory.py list
    python scripts/local_memory.py add "タンクマン（無名の反逆者）は1989年6月5日に北京の天安門広場近くで戦車列の前に立ちはだかった人物。"
    python scripts/local_memory.py del 1
    python scripts/local_memory.py clear
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

_REMEMBER_PAT = re.compile(
    r"(?:これを)?(?:覚えておいて|覚えて|記憶しておいて|記憶して|メモしておいて|メモして|remember)\s*[：:、,。\s]*",
    re.IGNORECASE,
)
_FORGET_PAT = re.compile(
    r"(?:記憶を消して|記憶から消して|忘れて|forget)\s*[：:、,。\s]*",
    re.IGNORECASE,
)
_ASCII_WORD = re.compile(r"[a-z0-9_]{2,}")
_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")
_STOP_BIGRAMS = {
    "につ", "つい", "いて", "て教", "教え", "えて", "てく", "くだ", "ださ", "さい",
    "とは", "は何", "です", "ます", "した", "して", "から", "まで", "につい", "あり",
    "いる", "こと", "もの", "それ", "これ", "あれ", "どの", "どう", "なん", "なに",
}


def tokenize(text: str) -> set[str]:
    low = text.lower()
    toks: set[str] = set(_ASCII_WORD.findall(low))
    for run in _CJK_RUN.findall(low):
        n = len(run)
        if n == 1:
            continue
        for i in range(n - 1):
            bg = run[i : i + 2]
            if bg not in _STOP_BIGRAMS:
                toks.add(bg)
        if n >= 3:
            for i in range(n - 2):
                toks.add(run[i : i + 3])
    return toks


class LocalMemoryStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    text TEXT NOT NULL UNIQUE
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def add(self, text: str) -> int | None:
        clean = text.strip()
        if len(clean) < 4:
            return None
        with self._lock, self._connect() as con:
            cur = con.execute(
                "INSERT OR IGNORE INTO memories (created_at, text) VALUES (?, ?)",
                (time.time(), clean),
            )
            con.commit()
            return cur.lastrowid if cur.rowcount else None

    def list_all(self) -> list[tuple[int, float, str]]:
        with self._lock, self._connect() as con:
            return con.execute(
                "SELECT id, created_at, text FROM memories ORDER BY id DESC"
            ).fetchall()

    def delete(self, mem_id: int) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            con.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM memories")
            con.commit()
            return cur.rowcount

    def search(self, query: str, top_k: int = 3, min_score: float = 0.25) -> list[tuple[int, float, str]]:
        q_toks = tokenize(query)
        if len(q_toks) < 2:
            return []
        rows = self.list_all()
        if not rows:
            return []
        scored: list[tuple[float, int, str]] = []
        for mid, _ts, text in rows:
            m_toks = tokenize(text)
            if not m_toks:
                continue
            inter = q_toks & m_toks
            if len(inter) < 2:
                continue
            # Prefer 3-grams / ASCII words over 2-grams
            weight = sum(2.0 if len(t) >= 3 else 1.0 for t in inter)
            denom = sum(2.0 if len(t) >= 3 else 1.0 for t in q_toks)
            score = weight / max(1.0, min(denom, 24.0))
            if score >= min_score:
                scored.append((score, mid, text))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [(mid, sc, txt) for sc, mid, txt in scored[:top_k]]

    def process_user_text(self, user_text: str) -> tuple[list[str], str | None]:
        """Handle explicit remember/forget commands and recall relevant memories."""
        txt = (user_text or "").strip()
        if not txt or len(txt) > 2000:
            return [], None

        # 1. Explicit forget
        if len(txt) <= 300 and _FORGET_PAT.search(txt):
            target = _FORGET_PAT.sub("", txt).strip(" 　。！？!?")
            hits = self.search(target or txt, top_k=10, min_score=0.20)
            deleted = sum(1 for mid, _, _ in hits if self.delete(mid))
            return [], f"[Local memory: deleted {deleted} matching item(s)]"

        # 2. Explicit remember
        if len(txt) <= 1000 and _REMEMBER_PAT.search(txt):
            fact = _REMEMBER_PAT.sub("", txt).strip()
            fact = re.sub(r"(?:と)?(?:覚えておいて|覚えて|記憶して|メモして)(?:ください|ね)?[。！!]*$", "", fact).strip()
            if len(fact) >= 4:
                self.add(fact)
                return [fact], "[Local memory: saved this fact to local_memory.db for future conversations]"

        # 3. Normal recall
        hits = self.search(txt, top_k=3, min_score=0.25)
        return [t for _, _, t in hits], None


def default_store() -> LocalMemoryStore:
    env_path = os.environ.get("STRATA_MEMORY_DB")
    if env_path:
        return LocalMemoryStore(env_path)
    root = Path(__file__).resolve().parent.parent
    return LocalMemoryStore(root / "sync_strata_lab" / "local_memory.db")


def _main(argv: list[str]) -> int:
    store = default_store()
    cmd = argv[1] if len(argv) > 1 else "list"
    if cmd == "list":
        rows = store.list_all()
        if not rows:
            print("(empty)")
        for mid, ts, txt in rows:
            print(f"[{mid}] {txt}")
    elif cmd == "add" and len(argv) > 2:
        mid = store.add(" ".join(argv[2:]))
        print(f"added id={mid}")
    elif cmd == "del" and len(argv) > 2:
        ok = store.delete(int(argv[2]))
        print(f"deleted={ok}")
    elif cmd == "clear":
        n = store.clear()
        print(f"cleared={n}")
    elif cmd == "search" and len(argv) > 2:
        for mid, sc, txt in store.search(" ".join(argv[2:])):
            print(f"[{mid}] ({sc:.2f}) {txt}")
    else:
        print("Usage: local_memory.py [list | add <text> | del <id> | search <query> | clear]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
