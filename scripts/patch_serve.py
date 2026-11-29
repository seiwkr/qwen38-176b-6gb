"""Idempotent patcher for upstream Sync-Strata serve/server.py & web/app.js.

Applies only our targeted delta (no redistribution of upstream server.py):
  1. CJK/Japanese & long-paragraph loop detection (LOOP_CHECK_EVERY=32, answering-phase stop,
     and <think> wrap-up instead of empty reply on reasoning loop).
  2. Multi-turn identical tool-call loop breaker (_break_repeated_tool_loop).
  3. Zero-VRAM local conversation memory hook (_apply_local_memory -> scripts/local_memory.py).
  4. Sampling defaults for qwen4exp (Thinking: T=0.6, top_p=0.95, top_k=20; Instruct: official
     T=0.7, top_p=0.8, top_k=20, presence_penalty=1.5; no repetition_penalty) and Web UI default thinking="none".
"""
from __future__ import annotations

import sys
from pathlib import Path


def _replace_once(text: str, old: str, new: str, label: str, marker: str | None = None) -> tuple[str, bool]:
    if (marker and marker in text) or new in text:
        return text, False
    if old not in text:
        print(f"[patch_serve] skip (upstream changed): {label}")
        return text, False
    return text.replace(old, new, 1), True


def patch_server_py(path: Path) -> int:
    if not path.exists():
        return 0
    src = path.read_text(encoding="utf-8")
    changed = 0

    # 1a. Check interval 512 -> 32
    src, ok = _replace_once(
        src,
        "LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)",
        "LOOP_CHECK_EVERY = 32            # output tokens between two looks at the reasoning/answer (at a clean parser boundary)",
        "LOOP_CHECK_EVERY",
    )
    changed += int(ok)

    # 1b. CJK / long-paragraph repeat check in reasoning_repeat_coverage
    src, ok = _replace_once(
        src,
        "    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):\n        return 1.0\n    words = re.findall(r\"\\w+|[^\\w\\s]\", text.lower())[-LOOP_HISTORY_WORDS:]",
        """    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    # CJK / non-space-delimited text & repeated-block guard:
    # 1) consecutive 3x period (6..600 chars),
    # 2) 40-char tail chunk appearing >= 3 times within the last 2048 chars,
    # 3) 64-char tail chunk appearing >= 2 times within the last 4096 chars (stops 4-paragraph loops on the 2nd copy!).
    recent = text[-4096:].lower()
    if len(recent) >= 64:
        for p in range(6, min(601, len(recent) // 3 + 1)):
            if recent[-p:] == recent[-2 * p:-p] == recent[-3 * p:-2 * p]:
                return 1.0
        tail2048 = recent[-2048:]
        probe40 = tail2048[-40:]
        if len(probe40.strip()) >= 20 and tail2048.count(probe40) >= 3:
            return 1.0
        if len(recent) >= 160:
            probe64 = recent[-64:]
            if len(probe64.strip()) >= 36 and recent.count(probe64) >= 2:
                return 1.0
    words = re.findall(r"\\w+|[^\\w\\s]", text.lower())[-LOOP_HISTORY_WORDS:]""",
        "reasoning_repeat_coverage CJK guard",
    )
    changed += int(ok)

    # 2 & 3. Repeated tool-call breaker + local conversation memory in Service.prepare()
    src, ok = _replace_once(
        src,
        "    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):\n"
        "        \"\"\"-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means \"unlimited\":\n"
        "        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the\n"
        "        prompt; with thinking, Service.run writes it once the thinking is over.\"\"\"\n"
        "        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop\n"
        "        # between pictures and raise ClientGone\n"
        "        fetched = self._note_unreadable_tool_images(messages, cancel)",
        """    @staticmethod
    def _break_repeated_tool_loop(messages):
        \"\"\"If the trailing >=2 assistant turns called the exact same tool(s) with identical arguments,
        append a brief loop-break notice to the last tool result (ephemeral copy, zero impact otherwise).\"\"\"
        if not messages or messages[-1].get("role") != "tool":
            return messages
        sigs = []
        for m in reversed(messages):
            role = m.get("role")
            if role == "tool":
                continue
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if not tcs:
                    break
                sig = tuple(
                    ((tc.get("function") or {}).get("name") or tc.get("name") or "",
                     str((tc.get("function") or {}).get("arguments") or tc.get("arguments") or ""))
                    for tc in tcs
                )
                if sigs and sig != sigs[0]:
                    break
                sigs.append(sig)
                if len(sigs) >= 2:
                    break
            else:
                break
        if len(sigs) < 2:
            return messages
        notice = ("\\n\\n[System notice: You have already executed this exact tool call "
                  f"{len(sigs)} times in a row with identical arguments. "
                  "Do NOT repeat the same tool call again; use the results already obtained to move to the next step or give your final answer.]")
        out = list(messages)
        last = dict(out[-1])
        c = last.get("content")
        if isinstance(c, str):
            last["content"] = c + notice
        elif isinstance(c, list):
            last["content"] = list(c) + [{"type": "text", "text": notice}]
        else:
            return messages
        out[-1] = last
        print(f"[strata] repeated identical tool call detected ({len(sigs)}x): injected loop-break notice", flush=True)
        return out

    @staticmethod
    def _apply_local_memory(messages):
        \"\"\"Zero-VRAM local conversation memory (scripts/local_memory.py).\"\"\"
        if os.environ.get("STRATA_LOCAL_MEMORY", "1") == "0" or not messages:
            return messages
        if messages[-1].get("role") != "user":
            return messages
        c = messages[-1].get("content")
        if isinstance(c, str):
            utext = c
        elif isinstance(c, list):
            utext = "\\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        else:
            return messages
        if not utext or len(utext) > 2000:
            return messages
        try:
            scripts_dir = str(Path(__file__).resolve().parents[4] / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import local_memory as _lm
            store = _lm.default_store()
            recalled, note = store.process_user_text(utext)
        except Exception:
            return messages
        if not recalled and not note:
            return messages
        parts = []
        if note:
            parts.append(note)
        if recalled:
            bullets = "\\n".join(f"- {m}" for m in recalled)
            parts.append(f"[Relevant local memory (use as factual context if applicable):\\n{bullets}]")
        addon = "\\n\\n" + "\\n".join(parts)
        out = list(messages)
        last = dict(out[-1])
        if isinstance(c, str):
            last["content"] = c + addon
        else:
            last["content"] = list(c) + [{"type": "text", "text": addon}]
        out[-1] = last
        print(f"[strata] local memory: recalled={len(recalled)} note={bool(note)}", flush=True)
        return out

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        \"\"\"-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over.\"\"\"
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        messages = self._break_repeated_tool_loop(messages)
        messages = self._apply_local_memory(messages)
        fetched = self._note_unreadable_tool_images(messages, cancel)""",
        "Service.prepare hooks",
        marker="def _apply_local_memory(",
    )
    changed += int(ok)

    # 1c. Per-effort thinking budget (low=512, medium=2048, high=4096, xhigh=8192)
    src, ok = _replace_once(
        src,
        "        messages = self._break_repeated_tool_loop(messages)\n"
        "        messages = self._apply_local_memory(messages)\n"
        "        fetched = self._note_unreadable_tool_images(messages, cancel)",
        "        self.embeddings.effort = (kwargs or {}).get(\"reasoning_effort\")\n"
        "        messages = self._break_repeated_tool_loop(messages)\n"
        "        messages = self._apply_local_memory(messages)\n"
        "        fetched = self._note_unreadable_tool_images(messages, cancel)",
        "prepare effort capture",
        marker="self.embeddings.effort =",
    )
    changed += int(ok)

    new_budget = (
        '        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None\n'
        '        if value is None:\n'
        '            r = req if isinstance(req, dict) else {}\n'
        '            eff = (r.get("reasoning_effort")\n'
        '                   or ((r.get("reasoning") or {}).get("effort") if isinstance(r.get("reasoning"), dict) else None)\n'
        '                   or ((r.get("chat_template_kwargs") or {}).get("reasoning_effort") if isinstance(r.get("chat_template_kwargs"), dict) else None)\n'
        '                   or getattr(self.embeddings, "effort", None)\n'
        '                   or self.effort_default() or "")\n'
        '            eff = str(eff).lower()\n'
        '            value = {"low": 512, "medium": 2048, "high": 4096, "xhigh": 8192}.get(eff, self.reasoning_budget_tokens)'
    )
    old_budget_v1 = (
        '        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None\n'
        '        if value is None:\n'
        '            eff = str(getattr(self.embeddings, "effort", "") or "").lower()\n'
        '            value = {"low": 512, "medium": 2048, "high": 4096, "xhigh": 8192}.get(eff, self.reasoning_budget_tokens)'
    )
    old_budget_up = (
        '        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None\n'
        '        if value is None:\n'
        '            value = self.reasoning_budget_tokens'
    )
    if 'r.get("reasoning_effort")' not in src:
        for old_b, lbl in ((old_budget_v1, "per-effort reasoning_budget (v2 from v1)"), (old_budget_up, "per-effort reasoning_budget (v2 from upstream)")):
            if old_b in src:
                src, ok = _replace_once(src, old_b, new_budget, lbl)
                changed += int(ok)
                break

    # 1d. Extend loop check to answering phase + wrap reasoning loops
    src, ok = _replace_once(
        src,
        "        recovery_count, reasoning_text, repeat_coverage = 0, \"\", 0.0\n"
        "        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages",
        "        recovery_count, reasoning_text, answer_text, repeat_coverage = 0, \"\", \"\", 0.0\n"
        "        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning/content that repeats whole passages",
        "answer_text init",
    )
    changed += int(ok)

    src, ok = _replace_once(
        src,
        """                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if (self.reasoning_loop_recovery and not recovery_count and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break""",
        """                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    elif self.reasoning_loop_recovery == "stop" and ev.kind == "content":
                                        answer_text = (answer_text + (ev.text or ""))[-8192:]
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if (self.reasoning_loop_recovery and not recovery_count
                                        and parser.state in ("reasoning", "content")
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    check_text = reasoning_text if parser.state == "reasoning" else answer_text
                                    if parser.state == "reasoning" or self.reasoning_loop_recovery == "stop":
                                        repeat_coverage = reasoning_repeat_coverage(check_text)
                                        thresh = LOOP_COVERAGE if parser.state == "reasoning" else 0.35
                                        if repeat_coverage >= thresh:
                                            if parser.state == "reasoning" and self.reasoning_loop_recovery == "stop":
                                                wrap = True          # close looping thinking and let the model answer
                                                print(f"[strata] repeated reasoning detected at {n} tokens "
                                                      f"(coverage={repeat_coverage:.3f}); closing thinking to answer",
                                                      flush=True)
                                                break
                                            if self.reasoning_loop_recovery == "stop" or parser.state == "content":
                                                looped = True        # #728: end the reply here, as for a repeated token
                                                break
                                            if not emb:              # "recover": not for a request with pictures
                                                recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                                if recover_prompt is not None:
                                                    break""",
        "content loop check + reasoning wrap",
    )
    changed += int(ok)

    # 4a. Sampling defaults for qwen4exp (upgrade from upstream or v1/v2 patch):
    #     Thinking: T=0.6, top_p=0.95, top_k=20 (stable on 1.4-bit quant with k8v4 KV)
    #     Instruct: official card (T=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, no repetition_penalty)
    new_qwen4 = (
        '    # Qwen3.8-Flash-Next (and Gyro, the same base model)\n'
        '    "qwen4exp": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},\n'
        '                 "instruct": {"temperature": 0.7, "top_p": 0.85, "top_k": 20, "presence_penalty": 0.5}},'
    )
    old_qwen4_v3 = (
        '    # Qwen3.8-Flash-Next (and Gyro, the same base model)\n'
        '    "qwen4exp": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},\n'
        '                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},'
    )
    old_qwen4_upstream = (
        '    # Qwen3.8-Flash-Next (and Gyro, the same base model)\n'
        '    "qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},\n'
        '                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},'
    )
    old_qwen4_v1 = (
        '    # Qwen3.8-Flash-Next (and Gyro, the same base model)\n'
        '    "qwen4exp": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},\n'
        '                 "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0,\n'
        '                              "repetition_penalty": 1.05, "penalty_last_n": 256}},'
    )
    old_qwen4_v2 = (
        '    # Qwen3.8-Flash-Next (and Gyro, the same base model)\n'
        '    "qwen4exp": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.3,\n'
        '                              "repetition_penalty": 1.05, "penalty_last_n": 256},\n'
        '                 "instruct": {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.4,\n'
        '                              "repetition_penalty": 1.08, "penalty_last_n": 256}},'
    )
    if new_qwen4 not in src:
        for old_cand, label in (
            (old_qwen4_v3, "qwen4exp sampling defaults (v4 from v3)"),
            (old_qwen4_v2, "qwen4exp sampling defaults (v4 from v2)"),
            (old_qwen4_v1, "qwen4exp sampling defaults (v4 from v1)"),
            (old_qwen4_upstream, "qwen4exp sampling defaults (v4 from upstream)"),
        ):
            if old_cand in src:
                src, ok = _replace_once(src, old_cand, new_qwen4, label)
                changed += int(ok)
                break

    if changed:
        path.write_text(src, encoding="utf-8")
    return changed


def patch_app_js(path: Path) -> int:
    if not path.exists():
        return 0
    src = path.read_text(encoding="utf-8")
    new_def = 'const DEFAULTS = {thinking: "medium", temperature: 0.6, top_p: 0.95, top_k: 20, max: "", seed: "", show: true,'
    if new_def in src:
        return 0
    ok = False
    for old_def in (
        'const DEFAULTS = {thinking: "none", temperature: 0.7, top_p: 0.8, top_k: 20, max: "", seed: "", show: true,',
        'const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true,',
    ):
        if old_def in src:
            src, ok = _replace_once(src, old_def, new_def, "app.js default thinking=medium")
            break
    if ok:
        path.write_text(src, encoding="utf-8")
    return int(ok)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    serve_dir = root / "sync_strata_lab" / "engine" / "serve" / "serve"
    c1 = patch_server_py(serve_dir / "server.py")
    c2 = patch_app_js(serve_dir / "web" / "app.js")
    if c1 or c2:
        print(f"[patch_serve] Applied {c1} server.py + {c2} app.js patch(es).")
    else:
        print("[patch_serve] Already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
