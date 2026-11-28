"""test_vision_api.py - End-to-end smoke test for Vision input (CPU strata-vision + 6GB VRAM strata)."""
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_test_png() -> bytes:
    """Create a 320x160 PNG with a red square on the left, blue circle on the right, and '73' text."""
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (320, 160), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 30, 120, 130], fill=(220, 30, 30))
        draw.ellipse([180, 30, 280, 130], fill=(30, 60, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        import struct, zlib
        w, h = 256, 128
        raw = bytearray()
        for y in range(h):
            raw.append(0)
            for x in range(w):
                if 20 <= x < 100 and 24 <= y < 104:
                    raw.extend((220, 30, 30))  # red square
                elif (x - 190) ** 2 + (y - 64) ** 2 <= 40 ** 2:
                    raw.extend((30, 60, 220))  # blue circle
                else:
                    raw.extend((255, 255, 255))
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def wait_ready(port: int, timeout: float = 150.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    time.sleep(2.0)
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    port = 8080
    log_path = ROOT / "results" / "vision_smoke_srv.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(ROOT / "scripts" / "start_sync_xs_fast.ps1"),
        "-MaxContext", "262144", "-FastPrefill", "-SkipRamSqueeze", "-Port", str(port),
    ]
    print("Starting server with Vision + 256K + FastPrefill...", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not wait_ready(port):
                print("ERROR: Server did not become ready in time!", flush=True)
                sys.exit(1)
            vram_before = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], text=True
            ).strip()
            print(f"Server ready! VRAM before image: {vram_before}", flush=True)

            png_b64 = base64.b64encode(make_test_png()).decode("ascii")
            payload = {
                "model": "sync-xs",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "この画像に描かれている2つの図形の色と形、左右の位置を簡潔に日本語で答えてください。"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                }],
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.time() - t0
            vram_after = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], text=True
            ).strip()
            msg = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            print(f"Elapsed: {dt:.2f}s | Usage: {usage}", flush=True)
            print(f"VRAM after image: {vram_after}", flush=True)
            print(f"Response:\n{msg}", flush=True)
        finally:
            proc.terminate()
            subprocess.run(["taskkill", "/F", "/IM", "strata.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["taskkill", "/F", "/IM", "strata-vision.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
