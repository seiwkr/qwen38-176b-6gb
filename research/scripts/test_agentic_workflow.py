#!/usr/bin/env python3
"""
test_agentic_workflow.py
========================
Multi-turn agentic coding workflow test against the local Strata server (http://127.0.0.1:8080/v1).
Tests:
  Turn 1: Tool call 1 (read_file) -> inspect a buggy Python script
  Turn 2: Tool call 2 (write_file) -> write the fixed Python script + unit test
  Turn 3: Tool call 3 (run_pytest) -> run the test and provide final summary
Records exact outputs, reasoning (<think>), tool call JSON arguments, and token generation speeds.
"""
import json
import time
import urllib.request
import subprocess
from pathlib import Path

BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"
WORK_DIR = Path(r".\tests\agent_test_sandbox")
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Prepare a buggy Python file in the sandbox
BUGGY_CODE = '''def parse_trade_log(lines: list[str]) -> dict[str, float]:
    """
    Parse lines like 'AAPL,BUY,10,150.5' or 'AAPL,SELL,5,155.0'
    and return net cash flow per ticker (SELL is positive cash flow, BUY is negative).
    Ignore empty lines or comment lines starting with '#'.
    """
    totals = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        ticker, side, qty, price = line.split(",")
        amount = int(qty) * float(price)
        # BUG 1: whitespace-only lines crash split(",")
        # BUG 2: BUY and SELL signs are inverted below
        # BUG 3: overwrites totals[ticker] instead of accumulating!
        if side == "BUY":
            totals[ticker] = amount
        elif side == "SELL":
            totals[ticker] = -amount
    return totals
'''
(WORK_DIR / "trade_parser.py").write_text(BUGGY_CODE, encoding="utf-8")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File name relative to workspace"}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File name relative to workspace"},
                    "content": {"type": "string", "description": "Full file content to write"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a python script or pytest command in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Command to execute, e.g. 'python test_trade.py'"}
                },
                "required": ["cmd"]
            }
        }
    }
]

def execute_tool(name: str, args_str: str) -> str:
    print(f"\n[EXEC TOOL] {name}({args_str})")
    try:
        args = json.loads(args_str)
    except Exception as e:
        return f"JSON Decode Error in tool arguments: {e}"

    if name == "read_file":
        target = WORK_DIR / args["filename"]
        if not target.exists():
            return f"Error: {args['filename']} not found"
        return target.read_text(encoding="utf-8")
    elif name == "write_file":
        target = WORK_DIR / args["filename"]
        target.write_text(args["content"], encoding="utf-8")
        return f"Successfully wrote {len(args['content'])} bytes to {args['filename']}"
    elif name == "run_command":
        res = subprocess.run(
            args["cmd"],
            cwd=str(WORK_DIR),
            shell=True,
            capture_output=True,
            text=True,
            timeout=15
        )
        return f"Exit code: {res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return f"Unknown tool: {name}"

def call_chat(messages):
    payload = {
        "model": "qwen3.8-flash-next-coder-iq1_m",
        "messages": messages,
        "tools": TOOLS,
        "temperature": 0.2,
        "max_tokens": 1024,
        "reasoning_effort": "low"
    }
    req = urllib.request.Request(
        BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    return data, elapsed

def main():
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Keep your thinking brief and direct. Always use the provided tools to inspect files, fix bugs, and verify with a test."
        },
        {
            "role": "user",
            "content": (
                "In the workspace there is a file `trade_parser.py` with bugs. "
                "1) First read `trade_parser.py`. "
                "2) Fix all bugs in `trade_parser.py` and also create `test_trade.py` to test multiple trades, whitespace lines, and BUY/SELL net cash flow. "
                "3) Run `python test_trade.py` using `run_command` to verify it passes, then give a short summary."
            )
        }
    ]

    for turn in range(1, 7):
        print(f"\n{'='*60}\n--- TURN {turn} ---")
        data, elapsed = call_chat(messages)
        usage = data.get("usage", {})
        comp_tokens = usage.get("completion_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens", 0)
        msg = data["choices"][0]["message"]
        finish_reason = data["choices"][0].get("finish_reason")

        print(f"Elapsed: {elapsed:.2f}s | Prompt tokens: {prompt_tokens} | Completion tokens: {comp_tokens} | Finish: {finish_reason}")
        if msg.get("reasoning_content"):
            print(f"[REASONING]:\n{msg['reasoning_content']}")
        if msg.get("content"):
            print(f"[CONTENT]:\n{msg['content']}")

        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            print("\n[DONE] Agent finished workflow without further tool calls.")
            break

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            result = execute_tool(fn_name, fn_args)
            print(f"[TOOL RESULT]:\n{result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result
            })

if __name__ == "__main__":
    main()
