#!/usr/bin/env python3
"""Quality and multimodal smoke gate for NemoChonk in Hyperflare."""
from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime

from PIL import Image, ImageDraw


def post(base: str, path: str, payload: dict, timeout: float = 1800.0):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read()), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", "replace")[:4000]}, time.perf_counter() - started
    except Exception as exc:
        return 0, {"error": repr(exc)}, time.perf_counter() - started


def get(base: str, path: str, timeout: float = 60.0):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


class Client:
    def __init__(self, base: str, model: str):
        self.base, self.model = base.rstrip("/"), model

    def ask(self, messages, *, max_tokens: int = 2048, extra: dict | None = None):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 4242,
        }
        if extra:
            payload.update(extra)
        status, body, elapsed = post(self.base, "/v1/chat/completions", payload)
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        if isinstance(reasoning, list):
            reasoning = "".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in reasoning
            )
        return {
            "http": status,
            "wall_s": round(elapsed, 3),
            "finish_reason": choice.get("finish_reason"),
            "content": content,
            "reasoning_chars": len(reasoning),
            "reasoning_excerpt": reasoning[:1000],
            "tool_calls": msg.get("tool_calls"),
            "usage": body.get("usage"),
            "timings": body.get("timings"),
            "error": body.get("error"),
        }

    def prompt_tokens(self, text: str) -> int:
        status, body, _ = post(self.base, "/tokenize", {"prompt": text, "add_special_tokens": False}, 120)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("tokens"), list):
            return len(body["tokens"])
        raise RuntimeError(f"/tokenize failed: {status} {str(body)[:500]}")


def image_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://100.64.0.7:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--needle-target", type=int, default=32000)
    args = parser.parse_args()
    client = Client(args.base, args.model)
    results = {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": args.model,
        "needle_target": args.needle_target,
        "tests": [],
    }
    health_status, health_body = get(args.base, "/health")
    results["health"] = {"status": health_status, "body": health_body[:500]}
    try:
        post(args.base, "/v1/cache/reset", {})
    except Exception:
        pass

    tests = [
        ("math_17x19", "What is 17 * 19? Reply with only the number.", "323"),
        (
            "logic_syllogism",
            "Assume all bloops are razy, and all razy are lazzies. "
            "Does it follow that all bloops are lazzies? Reply with only Yes or No.",
            "yes",
        ),
        (
            "python_add",
            "Write only a Python function `def add(a, b):` that returns a + b. Output code only.",
            None,
        ),
    ]
    for name, prompt, expected in tests:
        r = client.ask([{"role": "user", "content": prompt}], max_tokens=2048)
        entry = {"name": name, **r}
        if expected is not None:
            low = r["content"].strip().lower()
            if name == "math_17x19":
                entry["pass"] = "323" in re.sub(r"[^0-9]", "", low)
            else:
                words = re.findall(r"[a-z]+", low)
                entry["pass"] = bool(words) and words[0] == "yes"
        else:
            text = r["content"]
            match = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
            code = (match.group(1) if match else text).strip()
            entry["code"] = code
            try:
                tree = ast.parse(code)
                namespace = {}
                exec(compile(tree, "<quality-smoke>", "exec"), namespace)
                add = namespace["add"]
                checks = [add(2, 3) == 5, add(-2, 7) == 5, add(0, 0) == 0, add(1.5, 2.5) == 4.0]
                entry["checks"] = checks
                entry["pass"] = all(checks)
            except Exception as exc:
                entry["pass"] = False
                entry["error"] = repr(exc)
        results["tests"].append(entry)
        print(json.dumps({"name": name, "http": entry["http"], "pass": entry.get("pass"),
                          "content": entry["content"][:1200], "error": entry.get("error")}, ensure_ascii=False), flush=True)

    # Native tool call smoke.
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup_weather",
            "description": "Return the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    r = client.ask(
        [{"role": "user", "content": "Use lookup_weather to find today's weather in Paris."}],
        max_tokens=2048,
        extra={"tools": tools, "tool_choice": "auto"},
    )
    calls = r.get("tool_calls") or []
    name_ok = any((call.get("function") or {}).get("name") == "lookup_weather" for call in calls)
    args_ok = any("paris" in ((call.get("function") or {}).get("arguments") or "").lower() for call in calls)
    results["tests"].append({"name": "tool_call_weather_paris", **r, "pass": name_ok and args_ok})
    print(json.dumps({"name": "tool_call_weather_paris", "http": r["http"],
                      "pass": name_ok and args_ok, "tool_calls": calls,
                      "content": r["content"][:500]}, ensure_ascii=False), flush=True)

    # Synthetic vision smoke (not relying on learned checkpoint art).
    image = Image.new("RGB", (720, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 80, 180, 200), fill="#dc2626")       # red circle
    draw.rectangle((300, 75, 420, 195), fill="#2563eb")    # blue square
    draw.polygon([(600, 65), (660, 195), (540, 195)], fill="#16a34a")  # green triangle
    url = image_data_url(image)
    r = client.ask([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Name the three colored shapes from left to right. Include each color and shape."},
        ],
    }], max_tokens=2048)
    c = r.get("content", "").lower()
    vision_pass = all(part in c for part in ("red", "circle", "blue", "square", "green", "triangle"))
    results["tests"].append({"name": "vision_three_shapes", **r, "pass": vision_pass})
    print(json.dumps({"name": "vision_three_shapes", "http": r["http"], "pass": vision_pass,
                      "content": r["content"][:800]}, ensure_ascii=False), flush=True)

    # Long-context needle placed in the middle of a deterministic corpus.
    unit = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
    unit_tokens = client.prompt_tokens(unit)
    header = "Read the following document carefully and answer the question at the end.\n\n"
    trailer = "\n\nQuestion: What is the verification code stated in the note above? Reply with only the code."
    needle = "\n\nNOTE: The verification code is SILVER-OTTER-9137.\n\n"
    reps = max(1, (args.needle_target - 200) // unit_tokens)
    filler = unit * reps
    cut = len(filler) // 2
    document = header + filler[:cut] + needle + filler[cut:] + trailer
    try:
        post(args.base, "/v1/cache/reset", {})
    except Exception:
        pass
    r = client.ask([{"role": "user", "content": document}], max_tokens=2048)
    results["tests"].append({
        "name": "needle_32k" if args.needle_target <= 40000 else f"needle_{args.needle_target}",
        **r,
        "pass": "SILVER-OTTER-9137" in r.get("content", ""),
        "unit_tokens": unit_tokens,
        "filler_repeats": reps,
        "prompt_chars": len(document),
    })
    print(json.dumps({"name": "needle", "http": r["http"], "pass": "SILVER-OTTER-9137" in r.get("content", ""),
                      "usage": r.get("usage"), "content": r.get("content", "")[:600]}, ensure_ascii=False), flush=True)

    results["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    results["all_pass"] = all(t.get("pass") for t in results["tests"])
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print("RESULT_JSON " + json.dumps({"all_pass": results["all_pass"], "out": args.out}), flush=True)
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
