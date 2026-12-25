#!/usr/bin/env python3
"""Targeted synthetic vision suite for the live NemoChonk NVFP4-Spark service."""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size: int):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def post(base: str, path: str, payload: dict, timeout: float = 900.0):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read()), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", "replace")[:4000]}, time.perf_counter() - started
    except Exception as exc:
        return 0, {"error": repr(exc)}, time.perf_counter() - started


class Client:
    def __init__(self, base: str, model: str):
        self.base, self.model = base.rstrip("/"), model

    def ask_image(self, png: bytes, prompt: str, *, max_tokens: int = 2048, images: list[bytes] | None = None):
        blobs = images if images is not None else [png]
        content = [
            {"type": "image_url", "image_url": {"url": data_url(blob)}}
            for blob in blobs
        ]
        content.append({"type": "text", "text": prompt})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 4242,
        }
        status, body, elapsed = post(self.base, "/v1/chat/completions", payload)
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content_out = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if isinstance(content_out, list):
            content_out = "".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content_out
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
            "content": content_out,
            "reasoning_chars": len(reasoning),
            "reasoning_excerpt": reasoning[:500],
            "usage": body.get("usage"),
            "timings": body.get("timings"),
            "error": body.get("error"),
        }


def shapes_image() -> bytes:
    image = Image.new("RGB", (720, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 80, 180, 200), fill="#dc2626")
    draw.rectangle((300, 75, 420, 195), fill="#2563eb")
    draw.polygon([(600, 65), (660, 195), (540, 195)], fill="#16a34a")
    return png_bytes(image)


def ocr_image() -> bytes:
    image = Image.new("RGB", (900, 300), "#f8fafc")
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 3, 896, 296), outline="#111827", width=5)
    draw.text((450, 150), "NEMO-7429", fill="#111827", font=font(110), anchor="mm")
    return png_bytes(image)


def counting_image() -> bytes:
    image = Image.new("RGB", (960, 480), "white")
    draw = ImageDraw.Draw(image)
    for cx, cy in ((120, 140), (260, 140), (400, 140), (140, 330), (280, 330)):
        draw.ellipse((cx - 48, cy - 48, cx + 48, cy + 48), fill="#dc2626")
    for x in (610, 740, 870):
        draw.rectangle((x - 42, 190, x + 42, 274), fill="#2563eb")
    return png_bytes(image)


def color_sequence_image() -> bytes:
    image = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(image)
    for cx, color in ((170, "#eab308"), (450, "#7c3aed"), (730, "#f97316")):
        draw.ellipse((cx - 70, 60, cx + 70, 200), fill=color)
    return png_bytes(image)


def bar_chart_image() -> bytes:
    image = Image.new("RGB", (960, 560), "white")
    draw = ImageDraw.Draw(image)
    base_y = 480
    draw.line((80, 50, 80, base_y, 910, base_y), fill="#111827", width=4)
    bars = (("A", 12, "#64748b"), ("B", 37, "#2563eb"), ("C", 25, "#16a34a"))
    for index, (label, value, color) in enumerate(bars):
        x0 = 180 + index * 250
        top = base_y - value * 9
        draw.rectangle((x0, top, x0 + 130, base_y - 1), fill=color)
        draw.text((x0 + 65, top - 18), str(value), fill="#111827", font=font(38), anchor="ms")
        draw.text((x0 + 65, base_y + 12), label, fill="#111827", font=font(40), anchor="ma")
    draw.text((480, 25), "Monthly units", fill="#111827", font=font(36), anchor="ma")
    return png_bytes(image)


def invoice_image() -> bytes:
    image = Image.new("RGB", (1000, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 970, 570), outline="#334155", width=3)
    draw.text((70, 60), "INVOICE", fill="#111827", font=font(54))
    draw.line((70, 140, 930, 140), fill="#334155", width=3)
    draw.text((70, 180), "Invoice number: INV-58241", fill="#111827", font=font(40))
    draw.text((70, 250), "Date: 24 December 2026", fill="#334155", font=font(34))
    draw.text((70, 330), "Consulting services - December", fill="#334155", font=font(34))
    draw.text((70, 450), "Total due: $1,279.40", fill="#111827", font=font(48))
    return png_bytes(image)


def circle_image(color: str = "#dc2626", size: int = 400) -> bytes:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 70, size - 70, size - 70), fill=color)
    return png_bytes(image)


def square_image(color: str = "#2563eb", size: int = 400) -> bytes:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((75, 75, size - 75, size - 75), fill=color)
    return png_bytes(image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://100.64.0.7:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save-images", default=None)
    args = parser.parse_args()
    client = Client(args.base, args.model)
    save_dir = Path(args.save_images) if args.save_images else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": args.model,
        "base": args.base,
        "tests": [],
    }
    status, body, _ = post(args.base, "/v1/cache/reset", {})
    results["cache_reset_http"] = status
    if save_dir is not None:
        (save_dir / "startup_health_check.json").write_text(
            json.dumps({"reset_status": status}, indent=2), encoding="utf-8"
        )

    test_cases = [
        ("color_shapes_order", shapes_image(), "Name the three colored shapes from left to right. Include each color and shape."),
        ("ocr_code", ocr_image(), "Read the code text in the image. Reply with only the code."),
        ("count_red_blue", counting_image(), "How many red circles and how many blue squares are in the image? Reply with only: red=N, blue=M."),
        ("color_sequence", color_sequence_image(), "What are the colors of the three circles from left to right? Reply with only three lowercase color words separated by commas."),
        ("bar_chart_tallest", bar_chart_image(), "Look at the bar chart. Which category has the tallest bar, and what number is printed above it? Reply with only the category letter, comma, number."),
        ("invoice_fields", invoice_image(), "Read the invoice. Reply with only the invoice number and total due, separated by a comma."),
    ]

    for name, png, prompt in test_cases:
        if save_dir is not None:
            (save_dir / f"{name}.png").write_bytes(png)
        response = client.ask_image(png, prompt)
        content = response["content"].strip()
        low = content.lower()
        if name == "color_shapes_order":
            passed = all(token in low for token in ("red", "circle", "blue", "square", "green", "triangle"))
        elif name == "ocr_code":
            passed = "NEMO-7429" in content.upper()
        elif name == "count_red_blue":
            passed = bool(re.search(r"red\s*[=:]\s*5\b", low) and re.search(r"blue\s*[=:]\s*3\b", low))
        elif name == "color_sequence":
            order = [low.find(token) for token in ("yellow", "purple", "orange")]
            passed = all(index >= 0 for index in order) and order == sorted(order)
        elif name == "bar_chart_tallest":
            passed = bool(re.search(r"\bB\b", content)) and "37" in content
        else:
            normalized = re.sub(r"[^0-9a-z]", "", low)
            passed = "inv58241" in normalized and "127940" in normalized
        results["tests"].append({
            "name": name,
            "prompt": prompt,
            "image_bytes": len(png),
            **response,
            "pass": bool(passed),
        })
        print(json.dumps({
            "name": name,
            "http": response["http"],
            "pass": bool(passed),
            "wall_s": response["wall_s"],
            "content": content[:1000],
            "error": response["error"],
        }, ensure_ascii=False), flush=True)

    # Multi-image request: two image parts in one user message.
    first, second = circle_image(), square_image()
    if save_dir is not None:
        (save_dir / "multi_first.png").write_bytes(first)
        (save_dir / "multi_second.png").write_bytes(second)
    multi_prompt = "Compare the two images. Is the second shape the same as the first? Reply with only SAME or DIFFERENT."
    response = client.ask_image(first, multi_prompt, images=[first, second])
    content = response["content"].strip()
    normalized = re.sub(r"[^A-Za-z]", "", content).upper()
    passed = normalized == "DIFFERENT" or "DIFFERENT" in normalized[:40]
    results["tests"].append({
        "name": "multi_image_compare",
        "prompt": multi_prompt,
        "image_bytes": [len(first), len(second)],
        **response,
        "pass": bool(passed),
    })
    print(json.dumps({
        "name": "multi_image_compare",
        "http": response["http"],
        "pass": bool(passed),
        "wall_s": response["wall_s"],
        "content": content[:1000],
        "error": response["error"],
    }, ensure_ascii=False), flush=True)

    results["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    results["all_pass"] = all(test["pass"] for test in results["tests"])
    results["passed_count"] = sum(1 for test in results["tests"] if test["pass"])
    results["total_count"] = len(results["tests"])
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print("RESULT_JSON " + json.dumps({
        "all_pass": results["all_pass"],
        "passed": results["passed_count"],
        "total": results["total_count"],
        "out": args.out,
    }), flush=True)
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
