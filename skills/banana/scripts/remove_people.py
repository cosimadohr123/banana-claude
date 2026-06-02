#!/usr/bin/env python3
"""Banana Claude -- Background Person Removal

Remove people from the background of an image while preserving the main subject.
Uses Gemini's image editing API with an optimized inpainting prompt.

Usage:
    remove_people.py --image path/to/photo.jpg
                     [--target "left side|all|background" (default: all)]
                     [--replace-with "park bench|empty path|blurred scenery"]
                     [--model MODEL] [--api-key KEY]
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

DEFAULT_MODEL = "gemini-3.1-flash-image-preview"
OUTPUT_DIR = Path.home() / "Documents" / "nanobanana_generated"
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

REMOVAL_PROMPT_TEMPLATE = (
    "Edit this photo: remove {target} from the background. "
    "Keep the main foreground subject (the person closest to the camera and in sharpest focus) "
    "completely unchanged — do not alter their face, clothing, posture, or any held objects. "
    "Replace the removed people with {replacement}, "
    "seamlessly matching the lighting, color palette, and perspective of the existing scene. "
    "The result must look like a natural, unaltered photograph with no visible compositing artifacts, "
    "no smearing, and no blurring of the main subject."
)


def build_prompt(target: str, replace_with: str | None) -> str:
    target_phrase = {
        "all": "all people",
        "background": "all background people",
        "left": "the person on the left side of the background",
        "right": "the person on the right side of the background",
        "center": "the person in the center background",
    }.get(target.lower(), f"the {target}")

    if replace_with:
        replacement = replace_with
    else:
        replacement = (
            "a natural continuation of the surrounding environment "
            "(matching ground texture, foliage, sky, and any architectural elements already visible)"
        )

    return REMOVAL_PROMPT_TEMPLATE.format(target=target_phrase, replacement=replacement)


def remove_people(image_path: str, target: str, replace_with: str | None, model: str, api_key: str) -> dict:
    path = Path(image_path).resolve()
    if not path.exists():
        print(json.dumps({"error": True, "message": f"Image not found: {path}"}))
        sys.exit(1)

    with open(path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    suffix = path.suffix.lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif"}
    mime_type = mime_map.get(suffix, "image/jpeg")

    prompt = build_prompt(target, replace_with)

    url = f"{API_BASE}/{model}:generateContent?key={api_key}"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime_type, "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
        },
    }

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    result = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            if e.code == 429 and attempt < 2:
                wait = 2 ** (attempt + 1)
                print(json.dumps({"retry": True, "attempt": attempt + 1, "wait_seconds": wait}), file=sys.stderr)
                time.sleep(wait)
                req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
                continue
            if e.code == 400 and "FAILED_PRECONDITION" in error_body:
                print(json.dumps({"error": True, "message": "Billing not enabled. Enable at https://aistudio.google.com/apikey"}))
                sys.exit(1)
            print(json.dumps({"error": True, "status": e.code, "message": error_body}))
            sys.exit(1)
        except urllib.error.URLError as e:
            print(json.dumps({"error": True, "message": str(e.reason)}))
            sys.exit(1)

    if result is None:
        print(json.dumps({"error": True, "message": "Max retries exceeded"}))
        sys.exit(1)

    candidates = result.get("candidates", [])
    if not candidates:
        reason = result.get("promptFeedback", {}).get("blockReason", "UNKNOWN")
        print(json.dumps({"error": True, "message": f"No candidates. Reason: {reason}"}))
        sys.exit(1)

    parts = candidates[0].get("content", {}).get("parts", [])
    image_data = None
    text_response = ""
    for part in parts:
        if "inlineData" in part:
            image_data = part["inlineData"]["data"]
        elif "text" in part:
            text_response = part["text"]

    if not image_data:
        finish_reason = candidates[0].get("finishReason", "UNKNOWN")
        print(json.dumps({"error": True, "message": f"No image in response. finishReason: {finish_reason}"}))
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"banana_remove_people_{timestamp}.png"
    output_path = (OUTPUT_DIR / filename).resolve()

    with open(output_path, "wb") as f:
        f.write(base64.b64decode(image_data))

    return {
        "path": str(output_path),
        "model": model,
        "source": str(path),
        "prompt_used": prompt,
        "text": text_response,
    }


def main():
    parser = argparse.ArgumentParser(description="Remove background people from images via Gemini")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--target", default="all",
                        help="Which people to remove: 'all', 'background', 'left', 'right', 'center', or a description")
    parser.add_argument("--replace-with", default=None,
                        help="What to replace removed people with (default: natural environment)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)

    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GOOGLE_AI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(json.dumps({"error": True, "message": "No API key. Set GOOGLE_AI_API_KEY or pass --api-key"}))
        sys.exit(1)

    result = remove_people(
        image_path=args.image,
        target=args.target,
        replace_with=args.replace_with,
        model=args.model,
        api_key=api_key,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
