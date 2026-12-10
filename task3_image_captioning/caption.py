#!/usr/bin/env python3
"""CodSoft Artificial Intelligence internship - Task 3.

Image captioning: turn the content of a photo into one English sentence.

Two engines
-----------
classic  (default)  Pure computer vision features, no model download:
                    dominant colours (k-means), brightness, saturation,
                    colourfulness, edge density, sky / grass / water
                    detection and face detection. A small template grammar
                    turns those features into a caption. This is the same
                    idea as an encoder-decoder model: first describe the
                    image as numbers, then generate language.
blip                Optional pretrained transformer captioner
                    (Salesforce BLIP). Needs `pip install torch transformers`
                    and about 1 GB of download. Best quality.

Run:
    python caption.py --image samples/portrait.jpg
    python caption.py --image samples/portrait.jpg --json
    python caption.py --image photo.jpg --engine blip
"""

from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

MAX_SIDE = 640

# -- colour naming -------------------------------------------------------

def colour_name(bgr: np.ndarray) -> str:
    """Give a human name to one BGR colour."""
    pixel = np.uint8([[bgr]])
    h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(h), int(s), int(v)

    if v < 55:
        return "black"
    if s < 35:
        if v > 200:
            return "white"
        if v > 140:
            return "light grey"
        return "dark grey"
    if s < 70 and v > 200:
        return "pale " + _hue_name(h)

    name = _hue_name(h)
    if v < 90:
        return "dark " + name
    if s < 110:
        return "muted " + name
    return name


def _hue_name(h: int) -> str:
    """Map an OpenCV hue (0-179) to a colour word."""
    if h < 8 or h >= 170:
        return "red"
    if h < 18:
        return "orange"
    if h < 33:
        return "yellow"
    if h < 78:
        return "green"
    if h < 95:
        return "turquoise"
    if h < 130:
        return "blue"
    if h < 155:
        return "purple"
    return "pink"


# -- feature extraction --------------------------------------------------

def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Cannot open image: {path}")
    height, width = image.shape[:2]
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def dominant_colours(image: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    """Return the main colours of the image as (name, share)."""
    pixels = image.reshape(-1, 3).astype(np.float32)
    step = max(1, len(pixels) // 20000)
    sample = pixels[::step]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(sample, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    total = counts.sum()
    found = []
    for index in np.argsort(-counts):
        share = counts[index] / total
        if share < 0.12:
            continue
        found.append((colour_name(centres[index]), round(float(share), 2)))
    return found or [("grey", 1.0)]


def hue_fraction(hsv: np.ndarray, low: int, high: int, min_sat: int, min_val: int,
                 rows: tuple[float, float] = (0.0, 1.0)) -> float:
    """Share of pixels in a row band whose hue is inside [low, high]."""
    top, bottom = int(hsv.shape[0] * rows[0]), int(hsv.shape[0] * rows[1])
    band = hsv[top:bottom]
    if band.size == 0:
        return 0.0
    hue, sat, val = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    mask = (hue >= low) & (hue <= high) & (sat >= min_sat) & (val >= min_val)
    return float(mask.mean())


def colourfulness(bgr: np.ndarray) -> float:
    """Hasler-Suesstrunk colourfulness metric. Higher means more vivid."""
    blue, green, red = cv2.split(bgr.astype(np.float32))
    rg, yb = red - green, 0.5 * (red + green) - blue
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def count_faces(gray: np.ndarray) -> int:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
    return len(faces)


def analyse(image: np.ndarray) -> dict:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(hsv[:, :, 2].mean()) / 255
    saturation = float(hsv[:, :, 1].mean()) / 255
    edges = cv2.Canny(gray, 80, 160)
    detail = float(edges.mean()) / 255

    return {
        "palette": dominant_colours(image),
        "brightness": round(brightness, 2),
        "saturation": round(saturation, 2),
        "colourfulness": round(colourfulness(image), 1),
        "detail": round(detail, 4),
        "sky": round(hue_fraction(hsv, 90, 135, 45, 120, (0.0, 0.4)), 2),
        "clouds": round(hue_fraction(hsv, 0, 179, 0, 205, (0.0, 0.4)), 2),
        "greenery": round(hue_fraction(hsv, 30, 90, 55, 40), 2),
        "water": round(hue_fraction(hsv, 85, 130, 55, 80, (0.45, 1.0)), 2),
        "faces": count_faces(gray),
    }


# -- grammar -------------------------------------------------------------

def build_caption(features: dict) -> tuple[str, list[str]]:
    """Turn the feature numbers into one sentence plus a tag list."""
    palette = features["palette"]
    colours = [name for name, _ in palette]
    palette_text = _join(colours[:2])

    if features["faces"] == 1:
        subject = "A photo of a person"
    elif features["faces"] > 1:
        subject = f"A photo of {features['faces']} people"
    else:
        subject = "A photo of a scene"

    if features["brightness"] > 0.68:
        light = "in bright light"
    elif features["brightness"] > 0.45:
        light = "in soft light"
    elif features["brightness"] > 0.28:
        light = "in low light"
    else:
        light = "in a dark setting"

    parts = [f"{subject} {light}"]
    tags = [f"faces={features['faces']}", f"brightness={features['brightness']}"]

    if features["sky"] > 0.32:
        scene = "with a clear blue sky" if features["clouds"] < 0.5 else "with a sky full of clouds"
        parts.append("outdoors " + scene)
        tags.append("outdoor")
    elif features["water"] > 0.25:
        parts.append("near water")
        tags.append("water")
    elif features["greenery"] > 0.30:
        parts.append("surrounded by green plants")
        tags.append("plants")
    else:
        parts.append("in an indoor setting" if features["brightness"] < 0.55 else "in a simple setting")
        tags.append("indoor-ish")

    parts.append(f"with mostly {palette_text} tones")
    tags.append(f"colour={','.join(colours)}")

    if features["colourfulness"] > 55:
        parts.append("vividly coloured")
    elif features["saturation"] < 0.18:
        parts.append("close to black and white")
    else:
        parts.append("natural in colour")
    tags.append(f"colourfulness={features['colourfulness']}")

    if features["detail"] > 0.09:
        parts.append("a busy, detailed composition")
    elif features["detail"] < 0.02:
        parts.append("a smooth, simple composition")

    return _sentence(parts), tags


def _sentence(parts: list[str]) -> str:
    if len(parts) == 1:
        text = parts[0]
    else:
        text = ", ".join(parts[:-1]) + ", and " + parts[-1]
    return text[0].upper() + text[1:] + "."


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{items[0]} and {items[1]}"


# -- engines -------------------------------------------------------------

def caption_classic(path: str) -> dict:
    image = load_image(path)
    features = analyse(image)
    caption, tags = build_caption(features)
    return {"engine": "classic", "caption": caption, "features": features, "tags": tags}


def caption_blip(path: str) -> dict:
    """Pretrained BLIP captioner. Needs torch and transformers installed."""
    try:
        from transformers import pipeline
    except ImportError:
        raise SystemExit(
            "The blip engine needs extra packages: pip install torch transformers\n"
            "Without them, use the default classic engine."
        )
    captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    text = captioner(path)[0]["generated_text"].strip()
    return {"engine": "blip", "caption": text[0].upper() + text[1:] + ".", "features": {}, "tags": ["blip"]}


def caption_image(path: str, engine: str = "classic") -> dict:
    if engine == "blip":
        return caption_blip(path)
    return caption_classic(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Image captioning (CodSoft Task 3).")
    parser.add_argument("--image", "-i", required=True, help="path to an image")
    parser.add_argument("--engine", choices=["classic", "blip"], default="classic")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    result = caption_image(args.image, args.engine)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Caption: {result['caption']}")
        if result["features"]:
            features = result["features"]
            palette = ", ".join(f"{name} ({share:.0%})" for name, share in features["palette"])
            print(f"Colours: {palette}")
            print(f"Faces: {features['faces']}  Sky: {features['sky']:.0%}  "
                  f"Greenery: {features['greenery']:.0%}  Detail: {features['detail']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
