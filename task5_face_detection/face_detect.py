#!/usr/bin/env python3
"""CodSoft Artificial Intelligence internship - Task 5.

Face detection and face recognition.

Detection uses a pretrained Haar cascade, which ships with OpenCV, so there is
no download. Recognition uses the LBPH (Local Binary Pattern Histogram) face
recogniser: you give it a folder of labelled photos, it learns a histogram for
each person, and later it matches new faces to the closest histogram.

Run:
    # detect faces in a photo and save an annotated copy
    python face_detect.py --image samples/portrait.jpg --save detected.jpg

    # detect in a video file, or on the webcam (source 0)
    python face_detect.py --video clip.mp4 --save annotated.mp4
    python face_detect.py --webcam

    # train a recogniser from faces/<person>/*.jpg
    python face_detect.py --train faces --model model.yml

    # recognise the faces in a new photo
    python face_detect.py --recognize samples/portrait.jpg --model model.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

FRONTAL = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
PROFILE = cv2.data.haarcascades + "haarcascade_profileface.xml"
FACE_SIZE = (200, 200)  # LBPH wants one size for all training faces


def load_cascade(profile: bool = False) -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(PROFILE if profile else FRONTAL)
    if cascade.empty():
        raise SystemExit("Cannot load the Haar cascade file from OpenCV.")
    return cascade


def detect_faces(image: np.ndarray, cascade: cv2.CascadeClassifier) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
    return [tuple(int(v) for v in rect) for rect in faces]


def annotate(image: np.ndarray, faces: list[tuple[int, int, int, int]],
             labels: list[str] | None = None) -> np.ndarray:
    out = image.copy()
    for index, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        text = labels[index] if labels and index < len(labels) else "face"
        cv2.putText(out, text, (x, max(y - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
    cv2.putText(out, f"{len(faces)} face(s)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


def read_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Cannot open image: {path}")
    height, width = image.shape[:2]
    scale = 900 / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


# -- training ------------------------------------------------------------

def _crop_face(gray: np.ndarray, cascade: cv2.CascadeClassifier) -> np.ndarray | None:
    faces = detect_faces(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cascade)
    if not faces:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    crop = gray[y:y + h, x:x + w]
    return cv2.resize(crop, FACE_SIZE)


def train(faces_dir: str, model_path: str) -> int:
    root = Path(faces_dir)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {faces_dir}")
    cascade = load_cascade()

    samples, labels, names = [], [], []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = len(names)
        added = 0
        for image_path in sorted(person_dir.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            face = _crop_face(gray, cascade)
            if face is None:
                continue
            samples.append(face)
            labels.append(label)
            added += 1
        if added:
            names.append(person_dir.name)
            print(f"  {person_dir.name}: {added} face(s)")
        else:
            print(f"  {person_dir.name}: skipped, no face found")

    if not samples:
        raise SystemExit("No usable faces found. Use clear front-facing photos.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(samples, np.array(labels))
    recognizer.write(model_path)
    Path(model_path).with_suffix(".names.json").write_text(json.dumps(names, indent=2))
    print(f"Trained on {len(samples)} faces from {len(names)} people -> {model_path}")
    return 0


def load_recognizer(model_path: str):
    if not Path(model_path).exists():
        raise SystemExit(f"Model not found: {model_path}. Run --train first.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    names_file = Path(model_path).with_suffix(".names.json")
    names = json.loads(names_file.read_text()) if names_file.exists() else []
    return recognizer, names


def recognise(path: str, model_path: str, save: str | None, threshold: float = 70.0) -> int:
    recognizer, names = load_recognizer(model_path)
    image = read_image(path)
    cascade = load_cascade()
    faces = detect_faces(image, cascade)
    print(f"Found {len(faces)} face(s)")

    labels = []
    for x, y, w, h in faces:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
        crop = cv2.resize(gray, FACE_SIZE)
        label, distance = recognizer.predict(crop)
        # LBPH distance: 0 is a perfect match, higher is worse
        if distance <= threshold and 0 <= label < len(names):
            labels.append(f"{names[label]} ({distance:.0f})")
        else:
            labels.append(f"unknown ({distance:.0f})")
        print(f"  face at ({x},{y}) {w}x{h}: {labels[-1]}")

    if save:
        cv2.imwrite(save, annotate(image, faces, labels))
        print(f"Saved {save}")
    return 0


# -- video ---------------------------------------------------------------

def run_video(source: str, save: str | None, profile: bool) -> int:
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video source: {source}")
    cascade = load_cascade(profile)
    writer = None
    if save:
        fps = capture.get(cv2.CAP_PROP_FPS) or 20
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print("Press q to stop.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            out = annotate(frame, detect_faces(frame, cascade))
            if writer:
                writer.write(out)
            else:
                cv2.imshow("Face detection", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer:
            writer.release()
            print(f"Saved {save}")
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Face detection and recognition (CodSoft Task 5).")
    parser.add_argument("--image", help="detect faces in one image")
    parser.add_argument("--video", help="detect faces in a video file")
    parser.add_argument("--webcam", action="store_true", help="detect faces from the webcam")
    parser.add_argument("--save", help="write the annotated image or video here")
    parser.add_argument("--profile", action="store_true", help="use the side-face cascade too")
    parser.add_argument("--train", help="folder of labelled faces: <person>/*.jpg")
    parser.add_argument("--model", default="model.yml", help="recogniser model file (default model.yml)")
    parser.add_argument("--recognize", help="image file to identify with a trained model")
    parser.add_argument("--threshold", type=float, default=70.0,
                        help="LBPH distance limit for a match (default 70, lower is stricter)")
    args = parser.parse_args()

    if args.train:
        return train(args.train, args.model)
    if args.recognize:
        return recognise(args.recognize, args.model, args.save, args.threshold)
    if args.video:
        return run_video(args.video, args.save, args.profile)
    if args.webcam:
        return run_video("0", args.save, args.profile)
    if not args.image:
        parser.print_help()
        return 0

    image = read_image(args.image)
    faces = detect_faces(image, load_cascade())
    print(f"Found {len(faces)} face(s)")
    for x, y, w, h in faces:
        print(f"  at x={x} y={y} width={w} height={h}")
    if args.save:
        cv2.imwrite(args.save, annotate(image, faces))
        print(f"Saved {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
