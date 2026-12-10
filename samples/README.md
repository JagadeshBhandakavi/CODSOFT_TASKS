# Sample photos

Tasks 3 and 5 need an image. Two small sample photos are included:

- `portrait.jpg` — a person in front of green plants (used by the demos)
- `portrait2.jpg` — a man with glasses in front of a blue sky (for the recognition demo)

Both are 208x153 and 224x165 pixels, small enough to keep the repository light.

Run from the repository root:

```bash
python task3_image_captioning/caption.py --image samples/portrait.jpg
python task5_face_detection/face_detect.py --image samples/portrait.jpg --save detected.jpg
```

Use `--image <path>` to work on any other photo. A bigger photo gives a better
caption, because the caption engine reads colours, edges and detail.
