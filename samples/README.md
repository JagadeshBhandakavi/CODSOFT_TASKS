# Sample photos

Tasks 3 and 5 need an image. Put any photo here:

- `portrait.jpg` — a person, front facing, good light (used by the demos)
- `portrait2.jpg` — a second person, for the recognition demo

Then run from the repository root:

```bash
python task3_image_captioning/caption.py --image samples/portrait.jpg
python task5_face_detection/face_detect.py --image samples/portrait.jpg --save detected.jpg
```

Use `--image <path>` to work on any other photo.
