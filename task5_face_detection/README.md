# Task 5 — Face detection and recognition

Finds faces in photos and videos, and can learn to identify people.

## Run

```bash
# detection, with a saved annotated copy
python face_detect.py --image ../samples/portrait.jpg --save detected.jpg

# video file or webcam (needs a display for the live window)
python face_detect.py --video clip.mp4 --save annotated.mp4
python face_detect.py --webcam
```

From the repository root:

```bash
python task5_face_detection/face_detect.py --image samples/portrait.jpg --save detected.jpg
```

## Recognition

LBPH (Local Binary Pattern Histogram) needs labelled photos, one folder per
person:

```
faces/
  priya/   img1.jpg img2.jpg img3.jpg
  arjun/   img1.jpg img2.jpg img3.jpg
```

Use 10 or more clear, front-facing photos per person, with different light and
small head angles. Then:

```bash
python face_detect.py --train faces --model model.yml
python face_detect.py --recognize ../samples/portrait2.jpg --model model.yml
```

The program crops the largest face in each training photo, converts it to grey
200x200 and trains an LBPH model. `model.yml` and `model.names.json` are
written next to each other. On a new photo it prints the closest name and the
LBPH distance: lower is better, and above `--threshold` (default 70) the face
is reported as unknown.

## How detection works

`cv2.CascadeClassifier` with the Haar cascade `haarcascade_frontalface_default.xml`,
which ships with OpenCV. The detector slides a set of simple black-and-white
edge patterns over the grey image and asks how much each patch looks like a
face. There is no training step and no download.

## Limits to mention in the video

- Haar cascades miss tilted and very small faces, and can give false positives.
- LBPH is weak across large changes in light or age; a deep metric model
  (ArcFace, Siamese network) is the modern answer.
- Always ask people before you collect and train on their faces.
