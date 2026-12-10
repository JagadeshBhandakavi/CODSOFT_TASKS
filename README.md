# CODSOFT Artificial Intelligence Internship — Tasks

Five projects from the CodSoft Artificial Intelligence task list. Each task is
self-contained: its own folder, its own README and no shared code.

| Task | Folder | What it shows |
|------|--------|---------------|
| 1. Chatbot with rule-based responses | `task1_chatbot/` | Pattern matching (regex) and if-else rules |
| 2. Tic-Tac-Toe AI | `task2_tictactoe/` | Minimax search with alpha-beta pruning |
| 3. Image captioning | `task3_image_captioning/` | Computer vision features to natural language |
| 4. Recommendation system | `task4_recommendation/` | Content-based and collaborative filtering |
| 5. Face detection and recognition | `task5_face_detection/` | Haar cascades and LBPH recognition |

## Setup

Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tasks 1, 2 and 4 use only the Python standard library. Tasks 3 and 5 use
`numpy`, `pillow` and `opencv-contrib-python-headless`.

## Quick run

```bash
python task1_chatbot/chatbot.py --demo
python task2_tictactoe/tictactoe.py
python task3_image_captioning/caption.py --image samples/portrait.jpg
python task4_recommendation/recommender.py --demo
python task5_face_detection/face_detect.py --image samples/portrait.jpg --save out.jpg
```

`python <file> -h` lists every option.

## Sample photos

Tasks 3 and 5 read a photo. Put any portrait photo in `samples/` as
`portrait.jpg` (and a second one as `portrait2.jpg` for the recognition demo),
or pass your own path with `--image`.

## Notes

- The files `LINKEDIN_POST.md` and `DEMO_VIDEO_SCRIPT.md` hold the post text and
  a talk track for the required LinkedIn video.
- The repository name for submission is `CODSOFT_TASKS`.
