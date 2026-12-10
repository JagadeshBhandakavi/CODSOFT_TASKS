# Submission checklist

## Done in this repository

- [x] Task 1 — rule-based chatbot (`task1_chatbot/`)
- [x] Task 2 — Tic-Tac-Toe AI with Minimax and alpha-beta (`task2_tictactoe/`)
- [x] Task 3 — image captioning (`task3_image_captioning/`)
- [x] Task 4 — recommendation system (`task4_recommendation/`)
- [x] Task 5 — face detection and recognition (`task5_face_detection/`)
- [x] One README per task with run commands
- [x] `requirements.txt` for the two tasks that need packages
- [x] LinkedIn post text (`LINKEDIN_POST.md`)
- [x] Video script (`DEMO_VIDEO_SCRIPT.md`)

The internship asks for at least 3 tasks. All 5 are here.

## What you must do yourself

1. **Add a sample photo.** Put a portrait photo in `samples/` as
   `portrait.jpg` (and a second one as `portrait2.jpg` for the recognition
   demo). Tasks 3 and 5 read it.

2. **Record the video.** Follow `DEMO_VIDEO_SCRIPT.md`. Show the code running,
   not slides.

3. **Post on LinkedIn.** Use `LINKEDIN_POST.md`, add the repository link, tag
   `@CODSOFT`, and add `#codsoft`.

4. **Update your LinkedIn profile** with the internship, as the task sheet asks.

5. **Submit the form.** CodSoft sends the submission form by email later. Put
   the GitHub link and the LinkedIn post link in it.

## Before you record: check

- [ ] `python task1_chatbot/chatbot.py --demo` prints a conversation.
- [ ] `python task2_tictactoe/tictactoe.py --demo` ends with "The AI never lost."
- [ ] `python task3_image_captioning/caption.py --image samples/portrait.jpg` prints a caption.
- [ ] `python task4_recommendation/recommender.py --demo` prints hit rates.
- [ ] `python task5_face_detection/face_detect.py --image samples/portrait.jpg` finds 1 face.
- [ ] No `.venv/`, `model.yml` or `detected.jpg` in the commit (`.gitignore` covers them).
