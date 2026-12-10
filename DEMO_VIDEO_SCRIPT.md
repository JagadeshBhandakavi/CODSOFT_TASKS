# Demo video script (about 4-5 minutes)

Record the terminal at a readable font size. Speak over the terminal, do not
show slides for long. Keep the video under 5 minutes.

## 0:00 — Opening (20 s)

> "Hi, I am <name>. This is my CodSoft Artificial Intelligence internship
> submission. I built all five tasks in Python: a chatbot, an unbeatable
> Tic-Tac-Toe AI, an image captioner, a movie recommender and face detection
> with recognition. Everything is in one GitHub repository."

Show the repository tree.

## 0:20 — Task 1: Chatbot (45 s)

```bash
python task1_chatbot/chatbot.py --demo
```

> "The bot does not use a language model. Each message is lower-cased and
> matched against an ordered table of regular expressions. The first match
> wins. Replies are chosen at random from that rule's list. Two small handlers
> sit outside the table: arithmetic and the user's name, so it can answer
> 'what is 12 times 8' and remember a name. If nothing matches, it says so
> instead of failing."

## 1:05 — Task 2: Tic-Tac-Toe AI (60 s)

```bash
python task2_tictactoe/tictactoe.py --demo
python task2_tictactoe/tictactoe.py --first ai
```

> "The AI uses Minimax. It plays out every possible ending and scores a win as
> ten minus the depth, so it wins as fast as it can and loses as slowly as it
> can. Alpha-beta pruning drops branches that cannot change the result. In a
> hundred games against random play it won 80 and drew 20, and it never lost.
> Here I play it myself and it draws."

Play a few moves, then let the AI draw.

## 2:05 — Task 3: Image captioning (60 s)

```bash
python task3_image_captioning/caption.py --image samples/portrait.jpg --json
```

> "First the image becomes numbers: three dominant colours from k-means,
> brightness, saturation, a colourfulness score, edge density, and the share of
> sky, clouds, greenery and water, plus a face count from a Haar cascade. Then
> a small grammar turns those numbers into a sentence. That is the
> encoder-decoder pattern: features first, language second. The optional BLIP
> engine uses a pretrained transformer and can name objects; it needs a one
> gigabyte download, so the demo uses the classic engine."

## 3:05 — Task 4: Recommendation system (60 s)

```bash
python task4_recommendation/recommender.py --movie "Inception"
python task4_recommendation/recommender.py --demo
```

> "Two methods. Content-based filtering builds a TF-IDF vector from genres and
> keywords and ranks by cosine similarity, so Inception leads to other
> mind-bending science fiction. Collaborative filtering learns from a rating
> matrix with item-item cosine similarity. To check quality I hide one
> well-liked movie per user and count how often it returns in the top five.
> These are the real numbers, not a claim."

## 4:05 — Task 5: Face detection and recognition (60 s)

```bash
python task5_face_detection/face_detect.py --image samples/portrait.jpg --save detected.jpg
python task5_face_detection/face_detect.py --recognize samples/portrait2.jpg --model model.yml
```

> "Detection uses OpenCV's pretrained Haar cascade, which needs no training.
> Recognition uses LBPH: I train it on labelled folders, one folder per person,
> and it matches a new face to the closest histogram. The distance tells us how
> sure it is; above the threshold the face is reported as unknown. Haar misses
> tilted and very small faces, and LBPH is weak across big lighting changes,
> which is why production systems use deep metric learning instead."

## 5:05 — Closing (20 s)

> "All five tasks are in one repository with a README and run commands, plus a
> sample photo. Thank you to CodSoft for the task list. The code is on GitHub
> at the link in the post."

## Before you upload

- [ ] The terminal font is large enough to read on a phone.
- [ ] Record video and sound together; a silent screen recording is weaker.
- [ ] Say your name in the first 15 seconds.
- [ ] Add the GitHub link in the LinkedIn post text.
- [ ] Add `#codsoft` and tag `@CODSOFT`.
