# Task 2 — Tic-Tac-Toe AI

A Tic-Tac-Toe agent that plays against you in the terminal. In hard mode it
uses Minimax with alpha-beta pruning and it cannot lose: the worst result is a
draw.

## Run

```bash
python tictactoe.py                 # you are X and move first
python tictactoe.py --first ai      # the AI starts
python tictactoe.py --mode medium   # beatable AI
python tictactoe.py --mode easy     # very beatable AI
python tictactoe.py --demo          # 100 AI-vs-random games, then a pass/fail check
```

Squares are numbered 1-9:

```
 1 | 2 | 3
-----------
 4 | 5 | 6
-----------
 7 | 8 | 9
```

## How the AI thinks

`minimax()` looks ahead to the end of the game for every legal move. The score
is `10 - depth` for an AI win, `depth - 10` for a human win and `0` for a draw:

- A win now beats a win later (the depth term).
- Losing later is better than losing now.
- Alpha-beta pruning skips branches that cannot change the result, so the
  search does less work.

The board has at most 9! = 362 880 move orders, so the full search is fast.

## Measured result

`--demo` plays 100 games of the hard AI against random moves and stops with an
error if the AI loses any game. Last run: AI won 80, drew 20, lost 0.
