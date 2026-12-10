#!/usr/bin/env python3
"""CodSoft Artificial Intelligence internship - Task 2.

Tic-Tac-Toe AI with Minimax and alpha-beta pruning.

The human plays X, the AI plays O. In "hard" mode the AI searches the full
game tree, so it can never lose. In "medium" and "easy" modes it picks a
random legal move some of the time, which makes the game beatable.

Run:
    python tictactoe.py                 # human is X, moves first
    python tictactoe.py --first ai      # AI moves first
    python tictactoe.py --mode easy     # AI makes mistakes
    python tictactoe.py --demo          # 100 AI-vs-random games, no typing
"""

from __future__ import annotations

import argparse
import math
import random
import sys

HUMAN, AI, EMPTY = "X", "O", " "
LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
)

DIFFICULTY_BLUNDER_CHANCE = {"hard": 0.0, "medium": 0.35, "easy": 0.75}


def new_board() -> list[str]:
    return [EMPTY] * 9


def winner(board: list[str]) -> str | None:
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_full(board: list[str]) -> bool:
    return EMPTY not in board


def empty_cells(board: list[str]) -> list[int]:
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def show(board: list[str]) -> str:
    rows = []
    for row in range(3):
        cells = [board[row * 3 + col] for col in range(3)]
        rows.append(" " + " | ".join(cells))
    return ("\n" + "-" * 9 + "\n").join(rows)


def minimax(board: list[str], turn: str, depth: int, alpha: float, beta: float) -> int:
    """Score the position. AI wins give +10 (minus depth), human wins -10.

    Subtracting the depth makes the AI win as fast as possible and lose as
    slowly as possible.
    """
    won = winner(board)
    if won == AI:
        return 10 - depth
    if won == HUMAN:
        return depth - 10
    if is_full(board):
        return 0

    if turn == AI:
        best = -math.inf
        for move in empty_cells(board):
            board[move] = AI
            best = max(best, minimax(board, HUMAN, depth + 1, alpha, beta))
            board[move] = EMPTY
            alpha = max(alpha, best)
            if beta <= alpha:
                break  # prune: the human would not allow this branch
        return int(best)

    best = math.inf
    for move in empty_cells(board):
        board[move] = HUMAN
        best = min(best, minimax(board, AI, depth + 1, alpha, beta))
        board[move] = EMPTY
        beta = min(beta, best)
        if beta <= alpha:
            break
    return int(best)


def scored_moves(board: list[str]) -> list[tuple[int, int]]:
    """Return (score, move) for every legal AI move, best first."""
    results = []
    for move in empty_cells(board):
        board[move] = AI
        score = minimax(board, HUMAN, 0, -math.inf, math.inf)
        board[move] = EMPTY
        results.append((score, move))
    results.sort(key=lambda pair: (-pair[0], pair[1]))
    return results


def choose_move(board: list[str], difficulty: str = "hard", rng: random.Random | None = None) -> int:
    rng = rng or random.Random()
    moves = empty_cells(board)
    if not moves:
        raise ValueError("No legal move: the board is full.")
    if rng.random() < DIFFICULTY_BLUNDER_CHANCE.get(difficulty, 0.0):
        return rng.choice(moves)
    return scored_moves(board)[0][1]


def play(board: list[str], difficulty: str, human_first: bool, rng: random.Random) -> str:
    """Play one full game in the terminal. Return 'human', 'ai' or 'draw'."""
    turn = HUMAN if human_first else AI
    print(show(board))
    while True:
        won = winner(board)
        if won:
            if won == HUMAN:
                print("You win! Nice game.")
                return "human"
            print("AI wins. The minimax search saw it coming.")
            return "ai"
        if is_full(board):
            print("It is a draw.")
            return "draw"

        if turn == HUMAN:
            move = None
            while move is None:
                raw = input("Your move (1-9, q to quit): ").strip()
                if raw.lower() in {"q", "quit", "exit"}:
                    raise SystemExit(0)
                if raw.isdigit() and 1 <= int(raw) <= 9 and board[int(raw) - 1] == EMPTY:
                    move = int(raw) - 1
                else:
                    print("Pick a free square from 1 to 9.")
            board[move] = HUMAN
        else:
            move = choose_move(board, difficulty, rng)
            board[move] = AI
            print(f"AI plays square {move + 1}.")
        print(show(board))
        turn = AI if turn == HUMAN else HUMAN


def run_demo(games: int = 100) -> None:
    """Play the AI against random moves. The hard AI must never lose."""
    results = {"ai": 0, "human": 0, "draw": 0}
    rng = random.Random(42)
    for _ in range(games):
        board = new_board()
        turn = HUMAN
        while True:
            won = winner(board)
            if won:
                results["ai" if won == AI else "human"] += 1
                break
            if is_full(board):
                results["draw"] += 1
                break
            if turn == HUMAN:
                board[rng.choice(empty_cells(board))] = HUMAN
                turn = AI
            else:
                board[choose_move(board, "hard", rng)] = AI
                turn = HUMAN
    print(f"Demo: {games} games of hard AI against random moves")
    print(f"  AI wins:    {results['ai']}")
    print(f"  Draws:      {results['draw']}")
    print(f"  Human wins: {results['human']}")
    if results["human"]:
        print("  ERROR: the unbeatable AI lost a game.")
        raise SystemExit(1)
    print("  Check passed: the AI never lost.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Tic-Tac-Toe AI (CodSoft Task 2).")
    parser.add_argument("--mode", choices=["hard", "medium", "easy"], default="hard",
                        help="hard = unbeatable (default)")
    parser.add_argument("--first", choices=["human", "ai"], default="human",
                        help="who starts the game")
    parser.add_argument("--demo", action="store_true", help="run AI-vs-random games and exit")
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return 0

    print("Squares are numbered 1-9, left to right, top to bottom.")
    print("You are X, the AI is O.\n")
    play(new_board(), args.mode, args.first == "human", random.Random())
    return 0


if __name__ == "__main__":
    sys.exit(main())
