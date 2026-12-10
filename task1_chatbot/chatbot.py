#!/usr/bin/env python3
"""CodSoft Artificial Intelligence internship - Task 1.

Chatbot with rule-based responses.

How it works
------------
Every user message is lower-cased and matched against a table of rules. A rule
holds a name, one or more regular expressions and the replies it may give. The
first rule that matches wins, so the table runs from specific to general. A
few small handlers (arithmetic, remembering the user's name) run before the
table. Replies come from the table only: there is no machine learning here.

Run:
    python chatbot.py                  # talk in the terminal
    python chatbot.py --message "hi"   # one message, then exit
    python chatbot.py --demo           # scripted conversation, no typing
"""

from __future__ import annotations

import argparse
import random
import re
import sys

BOT_NAME = "Cody"

# name, patterns (regex, matched against the lower-case text), replies
RULES: list[tuple[str, list[str], list[str]]] = [
    (
        "greeting",
        [r"\b(hi|hii+|hello|hey|hiya|howdy)\b", r"\bgood (morning|afternoon|evening)\b"],
        [
            "Hello! I am {bot}. How can I help you today?",
            "Hi there! You can ask me about this internship, Python or AI.",
            "Hey! What would you like to talk about?",
        ],
    ),
    (
        "how_are_you",
        [r"how (are|r) (you|u)\b", r"how is it going", r"what'?s up"],
        [
            "I am fine, thank you. All of my rules are in place.",
            "I feel good: no pattern has failed me yet.",
            "Doing well. I only know rules, but they keep me busy.",
        ],
    ),
    (
        "bot_identity",
        [r"(who|what) (are|r) (you|u)\b", r"your name", r"are (you|u) (a )?(robot|human|bot|ai)\b"],
        [
            "I am {bot}, a rule-based chatbot built for CodSoft Task 1.",
            "My name is {bot}. I answer with if-else rules and pattern matching, not with a language model.",
        ],
    ),
    (
        "capabilities",
        [r"what can you (do|help|answer)", r"^help$", r"^/help$", r"your (features|abilities|skills)"],
        [
            "I can talk about greetings, my name, this internship, Python, AI, jokes and simple maths. "
            "Try: 'what is 12 * 8', 'tell me a joke', 'what is task 3'.",
        ],
    ),
    (
        "internship",
        [r"codsoft", r"internship", r"task ?[1-5]\b", r"certificate", r"submission", r"linkedin"],
        [
            "This is the CodSoft AI internship. You must finish at least 3 of the 5 tasks, keep them in one "
            "GitHub repository and post a video on LinkedIn with #codsoft.",
            "Tasks: 1 chatbot, 2 Tic-Tac-Toe AI, 3 image captioning, 4 recommendation system, 5 face detection. "
            "I am Task 1.",
        ],
    ),
    (
        "ai_topics",
        [r"\bai\b", r"artificial intelligence", r"machine learning", r"\bml\b", r"\bnlp\b", r"deep learning"],
        [
            "AI is the field that builds systems which learn from data. Natural language processing (NLP) is the "
            "part that deals with human language.",
            "I am a simple form of NLP: I look for patterns in your words. A language model learns those patterns "
            "from data instead.",
        ],
    ),
    (
        "python",
        [r"\bpython\b", r"\bcode\b", r"programming"],
        [
            "All five CodSoft tasks can be done in Python. This chatbot uses only the standard library.",
            "Python is a good first language for AI, because of libraries such as numpy, scikit-learn and PyTorch.",
        ],
    ),
    (
        "joke",
        [r"\bjoke\b", r"make me laugh", r"\bfunny\b"],
        [
            "Why did the chatbot go to therapy? Too many unresolved patterns.",
            "I asked an if-statement out on a date. It said: it depends.",
            "A rule-based chatbot never guesses. That is also why it never wins a quiz.",
        ],
    ),
    (
        "thanks",
        [r"\b(thanks|thank you|thx|ty)\b"],
        ["You are welcome!", "Any time. Ask me something else if you like."],
    ),
    (
        "bye",
        [r"\b(bye|goodbye|see you|see ya|farewell)\b", r"^exit$", r"^quit$"],
        ["Goodbye! Good luck with the internship.", "See you soon. Keep building."],
    ),
]

EXIT_WORDS = {"quit", "exit", "bye", "goodbye", "stop"}

# (regex, number words) used when the user asks for arithmetic
MATH_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/x])\s*(-?\d+(?:\.\d+)?)")
NAME_RE = re.compile(r"\b(?:my name is|i am|i'm|call me)\s+([a-zA-Z][a-zA-Z'-]{1,20})\b")


def do_math(text: str) -> str | None:
    """Answer simple arithmetic such as '12 * 8'. Return None if not maths."""
    match = MATH_RE.search(text)
    if not match:
        return None
    left, op, right = float(match.group(1)), match.group(2), float(match.group(3))
    if op in "+x":
        op = "+" if op == "+" else "*"
    if op == "+":
        result = left + right
    elif op == "-":
        result = left - right
    elif op == "*":
        result = left * right
    else:
        if right == 0:
            return "I cannot divide by zero. That is one rule I will not break."
        result = left / right
    shown = int(result) if result == int(result) else round(result, 4)
    return f"{left:g} {op} {right:g} = {shown}"


class Chatbot:
    """Rule-based chatbot with a little memory of the conversation."""

    def __init__(self, bot_name: str = BOT_NAME, seed: int | None = None) -> None:
        self.bot_name = bot_name
        self.user_name: str | None = None
        self.turns = 0
        self.misses = 0
        self._random = random.Random(seed)

    # -- helpers ---------------------------------------------------------
    def _fill(self, template: str) -> str:
        if self.user_name:
            template = template.replace("Hello!", f"Hello {self.user_name}!")
        return template.format(bot=self.bot_name)

    def _match_rule(self, text: str) -> str | None:
        for _name, patterns, replies in RULES:
            for pattern in patterns:
                if re.search(pattern, text):
                    return self._fill(self._random.choice(replies))
        return None

    def _fallback(self, text: str) -> str:
        self.misses += 1
        words = [w for w in re.findall(r"[a-zA-Z']{3,}", text) if w not in STOP_WORDS]
        topic = words[0] if words else "that"
        if self.misses >= 3:
            return (
                "I am still not sure what you mean. I only answer from my rule table, so try a simpler "
                "sentence, or type 'help' to see the topics I know."
            )
        return (
            f"Sorry, I have no rule for '{topic}'. I know about the internship, Python, AI, jokes and "
            "simple maths. Type 'help' for examples."
        )

    # -- main entry point ------------------------------------------------
    def reply(self, message: str) -> str:
        text = message.strip().lower()
        self.turns += 1
        if not text:
            return "You sent an empty message. Say something and I will try to match it."

        answer = do_math(text)
        if answer:
            return answer

        name = NAME_RE.search(text)
        if name and not re.search(r"\b(i am (fine|good|ok|okay|sad|tired|happy|bored))\b", text):
            self.user_name = name.group(1).capitalize()
            return f"Nice to meet you, {self.user_name}. I will remember your name for this chat."

        if re.search(r"my name|who am i", text):
            if self.user_name:
                return f"Your name is {self.user_name}."
            return "You have not told me your name yet. Say 'my name is ...' and I will remember it."

        rule_answer = self._match_rule(text)
        if rule_answer:
            return rule_answer

        # unknown input: soften it with the user's name if we know it
        answer = self._fallback(text)
        if self.user_name:
            answer = f"{self.user_name}, {answer[0].lower()}{answer[1:]}"
        return answer


STOP_WORDS = {
    "the", "and", "you", "your", "for", "are", "what", "who", "how", "why",
    "can", "could", "please", "tell", "about", "with", "this", "that", "have",
    "does", "did", "was", "were", "will", "would", "should", "there", "here",
}


def run_cli(bot: Chatbot) -> None:
    print(f"{bot.bot_name}: Hello! I am a rule-based chatbot. Type 'help' for topics, 'quit' to stop.")
    while True:
        try:
            message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print(f"\n{bot.bot_name}: Goodbye!")
            return
        if message.strip().lower() in EXIT_WORDS:
            print(f"{bot.bot_name}: Goodbye! Good luck with the internship.")
            return
        print(f"{bot.bot_name}: {bot.reply(message)}")


DEMO_MESSAGES = [
    "Hello",
    "Who are you?",
    "My name is Priya",
    "What can you do?",
    "what is 12 * 8",
    "Tell me about the CodSoft internship",
    "Tell me a joke",
    "What is my name?",
    "explain quantum chromodynamics",
    "bye",
]


def run_demo() -> None:
    bot = Chatbot(seed=1)
    for message in DEMO_MESSAGES:
        print(f"You: {message}")
        print(f"{bot.bot_name}: {bot.reply(message)}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rule-based chatbot (CodSoft Task 1).")
    parser.add_argument("--message", "-m", help="send one message and exit")
    parser.add_argument("--demo", action="store_true", help="run a scripted conversation")
    parser.add_argument("--name", default=BOT_NAME, help="name of the bot")
    args = parser.parse_args()

    bot = Chatbot(bot_name=args.name, seed=7)
    if args.demo:
        run_demo()
    elif args.message:
        print(f"{bot.bot_name}: {bot.reply(args.message)}")
    else:
        run_cli(bot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
