# Task 1 — Chatbot with rule-based responses

A terminal chatbot that answers from a fixed table of rules. Each rule has
regular expressions and possible replies. The first match wins. Arithmetic,
the user's name and a small fallback handler run around the table.

## Run

```bash
python chatbot.py                      # interactive chat
python chatbot.py --demo               # scripted conversation
python chatbot.py --message "what is 12 * 8"
python chatbot.py --name "Buddy"       # change the bot name
```

Type `quit` to stop.

## What it shows

- Pattern matching with `re.search`, the simple form of intent detection.
- Ordered rules: specific patterns before general ones.
- Memory inside one session (the user's name).
- A fallback reply when no rule matches, so the chat never crashes.
- Only the standard library: no data, no model, no install.

## Example

```
You: My name is Priya
Cody: Nice to meet you, Priya. I will remember your name for this chat.
You: what is 12 * 8
Cody: 12 * 8 = 96
You: Tell me a joke
Cody: Why did the chatbot go to therapy? Too many unresolved patterns.
```

## How to extend it

Add a tuple to `RULES` in `chatbot.py`:

```python
("weather", [r"\bweather\b"], ["I cannot see the sky, I only read rules."]),
```
