# Lab 30: Simple Chatbot Logic

## Objectives
- Build a basic rule-based chatbot using Python.
- Store predefined questions and responses in a dictionary.
- Handle unknown inputs and exit conditions.

## Implementation
- `FAQS` stores predefined chatbot responses.
- `simple_chatbot()` normalizes input using `strip().lower()`.
- `run_chatbot()` manages the conversation loop.
- `EOFError` is handled with a goodbye message.
- Typing `bye` exits the chatbot.

## Test Results
- Greeting input: PASS
- Name question: PASS
- Unknown input fallback: PASS
- `bye` exit: PASS
- EOF handling: PASS
- Python syntax check: PASS

## Files
- `simple_chatbot.py` — chatbot implementation.
- `evidence/verification.txt` — test and syntax verification.
