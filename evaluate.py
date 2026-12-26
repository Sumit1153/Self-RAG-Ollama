"""Run 20 questions with known answers and report the pass rate: python evaluate.py"""
import re
import time

from self_rag import NO_ANSWER, answer_question, build_app

# (question, text the answer must contain)
CASES = [
    ("Who is the CEO of Use Pen Ltd.?", "Priya Raman"),
    ("Who is the Head of Operations at Use Pen?", "Arun Kumar"),
    ("In which year was Use Pen Ltd. founded?", "2015"),
    ("Where is Use Pen's headquarters?", "Chennai"),
    ("How many employees does Use Pen have?", "120"),
    ("Where is Use Pen's manufacturing plant?", "Coimbatore"),
    ("How long is the probation period?", "6"),
    ("What is the notice period after confirmation?", "60"),
    ("What is the notice period during probation?", "30"),
    ("How many days of paid leave do employees get?", "18"),
    ("How many sick leave days are there per year?", "10"),
    ("How many days a week can confirmed employees work from home?", "2"),
    ("What does a GelFlow pen cost?", "25"),
    ("What discount do orders above 500 pens get?", "12"),
    ("Within how many days can damaged products be returned?", "15"),
    ("How long does a refund take?", "7"),
    ("Above what order value is shipping free?", "1000"),
    # Not in the documents: the right behaviour is to say so.
    ("What is Use Pen's annual revenue?", NO_ANSWER),
    ("Does Use Pen offer health insurance?", NO_ANSWER),
    ("Who founded Use Pen Ltd.?", NO_ANSWER),
]

def is_correct(answer: str, expected: str) -> bool:
    """Case-insensitive match. A number must not be part of a longer number."""
    pattern = re.escape(expected.lower())
    if expected.isdigit():
        pattern = rf"(?<!\d){pattern}(?!\d)"
    return re.search(pattern, answer.lower().replace(",", "")) is not None


if __name__ == "__main__":
    app = build_app()
    passed, start = 0, time.time()
    for question, expected in CASES:
        answer = answer_question(app, question)["answer"]
        ok = is_correct(answer, expected)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {question}  ->  {answer}")
    print(f"\n{passed}/{len(CASES)} passed, {(time.time() - start) / len(CASES):.1f}s per question")
