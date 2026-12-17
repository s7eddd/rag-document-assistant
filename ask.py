"""Ask the assistant a question from the command line.

    python ask.py "Who ruled the duchy of Normandy?"
"""
import sys

import yaml

from src.rag.assistant import Guard, RAGAssistant
from src.rag.data import load_squad


def load_assistant():
    cfg = yaml.safe_load(open("config.yaml"))
    passages, _ = load_squad(cfg["data"]["path"], cfg["data"]["url"])
    return RAGAssistant(passages, cfg, guard=Guard.load("reports/guard.json"))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    result = load_assistant().ask(question)
    print(f"\n{result['answer']}\n\nconfidence: {result['confidence']}")
    print("retrieved:", ", ".join(pid for pid, _ in result["sources"]))
