"""Ask the Clinical Knowledge Assistant a question from the command line.

Usage: python main.py "Does patient P00002 have any medication interactions?"
"""

import sys

from src.agent.pipeline import answer_question


def main():
    if len(sys.argv) < 2:
        print('Usage: python main.py "<question>"')
        sys.exit(1)

    question = sys.argv[1]
    result = answer_question(question)

    print(f"Routed to: {result.routing.sources} ({result.routing.reasoning})")
    if result.reformulated_query:
        print(f"Reformulated query for retrieval: {result.reformulated_query}")
    print(f"\nAnswer:\n{result.synthesis.answer}\n")
    print(f"Latency: {result.latency_seconds:.2f}s")


if __name__ == "__main__":
    main()
