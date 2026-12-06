import sys

from config import ConfigError, check_setup
from vector_store import initialize_vector_store
from chat import ask_question, collect_sources


def display_sources(documents):

    sources = collect_sources(documents)

    if not sources:
        return

    by_file = {}

    for file, page in sources:
        by_file.setdefault(file, []).append(page)

    text = "; ".join(
        f"{file} (page {', '.join(str(page) for page in pages)})"
        for file, pages in by_file.items()
    )

    print(f"\nSources: {text}")


def main():

    try:
        check_setup()
        vector_store = initialize_vector_store()
    except ConfigError as error:
        print(f"\nSetup error: {error}")
        sys.exit(1)

    print("\nDocument Q&A Ready!")
    print("Type 'exit' or 'quit' to stop.")

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:

            print("\nGoodbye!")

            break

        answer, documents = ask_question(
            vector_store,
            question
        )

        print(f"\nAssistant: {answer}")

        display_sources(documents)


if __name__ == "__main__":
    main()
