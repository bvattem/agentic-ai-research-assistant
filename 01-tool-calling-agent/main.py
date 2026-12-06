import sys

from config import ConfigError, check_setup

try:
    check_setup()
    from agent import run_agent
except ConfigError as error:
    print(f"\nSetup error: {error}")
    sys.exit(1)

print("=" * 50)
print("AI Assistant Started")
print("Type 'exit' or 'quit' to quit.")
print("=" * 50)

while True:

    question = input("\nYou: ")

    if question.lower() == "exit" or question.lower() == "quit":
        print("\nExiting AI Assistant. Goodbye!")
        break

    answer = run_agent(question)

    print("\nAssistant: ")

    print(answer)