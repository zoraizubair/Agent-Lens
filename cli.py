"""Command-line interface for Agent Lens."""

import sys
from agent import AgentLens


def print_banner(provider: str, model: str):
    """Print the application banner."""
    print("\n" + "=" * 50)
    print("       AGENT LENS - CLI AI Assistant")
    print("=" * 50)
    print(f"Provider: {provider} | Model: {model}")
    print("-" * 50)
    print("Commands:")
    print("  /help     - Show this help message")
    print("  /clear    - Clear conversation history")
    print("  /history  - Show conversation history")
    print("  /provider - Switch provider (ollama/openai)")
    print("  /model    - Switch model (e.g., /model llama3.2)")
    print("  /quit     - Exit the application")
    print("-" * 50)


def main():
    """Main CLI entry point."""
    # Initialize with Ollama as default
    provider = "ollama"
    model = "qwen3.5:cloud"

    # Check for command-line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] in ["--provider", "-p"] and len(sys.argv) > 2:
            provider = sys.argv[2]
        elif sys.argv[1] in ["--model", "-m"] and len(sys.argv) > 2:
            model = sys.argv[2]
        elif sys.argv[1] in ["--help", "-h"]:
            print("Usage: python main.py [OPTIONS]")
            print("\nOptions:")
            print("  -p, --provider PROVIDER  Set provider (ollama/openai)")
            print("  -m, --model MODEL        Set model name")
            print("  -h, --help              Show this help message")
            print("\nExamples:")
            print("  python main.py")
            print("  python main.py -p ollama -m llama3.2")
            print("  python main.py -p openai -m gpt-4o-mini")
            sys.exit(0)

    try:
        agent = AgentLens(provider=provider, model=model)
    except ValueError as e:
        print(f"Error: {e}")
        print("\nFor OpenAI, set your API key:")
        print("  export OPENAI_API_KEY='your-key-here'  # Linux/Mac")
        print("  set OPENAI_API_KEY=your-key-here       # Windows CMD")
        print("  $env:OPENAI_API_KEY='your-key-here'    # Windows PowerShell")
        sys.exit(1)

    print_banner(agent.provider, agent.model)
    print("\nType /help for available commands.\n")
    print("Type /help for available commands.\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                command = user_input.lower().split()[0]
                args = user_input.split()[1:] if len(user_input.split()) > 1 else []

                if command == "/help":
                    print_banner(agent.provider, agent.model)
                elif command == "/clear":
                    agent.clear_history()
                    print("Conversation history cleared.")
                elif command == "/history":
                    history = agent.get_history()
                    if not history:
                        print("No conversation history.")
                    else:
                        print("\n--- Conversation History ---")
                        for msg in history:
                            print(f"[{msg['role']}]: {msg['content']}")
                        print("--- End of History ---\n")
                elif command == "/provider":
                    if not args:
                        print(f"Current provider: {agent.provider}")
                        print("Usage: /provider <ollama|openai>")
                    else:
                        new_provider = args[0].lower()
                        if new_provider not in ["ollama", "openai"]:
                            print("Invalid provider. Use 'ollama' or 'openai'.")
                        else:
                            try:
                                agent.switch_provider(new_provider)
                                print(f"Switched to provider: {new_provider} (Model: {agent.model})")
                            except ValueError as e:
                                print(f"Error: {e}")
                elif command == "/model":
                    if not args:
                        print(f"Current model: {agent.model}")
                        print("Usage: /model <model-name>")
                    else:
                        new_model = args[0]
                        agent.switch_model(new_model)
                        print(f"Switched to model: {new_model}")
                elif command in ["/quit", "/exit", "/q"]:
                    print("Goodbye!")
                    break
                else:
                    print(f"Unknown command: {command}. Type /help for available commands.")
            else:
                # Regular chat message
                print("Assistant: ", end="", flush=True)
                response = agent.chat(user_input)
                print(response)
                print()

        except KeyboardInterrupt:
            print("\n\nInterrupted. Type /quit to exit or continue chatting.")
        except EOFError:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
