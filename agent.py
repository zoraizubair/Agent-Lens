"""Agent Lens - CLI AI Agent with Ollama and OpenAI integration."""

import os
from typing import Optional

from ollama import chat, ChatResponse
from openai import OpenAI


class AgentLens:
    """CLI AI Agent supporting both Ollama (local) and OpenAI (cloud)."""

    def __init__(self, provider: str = "ollama", model: Optional[str] = None):
        """Initialize the agent with specified provider.

        Args:
            provider: Either 'ollama' or 'openai'
            model: Model name (auto-selected if not provided)
        """
        self.provider = provider.lower()
        self.messages: list[dict] = []

        if self.provider == "ollama":
            self.model = model or "qwen3.5:cloud"
            self._client = None
        elif self.provider == "openai":
            self.model = model or "gpt-4o-mini"
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            self._client = OpenAI(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'ollama' or 'openai'")

    def chat(self, user_message: str) -> str:
        """Send a message and get a response.

        Args:
            user_message: The user's input message

        Returns:
            The AI's response text
        """
        self.messages.append({"role": "user", "content": user_message})

        if self.provider == "ollama":
            response = self._chat_ollama(user_message)
        else:
            response = self._chat_openai(user_message)

        self.messages.append({"role": "assistant", "content": response})
        return response

    def _chat_ollama(self, user_message: str) -> str:
        """Chat using Ollama."""
        try:
            response: ChatResponse = chat(
                model=self.model,
                messages=self.messages
            )
            return response.message.content
        except Exception as e:
            return f"Error connecting to Ollama: {e}. Make sure Ollama is running and '{self.model}' is pulled."

    def _chat_openai(self, user_message: str) -> str:
        """Chat using OpenAI."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=self.messages
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error connecting to OpenAI: {e}"

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.messages = []

    def get_history(self) -> list[dict]:
        """Get conversation history."""
        return self.messages

    def switch_provider(self, provider: str) -> None:
        """Switch between Ollama and OpenAI.

        Args:
            provider: New provider ('ollama' or 'openai')
        """
        self.provider = provider.lower()
        self.clear_history()

    def switch_model(self, model: str) -> None:
        """Switch to a different model.

        Args:
            model: New model name
        """
        self.model = model
        self.clear_history()
