"""LLM provider abstraction.

Provides `build_llm()` which returns either a ChatOllama or ChatGroq instance
based on the `LLM_PROVIDER` environment variable.
"""
from __future__ import annotations

import sys

import config


def build_llm():
    """Build and return the configured LLM instance.

    Returns a LangChain-compatible chat model (ChatOllama or ChatGroq).
    Raises SystemExit with a helpful message on configuration errors.
    """
    provider = config.LLM_PROVIDER.lower().strip()

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            print(
                "ERROR: langchain-ollama is not installed. "
                "Install it with: pip install langchain-ollama",
                file=sys.stderr,
            )
            sys.exit(1)

        if not config.OLLAMA_BASE_URL:
            print("ERROR: OLLAMA_BASE_URL is not set.", file=sys.stderr)
            sys.exit(1)

        return ChatOllama(
            model=config.CHAT_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0,
            num_ctx=4096,
            num_predict=700,
            reasoning=False,
        )

    elif provider == "groq":
        if not config.GROQ_API_KEY:
            print(
                "ERROR: GROQ_API_KEY is not set. "
                "Add it to your .env file or export it as an environment variable.\n"
                "Get a free key at https://console.groq.com/keys",
                file=sys.stderr,
            )
            sys.exit(1)

        try:
            from langchain_groq import ChatGroq
        except ImportError:
            print(
                "ERROR: langchain-groq is not installed. "
                "Install it with: pip install langchain-groq",
                file=sys.stderr,
            )
            sys.exit(1)

        return ChatGroq(
            groq_api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL,
            temperature=0,
            max_tokens=700,
        )

    else:
        print(
            f"ERROR: Unknown LLM_PROVIDER '{provider}'. "
            f"Supported values: 'ollama', 'groq'",
            file=sys.stderr,
        )
        sys.exit(1)
