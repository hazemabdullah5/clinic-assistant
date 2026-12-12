"""
Swappable LLM. Pick the provider in your .env file:

    LLM_PROVIDER=gemini      (default, uses GOOGLE_API_KEY)
    LLM_PROVIDER=azure       (Azure OpenAI, set the AZURE_OPENAI_* variables)
    LLM_PROVIDER=openai      (uses OPENAI_API_KEY, set LLM_MODEL)
    LLM_PROVIDER=anthropic   (uses ANTHROPIC_API_KEY, set LLM_MODEL)

The rest of the code never knows which provider is used. That is the point:
a client can require Azure, a local model or another vendor and only this file changes.
"""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"


def get_model():
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "gemini":
        return init_chat_model(
            model or DEFAULT_GEMINI_MODEL, model_provider="google_genai", temperature=0
        )

    if provider == "azure":
        # Needs: pip install langchain-openai
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            temperature=0,
        )

    if provider in ("openai", "anthropic"):
        if not model:
            raise ValueError(f"Set LLM_MODEL in .env when LLM_PROVIDER={provider}")
        return init_chat_model(model, model_provider=provider, temperature=0)

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def describe_model() -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "azure":
        return f"azure / {os.getenv('AZURE_OPENAI_DEPLOYMENT')}"
    return f"{provider} / {os.getenv('LLM_MODEL') or DEFAULT_GEMINI_MODEL}"
