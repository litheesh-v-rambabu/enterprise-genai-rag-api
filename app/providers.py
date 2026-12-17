"""Provider-agnostic LLM layer.

One interface, several backends, selected by environment variable so the
same service runs against whichever cloud a client standardises on:

- ``local``   (default) offline extractive answerer; no key, no network.
              Used for CI, demos and air-gapped deployments.
- ``openai``  OpenAI chat completions API.
- ``azure``   Azure OpenAI (same wire format, deployment-scoped URL).
- ``gemini``  Google Gemini generateContent API.

AWS Bedrock and Vertex AI follow the same ``generate(prompt) -> str``
contract and slot in as additional classes without touching the API or
retrieval layers.
"""
import json
import os
import urllib.request


class LocalExtractiveProvider:
    """Answers by returning the most relevant retrieved passage.

    Deterministic and offline, which makes the full pipeline testable
    in CI without API keys or spend.
    """

    name = "local"

    def generate(self, prompt: str, hits) -> str:
        if not hits:
            return "I do not have that information in the indexed documents."
        top = hits[0]
        return f"{top.chunk.text.strip()} [{top.chunk.source}]"


class OpenAICompatibleProvider:
    """OpenAI and Azure OpenAI share the chat-completions wire format."""

    def __init__(self, provider: str = "openai"):
        self.name = provider
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if provider == "azure":
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
            deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", self.model)
            version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
            self.url = (
                f"{endpoint}/openai/deployments/{deployment}"
                f"/chat/completions?api-version={version}"
            )
            self.headers = {"api-key": self.api_key}
        else:
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            self.url = f"{base.rstrip('/')}/chat/completions"
            self.headers = {"Authorization": f"Bearer {self.api_key}"}

    def generate(self, prompt: str, hits) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            }
        ).encode()
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
        return payload["choices"][0]["message"]["content"].strip()


class GeminiProvider:
    name = "gemini"

    def __init__(self):
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", "gemini-2.0-flash")
        self.url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    def generate(self, prompt: str, hits) -> str:
        body = json.dumps(
            {"contents": [{"parts": [{"text": prompt}]}]}
        ).encode()
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
        return payload["candidates"][0]["content"]["parts"][0]["text"].strip()


def get_provider(name: str | None = None):
    choice = (name or os.environ.get("LLM_PROVIDER", "local")).lower()
    if choice == "local":
        return LocalExtractiveProvider()
    if choice in ("openai", "azure"):
        return OpenAICompatibleProvider(choice)
    if choice == "gemini":
        return GeminiProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {choice!r} (local|openai|azure|gemini)")
