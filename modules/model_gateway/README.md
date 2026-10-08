# Model Gateway

`model_gateway` is a small, application-independent Python package for asking a
model provider for a response that validates against a Pydantic model.

It was selectively adapted from the provider and retry layers in
`/Users/sunnywong/sandbox_try`. It intentionally does **not** include the agent
loop, tool registry, chat history, memory, middleware, scheduler, browser,
sandbox, tracing, or sub-agent code from that project.

## What it contains

- A provider-neutral `StructuredProvider` protocol.
- Typed `StructuredResponse` and token `Usage` models.
- A lazy-loading Gemini adapter.
- Provider-independent error classification.
- Bounded retry and ordered provider fallback through `ModelGateway`.

The package has no imports from `pop_can` or `sandbox_try`. Applications own
configuration, logging setup, tracing, prompts, and domain response models.

## Install

From this directory:

```bash
python -m pip install -e '.[gemini]'
```

For development:

```bash
python -m pip install -e '.[gemini,test]'
pytest
```

The Gemini dependency is optional so the base package and its fake providers
can be used without a vendor SDK.

## Use

```python
from pydantic import BaseModel, Field

from model_gateway import GeminiProvider, ModelGateway, ProviderChoice


class SongScore(BaseModel):
    theme: float = Field(ge=0, le=1)
    reason: str


gateway = ModelGateway(
    [
        ProviderChoice(
            name="gemini",
            provider=GeminiProvider(model="gemini-2.5-flash"),
            max_attempts=2,
        )
    ]
)

response = gateway.generate(
    prompt="Score this candidate against the supplied playlist theme.",
    system="Return evidence-based scores only.",
    response_model=SongScore,
)

print(response.output.theme)
print(response.usage)
```

For tests, implement `StructuredProvider` with a small fake and inject it in a
`ProviderChoice`; no network or provider SDK is required.

## Error behavior

- Transient failures retry the same provider up to `max_attempts`.
- Unavailable providers immediately fall through to the next choice.
- Permanent request errors are raised immediately because another provider
  would reject the same broken request.
- Exhausting every choice raises `AllProvidersFailed` with structured failure
  records.

Retries use bounded exponential backoff with equal jitter. Callers can inject a
sleep and jitter function for deterministic tests.

