import os

from pydantic import BaseModel

from model_gateway import GeminiProvider, ModelGateway, ProviderChoice


class SmokeResult(BaseModel):
    status: str
    number: int


provider = GeminiProvider(
    api_key=os.environ["GEMINI_API_KEY"],
    model="gemini-2.5-flash",
)

gateway = ModelGateway(
    [
        ProviderChoice(
            name="gemini",
            provider=provider,
            max_attempts=2,
        )
    ]
)

response = gateway.generate(
    prompt="Return status 'ok' and the number 4.",
    system="Follow the requested structured response exactly.",
    response_model=SmokeResult,
)

print(response.output.model_dump())
print(response.usage)