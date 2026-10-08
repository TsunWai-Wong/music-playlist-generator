from pydantic import BaseModel

from model_gateway import StructuredResponse, Usage


class Result(BaseModel):
    """Small response model used to verify generic serialization."""

    value: int


def test_structured_response_excludes_raw_provider_object() -> None:
    """Provider SDK objects must not leak into serialized application data."""
    response = StructuredResponse[Result](
        output=Result(value=3),
        model="example-model",
        usage=Usage(input_tokens=4, output_tokens=2, total_tokens=6),
        raw=object(),
    )

    assert response.output.value == 3
    assert response.model_dump() == {
        "output": {"value": 3},
        "model": "example-model",
        "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
    }
