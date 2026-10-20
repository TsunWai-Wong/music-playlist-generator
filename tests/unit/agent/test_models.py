"""Tests for the model gateway's response types.

``Usage`` and ``StructuredResponse`` are what a provider hands back, so they
must turn into plain data for tracing and logs and survive a round trip through
JSON. ``models.py`` is adapted from the ``sandbox_try`` harness; the last test
keeps that harness, its agent loop and every provider out of its imports.
"""

import ast
import json
import sys
from pathlib import Path

from pydantic import BaseModel

import pop_can.agent.models as models
from pop_can.agent import StructuredResponse, Usage


class Greeting(BaseModel):
    """A response model to wrap in a ``StructuredResponse``."""

    text: str


def make_response() -> StructuredResponse[Greeting]:
    """A response with every field set."""
    return StructuredResponse[Greeting](
        output=Greeting(text="hello"),
        model="model-a",
        usage=Usage(input_tokens=12, output_tokens=3, total_tokens=15),
    )


def imported_roots(path: Path) -> set[str]:
    """The top-level package of every import in a source file.

    Args:
        path: The Python source file to read.

    Returns:
        The root names, with a leading dot for each level of a relative import.
    """
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add("." * node.level + (node.module or "").split(".")[0])
    return roots


def test_a_response_dumps_to_plain_json_data() -> None:
    dumped = make_response().model_dump()

    assert dumped == {
        "output": {"text": "hello"},
        "model": "model-a",
        "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
    }
    assert json.loads(json.dumps(dumped)) == dumped


def test_a_response_dumps_the_same_without_naming_its_type() -> None:
    response = make_response()
    unparametrized: StructuredResponse[Greeting] = StructuredResponse(
        output=response.output, model=response.model, usage=response.usage
    )

    assert unparametrized.model_dump() == response.model_dump()


def test_a_response_survives_a_json_round_trip() -> None:
    response = make_response()

    restored = StructuredResponse[Greeting].model_validate_json(
        response.model_dump_json()
    )

    assert restored == response


def test_unreported_usage_dumps_as_null() -> None:
    response = StructuredResponse[Greeting](
        output=Greeting(text="hello"), model="model-a", usage=None
    )

    assert response.model_dump()["usage"] is None


def test_the_types_import_only_pydantic_and_the_standard_library() -> None:
    unexpected = (
        imported_roots(Path(models.__file__)) - sys.stdlib_module_names - {"pydantic"}
    )

    assert not unexpected
