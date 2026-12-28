"""The two text prefixes that tell an embedding model what a text is for.

EmbeddingGemma picks its retrieval behaviour from a text prefix rather than a
task id, so the two sides of retrieval must not share one. Formats are from the
published model card; the source repo is gated, so they could not be checked
against its sentence-transformers config. Gemini Embedding 2 takes the task from
a prefix of the same form, so both models use these two.

This module imports nothing, so the Gemini embedder can use the prefixes without
loading the local model's runtime.
"""

QUERY_PROMPT = "task: search result | query: {}"
DOCUMENT_PROMPT = "title: none | text: {}"
