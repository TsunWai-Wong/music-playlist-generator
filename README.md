# Pop Music Playlist Generator

A search workflow that builds Cantonese playlists from a theme, a mood and a scenario, using the meaning of the lyrics.

## Features

- **Search by meaning:** combines full-text search and vector search over the lyrics.
- **Scored songs:** a decider model rates how well each song fits the theme, mood and scenario.
- **Variety setting:** 5 levels, from "Familiar" to "Surprise me".
- **Artist and topic rules:** prefer some artists, and avoid others.
- **Checked playlists:** code checks each playlist, and tries once more if too few songs match.
- **Measured quality:** 500 test requests for the search, and 150 test pairs for the scoring.

## Quick start

You need [uv](https://docs.astral.sh/uv/), Docker and a [Gemini API key](https://aistudio.google.com/apikey). The local decider below needs a Mac with Apple silicon. A hosted one gives [much better results](#song-scoring), and `.env.example` shows how to set it up.

1. Copy the settings file.

   ```bash
   cp .env.example .env
   ```

2. Set these values in `.env`.

   ```bash
   DATABASE_URL=postgresql://sunnywong:postgres@localhost:5433/cantopop
   GEMINI_API_KEY=<your key>
   EMBEDDING_MODEL=gemini-embedding-2
   ```

3. Start the databases, then fetch the songs and prepare them for search.

   ```bash
   docker compose up -d db elasticsearch
   uv run python etl.py init    # create the tables
   uv run python etl.py         # fetch and clean the songs
   uv run python etl.py embed   # make the song vectors
   uv run python -c "from pop_can.db.database import Database; from pop_can.search.text_search import TextSearch; TextSearch().build_index(Database())"
   ```

4. Start the decider in a second terminal.

   ```bash
   uv run strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mlx
   ```

5. Check the services, then start the API.

   ```bash
   uv run python -m scripts.check_services
   uv run uvicorn pop_can.api.app:create_default_app --factory --port 8100
   ```

6. Open http://127.0.0.1:8100/docs to try it.

## Make a playlist

A playlist takes a while, so the API gives you a job to check.

```bash
curl -X POST http://127.0.0.1:8100/api/playlists \
  -H 'Content-Type: application/json' \
  -d '{"theme": "放下過去重新開始", "mood": "希望,平靜", "scenario": "深夜", "song_count": 5, "variability": 3}'

curl http://127.0.0.1:8100/api/playlists/<job_id>
```

| Field | Required | Meaning |
|---|---|---|
| `theme` | yes | What the songs are about |
| `song_count` | yes | 1 to 50 |
| `mood` | no | One or more moods |
| `scenario` | no | When you listen, e.g. late-night driving |
| `preferred_artists`, `avoid_artists` | no | Artists to favour or leave out |
| `avoid_terms` | no | Words, themes or genres to avoid |
| `variability` | no | 1 ("Familiar") to 5 ("Surprise me") |

## How it works

```mermaid
flowchart LR
    R[Request] --> P[Plan<br>check and write searches]
    P --> S[Retrieve<br>text + vector search]
    S --> E[Evaluate<br>score each song]
    E --> C[Compose<br>rank and pick]
    C --> V{Validate}
    V -- too few songs, once --> E
    V -- ok --> L[Playlist]
```

It is a fixed workflow, not an agent. The reasons are in [docs/adr/0001](docs/adr/0001-playlist-workflow-and-harness-reuse.md).

## Evaluation

### Search

Each of the 500 test requests was written from one song, and that song is the only right answer.

| Search | Right song in top 15 | Right song in top 30 | MRR@10 |
|---|---|---|---|
| Start: EmbeddingGemma 300M | 56.4% | 65.4% | 0.275 |
| Now: Gemini embeddings and tuned ranking | 74.6% | 83.0% | 0.368 |

The ranking was tuned on the same requests, so the real gain may be a little smaller.

Run the evaluation and draw the chart:

```bash
uv run python -m pop_can.evals.charts search \
    --ground-truth pop_can/evals/data/ground_truth.jsonl --k 5 10 15 30
```

### Embedding models

The same 500 requests, searching 500 songs by meaning only.

| Model | Right song in top 5 | In top 15 | In top 30 |
|---|---|---|---|
| EmbeddingGemma 300M | 59.8% | 73.6% | 81.8% |
| OpenAI text-embedding-3-large | 62.8% | 77.2% | 84.2% |
| **Gemini Embedding 2** (used here) | 74.4% | 85.8% | 90.8% |

### Song scoring

The decider judged 150 pairs of a request and a song. A third were good fits, a third were almost right, and a third were clearly wrong.

| Decider | Accepted songs that fit (precision) | Good songs it accepted (recall) | F1 |
|---|---|---|---|
| Strands 2B, on a Mac | 57% | 42% | 0.48 |
| Clef, on Cloudflare | 79% | 98% | 0.87 |

The pairs were written by a model. A person has not checked them yet.

## Project structure

- `pop_can/etl`: fetches songs and charts, and cleans them.
- `pop_can/search`: text, vector and hybrid search.
- `pop_can/playlist`: the workflow and its stages.
- `pop_can/agent`: the clients for the decider and Gemini.
- `pop_can/api`: the playlist API.
- `pop_can/evals`: test requests, evaluation and charts.
- `config.toml`: limits, weights and defaults, with the reason for each.

## Technical details

### Two searches, one list

- **Problem:** Word search misses songs that say the same thing in other words. Lyrics do this all the time.
- **Solution:** A second search compares meaning. Reciprocal Rank Fusion (RRF) then merges the two lists. A song near the top of a list gets more points.
- **Good to know:** Meaning search counts 1.5 times as much, because it is more accurate here. Chinese has no spaces, so word search uses pairs of characters.

### Songs that show up everywhere

- **Problem:** Some songs are close to many others. They show up for requests they do not fit.
- **Solution:** Each song gets a "hub" score. It is the average similarity to its 10 nearest songs. The search takes part of it off the song's score.
- **Result:** The right song is in the top 15 for 74.6% of requests. Without this step, it is 72.0%.

### Scoring each song

- **Problem:** A song can be close in meaning and still be a bad fit.
- **Solution:** A decider model reads the best candidates, at least 30 for each request. It scores the theme, mood and scenario of each one.
- **Good to know:** The model only gives scores. Code decides what counts as a match, so the limits are easy to change.

### Adding variety

- **Problem:** Accurate results can all sound the same.
- **Solution:** With more variety, the mood counts more and the theme counts less. The search also adds songs that are close to the best results.
- **Good to know:** One artist can fill at most 30% of a playlist.

### When too few songs fit

- **Problem:** A rare request may not have enough matches.
- **Solution:** The workflow tries once more with a lower standard. If that fails too, you get a clear error, not a short playlist.

## Checks

```bash
make check
```
