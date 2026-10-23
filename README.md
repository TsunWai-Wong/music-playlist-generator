## Start the API server

Start the services, then the server (port 8000 is the local decider's, so use another):

```bash
docker compose up -d db elasticsearch
uv run uvicorn pop_can.api.app:create_default_app --factory --port 8100
```

Open http://127.0.0.1:8100/docs to try `POST /api/playlists` and `GET /api/playlists/{job_id}`.
Check the services first with `uv run python -m scripts.check_services`.

## Evaluate search and draw the graph

One command runs the evaluation and saves the chart:

```bash
uv run python -m pop_can.evals.charts search \
    --ground-truth pop_can/evals/data/ground_truth.jsonl --k 5 10 20 30 \
    --rrf-k 10 20 60 --vector-weight 1 2
```

It prints the scores and writes `search_<time>.json` and `search_<time>.png` to `pop_can/evals/results/`.
To redraw a saved run: `uv run python -m pop_can.evals.charts plot --results pop_can/evals/results/search_<time>.json`.
