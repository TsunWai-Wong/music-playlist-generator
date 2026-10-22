# Candidate pool: a worked example

How the results of the retrieval queries are merged into one bounded
candidate pool (PL-019, PL-020 and RP-03 to RP-05 of
`REQUEST_PLANNING_STAGE_SCOPE.md`). The code is `retrieval_queries`,
`build_candidate_pool` and `merge_query_results` in
`pop_can/playlist/retrieval.py`, and `build_fallback_plan` (the deterministic
queries) in `pop_can/playlist/planning.py`. The songs below are fictional and every number
is checked by `tests/unit/playlist/test_candidate_pool.py`.

The request is the example from `PROJECT_SCOPE.md`: theme "starting over",
moods "hopeful" and "slightly melancholic", scenario "late-night driving",
preferred artists Coldplay and Radiohead. `rrf_k` is 60. The pool cap is 5 here
so that it is easy to see; see [Settings](#settings) to set it.

The example uses three queries, `q1` to `q3`, named by their position in the
plan. The plan can come from the rewriter or, as here, from the deterministic
fallback, which also makes a fourth query, the theme with the moods and the
scenario. No query has a category or a weight: they all count the same.

## 1. The three searches

`HybridSearch.search` runs once per planned query. Each query already fuses its
own full-text and semantic rankings, so each result carries that query's ranks
and its `fused_score`, the sum of `1 / (60 + rank)`.

| Query | Results, best first (text rank, semantic rank → fused) |
|---|---|
| **q1**: "starting over" | 101 (t1, s2 → 0.0325), 102 (t2, s1 → 0.0325), 103 (t3 → 0.0159), 104 (s3 → 0.0159) |
| **q2**: "starting over hopeful slightly melancholic" | 102 (t1, s1 → 0.0328), 105 (t2, s2 → 0.0323), 101 (t3 → 0.0159) |
| **q3**: "starting over late-night driving" | 106 (t1, s2 → 0.0325), 105 (s1 → 0.0164), 102 (t2 → 0.0161) |

Each search is also given the preferred artists, both boosts, and the artists to
avoid (none here). The boost is already inside the scores above.

## 2. Merge by song id

There are six distinct songs across ten results. A song keeps one hit per query
that found it, and its `pool_score` is the sum of those hits' fused scores.

| Song | Found by | Per-query fused | `pool_score` | `signals` copied from |
|---|---|---|---|---|
| 102 | q1, q2, q3 | 0.0325 + 0.0328 + 0.0161 | **0.0814** | q2 hit (0.0328 is the highest) |
| 105 | q2, q3 | 0.0323 + 0.0164 | **0.0487** | q2 hit |
| 101 | q1, q2 | 0.0325 + 0.0159 | **0.0484** | q1 hit |
| 106 | q3 only | 0.0325 | **0.0325** | q3 hit |
| 103 | q1 only | 0.0159 | **0.0159** | q1 hit |
| 104 | q1 only | 0.0159 | **0.0159** | q1 hit |

When two hits have the same fused score, the one from the earlier query
supplies the `signals`.

## 3. Fill the pool of 5

The front of the pool belongs to the queries, so that a query whose scores are
weaker than the others' still has songs in it. Each query may claim its best
`candidate_pool_max // number of queries` results, at least 1: here
`5 // 3 = 1`. The claims are taken in turns, the best result of each query in
plan order, and a song an earlier query claimed is not claimed again. Whatever
places are left are filled with the other songs by `pool_score`, best first,
with equal scores ordered by song id.

- **Turn 1:** q1 claims 101, q2 claims 102, q3 claims 106. Three places are
  taken, so two are left.
- **Fill:** of the other songs, 105 has the highest `pool_score` (0.0487) and
  103 and 104 tie at 0.0159, so the lower song id (103) takes the last place and
  104 is dropped. The order never depends on which query ran first.

The pool is 101, 102, 106, 105, 103.

- 102 has by far the highest `pool_score` (0.0814, three queries found it), yet
  it comes second: 101 was q1's best result. The pool score decides who fills
  the places left over, not who is first.
- 106 was found only by q3, yet it is in the front of the pool, because it was
  q3's best result.
- With a pool of 6 the share is `6 // 3 = 2`. Turn 2 adds only 105, q2's second
  result: q1's second result (102) was claimed in turn 1, and q3's second result
  is 105 again. The fill adds 103 and 104, and the pool is 101, 102, 106, 105,
  103, 104.

The pool is never padded. If fewer songs than the cap were found, fewer are
returned.

## 4. What the next stage sees for song 102

```text
song:        102
pool_score:  0.0814
signals:     text_rank 1, semantic_rank 1, fused 0.0328        (the mood hit's)
hits:        q1 → text 2, semantic 1, fused 0.0325
             q2 → text 1, semantic 1, fused 0.0328
             q3 → text 2,             fused 0.0161
passages:    p1 "begin again tonight"       (q1's first)
             p2 "a small light ahead"       (q2's first)
             p3 "empty road at midnight"    (q3's first)
```

Nothing about how the song was found is lost: a later step can see that it was a
top-2 song for all three queries.

## 5. Passages

Each search numbered its own passages `p1`, `p2`, so a plain merge would repeat
ids, which `SongCandidate` rejects. The merge:

1. Takes the first passage from each hit in query order: "begin again tonight",
   "a small light ahead" and "empty road at midnight". That fills the limit of
   three.
2. Numbers them `p1` to `p3` again.
3. Skips any text that was already taken, so a second hit with the same passage
   does not use up a place.

Because it takes one passage from each query first, the evidence of q2 and
q3 is not crowded out by q1's passages.

One limit: if q2's first passage repeats q1's, it is skipped and q2 gets nothing
until the second round. With a limit of three, a passage only q2 found can still
be cut.

## Settings

All of these are in `config.toml`. Any of them can also be set with the
environment variable of the same name in upper case, for example
`CANDIDATE_POOL_MAX=5`.

| Setting | What it does here |
|---|---|
| `candidate_pool_max` | The cap (5 in the example, 100 in `config.toml`). Each search also fetches this many songs, so one query alone could fill the pool. It also sets each query's share of the front of the pool: this number divided by the number of queries, rounded down, at least 1. |
| `candidate_pool_min` | A pool smaller than this counts as thin. It is not enforced when building the pool; the caller compares `len(pool)` with it. It may not exceed `candidate_pool_max`, so lower both to try a small pool. |
| `query_plan_max_count` | Most queries in a plan (6 in `config.toml`). The deterministic builder makes at most 4 (theme, theme + mood, theme + scenario, theme + mood + scenario; the example uses 3). |
| `passage_max_count`, `passage_max_length` | Passages kept per song, and their length. |
| `preferred_artist_boost`, `semantic_preferred_artist_boost` | How strongly each search lifts the preferred artists. |
| `rrf_k` | The fusion constant inside each query's `fused_score`. |
