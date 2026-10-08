# AI Playlist Generator — Project Scope

## 1. Project Overview

Build a small AI-powered application that generates personalized playlists based on a user's natural-language or structured preferences.

The application will use an existing song database containing song metadata and lyrics. A retrieval layer will search the database for candidate songs, while an evaluation model such as **Jev** will assess how well each candidate matches the user's requirements.

The initial version will use a **workflow-based architecture rather than a fully autonomous agent**. The system should, however, expose search and evaluation capabilities as well-defined tools so that an autonomous agent can be introduced later.

---

## 2. Goals

### Primary Goals

* Generate playlists that match a user's requested theme and mood.
* Use song lyrics as an important signal for semantic relevance.
* Support optional contextual requirements such as scenario and listening situation.
* Support preferred artists/singers.
* Allow the user to specify the desired number of songs.
* Evaluate candidate songs systematically rather than relying only on LLM generation.
* Produce a coherent playlist rather than simply returning the highest-ranked individual songs.

### Secondary Goals

* Provide an explanation for why songs were selected.
* Make the retrieval and evaluation process observable/debuggable.
* Keep the system modular enough to experiment with different models and ranking strategies.
* Eventually support an autonomous agent that can decide how to search and refine a playlist.

---

# 3. User Experience

## 3.1 Input Form

The frontend will initially provide a form with the following fields.

### Required

**Theme**

Examples:

* Songs about starting over
* Summer romance
* Missing someone
* Freedom
* Growing up

**Number of songs**

Examples:

* 5
* 10
* 20

### Optional

**Mood**

Examples:

* Happy
* Melancholic
* Energetic
* Peaceful
* Romantic
* Nostalgic
* Angry

**Scenario**

Examples:

* Late-night driving
* Studying
* Party
* Working
* Walking alone
* Rainy evening
* Workout

**Preferred artists**

Allow the user to specify one or more artists.

**Avoid**

Optional artists, genres, or themes the user does not want.

**Variability**

Optional preference controlling how much the playlist should stay within familiar preferences versus discovering unexpected songs.

Example:

```text
Familiar ──────────────── Surprise me
```

---

# 4. Example User Request

```text
Theme:
Songs about starting over

Mood:
Hopeful but slightly melancholic

Scenario:
Late-night driving

Number of songs:
12

Preferred artists:
Coldplay, Radiohead

Variability:
Somewhat surprising
```

The system should turn this into a structured playlist-generation request.

---

# 5. High-Level Architecture

The MVP will use a workflow-based architecture.

```text
                        ┌─────────────────┐
                        │    Frontend     │
                        │                 │
                        │ Theme           │
                        │ Mood            │
                        │ Scenario        │
                        │ Artists         │
                        │ # Songs         │
                        └────────┬────────┘
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │ Requirement Parser     │
                    │                        │
                    │ Normalize user request │
                    │ into structured format │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Candidate Retrieval    │
                    │                        │
                    │ DB / semantic search   │
                    │ metadata filtering     │
                    └───────────┬────────────┘
                                │
                                ▼
                       30–100 candidates
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Jev Evaluation         │
                    │                        │
                    │ Theme match            │
                    │ Mood match             │
                    │ Scenario match         │
                    │ Artist preference      │
                    │ Overall relevance      │
                    └───────────┬────────────┘
                                │
                                ▼
                       Scored candidates
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Playlist Composer      │
                    │                        │
                    │ Selection              │
                    │ Diversity              │
                    │ Ordering               │
                    │ Coherence              │
                    └───────────┬────────────┘
                                │
                                ▼
                       Candidate playlist
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Playlist Evaluation    │
                    │                        │
                    │ Overall requirements   │
                    │ Diversity              │
                    │ Coherence              │
                    │ Constraint validation  │
                    └───────────┬────────────┘
                                │
                                ▼
                         Final Playlist
```

---

# 6. Core Components

## 6.1 Frontend

The frontend provides the playlist generation interface.

### Responsibilities

* Collect user requirements.
* Submit playlist-generation request.
* Display generation status.
* Display generated playlist.
* Display song information.
* Optionally display why each song was selected.

### Initial Output

```text
Playlist title

Description

1. Song — Artist
   Why it fits...

2. Song — Artist
   Why it fits...

...

12. Song — Artist
   Why it fits...
```

---

# 7. Requirement Parser

Convert the frontend request into a normalized internal representation.

Example:

```json
{
  "theme": "starting over",
  "mood": ["hopeful", "slightly melancholic"],
  "scenario": "late-night driving",
  "song_count": 12,
  "preferred_artists": ["Coldplay", "Radiohead"],
  "avoid_artists": [],
  "variability": 0.7
}
```

The parser may use an LLM because the user may eventually provide natural-language requests.

Example:

```text
"I want something for a rainy night, kind of sad but comforting,
maybe some Radiohead, around 10 songs."
```

should become structured requirements.

---

# 8. Song Database

The existing database contains information about songs.

At minimum, the system should have access to:

```text
song_id
title
artist
lyrics
```

Potential additional metadata:

```text
album
release_year
genre
language
duration
artist_id
```

If available, additional metadata can significantly improve retrieval and ranking.

---

# 9. Search / Retrieval Layer

The retrieval layer is responsible for finding candidate songs.

The LLM should **not have unrestricted access to the database**.

Instead, expose well-defined search functions/tools.

## Suggested Tools

### `search_songs`

Search songs based on a general query.

```text
search_songs(
    query,
    artists?,
    limit?
)
```

### `search_lyrics`

Search song lyrics for semantic or keyword relevance.

```text
search_lyrics(
    query,
    artists?,
    limit?
)
```

### `get_song`

Retrieve complete information about a specific song.

```text
get_song(song_id)
```

### `get_artist`

Retrieve artist information.

```text
get_artist(artist_id)
```

### `get_similar_songs`

Find songs similar to an existing candidate.

```text
get_similar_songs(
    song_id,
    limit?
)
```

Not all of these need to be implemented for the MVP.

---

# 10. Candidate Retrieval Strategy

The retrieval stage should prioritize **recall** rather than trying to make the final decision.

Example:

```text
User requirements
       ↓
Multiple retrieval queries
       ↓
Candidate pool
       ↓
Deduplicate
       ↓
30–100 candidates
```

Potential retrieval signals:

* Semantic similarity to theme.
* Keyword/lexical similarity.
* Lyrics similarity.
* Artist preference.
* Genre.
* Metadata filters.
* Similarity to already relevant songs.

The system should ideally combine semantic and traditional search rather than relying on only one method.

---

# 11. Candidate Evaluation with Jev

After retrieving candidates, each song should be evaluated against the user's requirements.

Jev should be treated as a **structured evaluator**, rather than as the component responsible for constructing the entire playlist.

For each candidate, evaluate dimensions such as:

```text
Theme relevance
Mood relevance
Scenario relevance
Artist preference
Overall relevance
```

Example conceptual result:

```json
{
  "song_id": "123",
  "match": true,
  "scores": {
    "theme": 0.92,
    "mood": 0.87,
    "scenario": 0.73,
    "artist_preference": 1.0
  },
  "overall": 0.89
}
```

The exact output format will depend on the Jev API/model interface.

---

# 12. Candidate Ranking

After Jev evaluation, candidates can be ranked.

Conceptually:

```text
overall_score =
    theme_score
    + mood_score
    + scenario_score
    + artist_preference_score
    + other signals
```

The exact weighting should be configurable rather than hard-coded permanently.

For example:

```text
Theme:              35%
Mood:               25%
Scenario:           15%
Artist preference:  15%
Other factors:      10%
```

These values are initial hypotheses and should be evaluated experimentally.

---

# 13. Playlist Composition

Selecting the top N songs by score is **not sufficient**.

The final playlist should consider:

### Relevance

Does each song fit the request?

### Diversity

Avoid excessive repetition of:

* Artists
* Albums
* Similar songs
* Musical style

### Coherence

The playlist should feel like a unified listening experience.

### Ordering

Song order may consider:

* Emotional progression.
* Energy progression.
* Opening strength.
* Closing strength.
* Transitions between songs.

The playlist composer can be an LLM initially.

A deterministic optimization/ranking algorithm can be introduced later if needed.

---

# 14. Playlist-Level Evaluation

After composition, evaluate the entire playlist.

Questions can include:

```text
Does the playlist satisfy the original theme?

Does the overall mood match?

Does the playlist fit the requested scenario?

Is the playlist sufficiently diverse?

Are there obvious songs that do not belong?

Are too many songs from the same artist?

Does the playlist contain exactly N songs?

Does the sequence feel coherent?
```

If the playlist fails important constraints, the workflow can revise it.

Example:

```text
Compose playlist
       ↓
Evaluate playlist
       ↓
Pass ──────────────→ Return
       │
       │ Fail
       ▼
Replace/reorder songs
       ↓
Evaluate again
```

Set a maximum number of iterations to prevent runaway costs.

---

# 15. Workflow vs Autonomous Agent

## MVP Decision

Use a **workflow**.

The expected flow is sufficiently structured that a deterministic workflow provides better:

* Reliability
* Debuggability
* Cost control
* Latency
* Reproducibility
* Constraint enforcement

The application should not initially give an autonomous agent unrestricted control over the entire process.

---

# 16. Agent-Ready Architecture

Although the MVP uses a workflow, the underlying components should be designed as tools.

```text
search_songs()
search_lyrics()
get_song()
get_artist()
get_similar_songs()
evaluate_song()
evaluate_playlist()
```

This allows a future autonomous agent to use the same capabilities.

For example:

```text
                     ┌───────────────────┐
                     │ Autonomous Agent  │
                     └─────────┬─────────┘
                               │
             ┌─────────────────┼─────────────────┐
             ↓                 ↓                 ↓
       Search tools       Jev evaluator    Playlist tools
```

This makes it possible to experiment later with:

```text
Workflow:
search → evaluate → compose → validate
```

versus:

```text
Agent:
decide → search → evaluate → search again → compose → validate
```

without rebuilding the underlying database/search infrastructure.

---

# 17. Important Optimization

Do not send the full lyrics of every song to an expensive model if it is unnecessary.

A potential pipeline:

```text
10,000+ songs
      ↓
Fast retrieval
      ↓
100 candidates
      ↓
Cheap filtering/ranking
      ↓
30 candidates
      ↓
Jev evaluation
      ↓
15–20 strong candidates
      ↓
Playlist composition
      ↓
10 final songs
```

When possible, retrieval should also return the **relevant lyric passages** rather than always sending the complete lyrics.

---

# 18. MVP Scope

## In Scope

* Web frontend.
* Playlist generation form.
* Theme input.
* Optional mood.
* Optional scenario.
* Number of songs.
* Preferred artists.
* Song database integration.
* Song/lyric search.
* Candidate retrieval.
* Jev-based candidate evaluation.
* Candidate ranking.
* LLM-based playlist composition.
* Playlist-level validation.
* Generated playlist display.
* Basic explanation for song selection.

## Out of Scope for MVP

* Spotify/Apple Music integration.
* User accounts.
* Persistent personalized user profiles.
* Long-term learning from user behavior.
* Fully autonomous agent.
* Complex social features.
* Collaborative playlists.
* Real-time music playback.
* Advanced recommendation models trained specifically on user behavior.

---

# 19. Example End-to-End Request

### User

```text
Theme:
Songs about leaving the past behind

Mood:
Hopeful, nostalgic

Scenario:
Driving alone at night

Songs:
10

Preferred artists:
Coldplay, The National
```

### Step 1 — Parse

```json
{
  "theme": "leaving the past behind",
  "mood": ["hopeful", "nostalgic"],
  "scenario": "driving alone at night",
  "song_count": 10,
  "preferred_artists": [
    "Coldplay",
    "The National"
  ]
}
```

### Step 2 — Retrieve

Search the database using several queries and retrieve approximately 50 candidates.

### Step 3 — Evaluate

Jev scores each candidate for:

```text
theme
mood
scenario
artist preference
overall relevance
```

### Step 4 — Rank

Reduce candidates to approximately 15–20 strong options.

### Step 5 — Compose

Select 10 songs while considering:

```text
relevance
artist diversity
emotional variety
playlist flow
```

### Step 6 — Validate

Evaluate the complete playlist against the original requirements.

### Step 7 — Return

```text
"Leaving the Past Behind"

A nostalgic but hopeful late-night playlist
about moving forward without completely letting go.

1. ...
2. ...
3. ...
...
10. ...
```

---

# 20. Evaluation and Success Metrics

The MVP should be evaluated using a small manually labeled test set.

For example, create 50–100 user requests and manually judge generated playlists.

Measure:

### Song-level relevance

How many selected songs actually fit the request?

### Playlist-level quality

How good is the playlist as a whole?

### Constraint satisfaction

Does the output respect:

* requested song count?
* preferred artists?
* avoided artists?
* mood?
* scenario?

### Diversity

Are artists and songs sufficiently varied?

### Human preference

Given two generated playlists, which one would a human choose?

### System performance

Track:

* Latency
* Number of searches
* Number of Jev evaluations
* LLM calls
* Token usage
* Cost per playlist
* Retry rate

---

# 21. Development Phases

## Phase 1 — Retrieval

Build and test:

```text
search_songs()
search_lyrics()
get_song()
```

Goal: reliably retrieve relevant candidates.

## Phase 2 — Jev Evaluation

Build the song evaluation layer.

Goal: determine whether Jev scores correlate with human judgments.

## Phase 3 — Playlist Composition

Build the playlist selection and ordering logic.

Goal: generate coherent playlists from evaluated candidates.

## Phase 4 — Playlist Evaluation

Add playlist-level validation and revision.

Goal: improve overall quality.

## Phase 5 — Frontend

Build the user-facing generation interface.

## Phase 6 — Experimentation

Compare:

```text
Workflow
vs.
Agent
```

using the same underlying tools and evaluation dataset.

---

# 22. Future Direction

If the workflow performs well, the next major experiment is an autonomous playlist agent.

The agent could decide:

```text
"What information do I need?"

"What should I search for?"

"Do I have enough candidates?"

"Should I search for similar artists?"

"Should I broaden the theme?"

"Which candidates need deeper evaluation?"

"Does the final playlist satisfy the user?"
```

The key principle is:

> **Build the capabilities first; add autonomy later.**

The search, evaluation, and playlist tools should be useful both inside a deterministic workflow and inside a future autonomous agent.

---

# 23. Recommended MVP Architecture

```text
┌─────────────────────────────────────────────────────┐
│                     FRONTEND                        │
│                                                     │
│ Theme | Mood | Scenario | Artists | Count | etc.   │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│                 PLAYLIST WORKFLOW                   │
│                                                     │
│  1. Parse requirements                              │
│  2. Retrieve candidates                             │
│  3. Evaluate candidates with Jev                    │
│  4. Rank candidates                                 │
│  5. Compose playlist                                │
│  6. Evaluate playlist                               │
│  7. Revise if necessary                             │
│  8. Return final playlist                            │
└──────────────┬──────────────────────┬───────────────┘
               │                      │
               ▼                      ▼
     ┌──────────────────┐    ┌──────────────────┐
     │ Search / DB Layer│    │ AI Evaluation    │
     │                  │    │                  │
     │ Song DB          │    │ Jev              │
     │ Lyrics           │    │ LLM              │
     │ Search           │    │                  │
     └──────────────────┘    └──────────────────┘
```

## Core Design Principle

**Retrieval finds possibilities.
Jev evaluates relevance.
The composer creates the playlist.
The validator checks the result.**

This keeps each component focused and makes the system easier to improve independently.
