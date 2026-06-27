-- raw.songs
CREATE TABLE raw.songs (
    id                SERIAL PRIMARY KEY,
    song_name         VARCHAR,
    publish_time      TIMESTAMPTZ,
    singer            VARCHAR[],
    composer          VARCHAR[],
    arranger          VARCHAR[],
    lyricist          VARCHAR[],
    producer          VARCHAR[],
    description_text  TEXT,
    lyric             TEXT,
    image_url         VARCHAR,
    youtube_id        VARCHAR,
    article_id_903    INTEGER UNIQUE,
    song_id_903       INTEGER UNIQUE,
    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    batch_id            -- assigned one for each pipeline run
);

-- one row per chart issue / week
CREATE TABLE raw.chinese_chart_issue (
    id                    SERIAL PRIMARY KEY,
    article_id            INTEGER UNIQUE,
    weekly_id             INTEGER UNIQUE, -- to be transformed to year and weekly_issue_number later
    title                 TEXT NOT NULL,
    publish_time          TIMESTAMPTZ, -- schedule_ts
    last_update_datetime  TIMESTAMPTZ,
    ingested_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- one row per song in that issue
CREATE TABLE raw.chinese_chart_item (
    id                SERIAL PRIMARY KEY,
    issue_id          INTEGER NOT NULL REFERENCES raw.chinese_chart_issue(id),
    rank              INTEGER NOT NULL,
    last_week_rank    INTEGER,
    song_id           INTEGER REFERENCES raw.songs(id),
    song_name         VARCHAR,  -- can be deleted 
    audio_url         TEXT,
    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);