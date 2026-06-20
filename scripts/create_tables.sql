-- raw.songs

CREATE TABLE raw.songs (
    id                SERIAL PRIMARY KEY,
    song_name         VARCHAR,
    publish_time      TIMESTAMP WITH TIME ZONE,
    singer            VARCHAR[],
    composer          VARCHAR[],
    arranger          VARCHAR[],
    lyricist          VARCHAR[],
    producer          VARCHAR[],
    description_text  TEXT,
    lyric             TEXT,
    image_url         VARCHAR,
    youtube_id        VARCHAR,
    article_id_903    INTEGER,
    song_id_903       INTEGER
);

CREATE TABLE raw.canto_chart (
    title                VARCHAR,
    chart_article_id     INTEGER,
    publish_time         TIMESTAMP,
    rank                 INTEGER,
    last_week_rank       INTEGER,
    song_name            VARCHAR,
    song_id_903          INTEGER,
    song_article_id_903  INTEGER,
    audio_url            VARCHAR
);