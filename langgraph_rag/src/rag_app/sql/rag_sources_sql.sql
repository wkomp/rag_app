/*
Rag application Sql schema
Author: William Komp
Date:   2/7/2026
*/



DROP TABLE IF EXISTS sources
;

CREATE TABLE sources (
    uri TEXT PRIMARY KEY,               -- canonical identifier (url, file://, s3://, gdrive://)
    source_type TEXT NOT NULL,           -- web | local | s3 | gdrive | api
    title TEXT,                          -- human-readable title (if known)
    content_hash TEXT,                  -- hash of normalized full text
    last_ingested_at TEXT,              -- ISO-8601 timestamp
    status TEXT NOT NULL,               -- pending | ingested | failed | skipped
    error TEXT                          -- error message if failed
    mime_type TEXT,
    byte_size INTEGER,
    refresh_interval_hours INTEGER
)
;

drop INDEX IF EXISTS idx_sources_status
;

CREATE INDEX idx_sources_status
    ON sources(status)
;

-- chunk data table
drop TABLE if exists chunks
;

CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,           -- stable hash (uri + content_hash + chunk_index)
    uri TEXT NOT NULL,                   -- foreign key to sources.uri
    chunk_index INTEGER NOT NULL,         -- 0-based index within document
    content_hash TEXT NOT NULL,           -- same hash as source at time of ingestion
    FOREIGN KEY (uri) REFERENCES sources(uri)
        ON DELETE CASCADE
)
;

drop INDEX IF EXISTS idx_chunks_uri
;

CREATE INDEX idx_chunks_uri
    ON chunks(uri)
;

