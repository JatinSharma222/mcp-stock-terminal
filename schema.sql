-- schema.sql

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Stores news articles, analyst notes, report chunks
CREATE TABLE IF NOT EXISTS research (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    ticker      TEXT NOT NULL,
    content     TEXT NOT NULL,
    embedding   VECTOR(768),                    -- nomic-embed-text dimension
    timestamp   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source      TEXT NOT NULL DEFAULT 'yfinance',
    doc_type    TEXT NOT NULL DEFAULT 'news'    -- news | report | note
);

-- Index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS research_embedding_idx
    ON research
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Index for time-window filtering
CREATE INDEX IF NOT EXISTS research_ticker_ts_idx
    ON research (ticker, timestamp DESC);

-- Stores daily OHLCV price data
CREATE TABLE IF NOT EXISTS price_events (
    id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    ticker         TEXT NOT NULL,
    date           DATE NOT NULL,
    open           NUMERIC(12, 4),
    high           NUMERIC(12, 4),
    low            NUMERIC(12, 4),
    close          NUMERIC(12, 4),
    volume         BIGINT,
    pct_change     NUMERIC(8, 4),              -- % change from previous close
    is_significant BOOLEAN GENERATED ALWAYS AS (ABS(pct_change) > 2.0) STORED,
    UNIQUE (ticker, date)
);

CREATE INDEX IF NOT EXISTS price_events_ticker_date_idx
    ON price_events (ticker, date DESC);

CREATE INDEX IF NOT EXISTS price_events_significant_idx
    ON price_events (ticker, date DESC)
    WHERE is_significant = TRUE;