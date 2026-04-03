# retriever.py

import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

import psycopg
from psycopg.rows import dict_row
import ollama

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


# ─────────────────────────────────────────
# DB
# ─────────────────────────────────────────

def get_conn():
    return psycopg.connect(DB_URL)


# ─────────────────────────────────────────
# EMBEDDING
# ─────────────────────────────────────────

def embed(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


# ─────────────────────────────────────────
# SEARCH (with deduplication)
# ─────────────────────────────────────────

def search_similar(
    query: str,
    ticker: str | None = None,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
    limit: int = 5,
) -> list[dict]:

    vector = embed(query)
    vector_str = "[" + ",".join(str(x) for x in vector) + "]"

    conditions = []
    where_params = []

    if ticker:
        conditions.append("ticker = %s")
        where_params.append(ticker)

    if from_date:
        conditions.append("timestamp >= %s")
        where_params.append(from_date)

    if to_date:
        conditions.append("timestamp <= %s")
        where_params.append(to_date)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    # Wrap DISTINCT ON in a subquery so we can ORDER BY score and LIMIT correctly.
    # Inner query: deduplicates by content, keeping the row with lowest distance
    #              (most similar) per unique content value.
    # Outer query: sorts the deduplicated rows by score descending and applies LIMIT.
    sql = f"""
        SELECT content, ticker, timestamp, source, score
        FROM (
            SELECT DISTINCT ON (content)
                content,
                ticker,
                timestamp,
                source,
                1 - (embedding <=> %s::vector) AS score
            FROM research
            {where}
            ORDER BY content, embedding <=> %s::vector
        ) deduped
        ORDER BY score DESC
        LIMIT %s
    """

    # Params: inner SELECT vector, WHERE filters, inner ORDER BY vector, outer LIMIT
    params = [vector_str] + where_params + [vector_str, limit]

    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


# ─────────────────────────────────────────
# PRICE HISTORY
# ─────────────────────────────────────────

def get_price_history(
    ticker: str,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
) -> list[dict]:

    conditions = ["ticker = %s"]
    params = [ticker]

    if from_date:
        conditions.append("date >= %s")
        params.append(from_date.date())

    if to_date:
        conditions.append("date <= %s")
        params.append(to_date.date())

    sql = f"""
        SELECT date, open, high, low, close, volume, pct_change, is_significant
        FROM price_events
        WHERE {" AND ".join(conditions)}
        ORDER BY date DESC
    """

    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


# ─────────────────────────────────────────
# EVENT ATTRIBUTION
# ─────────────────────────────────────────

def attribute_event(ticker: str, date: datetime) -> dict:

    rows = get_price_history(
        ticker,
        from_date=date - timedelta(days=1),
        to_date=date + timedelta(days=1),
    )

    price_row = next((r for r in rows if r["date"] == date.date()), None)

    if not price_row:
        return {"error": f"No price data for {ticker} on {date.date()}"}

    pct = price_row["pct_change"]
    direction = "rose" if pct > 0 else "fell"

    query = f"why did {ticker} stock {direction} {abs(pct):.1f}% on {date.date()}"

    news_chunks = search_similar(
        query=query,
        ticker=ticker,
        from_date=date - timedelta(hours=24),
        to_date=date + timedelta(hours=24),
        limit=5,
    )

    news_text = "\n\n".join(
        f"[{i+1}] (score: {c['score']:.2f}, {c['timestamp']})\n{c['content']}"
        for i, c in enumerate(news_chunks)
    ) or "No news found."

    return {
        "price_row": price_row,
        "news_chunks": news_chunks,
        "context": f"Price: {direction} {abs(pct):.2f}%\n\nRelated news:\n{news_text}",
    }