# ingest.py

import sys
import os
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv

import time
import pandas as pd
import yfinance as yf
import psycopg
import ollama

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DB_URL      = os.getenv("DATABASE_URL")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Financial metrics to extract from income statements
INCOME_METRICS = [
    "Total Revenue",
    "Gross Profit",
    "Operating Income",
    "EBITDA",
    "Net Income",
    "Basic EPS",
]


# ─────────────────────────────────────────
# DB
# ─────────────────────────────────────────

def get_conn():
    return psycopg.connect(DB_URL)


# ─────────────────────────────────────────
# EMBEDDING
# ─────────────────────────────────────────

def embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def _store_research_chunk(
    cur,
    ticker: str,
    content: str,
    ts: datetime,
    source: str,
    doc_type: str,
):
    """Embed and insert one research chunk, skipping exact duplicates."""
    cur.execute(
        "SELECT 1 FROM research WHERE ticker = %s AND content = %s LIMIT 1",
        (ticker, content),
    )
    if cur.fetchone():
        log.debug(f"Skipping duplicate: {content[:60]}")
        return False

    try:
        vector = embed(content)
    except Exception as e:
        log.error(f"Embedding failed: {e}")
        return False

    cur.execute(
        """
        INSERT INTO research
        (ticker, content, embedding, timestamp, source, doc_type)
        VALUES (%s, %s, %s::vector, %s, %s, %s)
        """,
        (ticker, content, vector, ts, source, doc_type),
    )
    return True


def _get_quarterly_income_stmt(t):
    """Fetch quarterly income statement — compatible with yfinance 0.2.x and 1.x."""
    for attr in ("quarterly_income_stmt", "quarterly_financials"):
        try:
            df = getattr(t, attr, None)
            if df is not None and not df.empty:
                return df
        except Exception:
            continue
    return None


def _get_annual_income_stmt(t):
    """Fetch annual income statement — compatible with yfinance 0.2.x and 1.x."""
    for attr in ("income_stmt", "financials"):
        try:
            df = getattr(t, attr, None)
            if df is not None and not df.empty:
                return df
        except Exception:
            continue
    return None


def _retry(fn, retries=3, delay=5.0):
    """Call fn() up to retries times with exponential backoff."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == retries:
                raise
            log.warning(f"  Attempt {attempt} failed: {e} — retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2



def _fmt_value(val) -> str:
    """Format a financial value: large numbers as M/B, small ones as-is."""
    if pd.isna(val):
        return "N/A"
    try:
        v = float(val)
        if abs(v) >= 1_000_000_000:
            return f"{v / 1_000_000_000:.2f}B"
        if abs(v) >= 1_000_000:
            return f"{v / 1_000_000:.2f}M"
        return f"{v:.2f}"
    except (TypeError, ValueError):
        return str(val)


# ─────────────────────────────────────────
# FINANCIALS INGESTION
# ─────────────────────────────────────────

def _ingest_income_stmt(cur, ticker: str, df: pd.DataFrame, label: str):
    """
    Ingest one income statement DataFrame (quarterly or annual).
    Each column = one reporting period → one chunk in research table.
    """
    if df is None or df.empty:
        return 0

    stored = 0
    for col in df.columns:
        # Determine the period timestamp
        try:
            ts = pd.Timestamp(col).to_pydatetime().replace(tzinfo=timezone.utc)
            period_str = ts.strftime("%Y-%m-%d")
        except Exception:
            period_str = str(col)
            ts = datetime.now(tz=timezone.utc)

        # Collect available metrics for this period
        lines = []
        for metric in INCOME_METRICS:
            if metric in df.index:
                val = df.loc[metric, col]
                lines.append(f"  {metric}: {_fmt_value(val)}")

        if not lines:
            continue

        content = (
            f"{ticker} {label} ({period_str}):\n"
            + "\n".join(lines)
        )

        if _store_research_chunk(cur, ticker, content, ts, "yfinance", "report"):
            stored += 1

    return stored


def ingest_financials(ticker: str, t: yf.Ticker):
    """Fetch and store quarterly + annual income statements."""
    log.info(f"  Ingesting financials for {ticker}")

    with get_conn() as conn:
        with conn.cursor() as cur:
            total = 0

            # Quarterly income statement (try both yfinance attribute names)
            try:
                qdf = _retry(lambda: _get_quarterly_income_stmt(t))
                n = _ingest_income_stmt(cur, ticker, qdf, "Quarterly Income Statement")
                log.info(f"  Quarterly financials: {n} periods stored")
                total += n
            except Exception as e:
                log.warning(f"  Quarterly income stmt failed: {e}")

            time.sleep(1)  # be gentle with Yahoo's rate limiter

            # Annual income statement (try both yfinance attribute names)
            try:
                adf = _retry(lambda: _get_annual_income_stmt(t))
                n = _ingest_income_stmt(cur, ticker, adf, "Annual Income Statement")
                log.info(f"  Annual financials: {n} periods stored")
                total += n
            except Exception as e:
                log.warning(f"  Annual income stmt failed: {e}")

    if total == 0:
        log.warning(f"  No new financial chunks stored for {ticker}")
    return total


# ─────────────────────────────────────────
# MAIN INGESTION
# ─────────────────────────────────────────

def ingest_ticker(ticker: str, period: str = "max"):
    log.info(f"Ingesting {ticker} (period={period})")

    t = yf.Ticker(ticker)

    # ── PRICE DATA ───────────────────────
    hist = _retry(lambda: t.history(period=period))

    if hist.empty:
        log.warning("No price data")
    else:
        hist = hist.reset_index()
        hist["pct_change"] = hist["Close"].pct_change() * 100

        rows = [
            (
                ticker,
                row["Date"].date(),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                int(row["Volume"]),
                float(row["pct_change"]) if str(row["pct_change"]) != "nan" else 0.0,
            )
            for _, row in hist.iterrows()
        ]

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO price_events
                    (ticker, date, open, high, low, close, volume, pct_change)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (ticker, date) DO UPDATE SET
                        open=EXCLUDED.open,
                        high=EXCLUDED.high,
                        low=EXCLUDED.low,
                        close=EXCLUDED.close,
                        volume=EXCLUDED.volume,
                        pct_change=EXCLUDED.pct_change
                    """,
                    rows
                )

        log.info(f"Stored {len(rows)} price rows")

    time.sleep(2)  # pause before next Yahoo request

    # ── QUARTERLY + ANNUAL FINANCIALS ────
    ingest_financials(ticker, t)

    time.sleep(2)  # pause before news fetch

    # ── NEWS ─────────────────────────────
    news = _retry(lambda: t.news) or []

    if not news:
        log.warning("No news found")
        return

    with get_conn() as conn:
        with conn.cursor() as cur:
            stored = 0
            for item in news:
                title   = item.get("title", "").strip()
                summary = item.get("summary", "").strip()

                if not title:
                    continue

                content = f"{title}\n{summary}" if summary else title

                ts = datetime.fromtimestamp(
                    item.get("providerPublishTime", 0),
                    tz=timezone.utc,
                )

                if _store_research_chunk(cur, ticker, content, ts, "yfinance", "news"):
                    stored += 1

    log.info(f"News: {stored} new articles stored")


# ─────────────────────────────────────────

if __name__ == "__main__":
    tickers = sys.argv[1:] or ["RELIANCE.NS", "TCS.NS", "INFY.NS"]

    for i, ticker in enumerate(tickers):
        try:
            ingest_ticker(ticker.upper())
        except Exception as e:
            log.error(f"Failed: {ticker} → {e}")
        if i < len(tickers) - 1:
            log.info("Sleeping 5s before next ticker...")
            time.sleep(5)