# mcp_server.py — MCP server with Tools, Resources, Prompts

import logging
import asyncio
from datetime import datetime

from mcp.server.fastmcp import FastMCP

import retriever
import ingest

# Suppress noisy logs from MCP internals
logging.getLogger("mcp").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = FastMCP("stock-research")


# ─────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────

@mcp.tool()
def search_similar(query: str, ticker: str | None = None):
    """
    Semantic search across all ingested research data including news articles,
    earnings reports, revenue discussions, analyst notes, and financial news.
    Use this for ANY question about a company — revenue, earnings, news,
    sentiment, announcements, quarterly results, AI strategy, etc.
    The query is matched semantically so natural language works best.
    Ticker format: use NSE suffix for Indian stocks (e.g. TCS.NS, RELIANCE.NS, INFY.NS).
    """
    results = retriever.search_similar(query, ticker=ticker)

    # Auto-retry with .NS suffix for Indian tickers
    if not results and ticker and not ticker.endswith(".NS"):
        results = retriever.search_similar(query, ticker=f"{ticker}.NS")

    # Try without ticker filter as last resort
    if not results and ticker:
        results = retriever.search_similar(query, ticker=None)

    if not results:
        return "No results found."

    # Return with metadata so the LLM has context
    lines = []
    for r in results:
        ts = r["timestamp"].strftime("%Y-%m-%d") if r.get("timestamp") else "unknown"
        score = f"{r['score']:.2f}" if r.get("score") else "?"
        lines.append(f"[{r['ticker']} | {ts} | relevance: {score}]\n{r['content']}")
    return "\n\n---\n\n".join(lines)


@mcp.tool()
def get_price_history(ticker: str):
    """
    Get daily OHLCV price history for a stock ticker.
    Returns dates, open/close prices, percentage changes, and flags for significant moves.
    Use this for price trends, stock performance, and volatility analysis.
    Ticker format: use NSE suffix for Indian stocks (e.g. TCS.NS, RELIANCE.NS, INFY.NS).
    """
    rows = retriever.get_price_history(ticker)

    # Auto-retry with .NS suffix
    if not rows and not ticker.endswith(".NS"):
        rows = retriever.get_price_history(f"{ticker}.NS")

    if not rows:
        return "No price data found."

    lines = [f"Price history for {ticker} ({len(rows)} trading days):"]
    lines.append("Date       | Open     | Close    | Change%  | Significant")
    lines.append("-" * 62)
    for r in rows[:30]:
        sig = "★" if r["is_significant"] else " "
        lines.append(
            f"{r['date']} | {float(r['open']):>8.2f} | {float(r['close']):>8.2f} | "
            f"{float(r['pct_change']):>+7.2f}% | {sig}"
        )
    if len(rows) > 30:
        lines.append(f"... and {len(rows) - 30} more rows")
    return "\n".join(lines)


@mcp.tool()
def attribute_event(ticker: str, date: str):
    """
    Explain why a stock moved significantly on a given date.
    Combines price data with nearby news articles to provide full context.
    Ticker format: use NSE suffix for Indian stocks (e.g. TCS.NS).
    Date format: ISO (YYYY-MM-DD).
    """
    dt = datetime.fromisoformat(date)
    result = retriever.attribute_event(ticker, dt)

    # Auto-retry with .NS suffix
    if "error" in result and not ticker.endswith(".NS"):
        result = retriever.attribute_event(f"{ticker}.NS", dt)

    if "error" in result:
        return result["error"]

    return result["context"]


@mcp.tool()
def ingest_ticker(ticker: str):
    """
    Fetch and store the latest news and 1-year price history for a ticker from Yahoo Finance.
    Use NSE suffix for Indian stocks (e.g. TCS.NS, RELIANCE.NS, INFY.NS).
    Call this when no data exists for a ticker, or to refresh stale data.
    """
    ingest.ingest_ticker(ticker)
    return f"Successfully ingested {ticker}. News articles and price data are now available."


# ─────────────────────────────────────────
# RESOURCES
# ─────────────────────────────────────────

@mcp.resource("research://{ticker}")
def research_resource(ticker: str):
    """Latest research and news for a ticker."""
    results = retriever.search_similar(
        query=f"latest news and financial updates about {ticker}",
        ticker=ticker,
        limit=5,
    )

    if not results:
        # Try with .NS suffix
        results = retriever.search_similar(
            query=f"latest news and financial updates about {ticker}",
            ticker=f"{ticker}.NS" if not ticker.endswith(".NS") else ticker,
            limit=5,
        )

    if not results:
        return f"No research data found for {ticker}."

    lines = []
    for r in results:
        ts = r["timestamp"].strftime("%Y-%m-%d") if r.get("timestamp") else "?"
        lines.append(f"[{ts}] {r['content']}")
    return "\n\n".join(lines)


@mcp.resource("prices://{ticker}")
def prices_resource(ticker: str):
    """Recent price history for a ticker."""
    rows = retriever.get_price_history(ticker)

    if not rows:
        rows = retriever.get_price_history(
            f"{ticker}.NS" if not ticker.endswith(".NS") else ticker
        )

    if not rows:
        return f"No price data found for {ticker}."

    lines = [f"Recent prices for {ticker}:"]
    for r in rows[:20]:
        sig = " ★" if r["is_significant"] else ""
        lines.append(
            f"{r['date']} → close: {float(r['close']):.2f} "
            f"({float(r['pct_change']):+.2f}%){sig}"
        )
    return "\n".join(lines)


# ─────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────

@mcp.prompt()
def why(ticker: str, date: str):
    """Analyze why a stock moved on a specific date."""
    return f"""
Analyse why {ticker} moved on {date}.

Steps:
1. Call get_price_history for {ticker} to see the price move
2. Call attribute_event for {ticker} on {date} to find related news
3. Explain the cause clearly with data and sources
"""


@mcp.prompt()
def compare(t1: str, t2: str):
    """Compare two stocks side by side."""
    return f"""
Compare {t1} vs {t2} using the available data.

Steps:
1. Call get_price_history for both {t1} and {t2}
2. Call search_similar for recent news about each
3. Compare: price performance, recent news sentiment, and risks
"""


@mcp.prompt()
def risk(ticker: str):
    """Analyze risks for a stock based on recent data."""
    return f"""
Analyse risks for {ticker} using the available data.

Steps:
1. Call get_price_history for {ticker} to check volatility and significant moves
2. Call search_similar for negative news, risks, or concerns about {ticker}
3. Summarize the key risk factors with supporting evidence
"""


# ─────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()