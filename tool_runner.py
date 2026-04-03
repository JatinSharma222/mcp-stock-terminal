# tool_runner.py
"""
Dispatches Ollama tool_call requests to the correct retriever/ingest function.
All results are returned as strings — Ollama expects text back, not dicts.

chat.py calls:  result = run_tool(tool_name, tool_args)
"""

import json
from datetime import datetime, timezone

import retriever
import ingest as ingester


def run_tool(name: str, args: dict) -> str:
    """
    Execute a named tool and return its result as a plain string.
    Raises ValueError for unknown tool names.
    """

    # ── search_similar ────────────────────────────────────────────────────────
    if name == "search_similar":
        fd = _parse_dt(args.get("from_date"))
        td = _parse_dt(args.get("to_date"))

        results = retriever.search_similar(
            query     = args["query"],
            ticker    = args.get("ticker"),
            from_date = fd,
            to_date   = td,
            limit     = int(args.get("limit", 5)),
        )

        if not results:
            return "No matching research found."

        lines = []
        for r in results:
            ts = r["timestamp"].strftime("%Y-%m-%d") if r.get("timestamp") else "?"
            lines.append(
                f"[{r['ticker']} | {ts} | score: {r['score']:.2f}]\n{r['content']}"
            )
        return "\n\n".join(lines)

    # ── get_price_history ─────────────────────────────────────────────────────
    if name == "get_price_history":
        fd   = _parse_dt(args.get("from_date"))
        td   = _parse_dt(args.get("to_date"))
        rows = retriever.get_price_history(args["ticker"], from_date=fd, to_date=td)

        if not rows:
            return f"No price data found for {args['ticker']}."

        lines = ["Date        | Open     | Close    | %Change | Sig"]
        lines.append("-" * 54)
        for r in rows[:30]:    # cap at 30 rows to save context budget
            sig = "★" if r["is_significant"] else " "
            lines.append(
                f"{r['date']} | {r['open']:>8.2f} | {r['close']:>8.2f} | "
                f"{r['pct_change']:>+6.2f}% | {sig}"
            )
        if len(rows) > 30:
            lines.append(f"... and {len(rows) - 30} more rows")
        return "\n".join(lines)

    # ── attribute_event ───────────────────────────────────────────────────────
    if name == "attribute_event":
        dt     = _parse_dt(args["date"])
        result = retriever.attribute_event(args["ticker"], dt)

        if "error" in result:
            return result["error"]

        p = result["price_row"]
        return (
            f"{args['ticker']} on {p['date']}: "
            f"open {p['open']:.2f} -> close {p['close']:.2f} "
            f"({p['pct_change']:+.2f}%)\n\n"
            f"{result['context']}"
        )

    # ── ingest_ticker ─────────────────────────────────────────────────────────
    if name == "ingest_ticker":
        ticker = args["ticker"].upper()
        try:
            ingester.ingest_ticker(ticker)
            return f"Successfully ingested {ticker}. Data is now available."
        except Exception as e:
            return f"Ingestion failed for {ticker}: {e}"

    raise ValueError(f"Unknown tool: {name}")


# ── helpers ───────────────────────────────────────────────────────────────────

def _parse_dt(value: str | None) -> datetime | None:
    """Parse an ISO date string to a UTC-aware datetime, or return None."""
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt