# mcp-stock-terminal

> A fully local financial research terminal where you chat with your stock data using `@ticker` mentions and `/commands` — powered by pgvector for vector search, Ollama (qwen2.5:14b) for reasoning, and a true MCP client-server architecture that correlates stock price movements with news events to explain why a stock moved on any given day.

**No API keys. No cloud. No hallucinations. Everything runs on your machine.**

---

<img width="1710" height="1041" alt="Screenshot 2026-06-18 at 11 29 30 PM" src="https://github.com/user-attachments/assets/fceea9ed-c0a4-4bac-855a-66f7e1144424" />


---

## What Makes This Different

Most stock chatbots just ask an LLM and hope for the best. This terminal:

- **Grounds every answer in real data** — ingested from Yahoo Finance, stored in PostgreSQL with vector embeddings
- **Correlates price moves with news events** — the `/why` command joins two time-series streams (OHLCV + news) on a shared timeline, telling you *why* a stock fell 3% on a specific day
- **Runs a true MCP client-server architecture** — `chat.py` discovers and calls Tools, Resources, and Prompts from `mcp_server.py` over stdio, exactly how Cursor and Claude Desktop work
- **Manages context intelligently** — rolling summarisation + sliding window keeps the 14B model's context healthy over long sessions

---

### Ingestion pipeline

```bash
python ingest.py ICICIBANK.NS
```

<img width="1710" height="1041" alt="Screenshot 2026-06-18 at 11 31 56 PM" src="https://github.com/user-attachments/assets/94439ad0-c7c1-462e-a1bb-9c21467e2e3c" />

---

## Architecture

```
Terminal Chat UI  (chat.py — async MCP client)
  @RELIANCE earnings · /why @TCS 2024-10-15 · plain chat
          │
          │  stdio (MCP protocol)
          ▼
    mcp_server.py  (FastMCP — required, not optional)
  ┌─────────────┬──────────────┬──────────────────┐
  │   Tools     │ Resources(@) │   Prompts (/)    │
  │─────────────│──────────────│──────────────────│
  │search_similar│research://  │why (ticker, date)│
  │get_price_hist│  RELIANCE   │compare (t1, t2)  │
  │attribute_event│prices://   │risk (ticker)     │
  │ingest_ticker │  TCS        │                  │
  └─────────────┴──────────────┴──────────────────┘
          │                          │
  Ollama (local)              pgvector DB (local)
  nomic-embed-text             research table
  qwen2.5:14b                  price_events table
          │                          │
          └──── event attribution ───┘
                     ★ USP
                          │
               Yahoo Finance (yfinance)
```

`chat.py` spawns `mcp_server.py` as a subprocess over stdio. On startup it auto-discovers all Tools, Resources, and Prompts via `session.list_tools()` / `session.list_resource_templates()` / `session.list_prompts()`. The LLM decides when to call tools — `chat.py` just runs the MCP client loop.

---

## Tech Stack

| Component | Tool | Why |
|---|---|---|
| Reasoning LLM | `qwen2.5:14b` via Ollama | Strong tool-call reliability, fits in 24GB |
| Summarisation LLM | `qwen2.5:7b` via Ollama | Lighter model for compressing old turns |
| Embeddings | `nomic-embed-text` via Ollama | 768-dim, 274MB, fast on local hardware |
| Vector DB | PostgreSQL + pgvector | Cosine similarity search over news chunks |
| Data source | `yfinance` | Free, covers NSE/BSE, no API key needed |
| MCP framework | FastMCP (Python) | Decorator-based server, cleaner than raw `mcp.Server` |
| DB driver | `psycopg` v3 | Async-compatible, not psycopg2 |
| Terminal UI | Plain Python async | No `rich` — output stays copy-pasteable |

Hardware tested on: M4 MacBook Air, 24GB unified RAM.

---

## Prerequisites

- **PostgreSQL 15+** with the `pgvector` extension
- **Ollama** with `qwen2.5:14b`, `qwen2.5:7b`, and `nomic-embed-text` pulled
- **Python 3.11+**

```bash
# Pull required models
ollama pull qwen2.5:14b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/JatinSharma222/mcp-stock-terminal.git
cd mcp-stock-terminal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql://your_user:your_password@localhost:5432/stock_research
EMBED_MODEL=nomic-embed-text
REASON_MODEL=qwen2.5:14b
MAX_TOKENS=4096
```

### 3. Set up the database

```bash
psql -U your_user -d stock_research -f schema.sql
```

This creates the `research` table (news + report chunks with 768-dim embeddings) and the `price_events` table (OHLCV with a generated `is_significant` column).

### 4. Ingest your first tickers

```bash
python ingest.py RELIANCE.NS TCS.NS INFY.NS
```

Each ticker pulls price history, quarterly and annual income statements, and recent news articles from Yahoo Finance, embeds everything locally, and stores it in PostgreSQL.

### 5. Start the terminal

```bash
python chat.py
```

`chat.py` spawns the MCP server automatically — you don't need to run `mcp_server.py` separately.

---

## Usage

```
# @mention → reads MCP Resource, injects data as context before the LLM call
@RELIANCE what is the debt situation?

# /command → fetches MCP Prompt, then LLM calls tools automatically
/why @TCS 2024-10-15
/compare @TCS @INFY
/risk @RELIANCE

# plain chat → LLM auto-calls search_similar and/or get_price_history as needed
Is the IT sector looking weak this quarter?

# built-in commands (handled in chat.py, not sent to the LLM)
/reset    → clears conversation memory
/mem      → shows token budget breakdown across layers

# ingest a new ticker mid-session — LLM will call the ingest_ticker tool
Tell me about BAJFINANCE.NS — I haven't ingested it yet.

# exit
exit / quit / Ctrl+C  → saves session.json and exits
```

---

## How Event Attribution Works

The `/why` command is the core feature. When you run `/why @RELIANCE 2024-10-15`:

1. `chat.py` fetches the `why` prompt template from `mcp_server.py` via `session.get_prompt()`
2. The LLM calls `get_price_history` for `RELIANCE.NS` — sees e.g. `-2.4%` that day
3. The LLM calls `attribute_event` — this queries the `research` table for chunks with `timestamp` in a ±24h window around the date, ranked by cosine similarity to `"why did RELIANCE fall 2.4% on 2024-10-15"`
4. Returns: price move % + top news chunks with relevance scores + LLM explanation tied to sources

This is **event-price correlation across two time-series** — the same idea as Bloomberg's event attribution, running fully locally.

---

## Project Structure

```
mcp-stock-terminal/
├── chat.py           ← async MCP client + terminal UI + Ollama tool-call loop
├── mcp_server.py     ← FastMCP server — Tools, Resources, Prompts (spawned by chat.py)
├── ingest.py         ← yfinance pipeline: price + news + quarterly/annual financials
├── retriever.py      ← similarity search + event attribution (DISTINCT ON dedup)
├── memory.py         ← rolling summary + sliding window context manager
├── schema.sql        ← creates research + price_events tables and indexes
├── prompts.py        ← legacy prompt helper (not used by current server)
├── tool_runner.py    ← legacy dispatcher (not used by current chat.py)
├── requirements.txt
└── session.json      ← auto-saved session state (gitignored)
```

---

## Database Schema

**`research`** — news, reports, analyst notes, embedded and chunked

| Column | Type | Notes |
|---|---|---|
| ticker | text | e.g. `RELIANCE.NS` |
| content | text | chunked text |
| embedding | vector(768) | from `nomic-embed-text` |
| timestamp | timestamptz | date of the news/report |
| doc_type | text | `news` / `report` / `note` |

**`price_events`** — daily OHLCV

| Column | Type | Notes |
|---|---|---|
| ticker | text | e.g. `TCS.NS` |
| date | date | trading date |
| pct_change | numeric | % change from previous close |
| is_significant | boolean | generated: `abs(pct_change) > 2%` |

---

## Key Design Decisions

- **qwen2.5:14b** for reasoning — fits in 24GB, reliably follows tool-calling prompts
- **DISTINCT ON deduplication** in `retriever.py` — prevents near-duplicate news chunks flooding context
- **Auto `.NS` retry** — all MCP tools retry with NSE suffix if a bare ticker returns nothing
- **psycopg v3** — modern async-compatible driver (not psycopg2)
- **No cloud** — zero data leaves the machine, no API costs, fully reproducible

---

## Resume

> Built a fully local financial research terminal using Python, pgvector, and Ollama. Implemented a true MCP client-server architecture: an async terminal UI (chat.py) that discovers and calls Tools, Resources, and Prompts from a FastMCP server (mcp_server.py) over stdio. Core feature: temporal-aware event attribution that correlates stock price movements with news events using vector similarity search across time-windowed embeddings. Ingestion pipeline pulls price history, news, and quarterly/annual financials from Yahoo Finance. Terminal supports @ticker resource injection and /command prompt templates, modelled on the UX pattern used by Cursor and Claude Desktop.

---

## License

MIT
