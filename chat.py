# chat.py — MCP client with colored output + @/slash autocomplete

import asyncio
import json
import re
import os
import sys
import logging

from dotenv import load_dotenv
load_dotenv()

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import ollama
from memory import ConversationMemory, save_session, load_session

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.styles import Style

logging.getLogger("mcp").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MODEL           = os.getenv("REASON_MODEL", "qwen2.5:14b")
SESSION_FILE    = "session.json"
MAX_TOOL_ROUNDS = 5


# ─────────────────────────────────────────
# ANSI COLORS
# ─────────────────────────────────────────

R       = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"

# Named helpers — each wraps text and resets at end
def pu(t):  return f"{DIM}\033[35m{t}{R}"    # dim purple  → spinner / status
def or_(t): return f"\033[33m{t}{R}"          # orange      → tool calls
def cy(t):  return f"\033[36m{t}{R}"          # cyan        → resource / prompt loads
def gn(t):  return f"\033[32m{t}{R}"          # green       → success / sizes
def gy(t):  return f"\033[90m{t}{R}"          # gray        → secondary info
def bd(t):  return f"{BOLD}{t}{R}"            # bold


# ─────────────────────────────────────────
# ASYNC SPINNER
# ─────────────────────────────────────────

class Spinner:
    """Dim-purple braille spinner. Runs as an async task alongside run_in_executor."""
    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str):
        self.label = label
        self._task: asyncio.Task | None = None

    async def _run(self):
        i = 0
        pad = len(self.label) + 8
        try:
            while True:
                frame = self.FRAMES[i % len(self.FRAMES)]
                sys.stdout.write(f"\r  {pu(frame + '  ' + self.label)}")
                sys.stdout.flush()
                await asyncio.sleep(0.09)
                i += 1
        except asyncio.CancelledError:
            sys.stdout.write(f"\r{' ' * pad}\r")
            sys.stdout.flush()

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


# ─────────────────────────────────────────
# AUTOCOMPLETE
# ─────────────────────────────────────────

_SLASH_COMMANDS = [
    ("why",     "@TICKER YYYY-MM-DD  — why did this stock move?"),
    ("compare", "@T1 @T2             — side-by-side comparison"),
    ("risk",    "@TICKER             — risk factors analysis"),
    ("reset",   "                    — clear conversation memory"),
    ("mem",     "                    — show token budget"),
]

_DEFAULT_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "WIPRO.NS", "ICICIBANK.NS", "BAJFINANCE.NS", "LTIM.NS",
]


def _fetch_known_tickers() -> list[str]:
    """Pull distinct tickers from both tables. Falls back to common ones."""
    try:
        import psycopg
        db_url = os.getenv("DATABASE_URL")
        if not db_url:
            raise ValueError("DATABASE_URL not set")
        with psycopg.connect(db_url) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT ticker FROM (
                        SELECT ticker FROM research
                        UNION
                        SELECT ticker FROM price_events
                    ) t ORDER BY ticker
                """)
                rows = [r[0] for r in cur.fetchall()]
                return rows if rows else _DEFAULT_TICKERS
    except Exception:
        return _DEFAULT_TICKERS


class MCPCompleter(Completer):
    """
    Completes:
      /   → slash commands          (when line starts with / and has no space yet)
      @   → known tickers           (wherever @ appears in the line)
    """
    def __init__(self, tickers: list[str]):
        self.tickers = tickers

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor

        # ── /command completion ───────────────────────────────────────────────
        if text.startswith("/") and " " not in text:
            typed = text[1:].lower()
            for cmd, meta in _SLASH_COMMANDS:
                if cmd.startswith(typed):
                    yield Completion(
                        cmd,
                        start_position=-len(typed),
                        display=f"/{cmd}",
                        display_meta=meta,
                    )
            return

        # ── @ticker completion ────────────────────────────────────────────────
        m = re.search(r"@([A-Za-z0-9_.]*)$", text)
        if m:
            typed = m.group(1).upper()
            for ticker in self.tickers:
                short = ticker.split(".")[0]          # TCS.NS → TCS
                if ticker.upper().startswith(typed) or short.startswith(typed):
                    yield Completion(
                        ticker,
                        start_position=-len(m.group(1)),
                        display=f"@{short}",
                        display_meta=ticker,
                    )


# Catppuccin-ish dark style for the autocomplete dropdown
_PROMPT_STYLE = Style.from_dict({
    "completion-menu.completion":              "bg:#1e1e2e #cdd6f4",
    "completion-menu.completion.current":      "bg:#7c3aed #ffffff bold",
    "completion-menu.meta.completion":         "bg:#1e1e2e #585b70",
    "completion-menu.meta.completion.current": "bg:#5b21b6 #cdd6f4",
    "scrollbar.background":                    "bg:#313244",
    "scrollbar.button":                        "bg:#7c3aed",
})


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def extract_tickers(text: str) -> list[str]:
    return re.findall(r"@([A-Za-z0-9_.]+)", text)


def normalize_prompt(p) -> str:
    if isinstance(p, str):
        return p
    if hasattr(p, "messages") and p.messages:
        msg = p.messages[0]
        if hasattr(msg, "content"):
            c = msg.content
            return c if isinstance(c, str) else (c.text if hasattr(c, "text") else str(c))
    if isinstance(p, list) and len(p) > 0:
        first = p[0]
        return first.text if hasattr(first, "text") else str(first)
    return str(p)


def normalize_resource(res) -> str:
    if hasattr(res, "contents") and res.contents:
        return res.contents[0].text
    if isinstance(res, list) and len(res) > 0:
        first = res[0]
        return first.text if hasattr(first, "text") else str(first)
    return str(res)


def mcp_tools_to_ollama(mcp_tools) -> list[dict]:
    ollama_tools = []
    for t in mcp_tools:
        schema     = t.inputSchema or {}
        properties = {}
        for pname, pdef in schema.get("properties", {}).items():
            prop = {"type": pdef.get("type", "string")}
            if "description" in pdef:
                prop["description"] = pdef["description"]
            properties[pname] = prop
        ollama_tools.append({
            "type": "function",
            "function": {
                "name":        t.name,
                "description": t.description or "",
                "parameters": {
                    "type":       "object",
                    "properties": properties,
                    "required":   schema.get("required", []),
                },
            },
        })
    return ollama_tools


# ─────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────

SYSTEM_PROMPT = """\
LANGUAGE (non-negotiable): Respond in English only. No matter what language the \
user writes in, your reply must always be in English. Never use Thai, Hindi, or \
any other language.

You are a stock research assistant with access to a local database of stock prices \
and news via tools.

RULES:
1. For ANY question about a stock, company, price, news, revenue, or financial topic — \
ALWAYS call tools first. NEVER answer from your training data.
2. For comprehensive answers, use MULTIPLE tools:
   - search_similar     → news, earnings, revenue, analyst notes, sentiment
   - get_price_history  → price trends, volatility, OHLCV data
   - attribute_event    → explain why a stock moved on a specific date
3. Call each tool ONCE with the best possible query. Do NOT repeat the same call.
4. Answer ONLY using data returned by the tools. Do NOT add information not in results.
5. If a tool returns "No data found" or empty results, say so explicitly. \
   NEVER fabricate news, prices, or events.
6. Indian stocks use NSE format: TCS.NS, RELIANCE.NS, INFY.NS, HDFCBANK.NS, WIPRO.NS.
7. If attribute_event returns no data for a date, tell the user the data is unavailable. \
   Do NOT guess or invent news for that day.
"""


# ─────────────────────────────────────────
# MAIN CHAT LOOP
# ─────────────────────────────────────────

async def chat(
    session,
    ollama_tools:       list[dict],
    available_prompts:  list[str],
    available_resources: list[str],
    memory:             ConversationMemory,
    prompt_session:     PromptSession,
):
    tool_names = ", ".join(t["function"]["name"] for t in ollama_tools)

    print(f"\n{bd('🚀 MCP Terminal')}")
    print(f"   {gy('Model    :')} {cy(MODEL)}")
    print(f"   {gy('Tools    :')} {cy(tool_names)}")
    print(f"   {gy('Resources:')} {cy(', '.join(available_resources))}")
    print(f"   {gy('Prompts  :')} {cy(', '.join(available_prompts))}")
    print()
    print(f"   {gy('Usage:')}")
    print(f"   {gy('  @TICKER          ')}  → auto-loads context (Resource)")
    print(f"   {gy('  /why TICKER DATE ')}  → event attribution (Prompt)")
    print(f"   {gy('  /compare T1 T2   ')}  → comparison (Prompt)")
    print(f"   {gy('  /risk TICKER     ')}  → risk analysis (Prompt)")
    print(f"   {gy('  /reset           ')}  → clear memory")
    print(f"   {gy('  /mem             ')}  → token budget")
    print(f"   {gy('  Tab              ')}  → autocomplete @ tickers and / commands")
    print()

    usage = memory.token_usage()
    if usage["turns_in_window"] > 0:
        turns_n = usage["turns_in_window"]
        print(f"   📂 {gy(f'Resumed session: {turns_n} turns in memory')}\n")

    loop = asyncio.get_event_loop()

    while True:
        # ── Prompt (with autocomplete) ─────────────────────────────────────────
        try:
            user_input = (
                await prompt_session.prompt_async([("class:prompt", "❯ ")])
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{gy('Saving session…')}")
            save_session(memory, SESSION_FILE)
            break

        if not user_input:
            continue

        # ── Built-in commands ──────────────────────────────────────────────────
        if user_input.lower() in ("exit", "quit"):
            save_session(memory, SESSION_FILE)
            break

        if user_input.lower() == "/reset":
            memory.reset()
            save_session(memory, SESSION_FILE)
            print(f"  🔄 {cy('Conversation memory cleared.')}\n")
            continue

        if user_input.lower() == "/mem":
            u = memory.token_usage()
            used_bar = "█" * int(20 * u["total_estimated"] / u["budget"])
            free_bar = "░" * (20 - len(used_bar))
            print(
                f"  💾 {gy('Memory')}  "
                f"{or_(used_bar)}{gy(free_bar)}  "
                f"{cy(u['total_estimated'])} / {u['budget']} tokens  "
                f"│ {gy(str(u['turns_in_window']) + ' turns in window')}\n"
            )
            continue

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PRIMITIVE 2: RESOURCES (@ticker)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        resource_context: list[str] = []
        tickers = extract_tickers(user_input)
        for t in tickers:
            for uri_template in available_resources:
                if "{ticker}" in uri_template:
                    uri = uri_template.replace("{ticker}", t)
                    print(f"  {cy('📄')} {pu(f'Loading resource: {uri}…')}", end="", flush=True)
                    try:
                        res  = await session.read_resource(uri)
                        text = normalize_resource(res)
                        if text and text.strip() and not text.startswith("No "):
                            label = uri.split("://")[0]
                            resource_context.append(f"[{label} data for {t}]\n{text}")
                            print(f"\r  {cy('📄 Loaded:')} {cy(uri)} {gn(f'({len(text):,} chars)')}")
                        else:
                            print(f"\r  {gy('📄 Empty:')} {uri}")
                    except Exception as e:
                        print(f"\r  ⚠️  {or_(f'Resource {uri}: {e}')}")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PRIMITIVE 3: PROMPTS (/command)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd   = parts[0][1:]

            try:
                if cmd == "why" and len(parts) >= 3:
                    print(f"  {cy('📝')} {pu('Loading prompt: why…')}", end="", flush=True)
                    prompt     = await session.get_prompt("why", {
                        "ticker": parts[1].replace("@", ""),
                        "date":   parts[2],
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"\r  {cy('📝 Prompt:')} {cy('why')} {gn('→ loaded')}")

                elif cmd == "compare" and len(parts) >= 3:
                    print(f"  {cy('📝')} {pu('Loading prompt: compare…')}", end="", flush=True)
                    prompt     = await session.get_prompt("compare", {
                        "t1": parts[1].replace("@", ""),
                        "t2": parts[2].replace("@", ""),
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"\r  {cy('📝 Prompt:')} {cy('compare')} {gn('→ loaded')}")

                elif cmd == "risk" and len(parts) >= 2:
                    print(f"  {cy('📝')} {pu('Loading prompt: risk…')}", end="", flush=True)
                    prompt     = await session.get_prompt("risk", {
                        "ticker": parts[1].replace("@", ""),
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"\r  {cy('📝 Prompt:')} {cy('risk')} {gn('→ loaded')}")

                else:
                    print(f"  ⚠️  {or_(f'Unknown command: /{cmd}')}")
                    print(f"      {gy('Available: /why TICKER DATE | /compare T1 T2 | /risk TICKER | /reset | /mem')}")
                    continue

            except Exception as e:
                print(f"  ⚠️  {or_(f'Prompt error: {e}')}")
                continue

        # ── Assemble full message ──────────────────────────────────────────────
        if resource_context:
            full_message = "\n\n".join(resource_context) + "\n\n" + user_input
        else:
            full_message = user_input

        messages = memory.build_prompt(full_message)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PRIMITIVE 1: TOOLS (auto via LLM)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        final_answer: str | None = None
        print()

        try:
            seen_calls: set[tuple] = set()

            for round_num in range(MAX_TOOL_ROUNDS):

                # ── LLM call with spinner ──────────────────────────────────────
                async with Spinner(f"Thinking  (round {round_num + 1}/{MAX_TOOL_ROUNDS})"):
                    response = await loop.run_in_executor(
                        None,
                        lambda m=messages: ollama.chat(
                            model=MODEL, messages=m, tools=ollama_tools
                        ),
                    )

                msg        = response["message"]
                tool_calls = msg.get("tool_calls")

                # No tool calls → final answer
                if not tool_calls:
                    final_answer = msg["content"]
                    print(f"{final_answer}\n")
                    break

                messages.append(msg)

                # Deduplicate calls
                new_calls: list = []
                for tc in tool_calls:
                    key = (
                        tc["function"]["name"],
                        json.dumps(tc["function"]["arguments"], sort_keys=True),
                    )
                    if key not in seen_calls:
                        seen_calls.add(key)
                        new_calls.append(tc)

                if not new_calls:
                    messages.append({
                        "role":    "tool",
                        "name":    "system",
                        "content": (
                            "All requested data has already been retrieved. "
                            "Synthesise your final answer now using ONLY the "
                            "tool results above. Do NOT add any external information."
                        ),
                    })
                    continue

                # Execute tool calls
                for tc in new_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = tc["function"]["arguments"]

                    args_str = json.dumps(fn_args)
                    print(f"  {or_('🔧')} {or_(fn_name)}{gy('(')} {gy(args_str)} {gy(')')}")

                    try:
                        async with Spinner(f"Running {fn_name}…"):
                            result = await session.call_tool(fn_name, fn_args)

                        if hasattr(result, "content") and result.content:
                            tool_text = "\n".join(
                                c.text for c in result.content if hasattr(c, "text")
                            )
                        else:
                            tool_text = str(result)
                    except Exception as e:
                        tool_text = f"Tool error: {e}"

                    if not tool_text.strip():
                        tool_text = f"No data returned by {fn_name}."

                    n = len(tool_text)
                    print(f"  {gn('✓')} {gy(f'{n:,} chars returned')}")

                    messages.append({
                        "role":    "tool",
                        "name":    fn_name,
                        "content": tool_text,
                    })

            else:
                # Exhausted rounds → force final answer
                messages.append({
                    "role":    "user",
                    "content": (
                        "You have reached the tool call limit. "
                        "Provide your final answer now using only the data already retrieved."
                    ),
                })
                async with Spinner("Finalising answer…"):
                    response = await loop.run_in_executor(
                        None,
                        lambda m=messages: ollama.chat(model=MODEL, messages=m),
                    )
                final_answer = response["message"]["content"]
                print(f"\n{final_answer}\n")

        except Exception as e:
            print(f"  ⚠️  {or_(f'Error: {e}')}\n")
            continue

        # ── Persist turn ───────────────────────────────────────────────────────
        if final_answer:
            memory.add_turn("user",      user_input)
            memory.add_turn("assistant", final_answer)
            save_session(memory, SESSION_FILE)

            u = memory.token_usage()
            if u["turns_in_window"] > 0 and u["turns_in_window"] % 10 == 0:
                turns_label = str(u["turns_in_window"]) + " turns"
                print(
                    f"  💾 {gy('Memory:')} {cy(u['total_estimated'])} / {u['budget']} tokens "
                    f"({gy(turns_label)})\n"
                )


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

async def main():
    server = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
    )

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result         = await session.list_tools()
            ollama_tools         = mcp_tools_to_ollama(tools_result.tools)

            resources_result     = await session.list_resource_templates()
            available_resources  = [rt.uriTemplate for rt in resources_result.resourceTemplates]

            prompts_result       = await session.list_prompts()
            available_prompts    = [p.name for p in prompts_result.prompts]

            print(f"\n📦 {bd('MCP Server connected')}")
            print(f"   {gn(str(len(ollama_tools)))} tools  "
                  f"{gn(str(len(available_resources)))} resources  "
                  f"{gn(str(len(available_prompts)))} prompts\n")

            # Build autocomplete
            print(pu("  Loading ticker list from DB…"), end="", flush=True)
            tickers = _fetch_known_tickers()
            print(f"\r  {gn('✓')} {gy(f'{len(tickers)} tickers loaded for autocomplete')}   ")

            completer      = MCPCompleter(tickers)
            prompt_session = PromptSession(
                completer=completer,
                style=_PROMPT_STYLE,
                complete_while_typing=True,
            )

            memory = ConversationMemory(SYSTEM_PROMPT)
            if os.path.exists(SESSION_FILE):
                try:
                    load_session(memory, SESSION_FILE)
                except Exception as e:
                    print(f"  ⚠️  {or_(f'Could not restore session ({e}) — starting fresh.')}\n")

            await chat(
                session, ollama_tools, available_prompts,
                available_resources, memory, prompt_session,
            )


if __name__ == "__main__":
    asyncio.run(main())