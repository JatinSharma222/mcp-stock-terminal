# chat.py — MCP client using all 3 primitives: Tools, Resources, Prompts

import asyncio
import json
import re
import os
import logging

from dotenv import load_dotenv
load_dotenv()

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import ollama
from memory import ConversationMemory, save_session, load_session

# Suppress noisy logs
logging.getLogger("mcp").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MODEL        = os.getenv("REASON_MODEL", "qwen2.5:14b")
SESSION_FILE = "session.json"
MAX_TOOL_ROUNDS = 5


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def extract_tickers(text: str) -> list[str]:
    """Extract @TICKER mentions from user input."""
    return re.findall(r"@([A-Za-z0-9_.]+)", text)


def normalize_prompt(p) -> str:
    """Extract text from MCP GetPromptResult."""
    if isinstance(p, str):
        return p
    if hasattr(p, "messages") and p.messages:
        msg = p.messages[0]
        if hasattr(msg, "content"):
            c = msg.content
            if isinstance(c, str):
                return c
            if hasattr(c, "text"):
                return c.text
    if isinstance(p, list) and len(p) > 0:
        first = p[0]
        if hasattr(first, "text"):
            return first.text
    return str(p)


def normalize_resource(res) -> str:
    """Extract text from MCP ReadResourceResult."""
    if hasattr(res, "contents") and res.contents:
        return res.contents[0].text
    if isinstance(res, list) and len(res) > 0:
        first = res[0]
        return first.text if hasattr(first, "text") else str(first)
    return str(res)


def mcp_tools_to_ollama(mcp_tools) -> list[dict]:
    """Convert MCP tool list to Ollama tool-call format."""
    ollama_tools = []
    for t in mcp_tools:
        schema = t.inputSchema or {}
        properties = {}
        for pname, pdef in schema.get("properties", {}).items():
            prop = {"type": pdef.get("type", "string")}
            if "description" in pdef:
                prop["description"] = pdef["description"]
            properties[pname] = prop

        ollama_tools.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": schema.get("required", []),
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
    ollama_tools: list[dict],
    available_prompts: list[str],
    available_resources: list[str],
    memory: ConversationMemory,
):
    print("🚀 MCP Terminal")
    print(f"   Model    : {MODEL}")
    print(f"   Tools    : {', '.join(t['function']['name'] for t in ollama_tools)}")
    print(f"   Resources: {', '.join(available_resources)}")
    print(f"   Prompts  : {', '.join(available_prompts)}")
    print()
    print("   Usage:")
    print("     @TICKER             → auto-loads context (Resource)")
    print("     /why TICKER DATE    → event attribution (Prompt)")
    print("     /compare T1 T2      → comparison (Prompt)")
    print("     /risk TICKER        → risk analysis (Prompt)")
    print("     /reset              → clear conversation memory")
    print("     /mem                → show memory token usage")
    print("     free-form questions → uses Tools automatically")
    print()

    usage = memory.token_usage()
    if usage["turns_in_window"] > 0:
        print(f"   📂 Resumed session: {usage['turns_in_window']} turns in memory\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSaving session and exiting...")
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
            print("  🔄 Conversation memory cleared.\n")
            continue

        if user_input.lower() == "/mem":
            u = memory.token_usage()
            print(
                f"  💾 Memory: ~{u['total_estimated']} / {u['budget']} tokens  "
                f"| {u['turns_in_window']} turns in window  "
                f"| {u['remaining']} remaining\n"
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
                    try:
                        res  = await session.read_resource(uri)
                        text = normalize_resource(res)
                        if text and text.strip() and not text.startswith("No "):
                            label = uri.split("://")[0]
                            resource_context.append(f"[{label} data for {t}]\n{text}")
                            print(f"  📄 Loaded resource: {uri} ({len(text)} chars)")
                    except Exception as e:
                        print(f"  ⚠️  Resource {uri}: {e}")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PRIMITIVE 3: PROMPTS (/command)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd   = parts[0][1:]

            try:
                if cmd == "why" and len(parts) >= 3:
                    prompt     = await session.get_prompt("why", {
                        "ticker": parts[1].replace("@", ""),
                        "date":   parts[2],
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"  📝 Loaded prompt: why")

                elif cmd == "compare" and len(parts) >= 3:
                    prompt     = await session.get_prompt("compare", {
                        "t1": parts[1].replace("@", ""),
                        "t2": parts[2].replace("@", ""),
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"  📝 Loaded prompt: compare")

                elif cmd == "risk" and len(parts) >= 2:
                    prompt     = await session.get_prompt("risk", {
                        "ticker": parts[1].replace("@", ""),
                    })
                    user_input = normalize_prompt(prompt)
                    print(f"  📝 Loaded prompt: risk")

                else:
                    print(f"  ⚠️  Unknown command: /{cmd}")
                    print(f"      Available: /why TICKER DATE | /compare T1 T2 | /risk TICKER | /reset | /mem")
                    continue

            except Exception as e:
                print(f"  ⚠️  Prompt error: {e}")
                continue

        # ── Assemble the full message for this turn ────────────────────────────
        # Resource context is prepended to give the LLM the @ticker data inline,
        # but only plain user_input is stored in memory so history stays compact.
        if resource_context:
            full_message = "\n\n".join(resource_context) + "\n\n" + user_input
        else:
            full_message = user_input

        # Build full message list: system + rolling summary + recent turns + new message
        messages = memory.build_prompt(full_message)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PRIMITIVE 1: TOOLS (auto via LLM)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        final_answer: str | None = None
        try:
            seen_calls: set[tuple] = set()

            for round_num in range(MAX_TOOL_ROUNDS):
                response   = ollama.chat(model=MODEL, messages=messages, tools=ollama_tools)
                msg        = response["message"]
                tool_calls = msg.get("tool_calls")

                # No tool calls → the model has produced its final answer
                if not tool_calls:
                    final_answer = msg["content"]
                    print(f"\n{final_answer}\n")
                    break

                # Append the assistant turn that contains the tool_calls request
                messages.append(msg)

                # Deduplicate calls within this round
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
                    # Every call this round was a duplicate — nudge model to synthesise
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

                # Execute each unique tool call and append its result
                for tc in new_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = tc["function"]["arguments"]

                    print(f"  🔧 {fn_name}({json.dumps(fn_args)})")

                    try:
                        result = await session.call_tool(fn_name, fn_args)
                        if hasattr(result, "content") and result.content:
                            tool_text = "\n".join(
                                c.text for c in result.content if hasattr(c, "text")
                            )
                        else:
                            tool_text = str(result)
                    except Exception as e:
                        tool_text = f"Tool error: {e}"

                    # Never pass a blank result back — blank results trigger hallucination
                    if not tool_text.strip():
                        tool_text = f"No data returned by {fn_name}."

                    print(f"  ✅ → {len(tool_text)} chars")

                    # Include `name` so the model can match result to the call it made
                    messages.append({
                        "role":    "tool",
                        "name":    fn_name,
                        "content": tool_text,
                    })

            else:
                # Exhausted MAX_TOOL_ROUNDS — force a final answer without more tool calls
                messages.append({
                    "role":    "user",
                    "content": (
                        "You have reached the tool call limit. "
                        "Provide your final answer now using only the data already retrieved."
                    ),
                })
                response     = ollama.chat(model=MODEL, messages=messages)
                final_answer = response["message"]["content"]
                print(f"\n{final_answer}\n")

        except Exception as e:
            print(f"[error] {e}")
            continue

        # ── Persist the clean turn to memory and save session ──────────────────
        # Store user_input (not full_message) so that resource blobs from @ticker
        # don't bloat the rolling history — they'll be re-fetched on demand.
        if final_answer:
            memory.add_turn("user",      user_input)
            memory.add_turn("assistant", final_answer)
            save_session(memory, SESSION_FILE)

            # Periodic token budget report every 10 turns
            u = memory.token_usage()
            if u["turns_in_window"] > 0 and u["turns_in_window"] % 10 == 0:
                print(
                    f"  💾 Memory: ~{u['total_estimated']} / {u['budget']} tokens "
                    f"({u['turns_in_window']} turns)\n"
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

            # Discover all 3 MCP primitives
            tools_result     = await session.list_tools()
            ollama_tools     = mcp_tools_to_ollama(tools_result.tools)

            resources_result = await session.list_resource_templates()
            available_resources = [rt.uriTemplate for rt in resources_result.resourceTemplates]

            prompts_result   = await session.list_prompts()
            available_prompts = [p.name for p in prompts_result.prompts]

            print(f"📦 MCP Server connected")
            print(f"   {len(ollama_tools)} tools | {len(available_resources)} resources | {len(available_prompts)} prompts")
            print()

            # Initialise memory and restore previous session if one exists.
            # Corrupt or missing files are caught and skipped gracefully.
            memory = ConversationMemory(SYSTEM_PROMPT)
            if os.path.exists(SESSION_FILE):
                try:
                    load_session(memory, SESSION_FILE)
                except Exception as e:
                    print(f"  ⚠️  Could not restore session ({e}) — starting fresh.\n")

            await chat(session, ollama_tools, available_prompts, available_resources, memory)


if __name__ == "__main__":
    asyncio.run(main())