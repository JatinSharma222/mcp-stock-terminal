# memory.py
"""
Context window manager for the stock research terminal.

Keeps a fixed token budget split across three layers:
  1. System prompt       — fixed, always present
  2. Rolling summary     — compressed history of older turns
  3. Sliding window      — last N full turns verbatim

When turns exceed SUMMARISE_AFTER_TURNS, the oldest batch gets
compressed into a ~200 word summary using the local LLM, keeping
the context window healthy for qwen2.5:7b (4096 token limit).
"""

import json
import os
from datetime import datetime
from typing import Any

import ollama
from dotenv import load_dotenv

load_dotenv()

REASON_MODEL         = os.getenv("REASON_MODEL", "qwen2.5:7b")
MAX_TOKENS           = int(os.getenv("MAX_TOKENS", "4096"))
SUMMARISE_AFTER_TURNS = 10    # compress oldest turns after this many exchanges


def _rough_token_count(text: str) -> int:
    """Rough estimate: 1 token ≈ 4 characters."""
    return max(1, len(text) // 4)


class ConversationMemory:
    """
    Manages conversation history with automatic summarisation.

    Layers (in order, oldest → newest):
      system_prompt  →  rolling_summary  →  sliding_window (recent turns)
    """

    def __init__(self, system_prompt: str):
        self.system_prompt   = system_prompt
        self.rolling_summary = ""          # compressed older history
        self.turns: list[dict] = []        # full recent turns
        self.resource_cache: dict[str, str] = {}   # ticker → injected data block

    # ── public API ────────────────────────────────────────────────────────────

    def add_turn(self, role: str, content: str, tickers: list[str] | None = None):
        """Append a turn and compress if we've accumulated too many."""
        self.turns.append({"role": role, "content": content})
        if tickers:
            for ticker in tickers:
                self.resource_cache[ticker] = content   # cache latest context
        if len(self.turns) > SUMMARISE_AFTER_TURNS * 2:
            self._compress_oldest()

    def build_prompt(self, user_message: str) -> list[dict]:
        """
        Assemble the full message list to pass to Ollama.
        Order: system → summary injection → recent turns → new user message
        """
        messages = [{"role": "system", "content": self.system_prompt}]

        # inject rolling summary if we have one
        if self.rolling_summary:
            messages.append({
                "role": "system",
                "content": f"Summary of earlier conversation:\n{self.rolling_summary}",
            })

        # recent turns (sliding window — last SUMMARISE_AFTER_TURNS*2 messages)
        window = self.turns[-(SUMMARISE_AFTER_TURNS * 2):]
        messages.extend(window)

        # new user message
        messages.append({"role": "user", "content": user_message})

        return messages

    def token_usage(self) -> dict[str, Any]:
        """Return a breakdown of estimated token usage across layers."""
        sys_tokens     = _rough_token_count(self.system_prompt)
        summary_tokens = _rough_token_count(self.rolling_summary)
        window_tokens  = sum(
            _rough_token_count(t["content"]) for t in self.turns
        )
        total = sys_tokens + summary_tokens + window_tokens
        return {
            "system_prompt":   sys_tokens,
            "rolling_summary": summary_tokens,
            "sliding_window":  window_tokens,
            "total_estimated": total,
            "budget":          MAX_TOKENS,
            "remaining":       MAX_TOKENS - total,
            "turns_in_window": len(self.turns),
        }

    def reset(self):
        """Clear all history and caches."""
        self.rolling_summary = ""
        self.turns           = []
        self.resource_cache  = {}

    # ── internal ──────────────────────────────────────────────────────────────

    def _compress_oldest(self):
        """
        Take the oldest half of turns, summarise them with the LLM,
        merge into rolling_summary, and drop those turns from the window.
        """
        half       = len(self.turns) // 2
        old_turns  = self.turns[:half]
        self.turns = self.turns[half:]

        # build a text block of the old turns to summarise
        transcript = "\n".join(
            f"{t['role'].upper()}: {t['content']}" for t in old_turns
        )

        prompt = (
            "Summarise the following conversation excerpt in 150-200 words. "
            "Focus on: tickers discussed, key data points, conclusions reached. "
            "Be factual and concise — this summary will be used as context for "
            "a financial research assistant.\n\n"
            f"{transcript}"
        )

        try:
            response = ollama.chat(
                model=REASON_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            new_summary = response["message"]["content"].strip()
        except Exception:
            # if summarisation fails, just concatenate as plain text
            new_summary = transcript[:500] + "..."

        # merge with any existing rolling summary
        if self.rolling_summary:
            self.rolling_summary = (
                f"{self.rolling_summary}\n\n[Later]\n{new_summary}"
            )
        else:
            self.rolling_summary = new_summary


# ── session persistence ───────────────────────────────────────────────────────

def save_session(memory: ConversationMemory, path: str):
    """Persist memory state to a JSON file."""
    data = {
        "saved_at":       datetime.now().isoformat(),
        "rolling_summary": memory.rolling_summary,
        "turns":          memory.turns,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_session(memory: ConversationMemory, path: str):
    """Restore memory state from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    memory.rolling_summary = data.get("rolling_summary", "")
    memory.turns           = data.get("turns", [])