"""Unit tests for pure helper functions in bot.py."""

import unittest

import httpx
from openai import APITimeoutError, AuthenticationError, RateLimitError

from bot import (
    build_chat_messages,
    clamp_reply,
    clean_discord_text,
    format_api_error,
)


def _fake_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


class BotHelpersTest(unittest.TestCase):
    def test_clean_discord_text_strips_bot_and_resolves_others(self) -> None:
        text = "<@!999> hey <@111> check <#222> with <@&333>"
        cleaned = clean_discord_text(
            text,
            bot_id=999,
            user_mentions=[(999, "Bot"), (111, "Alex")],
            channel_mentions=[(222, "general")],
            role_mentions=[(333, "Gamers")],
        )
        self.assertEqual(cleaned, "hey @Alex check #general with @Gamers")

    def test_clamp_reply_enforces_line_limit_and_closes_dangling_fence(self) -> None:
        text = "\n\nline 1\nline 2\nline 3\n```python\nprint(1)\nprint(2)\n```\nline 9"
        clamped = clamp_reply(text, max_lines=6)
        self.assertEqual(clamped, "line 1\nline 2\nline 3")
        self.assertLessEqual(len(clamped.splitlines()), 6)

    def test_clamp_reply_empty_fallback(self) -> None:
        self.assertEqual(clamp_reply("   \n\n "), "I came up empty—try rephrasing that.")

    def test_build_chat_messages_alternates_and_caps_prompt(self) -> None:
        history = [
            ("assistant", "old bot reply that starts the window"),
            ("user", "Sam: first msg"),
            ("user", "Alex: second msg"),
            ("assistant", "bot reply"),
        ]
        long_prompt = "a" * 650
        msgs = build_chat_messages(
            system_prompt="SYS",
            history_entries=history,
            current_author="Nived",
            current_prompt=long_prompt,
            max_prompt_chars=500,
        )
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertIn("Sam: first msg\nAlex: second msg", msgs[1]["content"])
        self.assertLessEqual(len(msgs[-1]["content"]), len("Nived: ") + 500)

    def test_format_api_error_sanitizes_errors(self) -> None:
        rate_err = RateLimitError("secret sk-123", response=_fake_response(429), body=None)
        auth_err = AuthenticationError("bad key sk-123", response=_fake_response(401), body=None)
        timeout_err = APITimeoutError(request=httpx.Request("POST", "https://example.com"))

        for err in (rate_err, auth_err, timeout_err):
            msg = format_api_error(err)
            self.assertNotIn("sk-123", msg)
            self.assertTrue(len(msg) < 120)


if __name__ == "__main__":
    unittest.main()
