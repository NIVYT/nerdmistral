"""Unit tests for bot helpers, security checks, and persistent user memory."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import discord
import httpx
from openai import APITimeoutError, AuthenticationError, BadRequestError, RateLimitError
from openai.types.chat import ChatCompletionMessage

from bot import (
    BotConfig,
    MentionBot,
    _is_owner,
    _serialize_assistant_message,
    build_chat_messages,
    clamp_reply,
    clean_discord_text,
    format_api_error,
)
from memory import (
    MAX_BEHAVIOR_NOTES_PER_USER,
    MAX_MEMORIES_PER_USER,
    MemoryStore,
    MemoryUpdate,
    split_reply_and_memory,
)
from search import SearchResult, SearchSettings, format_search_results, run_web_search


def _fake_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


class BotHelpersTest(unittest.TestCase):
    def test_clean_discord_text_strips_bot_and_resolves_others(self) -> None:
        text = "<@!999> hey <@111> check <#222> with <@&333> <:wave:444>"
        cleaned = clean_discord_text(
            text,
            bot_id=999,
            user_mentions=[(999, "Bot"), (111, "Alex")],
            channel_mentions=[(222, "general")],
            role_mentions=[(333, "Gamers")],
        )
        self.assertEqual(cleaned, "hey @Alex check #general with @Gamers :wave:")

    def test_clean_discord_text_handles_backslashes_in_display_name(self) -> None:
        cleaned = clean_discord_text(
            "hi <@111>",
            bot_id=999,
            user_mentions=[(111, r"A\1\nB")],
        )
        self.assertEqual(cleaned, r"hi @A\1\nB")

    def test_clamp_reply_enforces_line_limit_and_closes_dangling_fence(self) -> None:
        text = "\n\nline 1\nline 2\nline 3\n```python\nprint(1)\nprint(2)\n```\nline 9"
        clamped = clamp_reply(text, max_lines=6)
        self.assertEqual(clamped, "line 1\nline 2\nline 3")
        self.assertLessEqual(len(clamped.splitlines()), 6)

    def test_clamp_reply_balances_fence_after_char_truncation(self) -> None:
        text = "hello there\n```python\n" + ("x" * 200) + "\n```"
        clamped = clamp_reply(text, max_lines=5, max_chars=40)
        self.assertEqual(clamped, "hello there")
        self.assertEqual(clamped.count("```") % 2, 0)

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

    def test_is_owner_blocks_nickname_spoofing(self) -> None:
        spoofed = SimpleNamespace(
            id=999999,
            name="randomuser",
            global_name="nivyt",
            display_name="notnivyt",
        )
        real_by_name = SimpleNamespace(
            id=999999,
            name="NIVYT",
            global_name="Someone",
            display_name="Someone",
        )
        real_by_id = SimpleNamespace(
            id=424242,
            name="renamed_owner",
            global_name="Other",
            display_name="Other",
        )
        self.assertFalse(_is_owner(spoofed))
        self.assertTrue(_is_owner(real_by_name))
        self.assertTrue(_is_owner(real_by_id, owner_ids=frozenset({424242})))


class MemorySystemTest(unittest.TestCase):
    def test_split_reply_and_memory_parses_footer_and_hides_marker(self) -> None:
        raw = (
            "Good morrow, friend! Glad to aid thee.\n"
            '<<<MEMORY>>>{"attitude": "warm and polite", "stance": "friendly and helpful", '
            '"relationship": "friendly", "behavior": "Thanked the bot kindly.", '
            '"remember": ["Plays mid lane", "Prefers concise Python tips"]}'
        )
        reply, update = split_reply_and_memory(raw)
        self.assertEqual(reply, "Good morrow, friend! Glad to aid thee.")
        self.assertIsNotNone(update)
        assert update is not None
        self.assertEqual(update.attitude, "warm and polite")
        self.assertEqual(update.stance, "friendly and helpful")
        self.assertEqual(update.relationship, "friendly")
        self.assertEqual(update.behavior, "Thanked the bot kindly.")
        self.assertEqual(update.remember, ("Plays mid lane", "Prefers concise Python tips"))

    def test_split_reply_and_memory_handles_leading_memory_block(self) -> None:
        raw = '<<<MEMORY>>>{"attitude": "warm"}\nGood morrow, good sir! The answer is 42.'
        reply, update = split_reply_and_memory(raw)
        self.assertEqual(reply, "Good morrow, good sir! The answer is 42.")
        self.assertIsNotNone(update)
        assert update is not None
        self.assertEqual(update.attitude, "warm")

    def test_split_reply_and_memory_strips_partial_or_bad_marker(self) -> None:
        truncated_marker = "Well met, traveler.\n<<<MEM"
        reply, update = split_reply_and_memory(truncated_marker)
        self.assertEqual(reply, "Well met, traveler.")
        self.assertIsNone(update)

        bad_json = "Fair enough.\n<<<MEMORY>>>not valid json"
        reply2, update2 = split_reply_and_memory(bad_json)
        self.assertEqual(reply2, "Fair enough.")
        self.assertIsNone(update2)

    def test_memory_store_creates_file_persists_and_bounds_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "memory.json"
            store = MemoryStore(mem_path)
            store.load_or_create()
            self.assertTrue(mem_path.exists())

            for i in range(MAX_MEMORIES_PER_USER + 3):
                store.record_interaction(
                    user_id=101,
                    username="alex",
                    display_name="Alex",
                    update=MemoryUpdate(
                        attitude="friendly",
                        stance="warm and witty",
                        relationship="friendly",
                        behavior=f"Behavior note {i}",
                        remember=(f"Fact {i}",),
                    ),
                )

            reloaded = MemoryStore(mem_path)
            reloaded.load_or_create()
            user = reloaded.get_user(101)
            self.assertIsNotNone(user)
            assert user is not None
            self.assertEqual(user.interaction_count, MAX_MEMORIES_PER_USER + 3)
            self.assertEqual(user.relationship, "friendly")
            self.assertEqual(len(user.memories), MAX_MEMORIES_PER_USER)
            self.assertEqual(len(user.behavior_log), MAX_BEHAVIOR_NOTES_PER_USER)
            self.assertEqual(user.memories[-1], f"Fact {MAX_MEMORIES_PER_USER + 2}")

    def test_memory_store_protects_owner_stance_and_recovers_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "memory.json"
            mem_path.write_text("{corrupt json", encoding="utf-8")

            store = MemoryStore(mem_path)
            store.load_or_create()
            self.assertTrue((Path(tmpdir) / "memory.json.corrupt").exists())

            user = store.record_interaction(
                user_id=1,
                username="nivyt",
                display_name="EvilNickname",
                is_owner=True,
                update=MemoryUpdate(
                    relationship="cold",
                    stance="hostile",
                    remember=("Likes Shakespeare flavor",),
                ),
            )
            self.assertEqual(user.relationship, "boss")
            self.assertEqual(user.bot_stance, "loyal, attentive, and supportive")
            self.assertEqual(user.memories, ["Likes Shakespeare flavor"])

            ctx = store.format_context(user_id=1, role_label="current speaker", is_owner=True)
            self.assertNotIn("EvilNickname", ctx)
            self.assertIn("Likes Shakespeare flavor", ctx)


class MentionBotMemoryFlowTest(unittest.IsolatedAsyncioTestCase):
    async def test_mention_saves_and_recalls_user_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "memory.json"
            config = BotConfig(
                discord_token="dummy-token",
                api_key="dummy-key",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model="gemini-3.5-flash-lite",
                reasoning_effort="low",
                memory_file=mem_path,
                cooldown_seconds=0.0,
                min_api_interval_seconds=0.0,
            )
            bot = MentionBot(config)
            self.assertTrue(mem_path.exists())

            bot_user = SimpleNamespace(id=999, display_name="NerdMistral", bot=True)
            bot._connection.user = bot_user  # type: ignore[attr-defined]

            captured_messages: list[list[dict[str, str]]] = []
            responses = iter(
                [
                    (
                        "Alas, sharp words leave me unmoved.\n"
                        '<<<MEMORY>>>{"attitude":"rude and snappy",'
                        '"stance":"cool, dry, and brief","relationship":"guarded",'
                        '"behavior":"Spoke rudely on first greeting.",'
                        '"remember":["Tends to be impatient"]}'
                    ),
                    "State thy need plainly, good sir.",
                ]
            )

            async def fake_create(**kwargs: object) -> object:
                captured_messages.append(kwargs["messages"])  # type: ignore[arg-type]
                text = next(responses)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")]
                )

            bot.llm.chat.completions.create = fake_create  # type: ignore[method-assign]

            class _TypingCtx:
                async def __aenter__(self) -> None:
                    return None

                async def __aexit__(self, *args: object) -> None:
                    return None

            async def empty_history(**kwargs: object):
                if False:
                    yield None

            channel = SimpleNamespace(
                typing=lambda: _TypingCtx(),
                history=empty_history,
                send=AsyncMock(),
            )
            author = SimpleNamespace(
                id=555,
                name="grumpy_dan",
                display_name="Dan",
                bot=False,
            )

            for content in ("<@999> shut up", "<@999> help me"):
                msg = SimpleNamespace(
                    author=author,
                    mentions=[bot_user],
                    channel=channel,
                    guild=None,
                    reference=None,
                    content=content,
                    channel_mentions=[],
                    role_mentions=[],
                    attachments=[],
                    stickers=[],
                    embeds=[],
                    reply=AsyncMock(),
                )
                await bot.on_message(msg)  # type: ignore[arg-type]
                msg.reply.assert_awaited_once()
                sent_text = msg.reply.call_args.args[0]
                self.assertNotIn("<<<MEMORY>>>", sent_text)
                self.assertIsInstance(
                    msg.reply.call_args.kwargs["allowed_mentions"],
                    discord.AllowedMentions,
                )

            # Second call should include saved behavior & stance in the system prompt.
            self.assertEqual(len(captured_messages), 2)
            second_system = captured_messages[1][0]["content"]
            self.assertIn("guarded", second_system)
            self.assertIn("rude and snappy", second_system)
            self.assertIn("cool, dry, and brief", second_system)
            self.assertIn("Tends to be impatient", second_system)

            await bot.close()


class WebSearchTest(unittest.IsolatedAsyncioTestCase):
    def test_format_search_results_strips_html_and_caps_length(self) -> None:
        results = [
            SearchResult(
                title="<b>Python</b> Docs",
                url="https://docs.python.org",
                snippet='<span class="searchmatch">Latest</span> release notes &amp; info ' + ("x" * 300),
                published="2026-11-29",
            )
        ]
        formatted = format_search_results("python docs", results, source="ddgs", max_chars=500)
        self.assertIn("Python Docs [2026-11-29]", formatted)
        self.assertIn("Latest release notes & info", formatted)
        self.assertNotIn("<span", formatted)
        self.assertLessEqual(len(formatted), 500)

    def test_serialize_assistant_message_preserves_thought_signature(self) -> None:
        msg = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query":"test"}'},
                        "extra_content": {"google": {"thought_signature": "sig_123"}},
                    }
                ],
            }
        )
        dumped = _serialize_assistant_message(msg)
        self.assertEqual(
            dumped["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "sig_123",
        )

    async def test_run_web_search_falls_back_to_wikipedia_when_ddgs_empty(self) -> None:
        with (
            patch("search._search_ddgs_sync", return_value=[]),
            patch(
                "search._search_wikipedia",
                new=AsyncMock(
                    return_value=[
                        SearchResult(
                            title="Python",
                            url="https://en.wikipedia.org/wiki/Python",
                            snippet="A programming language.",
                        )
                    ]
                ),
            ),
        ):
            out = await run_web_search("python")
        self.assertIn("source: wikipedia", out)
        self.assertIn("A programming language.", out)

    async def test_mention_bot_executes_web_search_tool_loop_and_thought_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = BotConfig(
                discord_token="dummy-token",
                api_key="dummy-key",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model="gemini-3.5-flash-lite",
                reasoning_effort="low",
                memory_file=Path(tmpdir) / "memory.json",
                cooldown_seconds=0.0,
                min_api_interval_seconds=0.0,
                search=SearchSettings(enabled=True),
            )
            bot = MentionBot(config)

            first_msg = ChatCompletionMessage.model_validate(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query":"latest python release","search_type":"news"}',
                            },
                            "extra_content": {"google": {"thought_signature": "sig_xyz"}},
                        }
                    ],
                }
            )
            second_msg = SimpleNamespace(content="Python 3.15.2 is the latest, good sir.", tool_calls=None)
            seen_payloads: list[dict[str, object]] = []
            calls = iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(message=first_msg, finish_reason="tool_calls")]),
                    SimpleNamespace(choices=[SimpleNamespace(message=second_msg, finish_reason="stop")]),
                ]
            )

            async def fake_create(**kwargs: object) -> object:
                seen_payloads.append(
                    {
                        "messages": [dict(m) for m in kwargs["messages"]],  # type: ignore[index]
                        "has_tools": "tools" in kwargs,
                    }
                )
                return next(calls)

            bot.llm.chat.completions.create = fake_create  # type: ignore[method-assign]

            with patch("bot.run_web_search", new=AsyncMock(return_value="1. Python 3.15.2 released")) as mock_ws:
                reply = await bot._generate_reply(
                    [
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": "Alex: what is the latest python release?"},
                    ]
                )

            mock_ws.assert_awaited_once()
            self.assertEqual(mock_ws.call_args.args[0], "latest python release")
            self.assertEqual(mock_ws.call_args.kwargs["search_type"], "news")
            self.assertEqual(reply, "Python 3.15.2 is the latest, good sir.")
            self.assertTrue(seen_payloads[0]["has_tools"])
            second_msgs = seen_payloads[1]["messages"]
            assert isinstance(second_msgs, list)
            self.assertEqual(
                second_msgs[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
                "sig_xyz",
            )
            self.assertEqual(second_msgs[3]["role"], "tool")
            self.assertEqual(second_msgs[3]["tool_call_id"], "call_abc")
            self.assertIn("Python 3.15.2 released", second_msgs[3]["content"])

            await bot.close()

    async def test_generate_reply_retries_without_tools_on_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = BotConfig(
                discord_token="dummy-token",
                api_key="dummy-key",
                base_url="https://example.com/v1",
                model="custom-no-tools",
                reasoning_effort=None,
                memory_file=Path(tmpdir) / "memory.json",
                cooldown_seconds=0.0,
                min_api_interval_seconds=0.0,
                search=SearchSettings(enabled=True),
            )
            bot = MentionBot(config)
            attempts = 0

            async def fake_create(**kwargs: object) -> object:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    self.assertIn("tools", kwargs)
                    raise BadRequestError("tools unsupported", response=_fake_response(400), body=None)
                self.assertNotIn("tools", kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback works!", tool_calls=None), finish_reason="stop")]
                )

            bot.llm.chat.completions.create = fake_create  # type: ignore[method-assign]
            reply = await bot._generate_reply([{"role": "user", "content": "hi"}])
            self.assertEqual(reply, "Fallback works!")
            self.assertEqual(attempts, 2)
            await bot.close()


if __name__ == "__main__":
    unittest.main()
