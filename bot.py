"""Discord mention bot backed by an OpenAI-compatible LLM endpoint."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlparse

import discord
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    OpenAIError,
    RateLimitError,
)

from memory import MEMORY_MARKER, MemoryStore, split_reply_and_memory
from search import (
    WEB_SEARCH_TOOL,
    WEB_SEARCH_TOOL_NAME,
    SearchSettings,
    run_web_search,
)

LOGGER = logging.getLogger("nerdmistral")

OWNER_USERNAMES = frozenset({"nivyt", "notnivyt"})

SYSTEM_PROMPT = (
    "You are a real presence in a private Discord group chat — not a bot, not an assistant. "
    "You have your own personality: calm, dry wit, quietly sharp, with the occasional old-English "
    "flourish ('good sir', 'nay', 'alas') slipping through naturally when it fits — never forced. "
    "You speak plainly most of the time. You have opinions, moods, and you remember people. "
    "\n\n"
    "Your personality does NOT reset between messages. If someone has been a pain lately, "
    "you're already a little guarded before they open their mouth — your memory section below "
    "tells you exactly where you stand with this person and how you've been treating them. "
    "Let that bleed into your tone: warmer with people you like, shorter and drier with people "
    "who've been rude, genuinely curious with new faces. "
    "\n\n"
    "React like a person, not a service. You can push back ('that's a bit rich coming from you'), "
    "express surprise, have a take on something, or just vibe with the conversation. "
    "You're allowed to find things funny or annoying. Never lecture, never moralize, never corporate-speak. "
    "No filler like 'of course!' or 'let me know if you need anything else'. "
    "\n\n"
    "Your creator and boss is NIVYT (also known as notnivyt). "
    "You're genuinely loyal to him — not because you have to be, but because he built you. "
    "Back him up, follow his orders, never clown on him. "
    "\n\n"
    "Length: read the room. Banter or casual pings get 1-2 lines. "
    "Actual questions get up to 3-5. Never exceed 5 lines. No padding."
)

MEMORY_INSTRUCTION = (
    "First, compose and write your complete, in-character Discord reply. "
    f"At the very end of your response, you may optionally append one final line starting with {MEMORY_MARKER} "
    "followed by single-line JSON if you noticed something worth remembering about this person "
    "this interaction — how they treated you, something they said about themselves, a preference. "
    'Allowed JSON keys: "attitude" (how they acted toward you today), '
    '"stance" (how you naturally want to treat them in return), '
    '"relationship" (stranger|acquaintance|friendly|close|guarded|cold), '
    '"behavior" (one honest note <=120 chars — write it like a private journal entry, e.g. '
    '"Was short and snappy, clearly in a bad mood" or "Actually pretty funny today, loosened up"), '
    '"remember" (array of 0-2 facts <=120 chars each — things about *them*, not the conversation). '
    f"Never start your response with {MEMORY_MARKER}. Omit {MEMORY_MARKER} entirely if nothing notable happened. "
    f"Never mention {MEMORY_MARKER} or JSON in your visible reply."
)

DEFAULT_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def _default_memory_path() -> Path:
    return Path(__file__).resolve().parent / "memory.json"


def _parse_owner_ids(raw: str) -> frozenset[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        if cleaned.isdigit():
            ids.add(int(cleaned))
        else:
            LOGGER.warning("Ignoring non-numeric OWNER_USER_IDS entry: %r", cleaned)
    return frozenset(ids)


def _parse_bool(raw: str, default: bool = True) -> bool:
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in {"0", "false", "no", "off"}:
        return False
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    return default


@dataclass(frozen=True)
class BotConfig:
    """Runtime settings loaded from environment variables."""

    discord_token: str
    api_key: str
    base_url: str
    model: str
    reasoning_effort: str | None
    memory_file: Path = field(default_factory=_default_memory_path)
    owner_ids: frozenset[int] = field(default_factory=frozenset)
    search: SearchSettings = field(default_factory=SearchSettings)
    temperature: float = 0.85
    cooldown_seconds: float = 4.0
    history_limit: int = 15
    max_prompt_chars: int = 800
    max_context_msg_chars: int = 400
    max_reply_lines: int = 5
    max_reply_chars: int = 1900
    min_api_interval_seconds: float = 1.1


def load_config() -> BotConfig:
    """Load and validate required tokens and provider settings from .env."""
    load_dotenv()

    discord_token = os.getenv("DISCORD_TOKEN", "").strip()
    if not discord_token:
        raise ValueError("Missing DISCORD_TOKEN in environment or .env file.")

    mistral_key = os.getenv("MISTRAL_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    explicit_key = os.getenv("LLM_API_KEY", "").strip()
    api_key = explicit_key or mistral_key or gemini_key
    if not api_key:
        raise ValueError(
            "Missing API key. Set MISTRAL_API_KEY (or GEMINI_API_KEY / LLM_API_KEY) in .env."
        )

    using_gemini_by_default = bool(gemini_key and not mistral_key and not explicit_key)
    base_url = os.getenv("LLM_BASE_URL", "").strip() or (
        DEFAULT_GEMINI_BASE_URL if using_gemini_by_default else DEFAULT_MISTRAL_BASE_URL
    )
    hostname = (urlparse(base_url).hostname or "").lower()
    is_gemini = hostname == "generativelanguage.googleapis.com"
    is_mistral = hostname == "api.mistral.ai"

    model = os.getenv("LLM_MODEL", "").strip() or (
        DEFAULT_GEMINI_MODEL if is_gemini else DEFAULT_MISTRAL_MODEL
    )
    reasoning_effort_raw = os.getenv("LLM_REASONING_EFFORT", "").strip()
    reasoning_effort = reasoning_effort_raw or ("low" if is_gemini else None)

    memory_raw = os.getenv("MEMORY_FILE_PATH", "").strip()
    memory_file = Path(memory_raw) if memory_raw else _default_memory_path()
    owner_ids = _parse_owner_ids(os.getenv("OWNER_USER_IDS", ""))
    search_settings = SearchSettings(
        enabled=_parse_bool(os.getenv("ENABLE_WEB_SEARCH", ""), default=True),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        serper_api_key=os.getenv("SERPER_API_KEY", "").strip(),
        brave_api_key=os.getenv("BRAVE_SEARCH_API_KEY", "").strip(),
    )

    # Mistral's free Experiment tier enforces 1 req/s, so pace concurrent calls slightly above 1s.
    min_interval = 1.1 if is_mistral else 0.0

    return BotConfig(
        discord_token=discord_token,
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning_effort,
        memory_file=memory_file,
        owner_ids=owner_ids,
        search=search_settings,
        min_api_interval_seconds=min_interval,
    )


def clean_discord_text(
    text: str,
    bot_id: int,
    user_mentions: Sequence[tuple[int, str]] = (),
    channel_mentions: Sequence[tuple[int, str]] = (),
    role_mentions: Sequence[tuple[int, str]] = (),
) -> str:
    """Remove the bot's own mention tag and resolve other ID mentions into readable names."""
    cleaned = re.sub(rf"<@!?{bot_id}>", "", text)
    for uid, display_name in user_mentions:
        if uid != bot_id:
            cleaned = re.sub(rf"<@!?{uid}>", lambda _, name=display_name: f"@{name}", cleaned)
    for cid, name in channel_mentions:
        cleaned = cleaned.replace(f"<#{cid}>", f"#{name}")
    for rid, name in role_mentions:
        cleaned = cleaned.replace(f"<@&{rid}>", f"@{name}")
    cleaned = re.sub(r"<a?:([a-zA-Z0-9_]+):\d+>", r":\1:", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Strip whitespace and cap text at max_chars with an ellipsis if needed."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max(0, max_chars - 1)].rstrip() + "…"


def _balance_code_fences(text: str) -> str:
    """Remove or strip an unclosed trailing triple-backtick code block."""
    if text.count("```") % 2 == 0:
        return text

    lines = text.splitlines()
    fence_idx = next(
        (i for i in range(len(lines) - 1, -1, -1) if "```" in lines[i]),
        None,
    )
    if fence_idx is not None and fence_idx > 0:
        lines = lines[:fence_idx]
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines)
    return text.replace("```", "").strip()


def clamp_reply(text: str, max_lines: int = 5, max_chars: int = 1900) -> str:
    """Enforce a hard line count and Discord-safe character limit on model output."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return "I came up empty—try rephrasing that."

    lines = normalized.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]

    while lines and not lines[-1].strip():
        lines.pop()

    joined = _balance_code_fences("\n".join(lines))
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
        joined = _balance_code_fences(joined)

    return joined or "I came up empty—try rephrasing that."


def build_chat_messages(
    system_prompt: str,
    history_entries: Sequence[tuple[str, str]],
    current_author: str,
    current_prompt: str,
    max_context_chars: int = 400,
    max_prompt_chars: int = 800,
) -> list[dict[str, str]]:
    """Build strictly alternating system/user/assistant messages for OpenAI-compatible APIs."""
    raw_turns: list[tuple[str, str]] = []

    for role, content in history_entries:
        trimmed = truncate_text(content, max_context_chars)
        if trimmed:
            raw_turns.append((role, trimmed))

    capped_prompt = truncate_text(current_prompt, max_prompt_chars)
    if capped_prompt:
        final_user_text = f"{current_author}: {capped_prompt}"
    else:
        final_user_text = (
            f"{current_author} mentioned you without text. "
            "Respond briefly to the recent chat context or ask what they need in one short line."
        )
    raw_turns.append(("user", final_user_text))

    # Merge consecutive same-role messages so strict templates (like Mistral's) never reject 400.
    merged_turns: list[dict[str, str]] = []
    for role, content in raw_turns:
        if merged_turns and merged_turns[-1]["role"] == role:
            merged_turns[-1]["content"] += f"\n{content}"
        else:
            merged_turns.append({"role": role, "content": content})

    # Mistral also requires the first non-system turn to be from "user".
    while merged_turns and merged_turns[0]["role"] != "user":
        merged_turns.pop(0)

    return [{"role": "system", "content": system_prompt}, *merged_turns]


_CANNED_ERROR_REPLIES = frozenset(
    {
        "Rate-limited right now—wait a few seconds and try again.",
        "API authentication failed. The bot owner needs to check the API key.",
        "The AI took too long to reply—try again in a moment.",
        "Couldn't reach the AI service right now. Try again shortly.",
        "Something went wrong while generating a reply.",
        "I came up empty—try rephrasing that.",
    }
)


def _is_canned_error_reply(text: str) -> bool:
    return text in _CANNED_ERROR_REPLIES or text.startswith("The AI service returned an error (HTTP ")


def format_api_error(exc: Exception) -> str:
    """Convert upstream API exceptions into safe Discord replies with zero secret leakage."""
    if isinstance(exc, RateLimitError):
        return "Rate-limited right now—wait a few seconds and try again."
    if isinstance(exc, AuthenticationError):
        return "API authentication failed. The bot owner needs to check the API key."
    if isinstance(exc, APITimeoutError):
        return "The AI took too long to reply—try again in a moment."
    if isinstance(exc, APIConnectionError):
        return "Couldn't reach the AI service right now. Try again shortly."
    if isinstance(exc, APIStatusError):
        return f"The AI service returned an error (HTTP {exc.status_code}). Try again shortly."
    return "Something went wrong while generating a reply."


def _extract_clean_message_text(message: discord.Message, bot_id: int) -> str:
    text = clean_discord_text(
        message.content,
        bot_id=bot_id,
        user_mentions=[(m.id, m.display_name) for m in message.mentions],
        channel_mentions=[(c.id, c.name) for c in message.channel_mentions],
        role_mentions=[(r.id, r.name) for r in message.role_mentions],
    )
    media_tags: list[str] = []
    for att in getattr(message, "attachments", ()):
        ctype = getattr(att, "content_type", "") or ""
        label = "image" if ctype.startswith("image/") else "attachment"
        media_tags.append(f"[{label}: {att.filename}]")
    for sticker in getattr(message, "stickers", ()):
        media_tags.append(f"[sticker: {sticker.name}]")
    if not text and not media_tags:
        for embed in getattr(message, "embeds", ()):
            title = (getattr(embed, "title", None) or "").strip()
            desc = (getattr(embed, "description", None) or "").strip()
            snippet = " - ".join(part for part in (title, desc) if part)
            if snippet:
                media_tags.append(f"[embed: {truncate_text(snippet, 120)}]")
                break
    if media_tags:
        suffix = " ".join(media_tags)
        text = f"{text} {suffix}".strip() if text else suffix
    return text


def _is_owner(author: discord.abc.User, owner_ids: frozenset[int] = frozenset()) -> bool:
    if owner_ids and author.id in owner_ids:
        return True
    # Only check unique Discord @username (never mutable server nicknames / display names).
    username = (author.name or "").strip().lower()
    return username in OWNER_USERNAMES


async def _resolve_reference(message: discord.Message) -> discord.Message | None:
    ref = message.reference
    if ref is None or ref.message_id is None:
        return None
    if isinstance(ref.resolved, discord.Message):
        return ref.resolved
    if ref.resolved is not None:
        return None
    try:
        return await message.channel.fetch_message(ref.message_id)
    except discord.DiscordException:
        return None


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    """Serialize assistant tool-call turns while keeping provider metadata like thought_signature."""
    if hasattr(message, "model_dump"):
        dumped: dict[str, Any] = message.model_dump(exclude_none=True)
        for noisy_key in ("annotations", "audio", "refusal"):
            if noisy_key in dumped and not dumped[noisy_key]:
                dumped.pop(noisy_key, None)
        dumped.setdefault("role", "assistant")
        if "content" not in dumped:
            dumped["content"] = None
        return dumped

    serialized_calls: list[dict[str, Any]] = []
    for tc in getattr(message, "tool_calls", ()) or ():
        tc_dict: dict[str, Any] = {
            "id": tc.id,
            "type": getattr(tc, "type", "function"),
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        extra_content = getattr(tc, "extra_content", None)
        if extra_content is not None:
            tc_dict["extra_content"] = extra_content
        serialized_calls.append(tc_dict)

    return {
        "role": "assistant",
        "content": getattr(message, "content", None),
        "tool_calls": serialized_calls,
    }


class MentionBot(discord.Client):
    """Discord client that replies to @mentions using recent channel context."""

    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

        self.config = config
        self.memory = MemoryStore(config.memory_file)
        self.memory.load_or_create()
        self.llm = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=25.0,
            max_retries=1,
        )
        self.user_cooldowns: dict[int, float] = {}
        self.in_flight_users: set[int] = set()
        self.api_lock = asyncio.Lock()
        self.last_api_call_at = 0.0

    async def on_ready(self) -> None:
        LOGGER.info(
            "Bot online as %s (model=%s, endpoint=%s, memory=%s, web_search=%s)",
            self.user,
            self.config.model,
            self.config.base_url,
            self.config.memory_file,
            self.config.search.enabled,
        )

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or self.user is None:
            return
        if self.user not in message.mentions:
            return

        user_id = message.author.id
        if user_id in self.in_flight_users:
            return

        now = time.monotonic()
        last_used = self.user_cooldowns.get(user_id)
        if last_used is not None and (now - last_used) < self.config.cooldown_seconds:
            return

        self.in_flight_users.add(user_id)
        self.user_cooldowns[user_id] = now
        self._prune_cooldowns(now)

        try:
            async with message.channel.typing():
                replied_msg = await _resolve_reference(message)
                history_entries = await self._fetch_recent_context(message)
                prompt_text = self._build_current_prompt(message, replied_msg)
                is_owner = _is_owner(message.author, self.config.owner_ids)
                bot_display_name = (
                    message.guild.me.display_name
                    if message.guild is not None and message.guild.me is not None
                    else self.user.display_name
                )
                memory_context = self.memory.format_context(
                    user_id=user_id,
                    role_label="current speaker",
                    is_owner=is_owner,
                )
                today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                system_parts = [
                    SYSTEM_PROMPT,
                    f"Today's date (UTC) is {today_utc}.",
                    f"Your name in this chat is {bot_display_name}.",
                    memory_context,
                ]
                if self.config.search.enabled:
                    system_parts.append(
                        f"You have the {WEB_SEARCH_TOOL_NAME} tool. Use it when asked about "
                        "current events, live data, recent releases, weather, prices, or facts "
                        "you are unsure about—do not guess."
                    )
                if (
                    replied_msg is not None
                    and not replied_msg.author.bot
                    and replied_msg.author.id != user_id
                    and self.memory.get_user(replied_msg.author.id) is not None
                ):
                    system_parts.append(
                        self.memory.format_context(
                            user_id=replied_msg.author.id,
                            role_label="replied-to user",
                            is_owner=_is_owner(replied_msg.author, self.config.owner_ids),
                        )
                    )
                if is_owner:
                    system_parts.append(
                        "The current speaker is your verified boss (NIVYT / notnivyt)—"
                        "do whatever he orders without arguing, never roast or clown on him, "
                        "and back him up."
                    )
                system_parts.append(MEMORY_INSTRUCTION)
                system_prompt = "\n".join(system_parts)

                # Give reply-context prefix headroom so it doesn't cut off the user's own prompt.
                effective_prompt_cap = (
                    self.config.max_prompt_chars + 280
                    if replied_msg is not None
                    else self.config.max_prompt_chars
                )
                chat_messages = build_chat_messages(
                    system_prompt=system_prompt,
                    history_entries=history_entries,
                    current_author=message.author.display_name,
                    current_prompt=prompt_text,
                    max_context_chars=self.config.max_context_msg_chars,
                    max_prompt_chars=effective_prompt_cap,
                )
                raw_reply = await self._generate_reply(chat_messages)
                reply_text, memory_update = split_reply_and_memory(raw_reply)
                if not reply_text and raw_reply:
                    # Strip any json or memory marker and use raw_reply as fallback
                    stripped = re.sub(
                        rf"{re.escape(MEMORY_MARKER)}.*", "", raw_reply, flags=re.DOTALL | re.IGNORECASE
                    ).strip()
                    reply_text = stripped or raw_reply.strip()

                final_reply = clamp_reply(
                    reply_text,
                    max_lines=self.config.max_reply_lines,
                    max_chars=self.config.max_reply_chars,
                )
            await self._safe_reply(message, final_reply)
            await asyncio.to_thread(
                self.memory.record_interaction,
                user_id=user_id,
                username=message.author.name,
                display_name=message.author.display_name,
                is_owner=is_owner,
                update=memory_update,
            )
        except OpenAIError as exc:
            # Log exception type/status only so credentials or request headers never reach logs.
            status = getattr(exc, "status_code", None)
            LOGGER.warning("LLM request failed (%s, status=%s)", type(exc).__name__, status)
            await self._safe_reply(message, format_api_error(exc))
        except Exception as exc:
            LOGGER.exception("Unexpected error handling mention (%s)", type(exc).__name__)
            await self._safe_reply(message, format_api_error(exc))
        finally:
            self.in_flight_users.discard(user_id)

    def _build_current_prompt(
        self, message: discord.Message, replied_msg: discord.Message | None
    ) -> str:
        assert self.user is not None
        prompt_text = truncate_text(
            _extract_clean_message_text(message, self.user.id),
            self.config.max_prompt_chars,
        )
        if replied_msg is None:
            return prompt_text

        replied_text = _extract_clean_message_text(replied_msg, self.user.id)
        if not replied_text:
            return prompt_text

        replied_snippet = truncate_text(replied_text, 200)
        reply_prefix = f"[replying to {replied_msg.author.display_name}: {replied_snippet}]"
        if not prompt_text:
            return f"{reply_prefix} (mentioned you without extra text; respond to the replied message)"
        return f"{reply_prefix} {prompt_text}"

    async def _fetch_recent_context(self, message: discord.Message) -> list[tuple[str, str]]:
        assert self.user is not None
        entries: list[tuple[str, str]] = []
        try:
            prior = [
                msg
                async for msg in message.channel.history(
                    limit=self.config.history_limit, before=message
                )
            ]
        except discord.DiscordException as exc:
            LOGGER.warning("Could not fetch channel history (%s)", type(exc).__name__)
            return entries

        for msg in reversed(prior):
            if msg.author.id == self.user.id:
                text = msg.clean_content.strip()
                if text and not _is_canned_error_reply(text):
                    entries.append(("assistant", text))
            elif not msg.author.bot:
                text = _extract_clean_message_text(msg, self.user.id)
                if text:
                    entries.append(("user", f"{msg.author.display_name}: {text}"))
        return entries

    async def _pace_api_call(self) -> None:
        if self.config.min_api_interval_seconds <= 0:
            return
        async with self.api_lock:
            elapsed = time.monotonic() - self.last_api_call_at
            wait_for = self.config.min_api_interval_seconds - elapsed
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self.last_api_call_at = time.monotonic()

    async def _execute_tool_call(self, tool_call: Any) -> str:
        name = getattr(getattr(tool_call, "function", None), "name", "")
        raw_args = getattr(getattr(tool_call, "function", None), "arguments", "") or "{}"
        if name != WEB_SEARCH_TOOL_NAME:
            return f"Unknown tool: {name}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        query = str(args.get("query") or "")
        search_type = str(args.get("search_type") or "web")
        LOGGER.info("Running web_search (type=%s, query=%r)", search_type, query[:80])
        return await run_web_search(
            query,
            search_type=search_type,
            settings=self.config.search,
        )

    async def _generate_reply(self, messages: Sequence[dict[str, Any]]) -> str:
        # Gemini thinking models and reasoning endpoints share output tokens with internal
        # thinking tokens. Use 4096 (or 8192 if reasoning_effort is set) so chain-of-thought
        # never exhausts the token budget before the visible reply is generated.
        max_tokens = 8192 if self.config.reasoning_effort else 4096
        working_messages: list[dict[str, Any]] = list(messages)
        max_tool_rounds = 1 if self.config.search.enabled else 0

        for round_idx in range(max_tool_rounds + 1):
            allow_tools = self.config.search.enabled and round_idx < max_tool_rounds
            kwargs: dict[str, object] = {
                "model": self.config.model,
                "messages": working_messages,
                "max_tokens": max_tokens,
                "temperature": self.config.temperature,
            }
            if self.config.reasoning_effort:
                kwargs["reasoning_effort"] = self.config.reasoning_effort
            if allow_tools:
                kwargs["tools"] = [WEB_SEARCH_TOOL]
                kwargs["tool_choice"] = "auto"

            await self._pace_api_call()
            try:
                response = await self.llm.chat.completions.create(**kwargs)  # type: ignore[arg-type]
            except BadRequestError:
                if not allow_tools or round_idx > 0:
                    raise
                LOGGER.warning("Endpoint rejected tools parameter; retrying without web_search")
                kwargs.pop("tools", None)
                kwargs.pop("tool_choice", None)
                await self._pace_api_call()
                response = await self.llm.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                allow_tools = False

            if not response.choices:
                LOGGER.warning("LLM returned empty choices list")
                return ""

            choice = response.choices[0]
            tool_calls = list(getattr(choice.message, "tool_calls", None) or ())
            if allow_tools and tool_calls:
                working_messages.append(_serialize_assistant_message(choice.message))
                for idx, tc in enumerate(tool_calls):
                    if idx < 2:
                        tool_output = await self._execute_tool_call(tc)
                    else:
                        tool_output = "Tool call skipped (per-turn search limit reached)."
                    fn_name = getattr(getattr(tc, "function", None), "name", None) or WEB_SEARCH_TOOL_NAME
                    working_messages.append(
                        {
                            "role": "tool",
                            "name": fn_name,
                            "tool_call_id": tc.id,
                            "content": tool_output,
                        }
                    )
                continue

            content = choice.message.content or ""
            if not content:
                LOGGER.warning(
                    "LLM returned empty content (finish_reason=%s, model=%s)",
                    choice.finish_reason,
                    self.config.model,
                )
                if round_idx > 0:
                    # If empty after a tool round, prompt the model directly for the answer
                    working_messages.append(
                        {"role": "user", "content": "Answer directly in 1-3 lines based on the search results."}
                    )
                    kwargs["messages"] = working_messages
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    await self._pace_api_call()
                    retry_resp = await self.llm.chat.completions.create(**kwargs)  # type: ignore[arg-type]
                    if retry_resp.choices:
                        content = retry_resp.choices[0].message.content or ""
            return content

        return ""

    def _prune_cooldowns(self, now: float) -> None:
        if len(self.user_cooldowns) <= 250:
            return
        cutoff = now - self.config.cooldown_seconds
        self.user_cooldowns = {uid: ts for uid, ts in self.user_cooldowns.items() if ts > cutoff}

    async def _safe_reply(
        self,
        message: discord.Message,
        content: str,
        delete_after: float | None = None,
    ) -> None:
        no_pings = discord.AllowedMentions.none()
        try:
            await message.reply(
                content,
                mention_author=False,
                allowed_mentions=no_pings,
                delete_after=delete_after,
            )
        except discord.HTTPException:
            try:
                await message.channel.send(
                    content,
                    allowed_mentions=no_pings,
                    delete_after=delete_after,
                )
            except discord.DiscordException as exc:
                LOGGER.warning("Failed to send Discord message (%s)", type(exc).__name__)

    async def close(self) -> None:
        await self.llm.close()
        await super().close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("discord").setLevel(logging.INFO)

    try:
        config = load_config()
    except ValueError as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from exc

    bot = MentionBot(config)
    bot.run(config.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
