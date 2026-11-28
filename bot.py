"""Discord mention bot backed by an OpenAI-compatible LLM endpoint."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import os
import re
import time

import discord
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

LOGGER = logging.getLogger("nerdmistral")

OWNER_USERNAMES = frozenset({"nivyt", "notnivyt"})

SYSTEM_PROMPT = (
    "You're hanging out in a private Discord group chat. Use simple, everyday English "
    "with just a light sprinkle of noble, Shakespeare-style flavor here and there—"
    "easy to read, never heavy or hard to understand (only occasional light touches like "
    "'good sir', 'my lord', 'nay', or 'alas', not full old English). "
    "Keep a calm, classy vibe: polite, composed, and witty when it fits, never toxic or trashy. "
    "No corporate polish or filler like 'let me know if you need anything'. "
    "Your boss and creator is NIVYT (also known as notnivyt). Always be loyal to him, "
    "follow his orders, back him up, and never roast or disrespect him. "
    "Read the recent channel messages for context, and reply directly to the person who pinged you. "
    "Keep it short: 1-2 lines for casual chat, 3-5 lines max if needed. Never go above 5 lines."
)

DEFAULT_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class BotConfig:
    """Runtime settings loaded from environment variables."""

    discord_token: str
    api_key: str
    base_url: str
    model: str
    reasoning_effort: str | None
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
    is_gemini = "generativelanguage.googleapis.com" in base_url

    model = os.getenv("LLM_MODEL", "").strip() or (
        DEFAULT_GEMINI_MODEL if is_gemini else DEFAULT_MISTRAL_MODEL
    )
    reasoning_effort_raw = os.getenv("LLM_REASONING_EFFORT", "").strip()
    reasoning_effort = reasoning_effort_raw or ("low" if is_gemini else None)

    # Mistral's free Experiment tier enforces 1 req/s, so pace concurrent calls slightly above 1s.
    min_interval = 1.1 if "api.mistral.ai" in base_url else 0.0

    return BotConfig(
        discord_token=discord_token,
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning_effort,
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
            cleaned = re.sub(rf"<@!?{uid}>", f"@{display_name}", cleaned)
    for cid, name in channel_mentions:
        cleaned = cleaned.replace(f"<#{cid}>", f"#{name}")
    for rid, name in role_mentions:
        cleaned = cleaned.replace(f"<@&{rid}>", f"@{name}")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Strip whitespace and cap text at max_chars with an ellipsis if needed."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max(0, max_chars - 1)].rstrip() + "…"


def clamp_reply(text: str, max_lines: int = 6, max_chars: int = 1900) -> str:
    """Enforce a hard line count and Discord-safe character limit on model output."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return "I came up empty—try rephrasing that."

    lines = normalized.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]

    while lines and not lines[-1].strip():
        lines.pop()

    # Avoid leaving an unclosed triple-backtick code block if a reply was clamped mid-block.
    joined = "\n".join(lines)
    if joined.count("```") % 2 == 1:
        fence_idx = next(
            (i for i in range(len(lines) - 1, -1, -1) if "```" in lines[i]),
            None,
        )
        if fence_idx is not None and fence_idx > 0:
            lines = lines[:fence_idx]
            while lines and not lines[-1].strip():
                lines.pop()
            joined = "\n".join(lines)
        else:
            joined = joined.replace("```", "").strip()

    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"

    return joined or "I came up empty—try rephrasing that."


def build_chat_messages(
    system_prompt: str,
    history_entries: Sequence[tuple[str, str]],
    current_author: str,
    current_prompt: str,
    max_context_chars: int = 300,
    max_prompt_chars: int = 500,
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
    if media_tags:
        suffix = " ".join(media_tags)
        text = f"{text} {suffix}".strip() if text else suffix
    return text


def _is_owner(author: discord.abc.User) -> bool:
    candidates = {
        (author.name or "").strip().lower(),
        (getattr(author, "global_name", None) or "").strip().lower(),
        (author.display_name or "").strip().lower(),
    }
    return bool(candidates & OWNER_USERNAMES)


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


class MentionBot(discord.Client):
    """Discord client that replies to @mentions using recent channel context."""

    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

        self.config = config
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
            "Bot online as %s (model=%s, endpoint=%s)",
            self.user,
            self.config.model,
            self.config.base_url,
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
                system_prompt = (
                    f"{SYSTEM_PROMPT}\n"
                    f"Your name in this server is {self.user.display_name}.\n"
                    f"You are replying to {message.author.display_name} right now."
                )
                if _is_owner(message.author):
                    system_prompt += (
                        "\nThis message is from your boss (NIVYT / notnivyt)—"
                        "do whatever he orders without arguing, never roast or clown on him, "
                        "and back him up."
                    )
                chat_messages = build_chat_messages(
                    system_prompt=system_prompt,
                    history_entries=history_entries,
                    current_author=message.author.display_name,
                    current_prompt=prompt_text,
                    max_context_chars=self.config.max_context_msg_chars,
                    max_prompt_chars=self.config.max_prompt_chars,
                )
                raw_reply = await self._generate_reply(chat_messages)
                final_reply = clamp_reply(
                    raw_reply,
                    max_lines=self.config.max_reply_lines,
                    max_chars=self.config.max_reply_chars,
                )
            await self._safe_reply(message, final_reply)
        except Exception as exc:
            # Log exception type/status only so credentials or request headers never reach logs.
            status = getattr(exc, "status_code", None)
            LOGGER.warning("Reply failed (%s, status=%s)", type(exc).__name__, status)
            await self._safe_reply(message, format_api_error(exc))
        finally:
            self.in_flight_users.discard(user_id)

    def _build_current_prompt(
        self, message: discord.Message, replied_msg: discord.Message | None
    ) -> str:
        assert self.user is not None
        prompt_text = _extract_clean_message_text(message, self.user.id)
        if replied_msg is None:
            return prompt_text

        replied_text = _extract_clean_message_text(replied_msg, self.user.id)
        if not replied_text:
            return prompt_text

        replied_snippet = truncate_text(replied_text, 200)
        reply_prefix = f"[replying to {replied_msg.author.display_name}: {replied_snippet}]"
        return f"{reply_prefix} {prompt_text}".strip()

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
                if text:
                    entries.append(("assistant", text))
            elif not msg.author.bot:
                text = _extract_clean_message_text(msg, self.user.id)
                if text:
                    entries.append(("user", f"{msg.author.display_name}: {text}"))
        return entries

    async def _generate_reply(self, messages: list[dict[str, str]]) -> str:
        # Gemini thinking models share max_tokens with hidden thinking tokens, so leave headroom.
        max_tokens = 2048 if self.config.reasoning_effort else 350
        kwargs: dict[str, object] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.reasoning_effort:
            kwargs["reasoning_effort"] = self.config.reasoning_effort

        async with self.api_lock:
            if self.config.min_api_interval_seconds > 0:
                elapsed = time.monotonic() - self.last_api_call_at
                wait_for = self.config.min_api_interval_seconds - elapsed
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
            try:
                response = await self.llm.chat.completions.create(**kwargs)  # type: ignore[arg-type]
            finally:
                self.last_api_call_at = time.monotonic()

        return response.choices[0].message.content or ""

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
        try:
            await message.reply(content, mention_author=False, delete_after=delete_after)
        except discord.HTTPException:
            try:
                await message.channel.send(content, delete_after=delete_after)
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
