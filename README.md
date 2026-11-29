# nerdmistral

A lightweight Discord bot that replies when `@mentioned`, reads the last 15 channel messages for context, keeps answers within 5 lines, searches the live web when needed (`web_search`), and maintains persistent per-user memory in `memory.json` so it remembers how people treat it and responds in kind.

## Setup

1. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Create `.env` from the example (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `DISCORD_TOKEN` and `MISTRAL_API_KEY` (or `GEMINI_API_KEY`) inside `.env`, and optionally set `OWNER_USER_IDS`.
   Make sure **Message Content Intent** is enabled for your bot in the Discord Developer Portal.

3. Run the bot:
   ```powershell
   .\.venv\Scripts\python.exe bot.py
   ```
   On startup, the bot automatically creates `memory.json` (or `MEMORY_FILE_PATH`) and updates it as people interact with it.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest test_bot.py -v
```
