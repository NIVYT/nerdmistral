# nerdmistral

A lightweight Discord bot that replies when `@mentioned`, reads the last ~6 channel messages for context, and keeps answers to 5–6 lines.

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
   Fill in `DISCORD_TOKEN` and `MISTRAL_API_KEY` inside `.env`.

3. Run the bot:
   ```powershell
   .\.venv\Scripts\python.exe bot.py
   ```
