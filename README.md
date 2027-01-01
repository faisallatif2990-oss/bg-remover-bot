# Background Remover — standalone Telegram bot

One tool, free and unlimited: send a photo, get a transparent PNG back.

- **Engine:** rembg (u2net model) — free library, no paid API, no watermark,
  no daily limit, no caps.
- **Input:** JPG, PNG, WebP, BMP, TIFF, HEIC (up to 20 MB).
- **Output:** transparent PNG with a real alpha channel (up to 50 MB).
- **Privacy:** every user file is deleted from the server right after
  processing; nothing about file contents is logged.
- **Model:** the u2net model (~176 MB) is downloaded once during the Docker
  build (`REMBG_HOME=/app/.rembg`), so the first live photo is fast. If the
  model is ever missing at runtime, rembg downloads it on first use and the
  bot tells the user the first photo takes a little longer.

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
BOT_TOKEN=<token from BotFather> .venv/bin/python bot.py   # polling
```

## Tests

```bash
.venv/bin/python run_tests.py
```

Real fixtures, real inference: a test image in, transparent PNG out, with
checks that the alpha channel exists and background pixels are actually
transparent. Report is written to `TEST-REPORT.md`.

## Deploy (not done yet)

1. Create the bot with BotFather (`/newbot`) — pick a free handle first.
2. Push to a GitHub repo, deploy on Railway from the Dockerfile.
3. Set Railway variables: `BOT_TOKEN`, `MODE=webhook`,
   `WEBHOOK_URL=https://<railway-domain>`.
4. Live-test: send a photo, check the transparent PNG comes back.
