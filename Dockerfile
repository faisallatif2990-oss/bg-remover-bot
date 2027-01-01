# Background Remover Telegram bot — Docker image for Railway (and any Docker host).
#
# Railway auto-detects a Dockerfile in the repo root and builds with it.
# rembg (u2net) is a pure-Python + onnxruntime library: no system packages
# are needed. The u2net model (~176 MB) is downloaded ONCE during the build
# into /app/.rembg so the first live use is fast (no first-run download).
# rembg 2.x reads REMBG_HOME (default ~/.rembg); U2NET_HOME is ignored
# by this version, so REMBG_HOME is what pins the location.
#
# Runtime env (set in Railway, never in this file):
#   BOT_TOKEN, MODE=webhook, WEBHOOK_URL=https://<railway-domain>
# Railway injects $PORT; bot.py reads it (default 8443).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REMBG_HOME=/app/.rembg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the u2net model at build time so the first live photo is fast.
RUN python -c "from rembg import new_session; new_session('u2net')"

COPY bot.py bgremove.py ./

CMD ["python", "bot.py"]
