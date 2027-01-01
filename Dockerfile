# Background Remover Telegram bot — Docker image for Railway (and any Docker host).
#
# Railway auto-detects a Dockerfile in the repo root and builds with it.
# rembg is a pure-Python + onnxruntime library: no system packages
# are needed. The models are downloaded ONCE during the build
# into /app/.rembg so no live photo ever pays for a download.
# rembg 2.x reads REMBG_HOME (default ~/.rembg); U2NET_HOME is ignored
# by this version, so REMBG_HOME is what pins the location.
# The model is warmed up once at startup (bot.py, background thread), so
# the first user photo never pays the model-load cost either.
#
# Runtime env (set in Railway, never in this file):
#   BOT_TOKEN, MODE=webhook, WEBHOOK_URL=https://<railway-domain>
# Railway injects $PORT; bot.py reads it (default 8443).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REMBG_HOME=/app/.rembg \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the models at build time so no live photo ever pays for a
# download. u2netp (~4 MB) is the default — fast on a shared CPU. u2net
# (~176 MB) is baked too, so REMBG_MODEL=u2net still works offline.
RUN python -c "from rembg import new_session; new_session('u2netp'); new_session('u2net')"

COPY bot.py bgremove.py ./

CMD ["python", "bot.py"]
