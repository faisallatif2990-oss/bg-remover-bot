"""Background Remover — standalone Telegram bot.

One tool, free and unlimited: send a photo, get a transparent PNG back.
Uses rembg (u2net model) — a free library, no paid API, no watermark,
no daily limit, no caps.

Token comes from env var BOT_TOKEN. No name is hard-coded anywhere.
Every user file is deleted from the server after processing.
"""
import asyncio
import io
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler, ContextTypes,
    MessageHandler, filters,
)

import bgremove
from bgremove import BgError

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", level=logging.INFO
)
log = logging.getLogger("bgremoverbot")

BOT_NAME = "Background Remover"  # neutral internal placeholder; real name set at deploy
WORKDIR = Path(os.environ.get("BGREMOVER_WORKDIR", Path(__file__).parent / "tmp"))
WORKDIR.mkdir(parents=True, exist_ok=True)
MAX_DOWNLOAD_MB = 20
MAX_UPLOAD_MB = 50
# Hard cap on one photo's processing. If inference ever stalls (e.g. a
# throttled CPU), the user gets a clear reply instead of "Working on it…"
# forever. Warm photos take ~1 s; 90 s is far above any legitimate time.
PROCESS_TIMEOUT_S = 90

# ---------------------------------------------------------------- menu
MENU = [
    ("removebg", "🎨 Remove Background"),
    ("help", "ℹ️ How it works"),
]

START_TEXT = (
    "👋 *Welcome to the Background Remover!*\n\n"
    "Send a photo and I will remove its background — free, unlimited, "
    "no watermark. You get a transparent PNG back, usually in just a few seconds.\n\n"
    "📌 *Limits:* send images up to 20 MB; results up to 50 MB.\n"
    "🔒 *Privacy:* your files are deleted from our server right after "
    "processing. We never keep them, and we never log what is inside them.\n\n"
    "Just send a photo, or tap below 👇"
)

HELP_TEXT = (
    "ℹ️ *How it works*\n\n"
    "1. Send a photo (as a photo or as a file — JPG, PNG, WebP, BMP, TIFF or HEIC).\n"
    "2. I remove the background and send you a transparent PNG.\n"
    "3. Use it for product photos, stickers, profile pictures — anything.\n\n"
    "Free, unlimited, no watermark — usually just a few seconds per photo.\n\n"
    "Limits: images up to 20 MB in, results up to 50 MB out. "
    "Your files are deleted right after processing.\n"
    "Stuck? Send /cancel to start over."
)

# ---------------------------------------------------------------- sessions
def new_session(user_id):
    tmp = WORKDIR / f"user_{user_id}_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    return {"files": [], "tmp": str(tmp)}


def get_session(context, user_id):
    s = context.user_data.get("session")
    if not s:
        s = new_session(user_id)
        context.user_data["session"] = s
    return s


def cleanup_session(context):
    s = context.user_data.pop("session", None)
    if s and s.get("tmp"):
        shutil.rmtree(s["tmp"], ignore_errors=True)


# ---------------------------------------------------------------- download cache
# Short-lived in-memory cache of result files, so the "⬇️ Download" button
# under a result can re-send the same file after the on-disk session files
# have been deleted. Entries expire after 15 minutes; the cache is capped
# (10 entries, at most 50 MB per file — Telegram's own upload cap).
_DOWNLOAD_CACHE = {}
_DOWNLOAD_TTL_S = 15 * 60
_DOWNLOAD_MAX_ENTRIES = 10


def _prune_download_cache():
    now = time.time()
    for key in [k for k, v in _DOWNLOAD_CACHE.items()
                if now - v["ts"] > _DOWNLOAD_TTL_S]:
        del _DOWNLOAD_CACHE[key]
    while len(_DOWNLOAD_CACHE) > _DOWNLOAD_MAX_ENTRIES:
        oldest = min(_DOWNLOAD_CACHE, key=lambda k: _DOWNLOAD_CACHE[k]["ts"])
        del _DOWNLOAD_CACHE[oldest]


def _cache_result(path, caption):
    """Store a result file's bytes for the Download button. Returns the key, or None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return None
    key = uuid.uuid4().hex[:12]
    _DOWNLOAD_CACHE[key] = {"data": data, "filename": os.path.basename(path),
                            "caption": caption, "ts": time.time()}
    _prune_download_cache()
    return key


def _download_kb(key):
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("⬇️ Download", callback_data=f"dl:{key}")]])


def menu_markup():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(label, callback_data=f"act:{key}")]
        for key, label in MENU
    ])


async def show_menu(update, context, text="What do you want to do? 👇"):
    if update.callback_query:
        await update.callback_query.edit_message_text(text, reply_markup=menu_markup())
    else:
        await update.message.reply_text(text, reply_markup=menu_markup())


# ---------------------------------------------------------------- file intake
async def on_file(update, context):
    """A photo or image file arrived — remove its background right away."""
    session = get_session(context, update.effective_user.id)
    msg = update.message

    tg_file, fname = None, None
    if msg.photo:
        tg_file = await msg.photo[-1].get_file()
        fname = f"photo_{msg.photo[-1].file_unique_id}.jpg"
    elif msg.document:
        tg_file = await msg.document.get_file()
        fname = msg.document.file_name or "file"
    else:
        await msg.reply_text("Please send a photo or an image file.")
        return

    size_mb = (tg_file.file_size or 0) / (1024 * 1024)
    if size_mb > MAX_DOWNLOAD_MB:
        await msg.reply_text(
            f"That file is {size_mb:.1f} MB — I can only download files up to "
            f"{MAX_DOWNLOAD_MB} MB. Please send a smaller image.")
        return

    ext = os.path.splitext(fname)[1].lower()
    allowed = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif",
               ".heic", ".heif", ".gif"}
    if ext not in allowed:
        await msg.reply_text(
            "That file won't work here. Please send an image "
            "(JPG, PNG, WebP, BMP, TIFF or HEIC).")
        return

    dest = os.path.join(session["tmp"], f"1_{fname}")
    await tg_file.download_to_drive(dest)
    session["files"] = [dest]
    await _do_process(update, context, session)


async def on_text(update, context):
    await update.message.reply_text(
        "Send me a photo and I will remove its background 👇",
        reply_markup=menu_markup())


# ---------------------------------------------------------------- processing
async def _do_process(update, context, session):
    msg = update.message or (update.callback_query.message if update.callback_query else None)
    src = session["files"][0]
    out = os.path.join(session["tmp"], "no_background.png")
    first_run = not bgremove.model_ready()
    note = ("⏳ Working on it… (first photo takes a little longer "
            "while the model loads, one time only)"
            if first_run else "⏳ Working on it…")
    if update.callback_query:
        try:
            await update.callback_query.edit_message_text(note)
        except Exception:
            pass
    else:
        await msg.reply_text(note)
    t_start = time.monotonic()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(bgremove.remove_background, src, out),
            timeout=PROCESS_TIMEOUT_S)
    except asyncio.TimeoutError:
        log.warning("processing timed out after %ss", PROCESS_TIMEOUT_S)
        await msg.reply_text(
            "❌ That photo is taking too long on our server "
            f"(over {PROCESS_TIMEOUT_S} seconds). Please try a smaller photo, or send /cancel.")
        cleanup_session(context)
        return
    except BgError as e:
        await msg.reply_text(f"❌ {e}\n\nTry again with a different photo, or send /cancel.")
        cleanup_session(context)
        return
    except Exception:
        log.exception("processing failed")
        await msg.reply_text(
            "❌ Something went wrong on our side. Please try again with a different photo.")
        cleanup_session(context)
        return
    caption = ("🎨 Background removed — transparent PNG, free and unlimited."
               "\n\n👆 Tap the file above to preview it, or tap ⬇️ Download to get it again.")
    key = _cache_result(result, caption)
    kb = _download_kb(key) if key else None
    try:
        with open(result, "rb") as f:
            await msg.reply_document(f, filename="no_background.png",
                                     caption=caption, reply_markup=kb)
    except Exception:
        log.exception("send failed")
        await msg.reply_text("❌ I made the file but couldn't send it (Telegram limit). Try a smaller image.")
    cleanup_session(context)
    dt = time.monotonic() - t_start
    log.info("photo done in %.2fs", dt)
    await msg.reply_text(f"✅ Done in {dt:.1f}s! Your file was deleted from our server.\n\nSend another photo any time 👇",
                         reply_markup=menu_markup())


# ---------------------------------------------------------------- callbacks & commands
async def on_callback(update, context):
    q = update.callback_query
    data = q.data
    if data == "act:removebg":
        await q.answer()
        await q.edit_message_text(
            "🎨 *Remove Background*\n\nSend a photo or image (JPG, PNG, WebP). "
            "Usually just a few seconds per photo.",
            parse_mode=ParseMode.MARKDOWN)
    elif data == "act:help":
        await q.answer()
        await q.edit_message_text(HELP_TEXT, parse_mode=ParseMode.MARKDOWN,
                                  reply_markup=menu_markup())
    elif data.startswith("dl:"):
        # Re-send a result file from the short-lived in-memory cache.
        key = data[3:]
        entry = _DOWNLOAD_CACHE.get(key)
        if not entry or time.time() - entry["ts"] > _DOWNLOAD_TTL_S:
            await q.answer("That download has expired — please send the photo again.",
                           show_alert=True)
            return
        await q.answer()
        await q.message.reply_document(io.BytesIO(entry["data"]),
                                       filename=entry["filename"],
                                       caption=entry["caption"],
                                       reply_markup=_download_kb(key))
    elif data == "cancel":
        await q.answer()
        cleanup_session(context)
        await q.edit_message_text("❌ Cancelled. Your files were deleted.\n\nSend a photo any time 👇",
                                  reply_markup=menu_markup())


async def cmd_start(update, context):
    cleanup_session(context)
    await update.message.reply_text(START_TEXT, parse_mode=ParseMode.MARKDOWN,
                                    reply_markup=menu_markup())


async def cmd_menu(update, context):
    await update.message.reply_text("Send a photo, or tap below 👇", reply_markup=menu_markup())


async def cmd_cancel(update, context):
    cleanup_session(context)
    await update.message.reply_text("❌ Cancelled. Your files were deleted.",
                                    reply_markup=menu_markup())


async def cmd_help(update, context):
    await update.message.reply_text(HELP_TEXT, parse_mode=ParseMode.MARKDOWN,
                                    reply_markup=menu_markup())


async def on_error(update, context):
    log.exception("update failed: %s", context.error)
    try:
        if update and update.effective_message:
            await update.effective_message.reply_text(
                "❌ Something went wrong. Please try again or send /cancel to start over.")
    except Exception:
        pass


def build_app():
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise SystemExit("BOT_TOKEN environment variable is not set.")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("menu", cmd_menu))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.ALL, on_file))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    return app


def _warmup_in_background():
    """Load the model + run one tiny inference in a background thread, so
    the first real photo never pays the load cost. Failures only log —
    the first photo then loads the model itself, as before."""
    try:
        bgremove.warmup()
    except Exception:
        log.exception("model warm-up failed; first photo will load it")


def main():
    mode = os.environ.get("MODE", "polling").lower()
    app = build_app()
    # Warm up in the background: the webhook/polling starts serving
    # immediately, and the model loads behind it.
    threading.Thread(target=_warmup_in_background, daemon=True).start()
    if mode == "webhook":
        url = os.environ.get("WEBHOOK_URL")
        port = int(os.environ.get("PORT", "8443"))
        path = os.environ.get("WEBHOOK_PATH", "/webhook")
        if not url:
            raise SystemExit("WEBHOOK_URL is required in webhook mode.")
        log.info("Starting webhook on port %s", port)
        app.run_webhook(listen="0.0.0.0", port=port, url_path=path.lstrip("/"),
                        webhook_url=url.rstrip("/") + path)
    else:
        log.info("Starting polling")
        app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
