"""Background removal with rembg (u2net) — free, unlimited, no watermark.

Real implementation only. Errors raise BgError with a user-friendly
message the bot can send straight to the user.
"""
import os
import threading

from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:
    HEIF_OK = False


class BgError(Exception):
    """User-facing error (message is safe to send to the user as-is)."""


MAX_UPLOAD_MB = 50

MODEL_NAME = os.environ.get("REMBG_MODEL", "u2net")

_SESSION = None
_SESSION_LOCK = threading.Lock()


def _model_path():
    """Where rembg 2.x keeps the model: <REMBG_HOME>/models/<name>/<name>.onnx
    (REMBG_HOME defaults to $XDG_CACHE_HOME/rembg, else ~/.rembg)."""
    home = os.environ.get("REMBG_HOME")
    if not home:
        xdg = os.environ.get("XDG_CACHE_HOME")
        home = os.path.join(xdg, "rembg") if xdg else os.path.expanduser("~/.rembg")
    return os.path.join(home, "models", MODEL_NAME, f"{MODEL_NAME}.onnx")


def model_ready():
    """True when the u2net model file is already on disk (no first-run download)."""
    return os.path.exists(_model_path())


def _get_session():
    global _SESSION
    if _SESSION is None:
        try:
            from rembg import new_session
        except ImportError:
            raise BgError(
                "Background remover is not installed on this server. Please try again later.")
        # First call downloads the model (~176 MB) if it is not on disk yet.
        _SESSION = new_session(MODEL_NAME)
    return _SESSION


def _check_upload_size(path):
    if os.path.getsize(path) / (1024 * 1024) > MAX_UPLOAD_MB:
        raise BgError(
            f"Result is {os.path.getsize(path) / (1024 * 1024):.1f} MB — Telegram bots can only "
            f"send files up to {MAX_UPLOAD_MB} MB. Try a smaller image."
        )


def remove_background(in_path, out_path):
    """Remove the background from an image -> transparent PNG (real alpha).

    Returns out_path. Raises BgError with a user-friendly message on failure.
    """
    ext = os.path.splitext(in_path)[1].lower()
    if ext in (".heic", ".heif") and not HEIF_OK:
        raise BgError(
            "HEIC support is not installed on this server. Send JPG/PNG/WebP instead.")
    try:
        img = Image.open(in_path)
        img.load()
    except Exception:
        raise BgError(
            "Could not read this image. Send a JPG, PNG, WebP, BMP, TIFF or HEIC image.")
    if img.mode == "P":
        img = img.convert("RGB")
    try:
        from rembg import remove
    except ImportError:
        raise BgError(
            "Background remover is not installed on this server. Please try again later.")
    with _SESSION_LOCK:
        session = _get_session()
        try:
            out = remove(img, session=session)
        except Exception as e:
            raise BgError(f"Background removal failed: {e}")
    if out.mode != "RGBA":
        out = out.convert("RGBA")
    out.save(out_path, "PNG")
    _check_upload_size(out_path)
    return out_path
