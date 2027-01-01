"""Background removal with rembg — free, unlimited, no watermark.

Speed design (measured 1 Jan 2027, warm, 4-vCPU VM):
- rembg runs inference at 320x320 internally whatever the input size, so
  the model itself decides the speed. The full u2net model (~176 MB) takes
  ~1.3-2.7 s per photo warm; the lightweight u2netp model (~4 MB) takes
  ~0.5-0.9 s — so u2netp is the default. REMBG_MODEL env switches back.
- Inference runs on a downscaled copy (longest side 640 px) and only the
  alpha mask is upscaled back to full resolution, then composited onto the
  original pixels — so the output keeps the input size (test 3) while the
  mask resize / PNG work stays bounded for huge photos.
- The session is warmed once at startup (warmup()), so no user photo pays
  the model-load cost. The model file is baked into the Docker image, so
  Railway never downloads it at runtime.

Real implementation only. Errors raise BgError with a user-friendly
message the bot can send straight to the user.
"""
import logging
import os
import threading
import time

from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:
    HEIF_OK = False

log = logging.getLogger("bgremoverbot.bgremove")


class BgError(Exception):
    """User-facing error (message is safe to send to the user as-is)."""


MAX_UPLOAD_MB = 50

MODEL_NAME = os.environ.get("REMBG_MODEL", "u2netp")
# Longest side (px) of the copy inference runs on. The alpha mask is
# upscaled back to full resolution, so output size is unaffected.
MAX_INFERENCE_SIDE = int(os.environ.get("REMBG_MAX_SIDE", "640"))

_SESSION = None
# Guards session CREATION only. Inference itself is deliberately NOT
# serialized: ONNX InferenceSession.run is thread-safe, and a lock around
# inference means one stuck photo blocks every later photo forever.
# (Live 1 Jan 10:36-10:47: 3 of 6 photos hung 3+ min, alternating.)
_CREATE_LOCK = threading.Lock()


def _model_path(model=None):
    """Where rembg 2.x keeps a model: <REMBG_HOME>/models/<name>/<name>.onnx
    (REMBG_HOME defaults to $XDG_CACHE_HOME/rembg, else ~/.rembg)."""
    name = model or MODEL_NAME
    home = os.environ.get("REMBG_HOME")
    if not home:
        xdg = os.environ.get("XDG_CACHE_HOME")
        home = os.path.join(xdg, "rembg") if xdg else os.path.expanduser("~/.rembg")
    return os.path.join(home, "models", name, f"{name}.onnx")


def model_ready():
    """True when the model file is already on disk (no first-run download)."""
    return os.path.exists(_model_path())


def _get_session():
    global _SESSION
    if _SESSION is None:
        with _CREATE_LOCK:
            if _SESSION is None:
                try:
                    from rembg import new_session
                except ImportError:
                    raise BgError(
                        "Background remover is not installed on this server. Please try again later.")
                # Model file is baked into the Docker image; this only
                # builds the ONNX session (no download at runtime).
                _SESSION = new_session(MODEL_NAME)
    return _SESSION


def warmup():
    """Load the session and run one tiny inference so the first real photo
    is fast. Returns seconds taken. Safe to call from a background thread;
    a photo arriving mid-warmup simply loads through the same shared
    session (session creation is locked; ONNX inference is thread-safe)."""
    t0 = time.monotonic()
    session = _get_session()
    tiny = Image.new("RGB", (32, 32), (255, 255, 255))
    try:
        from rembg import remove
        remove(tiny, session=session, only_mask=True)
    except Exception:
        log.exception("warm-up inference failed")
        raise
    secs = time.monotonic() - t0
    log.info("model warm-up done in %.1fs (model=%s)", secs, MODEL_NAME)
    return secs


def _check_upload_size(path):
    if os.path.getsize(path) / (1024 * 1024) > MAX_UPLOAD_MB:
        raise BgError(
            f"Result is {os.path.getsize(path) / (1024 * 1024):.1f} MB — Telegram bots can only "
            f"send files up to {MAX_UPLOAD_MB} MB. Try a smaller image."
        )


def remove_background(in_path, out_path):
    """Remove the background from an image -> transparent PNG (real alpha),
    at the input's own size.

    Returns out_path. Raises BgError with a user-friendly message on failure.
    """
    t0 = time.monotonic()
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
    if img.mode != "RGB":
        img = img.convert("RGB")
    orig_size = img.size
    try:
        from rembg import remove
    except ImportError:
        raise BgError(
            "Background remover is not installed on this server. Please try again later.")
    # Downscale for inference; the mask is upscaled back afterwards.
    w, h = orig_size
    scale = min(1.0, MAX_INFERENCE_SIDE / max(w, h))
    small = img if scale >= 1.0 else img.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    # Get the session first (creation is locked inside _get_session).
    # Inference runs WITHOUT a lock: ONNX sessions are thread-safe, and
    # serializing inference would let one stuck photo block all later ones.
    session = _get_session()
    try:
        mask = remove(small, session=session, only_mask=True)
    except Exception as e:
        raise BgError(f"Background removal failed: {e}")
    if mask.size != orig_size:
        mask = mask.resize(orig_size, Image.LANCZOS)
    out = img.copy()
    out.putalpha(mask)
    # compress_level=1: measured 4x faster than the default (6) on a
    # 3000x2000 RGBA (0.45 s vs 1.89 s) for ~18% bigger file — still far
    # under Telegram's 50 MB cap. Level 0 is faster still but 4x the size.
    out.save(out_path, "PNG", compress_level=1)
    _check_upload_size(out_path)
    log.info("removed background in %.2fs (model=%s, input=%dx%d, inference side=%d)",
             time.monotonic() - t0, MODEL_NAME, w, h, max(small.size))
    return out_path
