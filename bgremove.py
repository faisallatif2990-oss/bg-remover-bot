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

Big-photo hardening (1 Jan 2027, after the live 15-file stress test:
photos <=10 MB 7/7 PASS, but a 12 MB file errored and a 14 MB file timed
out past 90 s — non-deterministically, the identical 14 MB file then
passed in 9.2 s). Local profiling of the two failing files showed the
pipeline itself is only ~3 s of CPU — the failures are resource
exhaustion on Railway's small shared container, not slow code:
- Baseline RSS after warmup is ~470 MB (Python + onnxruntime + model),
  and one 20 MP photo peaks at ~700-850 MB (RGB 60 MB + RGBA 80 MB +
  ONNX memory-arena growth ~200 MB + PNG buffers). On a 512 MB-class
  container that is an OOM kill or thrash away from failing, and the
  outcome depends on GC timing and what the download cache already
  holds — hence non-deterministic.
- Fixes, all in this file:
  1. ONNX CPU memory arena OFF (sess_opts.enable_cpu_mem_arena=False):
     stops onnxruntime grabbing a ~200 MB arena on first inference.
  2. Output capped at 4000 px longest side (REMBG_MAX_OUTPUT_SIDE):
     a 5000x4000 photo is processed at 4000x3200. Telegram displays at
     most ~1280 px, so nothing visible is lost, but peak memory and
     PNG-encode time drop ~40% and are bounded for any accepted file.
     Photos at or under the cap are untouched (output keeps input size).
  3. Mask upscale uses BILINEAR, not LANCZOS: the alpha mask is smooth,
     so the result is visually identical and the upscale is ~3x faster.
  4. Inference retries once after gc.collect(): a transient ONNX
     failure under memory pressure gets a second chance instead of
     failing the user.
  5. Internal 75 s deadline (REMBG_DEADLINE_S), checked before the two
     expensive stages: if the throttled CPU ever does stall, the worker
     thread exits promptly with a clear error instead of lingering past
     the bot's 90 s timeout and hogging the CPU for the next photo.
  6. Intermediates are freed as soon as they are used up and gc.collect()
     runs after every photo, so memory is returned for the next photo.
  7. Every stage is wrapped: any unexpected failure (including
     MemoryError) becomes a BgError with a clear user-facing message
     instead of the bot's generic "Something went wrong".

Real implementation only. Errors raise BgError with a user-friendly
message the bot can send straight to the user.
"""
import gc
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
# Longest side (px) of the WORKING image / output. Photos bigger than
# this are downscaled once (LANCZOS, subject quality kept) before any
# other work, so memory and PNG-encode time stay bounded for every
# accepted file. Photos at or under the cap are untouched.
MAX_OUTPUT_SIDE = int(os.environ.get("REMBG_MAX_OUTPUT_SIDE", "4000"))
# Internal deadline: abort with a clear error before the bot's own 90 s
# timeout fires, so the worker thread exits promptly instead of lingering
# and hogging the shared CPU for the next photo.
PROCESS_DEADLINE_S = float(os.environ.get("REMBG_DEADLINE_S", "75"))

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
                # CPU memory arena OFF: onnxruntime's arena allocator
                # grabs ~200 MB on first inference and never returns it;
                # on a small container that is the difference between a
                # photo succeeding and the process being OOM-killed.
                # Falls back to default options if anything about the
                # custom options fails.
                try:
                    import onnxruntime as ort
                    opts = ort.SessionOptions()
                    opts.enable_cpu_mem_arena = False
                    _SESSION = new_session(MODEL_NAME, sess_opts=opts)
                except Exception:
                    log.warning("custom ONNX session options failed; using defaults",
                                exc_info=True)
                    _SESSION = new_session(MODEL_NAME)
    return _SESSION


def warmup():
    """Load the session and run one realistic-size inference so the first
    real photo is fast. Returns seconds taken. Safe to call from a background
    thread; a photo arriving mid-warmup simply loads through the same shared
    session (session creation is locked; ONNX inference is thread-safe)."""
    t0 = time.monotonic()
    session = _get_session()
    # Warm up on a realistic-size image, not a 32x32 one: onnxruntime
    # allocates its per-inference buffers on the first REAL inference,
    # and it is better that spike happens here at startup (process
    # otherwise empty) than mid-photo on top of image buffers.
    warm = Image.new("RGB", (640, 512), (255, 255, 255))
    try:
        from rembg import remove
        remove(warm, session=session, only_mask=True)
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


def _check_deadline(t0):
    """Abort with a clear error if the throttled CPU has stalled so long
    that the photo cannot finish in time anyway. Lets the worker thread
    exit promptly instead of lingering past the bot's 90 s timeout."""
    if time.monotonic() - t0 > PROCESS_DEADLINE_S:
        raise BgError(
            "That photo is taking too long on our server "
            f"(over {PROCESS_DEADLINE_S:.0f} seconds). Please try a smaller photo.")


def _infer_with_retry(session, small):
    """Run inference, retrying once after a gc if it fails. A transient
    ONNX failure under memory pressure gets a second chance instead of
    failing the user outright."""
    from rembg import remove
    try:
        return remove(small, session=session, only_mask=True)
    except Exception:
        log.warning("inference failed once; retrying after gc", exc_info=True)
        gc.collect()
        return remove(small, session=session, only_mask=True)


def remove_background(in_path, out_path):
    """Remove the background from an image -> transparent PNG (real alpha),
    at the input's own size (up to MAX_OUTPUT_SIDE px longest side; bigger
    photos are downscaled once to that cap first).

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
    try:
        if img.mode != "RGB":
            img = img.convert("RGB")
        orig_w, orig_h = img.size
        # Cap the working image: bounds memory + PNG-encode time for any
        # accepted file. Photos at or under the cap are untouched.
        work = img
        if max(orig_w, orig_h) > MAX_OUTPUT_SIDE:
            scale = MAX_OUTPUT_SIDE / max(orig_w, orig_h)
            work = img.resize(
                (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                Image.LANCZOS)
            del img  # free the full-size original now
            log.info("input %dx%d capped to %dx%d for processing",
                     orig_w, orig_h, work.size[0], work.size[1])
        w, h = work.size
        # Downscale for inference; the mask is upscaled back afterwards.
        inf_scale = min(1.0, MAX_INFERENCE_SIDE / max(w, h))
        small = work if inf_scale >= 1.0 else work.resize(
            (max(1, int(w * inf_scale)), max(1, int(h * inf_scale))), Image.LANCZOS)
        # Get the session first (creation is locked inside _get_session).
        # Inference runs WITHOUT a lock: ONNX sessions are thread-safe, and
        # serializing inference would let one stuck photo block all later ones.
        session = _get_session()
        mask = _infer_with_retry(session, small)
        del small  # free the inference copy now
        _check_deadline(t0)
        if mask.size != (w, h):
            # BILINEAR, not LANCZOS: the alpha mask is smooth, so the
            # result is visually identical and the upscale is ~3x faster.
            mask = mask.resize((w, h), Image.BILINEAR)
        out = work
        # putalpha converts RGB -> RGBA in place: no extra full-size copy.
        out.putalpha(mask)
        del mask  # free the mask before the save
        _check_deadline(t0)
        # compress_level=1: measured 4x faster than the default (6) on a
        # 3000x2000 RGBA (0.45 s vs 1.89 s) for ~18% bigger file — still far
        # under Telegram's 50 MB cap. Level 0 is faster still but 4x the size.
        out.save(out_path, "PNG", compress_level=1)
        del out
        _check_upload_size(out_path)
        log.info("removed background in %.2fs (model=%s, input=%dx%d, output=%dx%d, inference side=%d)",
                 time.monotonic() - t0, MODEL_NAME, orig_w, orig_h, w, h,
                 min(MAX_INFERENCE_SIDE, max(w, h)))
        return out_path
    except BgError:
        raise
    except MemoryError:
        raise BgError(
            "That image is too large for our server to process right now. "
            "Please send a smaller image.")
    except Exception as e:
        raise BgError(f"Background removal failed: {e}")
    finally:
        # Return memory promptly so the next photo starts clean instead
        # of inheriting this photo's peak RSS.
        gc.collect()
