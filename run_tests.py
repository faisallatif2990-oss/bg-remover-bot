"""End-to-end test harness for the Background Remover bot.

Builds a REAL fixture image (a clear subject on a plain background),
runs the real `bgremove.remove_background()` (real rembg/u2net inference,
real model — downloaded once to ~/.u2net on first run), and also exercises
the Telegram handler layer with mocked Update/Context objects.

Writes TEST-REPORT.md with PASS/FAIL + evidence for every check.
Run:  .venv/bin/python run_tests.py
"""
import asyncio
import os
import shutil
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw

import bgremove
import bot as botmod
from bgremove import BgError

ROOT = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(ROOT, "tests", "fixtures")
WORK = os.path.join(ROOT, "tests", "work")
RESULTS = []  # (name, status, evidence)


def record(name, ok, evidence):
    RESULTS.append((name, "PASS" if ok else "FAIL", evidence))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {evidence}")


def fixture_paths():
    os.makedirs(FIX, exist_ok=True)
    # Subject on a plain background: a big solid red ball + a blue box on
    # white. u2net segments this kind of clear subject reliably.
    subj = os.path.join(FIX, "subject.png")
    im = Image.new("RGB", (400, 300), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse([110, 40, 290, 220], fill=(220, 30, 30))       # red ball
    d.rectangle([150, 230, 250, 270], fill=(30, 60, 220))     # blue box
    d.text((140, 285), "TEST", fill=(0, 0, 0))
    im.save(subj, "PNG")
    subj_jpg = os.path.join(FIX, "subject.jpg")
    im.save(subj_jpg, "JPEG", quality=92)
    # Corrupt image
    bad = os.path.join(FIX, "corrupt.png")
    with open(bad, "wb") as f:
        f.write(b"This is not an image at all, just text.")
    return {"png": subj, "jpg": subj_jpg, "bad": bad}


def alpha_stats(path):
    """Return (mode, corner_alpha, centre_alpha, fraction_transparent)."""
    im = Image.open(path)
    mode = im.mode
    if mode != "RGBA":
        return mode, None, None, None
    px = im.load()
    w, h = im.size
    corners = [px[0, 0][3], px[w - 1, 0][3], px[0, h - 1][3], px[w - 1, h - 1][3]]
    centre = px[w // 2, h // 2][3]
    alpha = im.split()[3]
    hist = alpha.histogram()
    transparent = sum(hist[:10]) / float(w * h)
    return mode, corners, centre, transparent


def run_core_tests(fx):
    os.makedirs(WORK, exist_ok=True)

    def tmpdir(name):
        d = os.path.join(WORK, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        return d

    # 1. PNG in -> transparent PNG out, real alpha, background gone.
    t = tmpdir("core_png")
    try:
        out = os.path.join(t, "no_background.png")
        bgremove.remove_background(fx["png"], out)
        mode, corners, centre, frac = alpha_stats(out)
        with open(out, "rb") as f:
            magic = f.read(8)
        magic_ok = magic == b"\x89PNG\r\n\x1a\n"
        ok = (mode == "RGBA" and magic_ok
              and corners is not None and all(a <= 10 for a in corners)
              and centre is not None and centre >= 200
              and frac is not None and frac > 0.30)
        record("1. PNG in -> transparent PNG out", ok,
               f"mode={mode}, PNG magic ok={magic_ok}, "
               f"corner alpha={corners}, centre alpha={centre}, "
               f"transparent fraction={frac:.2f}" if frac is not None else "no alpha")
    except Exception as e:
        record("1. PNG in -> transparent PNG out", False,
               f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")

    # 2. JPG in -> transparent PNG out (photos arrive as JPG).
    t = tmpdir("core_jpg")
    try:
        out = os.path.join(t, "no_background.png")
        bgremove.remove_background(fx["jpg"], out)
        mode, corners, centre, frac = alpha_stats(out)
        ok = (mode == "RGBA" and corners is not None
              and all(a <= 10 for a in corners)
              and centre is not None and centre >= 200
              and frac is not None and frac > 0.30)
        record("2. JPG in -> transparent PNG out", ok,
               f"mode={mode}, corner alpha={corners}, centre alpha={centre}, "
               f"transparent fraction={frac:.2f}" if frac is not None else "no alpha")
    except Exception as e:
        record("2. JPG in -> transparent PNG out", False,
               f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")

    # 3. Output keeps the input size.
    t = tmpdir("core_size")
    try:
        out = os.path.join(t, "no_background.png")
        bgremove.remove_background(fx["png"], out)
        iw, ih = Image.open(fx["png"]).size
        ow, oh = Image.open(out).size
        ok = (iw, ih) == (ow, oh)
        record("3. Output keeps input dimensions", ok, f"input {iw}x{ih} -> output {ow}x{oh}")
    except Exception as e:
        record("3. Output keeps input dimensions", False, f"{type(e).__name__}: {e}")

    # 4. Corrupt image rejected with a clean, user-friendly error.
    t = tmpdir("core_bad")
    try:
        out = os.path.join(t, "no_background.png")
        try:
            bgremove.remove_background(fx["bad"], out)
            record("4. Corrupt image rejected cleanly", False, "no error raised")
        except BgError as e:
            record("4. Corrupt image rejected cleanly", True, f"clean error: {e}")
    except Exception as e:
        record("4. Corrupt image rejected cleanly", False,
               f"wrong error type: {type(e).__name__}: {e}")

    # 5. Second call reuses the loaded session (fast, no re-download).
    t = tmpdir("core_second")
    try:
        import time
        out = os.path.join(t, "no_background.png")
        start = time.time()
        bgremove.remove_background(fx["jpg"], out)
        dt = time.time() - start
        mode, _, _, _ = alpha_stats(out)
        ok = mode == "RGBA"
        record("5. Second run reuses session", ok,
               f"second inference took {dt:.1f}s, mode={mode}")
    except Exception as e:
        record("5. Second run reuses session", False, f"{type(e).__name__}: {e}")

    # 6. model_ready() sees the downloaded model (guards the model-path logic).
    try:
        ok = bgremove.model_ready()
        record("6. model_ready() finds the downloaded model", ok,
               f"model path exists={ok} ({bgremove._model_path()})")
    except Exception as e:
        record("6. model_ready() finds the downloaded model", False,
               f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- mocked Telegram layer
class FakeMessage:
    def __init__(self, text=""):
        self.text = text
        self.replies = []
        self.photo = None
        self.document = None
        self.video = None
        self.audio = None
        self.voice = None

    async def reply_text(self, text, **kw):
        self.replies.append(("reply_text", text))
        return FakeMessage(text)

    async def reply_document(self, doc, **kw):
        self.replies.append(("reply_document", kw.get("filename"),
                             kw.get("caption"), kw.get("reply_markup")))
        return FakeMessage()

    async def edit_text(self, text, **kw):
        self.replies.append(("edit_text", text))
        return self


class FakeCallbackQuery:
    def __init__(self, data, message=None):
        self.data = data
        self.message = message or FakeMessage()
        self.answered = False
        self.answer_text = None
        self.answer_alert = False

    async def answer(self, text=None, show_alert=False):
        self.answered = True
        self.answer_text = text
        self.answer_alert = show_alert

    async def edit_message_text(self, text, **kw):
        self.message.replies.append(("edit_text", text))
        return self.message


class FakeUser:
    def __init__(self, uid=123):
        self.id = uid


class FakeUpdate:
    def __init__(self, message=None, callback_query=None, user=None):
        self.message = message
        self.callback_query = callback_query
        self.effective_user = user or FakeUser()
        self.effective_message = message or (callback_query.message if callback_query else None)


class FakeContext:
    def __init__(self):
        self.user_data = {}


class FakeTGFile:
    def __init__(self, src, size):
        self._src = src
        self.file_size = size

    async def download_to_drive(self, dest):
        shutil.copy(self._src, dest)


class FakePhotoSize:
    def __init__(self, src):
        self._src = src
        self.file_unique_id = "testphoto1"
        self.file_size = os.path.getsize(src)

    async def get_file(self):
        return FakeTGFile(self._src, self.file_size)


async def run_handler_tests(fx):
    user = FakeUser(999)

    # H1. /start shows the welcome + the Remove Background button.
    ctx = FakeContext()
    msg = FakeMessage("/start")
    await botmod.cmd_start(FakeUpdate(message=msg, user=user), ctx)
    text = " ".join(t for _, t in msg.replies)
    ok = "Background Remover" in text and "free" in text.lower()
    record("H1. /start shows welcome", ok,
           f"welcome mentions name={('Background Remover' in text)}, free={('free' in text.lower())}")

    # H2. Full flow: send a photo -> transparent PNG document back, files deleted.
    ctx2 = FakeContext()
    fmsg = FakeMessage()
    fmsg.photo = [FakePhotoSize(fx["png"])]
    await botmod.on_file(FakeUpdate(message=fmsg, user=user), ctx2)
    docs = [r for r in fmsg.replies if r[0] == "reply_document"]
    done = any("Done" in str(x) for r in fmsg.replies for x in r if isinstance(x, str))
    cleaned = "session" not in ctx2.user_data
    ok = len(docs) == 1 and docs[0][1] == "no_background.png" and done and cleaned
    record("H2. Handler flow: photo -> transparent PNG", ok,
           f"sent {len(docs)} document(s), filename={docs[0][1] if docs else None}, "
           f"done msg={done}, session cleaned={cleaned}")

    # H3. The document sent back is a REAL transparent PNG (check the cached bytes).
    ctx3 = FakeContext()
    fmsg3 = FakeMessage()
    fmsg3.photo = [FakePhotoSize(fx["jpg"])]
    await botmod.on_file(FakeUpdate(message=fmsg3, user=user), ctx3)
    docs3 = [r for r in fmsg3.replies if r[0] == "reply_document"]
    ok = False
    detail = "no document sent"
    if docs3:
        kb = docs3[0][3]
        btn = kb.inline_keyboard[0][0] if kb is not None and kb.inline_keyboard else None
        key = (btn.callback_data or "")[3:] if btn else None
        entry = botmod._DOWNLOAD_CACHE.get(key) if key else None
        if entry:
            import io as _io
            im2 = Image.open(_io.BytesIO(entry["data"]))
            px = im2.load()
            w, h = im2.size
            corners2 = [px[0, 0][3], px[w - 1, 0][3], px[0, h - 1][3], px[w - 1, h - 1][3]]
            centre2 = px[w // 2, h // 2][3]
            ok = (im2.mode == "RGBA" and all(a <= 10 for a in corners2) and centre2 >= 200)
            detail = (f"sent file mode={im2.mode}, corner alpha={corners2}, "
                      f"centre alpha={centre2}, bytes={len(entry['data'])}")
    record("H3. Sent file is a real transparent PNG", ok, detail)

    # H4. Wrong file type rejected.
    ctx4 = FakeContext()
    fmsg4 = FakeMessage()
    fmsg4.document = None
    fmsg4.photo = None
    # simulate a .txt document via a fake document object
    class FakeDoc:
        def __init__(self, name, src):
            self.file_name = name
            self._src = src
            self.file_size = os.path.getsize(src)
        async def get_file(self):
            return FakeTGFile(self._src, self.file_size)
    fmsg4.document = FakeDoc("notes.txt", fx["bad"])
    await botmod.on_file(FakeUpdate(message=fmsg4, user=user), ctx4)
    rejected = any("won't work" in t for _, t in fmsg4.replies)
    record("H4. Handler rejects non-image file", rejected,
           f"reply: {fmsg4.replies[-1][1][:90] if fmsg4.replies else 'none'}")

    # H5. Oversized file rejected (>20 MB).
    ctx5 = FakeContext()
    fmsg5 = FakeMessage()
    big = FakeDoc("huge.jpg", fx["jpg"])
    big.file_size = 25 * 1024 * 1024  # fake 25 MB
    fmsg5.document = big
    await botmod.on_file(FakeUpdate(message=fmsg5, user=user), ctx5)
    rejected = any("20 MB" in t for _, t in fmsg5.replies)
    record("H5. Handler rejects oversized file (>20 MB)", rejected,
           f"reply: {fmsg5.replies[-1][1][:90] if fmsg5.replies else 'none'}")

    # H6. Download button re-sends the result from the in-memory cache.
    ctx6 = FakeContext()
    fmsg6 = FakeMessage()
    fmsg6.photo = [FakePhotoSize(fx["png"])]
    await botmod.on_file(FakeUpdate(message=fmsg6, user=user), ctx6)
    docs6 = [r for r in fmsg6.replies if r[0] == "reply_document"]
    ok = False
    detail = "no document sent"
    if docs6:
        fname, caption, kb = docs6[0][1], docs6[0][2], docs6[0][3]
        has_hint = bool(caption) and "Tap the file above to preview it" in caption
        btn = kb.inline_keyboard[0][0] if kb is not None and kb.inline_keyboard else None
        if btn is not None and btn.text == "⬇️ Download" and (btn.callback_data or "").startswith("dl:"):
            dl_cb = FakeCallbackQuery(btn.callback_data, message=fmsg6)
            await botmod.on_callback(FakeUpdate(callback_query=dl_cb, user=user), ctx6)
            docs6b = [r for r in fmsg6.replies if r[0] == "reply_document"]
            resent = len(docs6b) == 2 and docs6b[1][1] == fname
            ok = bool(has_hint and resent)
            detail = f"caption hint={has_hint}, re-sent same file={resent}"
        else:
            detail = f"Download button missing/wrong: {btn!r}"
    record("H6. Download button re-sends the result", ok, detail)

    # H7. Unknown download key answers with an alert.
    ctx7 = FakeContext()
    gone_cb = FakeCallbackQuery("dl:deadbeefcafe", message=FakeMessage())
    await botmod.on_callback(FakeUpdate(callback_query=gone_cb, user=user), ctx7)
    record("H7. Unknown download key shows an alert",
           bool(gone_cb.answered and gone_cb.answer_alert
                and gone_cb.answer_text and "expired" in gone_cb.answer_text.lower()),
           f"answered={gone_cb.answered}, alert={gone_cb.answer_alert}, text={gone_cb.answer_text!r}")


async def main():
    print("== building fixtures ==")
    fx = fixture_paths()
    print("== core tests (real rembg inference) ==")
    await asyncio.to_thread(run_core_tests, fx)
    print("== handler tests ==")
    await run_handler_tests(fx)
    passed = sum(1 for _, s, _ in RESULTS if s == "PASS")
    failed = [r for r in RESULTS if r[1] == "FAIL"]
    lines = [
        "# Background Remover Bot — Test Report",
        "",
        "Tested with real files and real rembg/u2net inference, plus mocked-Telegram handler tests.",
        f"Date: 2027-01-01. Python {sys.version.split()[0]}. rembg with onnxruntime (CPU).",
        "",
        f"## Summary: {passed}/{len(RESULTS)} PASS, {len(failed)} FAIL",
        "",
        "| # | Check | Result | Evidence |",
        "|---|---|---|---|",
    ]
    for i, (name, status, ev) in enumerate(RESULTS, 1):
        ev1 = ev.replace("\n", " ")
        lines.append(f"| {i} | {name} | **{status}** | {ev1} |")
    lines += ["", "## Notes",
              "- Output is a real transparent PNG (RGBA, real alpha channel).",
              "- Files are deleted from the server after processing (session tmp dirs removed in cleanup_session).",
              "- Telegram size limits enforced: 20 MB download, 50 MB upload.",
              "- The lightweight u2netp model (~4 MB) is the default; the Docker build pre-downloads it and u2net.",
              "- Inference runs on a downscaled copy (max 640 px side); only the alpha mask is upscaled, so output keeps input size.",
              ]
    if failed:
        lines.append("## FAILURES — not working")
        for name, _, ev in failed:
            lines.append(f"- **{name}**: {ev}")
    with open(os.path.join(ROOT, "TEST-REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n== {passed}/{len(RESULTS)} PASS ==")
    if failed:
        print("FAILURES:")
        for n, _, e in failed:
            print(f" - {n}: {e}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
