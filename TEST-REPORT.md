# Background Remover Bot — Test Report

Tested with real files and real rembg/u2net inference, plus mocked-Telegram handler tests.
Date: 2027-01-01. Python 3.12.3. rembg with onnxruntime (CPU).

## Summary: 13/13 PASS, 0 FAIL

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | 1. PNG in -> transparent PNG out | **PASS** | mode=RGBA, PNG magic ok=True, corner alpha=[0, 0, 0, 0], centre alpha=254, transparent fraction=0.78 |
| 2 | 2. JPG in -> transparent PNG out | **PASS** | mode=RGBA, corner alpha=[0, 0, 0, 0], centre alpha=254, transparent fraction=0.78 |
| 3 | 3. Output keeps input dimensions | **PASS** | input 400x300 -> output 400x300 |
| 4 | 4. Corrupt image rejected cleanly | **PASS** | clean error: Could not read this image. Send a JPG, PNG, WebP, BMP, TIFF or HEIC image. |
| 5 | 5. Second run reuses session | **PASS** | second inference took 0.9s, mode=RGBA |
| 6 | 6. model_ready() finds the downloaded model | **PASS** | model path exists=True (/home/hatch/.rembg/models/u2netp/u2netp.onnx) |
| 7 | H1. /start shows welcome | **PASS** | welcome mentions name=True, free=True |
| 8 | H2. Handler flow: photo -> transparent PNG | **PASS** | sent 1 document(s), filename=no_background.png, done msg=True, session cleaned=True |
| 9 | H3. Sent file is a real transparent PNG | **PASS** | sent file mode=RGBA, corner alpha=[0, 0, 0, 0], centre alpha=254, bytes=34926 |
| 10 | H4. Handler rejects non-image file | **PASS** | reply: That file won't work here. Please send an image (JPG, PNG, WebP, BMP, TIFF or HEIC). |
| 11 | H5. Handler rejects oversized file (>20 MB) | **PASS** | reply: That file is 25.0 MB — I can only download files up to 20 MB. Please send a smaller image. |
| 12 | H6. Download button re-sends the result | **PASS** | caption hint=True, re-sent same file=True |
| 13 | H7. Unknown download key shows an alert | **PASS** | answered=True, alert=True, text='That download has expired — please send the photo again.' |

## Notes
- Output is a real transparent PNG (RGBA, real alpha channel).
- Files are deleted from the server after processing (session tmp dirs removed in cleanup_session).
- Telegram size limits enforced: 20 MB download, 50 MB upload.
- The lightweight u2netp model (~4 MB) is the default; the Docker build pre-downloads it and u2net.
- Inference runs on a downscaled copy (max 640 px side); only the alpha mask is upscaled, so output keeps input size.
