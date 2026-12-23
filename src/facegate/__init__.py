"""facegate: quality-gated open-set face recognition with unknown-person alerting.

The package is organised by pipeline stage:

    detect   -> find faces and 5 landmarks (SCRFD)
    align    -> warp each face to the standard 112x112 ArcFace crop
    quality  -> score how reliable a face is; the gate passes or skips it
    embed    -> turn a face crop into a 512-d identity embedding (ArcFace)
    gallery  -> enrolled identities and cosine matching
    decision -> open-set rule: KNOWN / UNKNOWN / LOW_QUALITY
    track    -> follow faces across frames and decide when to alert
    alert    -> deliver alerts (log file, Telegram)
    pipeline -> glue for a live video stream

Offline evaluation lives in ``facegate.data`` and ``facegate.eval``.
"""

__version__ = "0.1.0"
