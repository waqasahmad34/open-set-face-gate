"""Alert delivery: a JSON-lines log and, optionally, Telegram.

Telegram credentials are read from the environment (or the git-ignored
``.env`` file), never from the config file, so they cannot be committed by
accident:

    TELEGRAM_BOT_TOKEN   token from @BotFather
    TELEGRAM_CHAT_ID     chat that receives alerts
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests


@dataclass
class AlertEvent:
    track_id: int
    frame_index: int
    best_score: float
    quality: float | None
    timestamp: float


class AlertSink:
    """Writes every alert to a JSON-lines file and saves a snapshot image."""

    def __init__(self, out_dir: str | Path = "runs/alerts") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "alerts.jsonl"

    def send(self, event: AlertEvent, snapshot_bgr: np.ndarray | None = None) -> Path | None:
        snap_path = None
        if snapshot_bgr is not None:
            snap_path = self.out_dir / f"alert_t{event.track_id}_f{event.frame_index}.jpg"
            cv2.imwrite(str(snap_path), snapshot_bgr)
        record = {**event.__dict__, "snapshot": str(snap_path) if snap_path else None}
        with self.log_path.open("a") as log:
            log.write(json.dumps(record) + "\n")
        return snap_path


class TelegramSink(AlertSink):
    """Same as :class:`AlertSink`, plus a Telegram photo message."""

    def __init__(self, out_dir: str | Path = "runs/alerts") -> None:
        super().__init__(out_dir)
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID")
        if not (self.token and self.chat_id):
            raise RuntimeError(
                "Telegram is on, but TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are not set in .env"
            )

    def send(self, event: AlertEvent, snapshot_bgr: np.ndarray | None = None) -> Path | None:
        snap_path = super().send(event, snapshot_bgr)
        caption = (
            f"Unknown person (track {event.track_id}) at "
            f"{time.strftime('%H:%M:%S', time.localtime(event.timestamp))}, "
            f"best match score {event.best_score:.2f}"
        )
        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        try:
            if snap_path:
                with snap_path.open("rb") as photo:
                    requests.post(
                        url,
                        data={"chat_id": self.chat_id, "caption": caption},
                        files={"photo": photo},
                        timeout=10,
                    )
            else:
                requests.post(
                    url.replace("sendPhoto", "sendMessage"),
                    data={"chat_id": self.chat_id, "text": caption},
                    timeout=10,
                )
        except requests.RequestException as exc:  # never crash the video loop
            print(f"[alert] Telegram delivery failed: {exc}")
        return snap_path
