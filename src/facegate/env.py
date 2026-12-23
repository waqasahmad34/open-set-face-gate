"""Settings for the live demo, read from environment variables or a ``.env`` file.

Copy ``.env.example`` to ``.env`` and edit it (``facegate setup`` does the
copy). Variables already set in the shell win over the file, so nothing in
``.env`` can override a value you export yourself. ``.env`` is git-ignored,
which keeps the Telegram token out of the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

# Name -> default used when neither the shell nor .env sets it.
DEFAULTS = {
    "FACEGATE_CONFIG": "configs/calibrated.yaml",  # thresholds calibrated in the paper
    "FACEGATE_CAMERA": "0",  # webcam index, or a video file path / stream URL
    "FACEGATE_PEOPLE_DIR": "people",  # captured enrolment photos, one folder per person
    "FACEGATE_GALLERY": "gallery/gallery",  # enrolled templates (.npy + .json)
    "FACEGATE_CAPTURE_COUNT": "5",  # photos taken per person by `facegate capture`
    "FACEGATE_DISPLAY": "true",  # show the camera window
    "FACEGATE_SAVE_VIDEO": "",  # e.g. runs/demo.mp4 to record the live session
    "FACEGATE_TELEGRAM": "false",  # send alerts to Telegram
    "TELEGRAM_BOT_TOKEN": "",
    "TELEGRAM_CHAT_ID": "",
}


def load_dotenv(path: str | Path = ".env") -> None:
    """Read ``KEY=value`` lines into ``os.environ`` without overriding existing values."""
    path = Path(path)
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()  # allow trailing comments
        os.environ.setdefault(key, value)


def get(name: str) -> str:
    """Value of a setting: shell, then .env, then the default above."""
    return os.environ.get(name) or DEFAULTS.get(name, "")


def flag(name: str) -> bool:
    """A true/false setting (true, 1, yes, on)."""
    return get(name).strip().lower() in {"1", "true", "yes", "on"}
