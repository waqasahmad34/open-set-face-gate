"""The .env loader: comments, quotes, and the shell taking priority."""

from facegate import env


def test_load_dotenv(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text(
        "# comment\nFACEGATE_CAMERA=1  # external\nexport FACEGATE_TELEGRAM=true\n"
        'TELEGRAM_CHAT_ID="123 456"\nFACEGATE_PEOPLE_DIR=from_file\n'
    )
    for k in ("FACEGATE_CAMERA", "FACEGATE_TELEGRAM", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FACEGATE_PEOPLE_DIR", "from_shell")
    env.load_dotenv(f)
    assert env.get("FACEGATE_CAMERA") == "1"
    assert env.flag("FACEGATE_TELEGRAM")
    assert env.get("TELEGRAM_CHAT_ID") == "123 456"
    assert env.get("FACEGATE_PEOPLE_DIR") == "from_shell"  # shell wins


def test_defaults(monkeypatch):
    monkeypatch.delenv("FACEGATE_CONFIG", raising=False)
    assert env.get("FACEGATE_CONFIG") == "configs/calibrated.yaml"
