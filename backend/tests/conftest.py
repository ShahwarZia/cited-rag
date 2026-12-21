from pathlib import Path

import pytest

SETTINGS_ENV_VARS = (
    "DATABASE_URL",
    "OLLAMA_BASE_URL",
    "OLLAMA_EMBED_MODEL",
    "OLLAMA_CHAT_MODEL",
    "OLLAMA_NUM_CTX",
    "EMBEDDING_DIMENSIONS",
    "UPLOAD_DIR",
    "CORS_ORIGINS",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Clear settings env vars and run from ``tmp_path/backend``, so no real .env is read.

    Settings look for ``../.env`` and ``.env``; both now resolve inside ``tmp_path``.
    Returns the working directory.
    """
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    workdir = tmp_path / "backend"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return workdir
