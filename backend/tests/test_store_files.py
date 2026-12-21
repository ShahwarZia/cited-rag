import os
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from cited_rag.errors import StoreError
from cited_rag.store.files import FileStore, LocalFileStore

pytestmark = pytest.mark.anyio

DATA = b"%PDF-1.7 sample"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "uploads"


@pytest.fixture
def store(root: Path) -> LocalFileStore:
    return LocalFileStore(root)


def test_local_file_store_satisfies_file_store_protocol(root: Path) -> None:
    store: FileStore = LocalFileStore(root)
    assert store is not None


@pytest.mark.parametrize("blank", [" ", "   ", "\t"])
def test_blank_root_is_rejected(blank: str) -> None:
    # Path("") normalizes to ".", so only a whitespace-only root can be blank.
    with pytest.raises(StoreError, match="must not be empty"):
        LocalFileStore(Path(blank))


async def test_save_load_delete_round_trip(store: LocalFileStore, root: Path) -> None:
    document_id = uuid4()
    await store.save(document_id, DATA)
    assert (root / f"{document_id}.pdf").read_bytes() == DATA
    assert await store.load(document_id) == DATA
    assert await store.delete(document_id) is True
    assert await store.load(document_id) is None
    assert list(root.iterdir()) == []


async def test_save_creates_missing_parent_directories(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "uploads"
    document_id = uuid4()
    await LocalFileStore(nested).save(document_id, DATA)
    assert (nested / f"{document_id}.pdf").read_bytes() == DATA


async def test_save_overwrites_idempotently(store: LocalFileStore, root: Path) -> None:
    document_id = uuid4()
    await store.save(document_id, b"first")
    await store.save(document_id, b"second")
    await store.save(document_id, b"second")
    assert await store.load(document_id) == b"second"
    assert [path.name for path in root.iterdir()] == [f"{document_id}.pdf"]


async def test_load_missing_returns_none(store: LocalFileStore) -> None:
    assert await store.load(uuid4()) is None


async def test_delete_missing_returns_false(store: LocalFileStore) -> None:
    assert await store.delete(uuid4()) is False


async def test_files_are_keyed_only_by_document_id(store: LocalFileStore, root: Path) -> None:
    first, second = uuid4(), uuid4()
    await store.save(first, b"one")
    await store.save(second, b"two")
    assert await store.load(first) == b"one"
    assert await store.load(second) == b"two"
    assert sorted(path.name for path in root.iterdir()) == sorted([f"{first}.pdf", f"{second}.pdf"])


async def test_temp_file_is_cleaned_up_when_replace_fails(
    store: LocalFileStore, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(src: Any, dst: Any) -> None:
        raise OSError(f"cannot move {src} to {dst}")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(StoreError, match="File storage operation failed"):
        await store.save(uuid4(), DATA)
    assert list(root.iterdir()) == []


async def test_failed_overwrite_keeps_previous_file(
    store: LocalFileStore, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = uuid4()
    await store.save(document_id, b"original")

    def failing_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(StoreError):
        await store.save(document_id, b"replacement")
    monkeypatch.undo()
    assert await store.load(document_id) == b"original"
    assert [path.name for path in root.iterdir()] == [f"{document_id}.pdf"]


async def test_save_still_raises_store_error_when_temp_cleanup_fails(
    store: LocalFileStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(src: Any, dst: Any) -> None:
        raise OSError("replace failed")

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("cleanup failed")

    monkeypatch.setattr(os, "replace", failing_replace)
    monkeypatch.setattr(Path, "unlink", failing_unlink)
    with pytest.raises(StoreError, match="File storage operation failed"):
        await store.save(uuid4(), DATA)


async def test_os_errors_become_path_free_store_errors(tmp_path: Path) -> None:
    secret_dir = tmp_path / "secret-location"
    secret_dir.write_bytes(b"a file where the root directory should be")
    store = LocalFileStore(secret_dir)
    document_id = uuid4()

    with pytest.raises(StoreError) as save_error:
        await store.save(document_id, DATA)
    assert store_error_is_path_free(save_error.value, tmp_path)


async def test_load_and_delete_os_errors_become_path_free_store_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileStore(tmp_path / "secret-location")

    def denied_read(self: Path) -> bytes:
        raise PermissionError(f"denied: {self}")

    def denied_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(f"denied: {self}")

    monkeypatch.setattr(Path, "read_bytes", denied_read)
    monkeypatch.setattr(Path, "unlink", denied_unlink)
    document_id = uuid4()
    for operation in (store.load(document_id), store.delete(document_id)):
        with pytest.raises(StoreError) as excinfo:
            await operation
        assert store_error_is_path_free(excinfo.value, tmp_path)


def store_error_is_path_free(error: StoreError, forbidden: Path) -> bool:
    return (
        str(error) == "File storage operation failed"
        and str(forbidden) not in str(error)
        and "secret-location" not in str(error)
        and error.__cause__ is None
        and error.__suppress_context__
    )


async def test_file_name_is_derived_from_the_uuid(store: LocalFileStore, root: Path) -> None:
    document_id = UUID(int=1)
    await store.save(document_id, DATA)
    assert [path.name for path in root.iterdir()] == ["00000000-0000-0000-0000-000000000001.pdf"]
