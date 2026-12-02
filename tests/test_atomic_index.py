import numpy as np
import pytest

from backend.retrieval import vector_store as vs


@pytest.fixture
def index_path(tmp_path):

    return tmp_path / "schema_index.npz"


def read_values(path):

    with np.load(path, allow_pickle=False) as data:
        return data["values"].tolist()


def test_atomic_save_creates_index(index_path):

    vs.atomic_save_index(
        index_path,
        values=np.array([1, 2, 3]),
    )

    assert index_path.exists()
    assert read_values(index_path) == [1, 2, 3]


def test_atomic_save_replaces_existing_index(index_path):

    vs.atomic_save_index(
        index_path,
        values=np.array([1, 2, 3]),
    )

    vs.atomic_save_index(
        index_path,
        values=np.array([4, 5, 6]),
    )

    assert read_values(index_path) == [4, 5, 6]


def test_atomic_save_creates_parent_directory(tmp_path):

    path = tmp_path / "nested" / "indexes" / "test.npz"

    vs.atomic_save_index(
        path,
        values=np.array([1]),
    )

    assert path.exists()


def test_successful_save_removes_temporary_file(index_path):

    vs.atomic_save_index(
        index_path,
        values=np.array([1]),
    )

    assert list(index_path.parent.iterdir()) == [
        index_path
    ]


def test_failed_write_preserves_existing_index(
    monkeypatch,
    index_path,
):

    vs.atomic_save_index(
        index_path,
        values=np.array([1, 2, 3]),
    )

    original = index_path.read_bytes()

    def failed_write(file, **payload):
        file.write(b"Partial index")
        raise OSError("Write failed")

    monkeypatch.setattr(
        vs.np,
        "savez_compressed",
        failed_write,
    )

    with pytest.raises(OSError):

        vs.atomic_save_index(
            index_path,
            values=np.array([4, 5, 6]),
        )

    assert index_path.read_bytes() == original

    assert list(index_path.parent.iterdir()) == [
        index_path
    ]


def test_failed_first_write_leaves_no_index(
    monkeypatch,
    index_path,
):

    def failed_write(file, **payload):
        file.write(b"Partial index")
        raise OSError("Write failed")

    monkeypatch.setattr(
        vs.np,
        "savez_compressed",
        failed_write,
    )

    with pytest.raises(OSError):

        vs.atomic_save_index(
            index_path,
            values=np.array([1]),
        )

    assert not index_path.exists()
    assert list(index_path.parent.iterdir()) == []


def test_failed_replace_preserves_existing_index(
    monkeypatch,
    index_path,
):

    vs.atomic_save_index(
        index_path,
        values=np.array([1, 2, 3]),
    )

    original = index_path.read_bytes()

    def failed_replace(source, destination):
        raise OSError("Replace failed")

    monkeypatch.setattr(
        vs.os,
        "replace",
        failed_replace,
    )

    with pytest.raises(OSError):

        vs.atomic_save_index(
            index_path,
            values=np.array([4, 5, 6]),
        )

    assert index_path.read_bytes() == original

    assert list(index_path.parent.iterdir()) == [
        index_path
    ]


def test_failed_fsync_preserves_existing_index(
    monkeypatch,
    index_path,
):

    vs.atomic_save_index(
        index_path,
        values=np.array([1]),
    )

    original = index_path.read_bytes()

    def failed_fsync(file_descriptor):
        raise OSError("Disk sync failed")

    monkeypatch.setattr(
        vs.os,
        "fsync",
        failed_fsync,
    )

    with pytest.raises(OSError):

        vs.atomic_save_index(
            index_path,
            values=np.array([2]),
        )

    assert index_path.read_bytes() == original

    assert list(index_path.parent.iterdir()) == [
        index_path
    ]


def test_old_index_remains_readable_during_write(
    monkeypatch,
    index_path,
):

    vs.atomic_save_index(
        index_path,
        values=np.array([1, 2, 3]),
    )

    original_writer = vs.np.savez_compressed

    def checked_write(file, **payload):

        assert read_values(index_path) == [1, 2, 3]

        original_writer(file, **payload)

        assert read_values(index_path) == [1, 2, 3]

    monkeypatch.setattr(
        vs.np,
        "savez_compressed",
        checked_write,
    )

    vs.atomic_save_index(
        index_path,
        values=np.array([4, 5, 6]),
    )

    assert read_values(index_path) == [4, 5, 6]


def test_atomic_save_preserves_multiple_fields(index_path):

    vs.atomic_save_index(
        index_path,
        ids=np.array(["A", "B"]),
        embeddings=np.array([
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=np.float32),
        fingerprint=np.array("test-fingerprint"),
    )

    with np.load(index_path, allow_pickle=False) as data:

        assert data["ids"].tolist() == ["A", "B"]
        assert data["embeddings"].shape == (2, 2)
        assert data["embeddings"].dtype == np.float32
        assert data["fingerprint"].item() == "test-fingerprint"
