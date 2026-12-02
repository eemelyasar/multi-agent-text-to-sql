import numpy as np
import pytest

from backend.retrieval import vector_store as vs


@pytest.fixture
def isolated_index(monkeypatch, tmp_path):

    documents = [
        {
            "id": "table_students",
            "table": "students",
            "document_type": "table",
            "text": "Student records",
        },
        {
            "id": "table_teachers",
            "table": "teachers",
            "document_type": "table",
            "text": "Teacher records",
        },
    ]

    class FakeEmbeddingModel:

        def encode(self, texts, **kwargs):

            return np.asarray(
                [[1.0, 0.0] for text in texts],
                dtype=np.float32,
            )

    monkeypatch.setattr(
        vs,
        "INDEX_PATH",
        tmp_path / "schema_index.npz",
    )

    monkeypatch.setattr(
        vs,
        "get_database_path",
        lambda: tmp_path / "school.sqlite",
    )

    monkeypatch.setattr(
        vs,
        "schema_to_documents",
        lambda: documents,
    )

    monkeypatch.setattr(
        vs,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    vs.index_schema()

    return vs.get_index_path()


def rewrite_index(path, changes=None, remove=None):

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        payload = {
            key: data[key].copy()
            for key in data.files
        }

    if changes:
        payload.update(changes)

    if remove:
        for key in remove:
            payload.pop(key, None)

    np.savez_compressed(path, **payload)


def test_valid_index_loads(isolated_index):

    result = vs.load_index()

    assert result is not None
    assert len(result["ids"]) == 2


def test_corrupt_index_returns_none(isolated_index):

    isolated_index.write_bytes(
        b"Invalid index content"
    )

    assert vs.load_index() is None


def test_empty_index_file(isolated_index):

    isolated_index.write_bytes(b"")

    assert vs.load_index() is None


def test_missing_index_file(isolated_index):

    isolated_index.unlink()

    assert vs.load_index() is None


def test_outdated_fingerprint(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "fingerprint": np.array("outdated")
        },
    )

    assert vs.load_index() is None


@pytest.mark.parametrize(
    "field",
    [
        "ids",
        "texts",
        "tables",
        "document_types",
        "columns",
        "related_tables",
        "embeddings",
        "fingerprint",
    ],
)
def test_missing_metadata_field(
    isolated_index,
    field,
):

    rewrite_index(
        isolated_index,
        remove=[field],
    )

    assert vs.load_index() is None


def test_metadata_length_mismatch(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "texts": np.array(["Only one document"])
        },
    )

    assert vs.load_index() is None


def test_invalid_metadata_dimensions(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "ids": np.array([["A", "B"]])
        },
    )

    assert vs.load_index() is None


def test_embedding_row_count_mismatch(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "embeddings": np.ones(
                (1, 2),
                dtype=np.float32,
            )
        },
    )

    assert vs.load_index() is None


def test_embedding_must_be_two_dimensional(
    isolated_index,
):

    rewrite_index(
        isolated_index,
        changes={
            "embeddings": np.array(
                [1.0, 0.0],
                dtype=np.float32,
            )
        },
    )

    assert vs.load_index() is None


def test_empty_embedding_dimensions(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "embeddings": np.empty(
                (2, 0),
                dtype=np.float32,
            )
        },
    )

    assert vs.load_index() is None


def test_invalid_embedding_dtype(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "embeddings": np.array([
                ["A", "B"],
                ["C", "D"],
            ])
        },
    )

    assert vs.load_index() is None


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_embeddings(
    isolated_index,
    invalid_value,
):

    rewrite_index(
        isolated_index,
        changes={
            "embeddings": np.array([
                [invalid_value, 0.0],
                [1.0, 0.0],
            ], dtype=np.float32)
        },
    )

    assert vs.load_index() is None


def test_duplicate_document_ids(isolated_index):

    rewrite_index(
        isolated_index,
        changes={
            "ids": np.array(["A", "A"])
        },
    )

    assert vs.load_index() is None


def test_corrupt_index_is_automatically_rebuilt(
    isolated_index,
):

    isolated_index.write_bytes(
        b"Corrupted index"
    )

    result = vs.search_schema(
        "Students",
        top_k=2,
    )

    assert len(result) == 2
    assert vs.load_index() is not None


def test_outdated_index_is_automatically_rebuilt(
    isolated_index,
):

    rewrite_index(
        isolated_index,
        changes={
            "fingerprint": np.array("outdated")
        },
    )

    assert vs.load_index() is None

    result = vs.search_schema(
        "Teachers",
        top_k=2,
    )

    assert len(result) == 2
    assert vs.load_index() is not None
