import numpy as np
import pytest

from backend.retrieval import vector_store as vs


@pytest.fixture
def isolated_vectors(monkeypatch, tmp_path):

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

    state = {
        "index_dimension": 2,
        "query_vectors": np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        ),
        "rebuilds": 0,
    }

    class FakeEmbeddingModel:

        def encode(self, texts, **kwargs):

            if len(texts) == 1:
                return state["query_vectors"]

            state["rebuilds"] += 1

            return np.ones(
                (
                    len(texts),
                    state["index_dimension"],
                ),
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

    state["rebuilds"] = 0

    return state


def test_matching_vector_dimensions(isolated_vectors):

    result = vs.search_schema(
        "Students",
        top_k=2,
    )

    assert len(result) == 2
    assert isolated_vectors["rebuilds"] == 0


def test_dimension_mismatch_rebuilds_index(
    isolated_vectors,
):

    isolated_vectors["index_dimension"] = 3

    isolated_vectors["query_vectors"] = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    result = vs.search_schema(
        "Students",
        top_k=2,
    )

    assert len(result) == 2
    assert isolated_vectors["rebuilds"] == 1

    index = vs.load_index()

    assert index["embeddings"].shape == (2, 3)


def test_persistent_dimension_mismatch(
    isolated_vectors,
):

    isolated_vectors["query_vectors"] = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="boyut uyusmazligi devam ediyor",
    ):
        vs.search_schema("Students")

    assert isolated_vectors["rebuilds"] == 1


@pytest.mark.parametrize(
    "invalid_vectors",
    [
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.empty((1, 0)),
        np.empty((0, 2)),
        np.ones((1, 2, 2)),
    ],
)
def test_invalid_query_vector_shape(
    isolated_vectors,
    invalid_vectors,
):

    isolated_vectors["query_vectors"] = (
        invalid_vectors
    )

    with pytest.raises(
        ValueError,
        match="Gecersiz sorgu embedding boyutu",
    ):
        vs.search_schema("Students")

    assert isolated_vectors["rebuilds"] == 0


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_query_vectors(
    isolated_vectors,
    invalid_value,
):

    isolated_vectors["query_vectors"] = np.array(
        [[invalid_value, 0.0]],
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="gecersiz sayisal deger",
    ):
        vs.search_schema("Students")

    assert isolated_vectors["rebuilds"] == 0


def test_failed_index_rebuild(
    monkeypatch,
    isolated_vectors,
):

    isolated_vectors["query_vectors"] = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    def failed_rebuild():
        vs.get_index_path().unlink()
        return 0

    monkeypatch.setattr(
        vs,
        "index_schema",
        failed_rebuild,
    )

    with pytest.raises(
        ValueError,
        match="indeksi yeniden olusturulamadi",
    ):
        vs.search_schema("Students")


def test_nonfinite_similarity_scores(
    monkeypatch,
    isolated_vectors,
):

    index = vs.load_index()

    index["embeddings"] = np.full(
        (2, 2),
        1e30,
        dtype=np.float32,
    )

    isolated_vectors["query_vectors"] = np.array(
        [[1e30, 1e30]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        vs,
        "load_index",
        lambda: index,
    )

    with np.errstate(over="ignore"):

        with pytest.raises(
            ValueError,
            match="benzerlik puanlari gecersiz",
        ):
            vs.search_schema("Students")
