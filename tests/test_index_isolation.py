import numpy as np
import pytest

from backend.retrieval import vector_store as vs


def test_demo_index_path():

    database = vs.PROJECT_ROOT / "data" / "demo.db"

    assert vs.get_index_path(database) == vs.INDEX_PATH


def test_custom_database_index_path(tmp_path):

    database = tmp_path / "school.sqlite"

    result = vs.get_index_path(database)

    assert result.suffix == ".npz"
    assert result.parent.name == "schema_indexes"
    assert len(result.stem) == 64


def test_same_name_different_extensions(tmp_path):

    first = tmp_path / "school.db"
    second = tmp_path / "school.sqlite"

    assert vs.get_index_path(first) != (
        vs.get_index_path(second)
    )


def test_same_name_different_directories(tmp_path):

    first = tmp_path / "a" / "school.sqlite"
    second = tmp_path / "b" / "school.sqlite"

    assert vs.get_index_path(first) != (
        vs.get_index_path(second)
    )


def test_index_path_is_deterministic(tmp_path):

    database = tmp_path / "school.sqlite"

    assert vs.get_index_path(database) == (
        vs.get_index_path(database)
    )


def test_equivalent_database_paths(tmp_path):

    first = tmp_path / "school.sqlite"
    second = tmp_path / "." / "school.sqlite"

    assert vs.get_index_path(first) == (
        vs.get_index_path(second)
    )


def test_active_database_index_path(
    monkeypatch,
    tmp_path,
):

    database = tmp_path / "hospital.sqlite"

    monkeypatch.setattr(
        vs,
        "get_database_path",
        lambda: database,
    )

    assert vs.get_index_path() == (
        vs.get_index_path(database)
    )


@pytest.fixture
def isolated_indexes(monkeypatch, tmp_path):

    databases = {
        "school": tmp_path / "school.sqlite",
        "hospital": tmp_path / "hospital.sqlite",
    }

    documents = {
        "school": [{
            "id": "table_students",
            "table": "students",
            "document_type": "table",
            "text": "Student records",
        }],
        "hospital": [{
            "id": "table_patients",
            "table": "patients",
            "document_type": "table",
            "text": "Patient records",
        }],
    }

    active = {"database": "school"}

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
        lambda: databases[active["database"]],
    )

    monkeypatch.setattr(
        vs,
        "schema_to_documents",
        lambda: documents[active["database"]],
    )

    monkeypatch.setattr(
        vs,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    return active


def test_missing_index_returns_none(isolated_indexes):

    assert vs.load_index() is None


def test_index_written_to_database_specific_path(
    isolated_indexes,
):

    assert vs.index_schema() == 1

    assert vs.get_index_path().exists()

    assert not vs.INDEX_PATH.exists()


def test_separate_database_indexes(isolated_indexes):

    vs.index_schema()

    school_path = vs.get_index_path()

    isolated_indexes["database"] = "hospital"

    vs.index_schema()

    hospital_path = vs.get_index_path()

    assert school_path != hospital_path
    assert school_path.exists()
    assert hospital_path.exists()


def test_database_switch_loads_correct_index(
    isolated_indexes,
):

    vs.index_schema()

    school_index = vs.load_index()

    assert school_index["ids"].tolist() == [
        "table_students"
    ]

    isolated_indexes["database"] = "hospital"

    assert vs.load_index() is None

    vs.index_schema()

    hospital_index = vs.load_index()

    assert hospital_index["ids"].tolist() == [
        "table_patients"
    ]

    isolated_indexes["database"] = "school"

    restored_index = vs.load_index()

    assert restored_index["ids"].tolist() == [
        "table_students"
    ]


def test_switch_does_not_overwrite_previous_index(
    isolated_indexes,
):

    vs.index_schema()

    school_path = vs.get_index_path()

    original_content = school_path.read_bytes()

    isolated_indexes["database"] = "hospital"

    vs.index_schema()

    assert school_path.read_bytes() == original_content


def test_search_uses_active_database_index(
    isolated_indexes,
):

    school_results = vs.search_schema(
        "Students",
        top_k=1,
    )

    assert school_results[0]["table"] == "students"

    isolated_indexes["database"] = "hospital"

    hospital_results = vs.search_schema(
        "Patients",
        top_k=1,
    )

    assert hospital_results[0]["table"] == "patients"

    isolated_indexes["database"] = "school"

    restored_results = vs.search_schema(
        "Students",
        top_k=1,
    )

    assert restored_results[0]["table"] == "students"
