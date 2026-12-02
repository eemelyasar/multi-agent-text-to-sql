from dataclasses import replace

import pytest

from backend.retrieval import vector_store as vs


@pytest.fixture
def isolated_cache(monkeypatch):

    loaded_models = []

    class FakeEmbeddingModel:

        def __init__(self, model_name):

            self.model_name = model_name
            loaded_models.append(model_name)

    monkeypatch.setattr(vs, "_model", None)

    monkeypatch.setattr(
        vs,
        "_loaded_model_name",
        None,
    )

    monkeypatch.setattr(
        vs,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="model-a",
        ),
    )

    return loaded_models


def test_first_model_load(isolated_cache):

    model = vs.get_embedding_model()

    assert model.model_name == "model-a"
    assert isolated_cache == ["model-a"]
    assert vs._loaded_model_name == "model-a"


def test_same_model_is_reused(isolated_cache):

    first = vs.get_embedding_model()
    second = vs.get_embedding_model()

    assert first is second
    assert isolated_cache == ["model-a"]


def test_model_change_refreshes_cache(
    monkeypatch,
    isolated_cache,
):

    first = vs.get_embedding_model()

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="model-b",
        ),
    )

    second = vs.get_embedding_model()

    assert first is not second
    assert second.model_name == "model-b"

    assert isolated_cache == [
        "model-a",
        "model-b",
    ]


def test_new_model_is_reused(
    monkeypatch,
    isolated_cache,
):

    vs.get_embedding_model()

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="model-b",
        ),
    )

    first = vs.get_embedding_model()
    second = vs.get_embedding_model()

    assert first is second

    assert isolated_cache == [
        "model-a",
        "model-b",
    ]


def test_failed_model_load_preserves_cache(
    monkeypatch,
    isolated_cache,
):

    previous = vs.get_embedding_model()

    def failing_loader(model_name):

        raise RuntimeError("Model loading failed")

    monkeypatch.setattr(
        vs,
        "SentenceTransformer",
        failing_loader,
    )

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="unavailable-model",
        ),
    )

    with pytest.raises(RuntimeError):
        vs.get_embedding_model()

    assert vs._model is previous
    assert vs._loaded_model_name == "model-a"


def test_model_change_updates_fingerprint(
    monkeypatch,
    isolated_cache,
):

    documents = [{
        "id": "table_students",
        "table": "students",
        "text": "Student records",
    }]

    first = vs.get_schema_fingerprint(
        documents
    )

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="model-b",
        ),
    )

    second = vs.get_schema_fingerprint(
        documents
    )

    assert first != second


def test_initial_loading_failure_keeps_cache_empty(
    monkeypatch,
    isolated_cache,
):

    def failing_loader(model_name):

        raise RuntimeError("Model loading failed")

    monkeypatch.setattr(
        vs,
        "SentenceTransformer",
        failing_loader,
    )

    with pytest.raises(RuntimeError):
        vs.get_embedding_model()

    assert vs._model is None
    assert vs._loaded_model_name is None
