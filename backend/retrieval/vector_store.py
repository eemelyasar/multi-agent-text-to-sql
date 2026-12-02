import json
import hashlib
import os
import tempfile
import logging
import zipfile
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import PROJECT_ROOT, settings
from backend.db import get_database_path
from backend.retrieval.documents import schema_to_documents


INDEX_PATH = PROJECT_ROOT / "data" / "schema_index.npz"

_model = None
_loaded_model_name = None

logger = logging.getLogger(__name__)



def get_index_path(
    database_path: Path | None = None,
) -> Path:

    active_database = Path(
        database_path
        if database_path is not None
        else get_database_path()
    ).resolve()

    demo_database = (
        PROJECT_ROOT / "data" / "demo.db"
    ).resolve()

    if active_database == demo_database:
        return INDEX_PATH

    database_identity = hashlib.sha256(
        str(active_database).encode("utf-8")
    ).hexdigest()

    return (
        INDEX_PATH.parent
        / "schema_indexes"
        / f"{database_identity}.npz"
    )



def get_embedding_model():

    global _model, _loaded_model_name

    requested_model = settings.embedding_model

    if (
        _model is None
        or _loaded_model_name != requested_model
    ):

        new_model = SentenceTransformer(
            requested_model
        )

        _model = new_model
        _loaded_model_name = requested_model

    return _model


def get_schema_fingerprint(documents=None) -> str:
    if documents is None:
        documents = schema_to_documents()

    payload = {
        "index_version": 2,
        "embedding_model": settings.embedding_model,
        "documents": sorted(
            documents,
            key=lambda doc: doc["id"],
        ),
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()



def atomic_save_index(
    index_path: Path,
    **payload,
) -> None:

    index_path = Path(index_path)

    index_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npz",
            prefix=".schema_index_",
            dir=index_path.parent,
            delete=False,
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            np.savez_compressed(
                temporary_file,
                **payload,
            )

            temporary_file.flush()

            os.fsync(
                temporary_file.fileno()
            )

        os.replace(
            temporary_path,
            index_path,
        )

    finally:

        if temporary_path is not None:

            temporary_path.unlink(
                missing_ok=True
            )


def index_schema() -> int:
    documents = schema_to_documents()

    if not documents:
        return 0

    model = get_embedding_model()

    texts = [document["text"] for document in documents]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    index_path = get_index_path()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    atomic_save_index(
        index_path,
        fingerprint=np.array(
            get_schema_fingerprint(documents)
        ),
        ids=np.array([doc["id"] for doc in documents]),
        texts=np.array(texts),
        tables=np.array([doc["table"] for doc in documents]),
        document_types=np.array([
            doc.get("document_type", "unknown")
            for doc in documents
        ]),
        columns=np.array([
            doc.get("column", "")
            for doc in documents
        ]),
        related_tables=np.array([
            doc.get("related_table", "")
            for doc in documents
        ]),
        embeddings=np.asarray(embeddings, dtype=np.float32),
    )

    return len(documents)



def load_index():

    index_path = get_index_path()

    if not index_path.exists():
        return None

    metadata_fields = [
        "ids",
        "texts",
        "tables",
        "document_types",
        "columns",
        "related_tables",
    ]

    required_fields = set(metadata_fields) | {
        "embeddings",
        "fingerprint",
    }

    expected_fingerprint = get_schema_fingerprint()

    try:

        with np.load(
            index_path,
            allow_pickle=False,
        ) as data:

            if not required_fields.issubset(data.files):

                logger.warning(
                    "Index metadata is incomplete."
                )

                return None

            stored_fingerprint = str(
                data["fingerprint"].item()
            )

            if stored_fingerprint != expected_fingerprint:

                logger.info(
                    "Index fingerprint is outdated."
                )

                return None

            result = {
                field: data[field].copy()
                for field in metadata_fields
            }

            result["embeddings"] = (
                data["embeddings"].copy()
            )

            embeddings = result["embeddings"]

            if any(
                result[field].ndim != 1
                for field in metadata_fields
            ):
                return None

            document_count = len(result["ids"])

            if document_count == 0:
                return None

            if any(
                len(result[field]) != document_count
                for field in metadata_fields
            ):
                return None

            if embeddings.ndim != 2:
                return None

            if embeddings.shape[0] != document_count:
                return None

            if embeddings.shape[1] == 0:
                return None

            if not np.issubdtype(
                embeddings.dtype,
                np.floating,
            ):
                return None

            if not np.isfinite(embeddings).all():
                return None

            if len(set(result["ids"].tolist())) != document_count:
                return None

            return result

    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        EOFError,
        zipfile.BadZipFile,
    ) as error:

        logger.warning(
            "Index could not be loaded: %s",
            type(error).__name__,
        )

        return None


def search_schema(question: str, top_k: int = 4) -> list[dict]:
    if not question.strip():
        return []

    index = load_index()

    if index is None or len(index["texts"]) == 0:
        index_schema()
        index = load_index()

    if index is None or len(index["texts"]) == 0:
        return []

    model = get_embedding_model()

    query_vectors = np.asarray(
        model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )

    if (
        query_vectors.ndim != 2
        or query_vectors.shape[0] != 1
        or query_vectors.shape[1] == 0
    ):
        raise ValueError(
            "Gecersiz sorgu embedding boyutu."
        )

    query_embedding = query_vectors[0]

    if not np.isfinite(query_embedding).all():
        raise ValueError(
            "Sorgu embedding gecersiz sayisal deger iceriyor."
        )

    if index["embeddings"].shape[1] != query_embedding.shape[0]:

        logger.warning(
            "Embedding dimension mismatch. Rebuilding index."
        )

        index_schema()
        index = load_index()

        if index is None:
            raise ValueError(
                "Embedding indeksi yeniden olusturulamadi."
            )

        if (
            index["embeddings"].shape[1]
            != query_embedding.shape[0]
        ):
            raise ValueError(
                "Embedding boyut uyusmazligi devam ediyor."
            )

    similarities = index["embeddings"] @ query_embedding

    if not np.isfinite(similarities).all():
        raise ValueError(
            "Embedding benzerlik puanlari gecersiz."
        )

    result_count = min(max(top_k, 1), len(similarities))

    best_indices = np.argsort(similarities)[::-1][:result_count]

    return [
        {
            "id": str(index["ids"][i]),
            "text": str(index["texts"][i]),
            "table": str(index["tables"][i]),
            "document_type": str(index["document_types"][i]),
            "column": str(index["columns"][i]),
            "related_table": str(index["related_tables"][i]),
            "distance": float(1.0 - similarities[i]),
            "similarity": float(similarities[i]),
        }
        for i in best_indices
    ]
