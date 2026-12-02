import json
import sqlite3

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from backend import db
from backend.retrieval import documents as docs
from backend.retrieval import vector_store as vs
from backend.agents.schema_agent import SchemaAgent


@pytest.fixture
def databases(monkeypatch, tmp_path):

    school = tmp_path / "school.sqlite"
    hospital = tmp_path / "hospital.sqlite"

    with closing(sqlite3.connect(school)) as connection:

        connection.executescript("""
            CREATE TABLE departments (
                department_id INTEGER PRIMARY KEY,
                department_name TEXT
            );

            CREATE TABLE students (
                student_id INTEGER PRIMARY KEY,
                student_name TEXT,
                department_id INTEGER,
                FOREIGN KEY (department_id)
                REFERENCES departments(department_id)
            );

            INSERT INTO departments
            VALUES (1, 'Engineering');

            INSERT INTO students
            VALUES (1, 'Student A', 1);
        """)

        connection.commit()

    with closing(sqlite3.connect(hospital)) as connection:

        connection.executescript("""
            CREATE TABLE doctors (
                doctor_id INTEGER PRIMARY KEY,
                doctor_name TEXT
            );

            CREATE TABLE patients (
                patient_id INTEGER PRIMARY KEY,
                patient_name TEXT,
                doctor_id INTEGER,
                FOREIGN KEY (doctor_id)
                REFERENCES doctors(doctor_id)
            );

            INSERT INTO doctors
            VALUES (1, 'Doctor A');

            INSERT INTO patients
            VALUES (1, 'Patient A', 1);
        """)

        connection.commit()

    for database, rule in [
        (school, "Education-specific rule"),
        (hospital, "Healthcare-specific rule"),
    ]:

        docs.get_dictionary_path(database).write_text(
            json.dumps({
                "business_rules": [rule]
            }),
            encoding="utf-8",
        )

    class FakeEmbeddingModel:

        def encode(self, texts, **kwargs):

            return np.asarray(
                [[1.0, 0.0] for text in texts],
                dtype=np.float32,
            )

    monkeypatch.setattr(
        vs,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    monkeypatch.setattr(
        vs,
        "INDEX_PATH",
        tmp_path / "schema_index.npz",
    )

    def activate(database):

        monkeypatch.setattr(
            db,
            "settings",
            replace(
                db.settings,
                database_path=database,
            ),
        )

    activate(school)

    return {
        "school": school,
        "hospital": hospital,
        "activate": activate,
    }


def test_real_school_schema(databases):

    assert set(db.get_schema()) == {
        "students", "departments"
    }


def test_real_hospital_schema(databases):

    databases["activate"](
        databases["hospital"]
    )

    assert set(db.get_schema()) == {
        "patients", "doctors"
    }


def test_real_school_relationships(databases):

    relationships = db.get_relationships()

    assert len(relationships) == 1

    relation = relationships[0]

    assert relation["from_table"] == "students"
    assert relation["from_column"] == "department_id"
    assert relation["to_table"] == "departments"
    assert relation["to_column"] == "department_id"


def test_real_hospital_relationships(databases):

    databases["activate"](
        databases["hospital"]
    )

    relationships = db.get_relationships()

    assert len(relationships) == 1

    relation = relationships[0]

    assert relation["from_table"] == "patients"
    assert relation["to_table"] == "doctors"


def test_real_database_dictionary_switch(databases):

    assert docs.load_data_dictionary()["business_rules"] == [
        "Education-specific rule"
    ]

    databases["activate"](
        databases["hospital"]
    )

    assert docs.load_data_dictionary()["business_rules"] == [
        "Healthcare-specific rule"
    ]


def test_real_database_documents_are_isolated(databases):

    school_documents = docs.schema_to_documents()

    assert any(
        doc["id"] == "table_students"
        for doc in school_documents
    )

    databases["activate"](
        databases["hospital"]
    )

    hospital_documents = docs.schema_to_documents()

    assert any(
        doc["id"] == "table_patients"
        for doc in hospital_documents
    )

    assert not any(
        doc["id"] == "table_students"
        for doc in hospital_documents
    )

    assert not any(
        "Education-specific rule" in doc["text"]
        for doc in hospital_documents
    )


def test_real_database_index_switch(databases):

    school_results = vs.search_schema(
        "Students",
        top_k=20,
    )

    school_path = vs.get_index_path()

    assert any(
        doc["id"] == "table_students"
        for doc in school_results
    )

    original_index = school_path.read_bytes()

    databases["activate"](
        databases["hospital"]
    )

    hospital_results = vs.search_schema(
        "Patients",
        top_k=20,
    )

    hospital_path = vs.get_index_path()

    assert school_path != hospital_path

    assert any(
        doc["id"] == "table_patients"
        for doc in hospital_results
    )

    assert not any(
        doc["id"] == "table_students"
        for doc in hospital_results
    )

    assert school_path.read_bytes() == original_index


def test_switch_back_to_previous_database(databases):

    vs.index_schema()

    school_path = vs.get_index_path()

    original_index = school_path.read_bytes()

    databases["activate"](
        databases["hospital"]
    )

    vs.index_schema()

    databases["activate"](
        databases["school"]
    )

    result = vs.load_index()

    assert result is not None

    assert "table_students" in result["ids"].tolist()

    assert school_path.read_bytes() == original_index


@pytest.mark.parametrize(
    "database_name,question,expected_tables,expected_rule",
    [
        (
            "school",
            "List students and departments",
            {"students", "departments"},
            "Education-specific rule",
        ),
        (
            "hospital",
            "List patients and doctors",
            {"patients", "doctors"},
            "Healthcare-specific rule",
        ),
    ],
)
def test_real_schema_agent_integration(
    databases,
    database_name,
    question,
    expected_tables,
    expected_rule,
):

    databases["activate"](
        databases[database_name]
    )

    result = SchemaAgent().retrieve(
        question=question,
        retrieval_method="hybrid_reranked",
        top_k=5,
        expansion_depth=1,
    )

    assert set(result["schema"]) == expected_tables

    assert set(result["selected_tables"]) == expected_tables

    rules = [
        doc for doc in result["retrieved_documents"]
        if doc.get("document_type") == "business_rule"
    ]

    assert len(rules) == 1

    assert expected_rule in rules[0]["text"]


def test_real_sqlite_connection_is_read_only(databases):

    with closing(db.get_connection()) as connection:

        with pytest.raises(sqlite3.OperationalError):

            connection.execute(
                "DELETE FROM students"
            )


def test_real_database_data_remains_unchanged(databases):

    with closing(db.get_connection()) as connection:

        result = connection.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()

        assert result[0] == 1
