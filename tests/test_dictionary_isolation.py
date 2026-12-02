import json
from pathlib import Path

import pytest

from backend.retrieval import documents as docs


def test_demo_dictionary_path():
    database = docs.PROJECT_ROOT / "data" / "demo.db"

    assert docs.get_dictionary_path(database) == (
        docs.DICTIONARY_PATH
    )


def test_custom_database_dictionary_path(tmp_path):
    database = tmp_path / "school.sqlite"

    assert docs.get_dictionary_path(database) == (
        tmp_path / "school.sqlite.dictionary.json"
    )


def test_same_name_different_extensions(tmp_path):
    first = tmp_path / "school.db"
    second = tmp_path / "school.sqlite"

    assert docs.get_dictionary_path(first) != (
        docs.get_dictionary_path(second)
    )


def test_same_name_different_directories(tmp_path):
    first = tmp_path / "school_a" / "school.sqlite"
    second = tmp_path / "school_b" / "school.sqlite"

    assert docs.get_dictionary_path(first) != (
        docs.get_dictionary_path(second)
    )


def test_active_database_path(monkeypatch, tmp_path):
    database = tmp_path / "hospital.sqlite"

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: database,
    )

    assert docs.get_dictionary_path() == (
        tmp_path / "hospital.sqlite.dictionary.json"
    )


def test_missing_dictionary_returns_empty(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: tmp_path / "unknown.sqlite",
    )

    assert docs.load_data_dictionary() == {}


def test_custom_dictionary_is_loaded(
    monkeypatch,
    tmp_path,
):
    database = tmp_path / "school.sqlite"

    dictionary = {
        "tables": {
            "students": {
                "description": "Student records"
            }
        },
        "business_rules": [
            "Student-specific business rule"
        ],
    }

    docs.get_dictionary_path(database).write_text(
        json.dumps(dictionary),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: database,
    )

    assert docs.load_data_dictionary() == dictionary


def test_database_dictionary_isolation(
    monkeypatch,
    tmp_path,
):
    school = tmp_path / "school.sqlite"
    hospital = tmp_path / "hospital.sqlite"

    school_dictionary = {
        "business_rules": ["School rule"]
    }

    hospital_dictionary = {
        "business_rules": ["Hospital rule"]
    }

    for database, dictionary in [
        (school, school_dictionary),
        (hospital, hospital_dictionary),
    ]:
        docs.get_dictionary_path(database).write_text(
            json.dumps(dictionary),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: school,
    )

    assert docs.load_data_dictionary() == school_dictionary

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: hospital,
    )

    assert docs.load_data_dictionary() == hospital_dictionary


def test_no_demo_dictionary_fallback(
    monkeypatch,
    tmp_path,
):
    demo_dictionary = tmp_path / "data_dictionary.json"

    demo_dictionary.write_text(
        json.dumps({
            "business_rules": ["Demo sales rule"]
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        docs,
        "DICTIONARY_PATH",
        demo_dictionary,
    )

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: tmp_path / "new_database.sqlite",
    )

    assert docs.load_data_dictionary() == {}


def test_invalid_dictionary_json(
    monkeypatch,
    tmp_path,
):
    database = tmp_path / "invalid.sqlite"

    docs.get_dictionary_path(database).write_text(
        "{invalid json",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: database,
    )

    with pytest.raises(json.JSONDecodeError):
        docs.load_data_dictionary()


@pytest.mark.parametrize(
    "invalid_value",
    [[], "invalid", 123, None],
)
def test_dictionary_must_be_json_object(
    monkeypatch,
    tmp_path,
    invalid_value,
):
    database = tmp_path / "invalid.sqlite"

    docs.get_dictionary_path(database).write_text(
        json.dumps(invalid_value),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        docs,
        "get_database_path",
        lambda: database,
    )

    with pytest.raises(ValueError):
        docs.load_data_dictionary()
