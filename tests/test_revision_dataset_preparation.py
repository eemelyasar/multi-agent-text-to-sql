import json
import sqlite3
import hashlib
import zipfile

import pytest

from evaluation import prepare_bird

from evaluation.prepare_bird_final import prepare_final

from turkish_benchmark.prepare_sources import prepare_sources


def test_bird_clean_directory(tmp_path):

    source = tmp_path / "source.jsonl"

    source.write_text('{"question":"test"}\n')

    raw = tmp_path / "empty" / "raw"

    result = prepare_bird.prepare_source(
        local_source=source,
        raw_dir=raw,
    )

    assert result.is_file()
    assert result.read_bytes() == source.read_bytes()


def test_bird_repeat_preparation(tmp_path):

    source = tmp_path / "source.jsonl"

    source.write_text("test")

    raw = tmp_path / "raw"

    first = prepare_bird.prepare_source(
        source, raw
    )

    second = prepare_bird.prepare_source(
        source, raw
    )

    assert first == second
    assert second.read_text() == "test"


def test_bird_same_source_destination(tmp_path):

    raw = tmp_path / "raw"

    raw.mkdir()

    source = raw / "mini_dev_sqlite.jsonl"

    source.write_text("test")

    assert prepare_bird.prepare_source(
        source, raw
    ) == source


def test_bird_missing_archive(tmp_path, monkeypatch):

    monkeypatch.setattr(
        prepare_bird, "RAW", tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="Missing BIRD database archive",
    ):

        prepare_bird.main()


def test_bird_final_reconstruction(tmp_path):

    db = tmp_path / "test.sqlite"

    db.touch()

    full = [
        {
            "id": f"q{i}",
            "source_index": i,
            "db_id": "demo",
            "difficulty": "medium",
            "database_path": str(db),
        }
        for i in range(251)
    ]

    expected = full[1:]

    digest = hashlib.sha256(
        json.dumps(
            expected,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
    ).hexdigest()

    selection = {
        "excluded_pilot_questions": ["q0"],
        "replacements": [
            {
                "removed": "q0",
                "replacement": "q250",
            }
        ],
        "replacement_seed": 42,
        "sha256": digest,
    }

    for name, value in [
        ("full", full),
        ("sample", full[:250]),
        ("selection", selection),
    ]:

        (tmp_path / f"{name}.json").write_text(
            json.dumps(value)
        )

    result = prepare_final(
        tmp_path / "full.json",
        tmp_path / "sample.json",
        tmp_path / "selection.json",
        tmp_path / "output" / "final.json",
    )

    assert result["questions"] == 250
    assert result["recorded_hash_matches"]

    selection["sha256"] = "wrong"

    (tmp_path / "selection.json").write_text(
        json.dumps(selection)
    )

    with pytest.raises(AssertionError):

        prepare_final(
            tmp_path / "full.json",
            tmp_path / "sample.json",
            tmp_path / "selection.json",
            tmp_path / "invalid.json",
        )


def test_turkish_missing_csv(tmp_path):

    with pytest.raises(
        FileNotFoundError,
        match="Missing TURSpider CSV",
    ):

        prepare_sources(tmp_path)


def test_turkish_missing_archives(tmp_path):

    data = tmp_path / "official" / "data"

    data.mkdir(parents=True)

    (data / "dev.csv").write_text(
        "db_id\tquestion\thardness\tquery\n"
    )

    with pytest.raises(
        FileNotFoundError,
        match="Missing TURSpider archive",
    ):

        prepare_sources(tmp_path)


def test_turkish_clean_extraction(
    tmp_path,
    monkeypatch,
):

    root = tmp_path / "turkish"

    official = root / "official"

    data = official / "data"

    archives = official / "database"

    data.mkdir(parents=True)
    archives.mkdir()

    (data / "dev.csv").write_text(
        "db_id\tquestion\thardness\tquery\n"
        "demo\tKaç kayıt var?\teasy\t"
        "SELECT COUNT(*) FROM items\n",
        encoding="utf-8",
    )

    db = tmp_path / "demo.sqlite"

    connection = sqlite3.connect(db)

    connection.execute(
        "CREATE TABLE items(id INTEGER)"
    )

    connection.commit()
    connection.close()

    with zipfile.ZipFile(
        archives / "database_part1.zip",
        "w",
    ) as z:

        z.write(db, "demo/demo.sqlite")

    with zipfile.ZipFile(
        archives / "database_part2.zip",
        "w",
    ):
        pass

    monkeypatch.setattr(
        "turkish_benchmark.prepare_sources."
        "subprocess.check_output",
        lambda *args, **kwargs: "test-revision\n",
    )

    manifest = prepare_sources(root)

    assert manifest["database_count"] == 1

    assert manifest["evaluation_rows"] == 1

    assert (
        root / "databases/demo/demo.sqlite"
    ).is_file()

    assert (root / "manifest.json").is_file()

    assert prepare_sources(root) == manifest
