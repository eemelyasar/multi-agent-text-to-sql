import json
import hashlib

from pathlib import Path
from collections import Counter


def prepare_final(
    full_path,
    sample_path,
    selection_path,
    output_path,
):

    full = json.loads(Path(full_path).read_text())
    sample = json.loads(Path(sample_path).read_text())

    selection = json.loads(
        Path(selection_path).read_text()
    )

    full_by_id = {q["id"]: q for q in full}

    sample_by_id = {q["id"]: q for q in sample}

    assert len(full_by_id) == len(full)
    assert len(sample_by_id) == len(sample)

    excluded = set(
        selection["excluded_pilot_questions"]
    )

    assert excluded <= set(sample_by_id)

    selected = [
        q for q in sample
        if q["id"] not in excluded
    ]

    used = {q["id"] for q in selected}

    replaced = set()

    for pair in selection["replacements"]:

        old_id = pair["removed"]
        new_id = pair["replacement"]

        assert old_id in excluded
        assert old_id not in replaced
        assert new_id not in excluded
        assert new_id not in used
        assert new_id in full_by_id

        old = sample_by_id[old_id]
        new = full_by_id[new_id]

        assert old["db_id"] == new["db_id"]

        assert (
            old["difficulty"]
            == new["difficulty"]
        )

        selected.append(new)

        used.add(new_id)
        replaced.add(old_id)

    assert replaced == excluded

    selected.sort(
        key=lambda q: q["source_index"]
    )

    assert len(selected) == 250
    assert len(used) == 250
    assert not used & excluded

    assert Counter(
        (q["db_id"], q["difficulty"])
        for q in selected
    ) == Counter(
        (q["db_id"], q["difficulty"])
        for q in sample
    )

    for row in selected:

        assert Path(
            row["database_path"]
        ).is_file(), row["id"]

    content = json.dumps(
        selected,
        ensure_ascii=False,
        indent=2,
    )

    digest = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    assert digest == selection["sha256"], {
        "expected": selection["sha256"],
        "actual": digest,
    }

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(content, encoding="utf-8")

    return {
        "questions": len(selected),
        "unique_questions": len(used),
        "excluded_pilots": sorted(excluded),
        "sha256": digest,
        "recorded_hash_matches": True,
        "sampling_seed": selection["replacement_seed"],
    }


def main():

    root = Path("evaluation/datasets")

    report = prepare_final(
        root / "bird_full.json",
        root / "bird_250.json",
        root / "bird_final_selection.json",
        root / "bird_final_250.json",
    )

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    print("BIRD FINAL RECONSTRUCTION: PASSED")


if __name__ == "__main__":
    main()
