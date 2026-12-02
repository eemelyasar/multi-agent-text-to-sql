from evaluation.bird_comparator import (
    bird_execution_match,
)

from evaluation.bird_runner import (
    build_question,
    choose_pilot_questions,
    summarize_bird,
)

from evaluation.comparator import compare_results


def result(rows, columns=None):

    return {
        "success": True,
        "columns": columns or ["x"],
        "rows": rows,
        "truncated": False,
    }


def test_bird_unordered_rows():

    assert bird_execution_match(
        result([[1], [2]]),
        result([[2], [1]]),
    )


def test_bird_duplicate_rows():

    assert bird_execution_match(
        result([[1], [1], [2]]),
        result([[1], [2]]),
    )


def test_strict_preserves_duplicates():

    assert not compare_results(
        result([[1], [1], [2]]),
        result([[1], [2]]),
    )


def test_bird_column_order():

    assert not bird_execution_match(
        result([[1, 2]], ["a", "b"]),
        result([[2, 1]], ["b", "a"]),
    )


def test_bird_null():

    assert bird_execution_match(
        result([[None]]),
        result([[None]]),
    )


def test_bird_no_added_numeric_tolerance():

    assert not bird_execution_match(
        result([[1.00000001]]),
        result([[1.0]]),
    )


def test_bird_failed_execution():

    assert not bird_execution_match(
        {"success": False},
        result([[1]]),
    )


def test_bird_empty_results():

    assert bird_execution_match(
        result([]),
        result([]),
    )


def test_bird_truncated_results():

    candidate = result([[1]])

    candidate["truncated"] = True

    assert not bird_execution_match(
        candidate,
        result([[1]]),
    )


def test_evidence_included_without_gold_sql():

    question = {
        "question": "Count active customers",
        "evidence": "Active means status = 1",
        "reference_sql": "SECRET_GOLD_SQL",
    }

    prompt = build_question(question)

    assert question["question"] in prompt
    assert question["evidence"] in prompt
    assert question["reference_sql"] not in prompt


def test_evidence_disabled():

    question = {
        "question": "Count customers",
        "evidence": "External knowledge",
    }

    assert build_question(
        question,
        use_evidence=False,
    ) == question["question"]


def test_pilot_covers_databases():

    questions = [
        {"db_id": "a", "id": "q1"},
        {"db_id": "a", "id": "q2"},
        {"db_id": "b", "id": "q3"},
    ]

    assert [
        row["id"]
        for row in choose_pilot_questions(
            questions
        )
    ] == ["q1", "q3"]


def test_incomplete_experiment_not_finalized():

    summary = summarize_bird(
        [],
        [{"id": "q1"}],
        ["basic_llm"],
    )[0]

    assert summary["planned_questions"] == 1
    assert summary["completed_questions"] == 0
    assert summary["final_bird_ex_pct"] is None
    assert not summary["experiment_complete"]
