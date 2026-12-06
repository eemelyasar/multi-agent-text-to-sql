import pytest

from evaluation import runner

from evaluation.methods import METHODS

from evaluation.revision_benchmark import (
    pending_cases,
    summarize,
    classify_record,
    get_questions,
)


QUESTION = {
    "id": "q1",
    "question": "Count records",
}

RECORD = {
    "question_id": "q1",
    "method": "basic_llm",
    "status": "completed",
    "execution_success": True,
    "method_success": True,
    "bird_execution_accuracy": True,
    "accepted_bird_accuracy": True,
    "total_tokens": 120,
    "method_duration_seconds": 2.0,
    "llm_calls": 1,
    "usage_missing_calls": 0,
}


def test_completed_checkpoint_is_skipped():

    pending = pending_cases(
        [QUESTION],
        [RECORD],
    )

    assert len(pending) == 3

    assert "basic_llm" not in [
        method for _, method in pending
    ]


def test_deferred_checkpoint_is_retried():

    pending = pending_cases(
        [QUESTION],
        [
            {
                **RECORD,
                "status": "deferred",
            }
        ],
    )

    assert len(pending) == 4


def test_checkpoint_roundtrip(tmp_path):

    path = tmp_path / "checkpoint.jsonl"

    runner.append_record(
        path,
        RECORD,
    )

    records = runner.load_records(path)

    assert records == [RECORD]

    assert len(
        pending_cases(
            [QUESTION],
            records,
        )
    ) == 3


def test_manifest_change_rejected(tmp_path):

    runner.validate_manifest(
        tmp_path,
        {"version": 1},
    )

    runner.validate_manifest(
        tmp_path,
        {"version": 1},
    )

    with pytest.raises(ValueError):

        runner.validate_manifest(
            tmp_path,
            {"version": 2},
        )


def test_incomplete_accuracy_is_not_final():

    summary = summarize(
        "bird",
        [
            QUESTION,
            {"id": "q2"},
        ],
        [RECORD],
    )

    basic = summary[0]

    assert basic["completed"] == 1
    assert basic["remaining"] == 1

    assert basic[
        "partial_accuracy_pct"
    ] == 100.0

    assert basic[
        "final_accuracy_pct"
    ] is None


def test_api_limit_not_counted_as_wrong_sql():

    deferred = {
        **RECORD,
        "status": "deferred",
        "error_type": "LLM_RATE_LIMIT",
        "total_tokens": 20,
    }

    summary = summarize(
        "bird",
        [QUESTION],
        [deferred],
    )

    assert summary[0]["completed"] == 0

    assert summary[0]["remaining"] == 1

    assert summary[0][
        "total_tokens_all_attempts"
    ] == 20

    assert summary[0][
        "partial_accuracy_pct"
    ] is None

    assert classify_record(
        deferred
    ) == "LLM_RATE_LIMIT"


def test_completed_and_deferred_usage_separated():

    deferred = {
        **RECORD,
        "status": "deferred",
        "total_tokens": 30,
    }

    summary = summarize(
        "bird",
        [QUESTION],
        [deferred, RECORD],
    )

    assert summary[0][
        "total_tokens_completed"
    ] == 120

    assert summary[0][
        "total_tokens_all_attempts"
    ] == 150


def test_all_four_methods_reported():

    summary = summarize(
        "bird",
        [QUESTION],
        [],
    )

    assert [
        row["method"] for row in summary
    ] == list(METHODS)

    assert all(
        row["completed"] == 0
        for row in summary
    )
