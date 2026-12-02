import json

import pytest

from evaluation import runner


def sample_question():

    return {
        "id": "test_001",
        "question": "Count customers",
        "reference_sql": (
            "SELECT COUNT(*) FROM customers"
        ),
        "ordered": False,
        "language": "en",
        "category": "count",
    }


def fake_method(method, question):

    return {
        "success": True,
        "sql": "SELECT COUNT(*) FROM customers",
        "query_result": {
            "success": True,
            "columns": ["COUNT(*)"],
            "rows": [[5]],
            "row_count": 1,
            "truncated": False,
        },
        "attempts": 1,
        "metrics": {
            "total_tokens": 100,
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "llm_calls": 1,
            "failed_calls": 0,
            "total_duration_seconds": 0.5,
        },
    }


def test_correct_benchmark_case(monkeypatch):

    monkeypatch.setattr(
        runner,
        "run_method",
        fake_method,
    )

    record = runner.run_case(
        sample_question(),
        "basic_llm",
    )

    assert record["execution_accuracy"]
    assert record["execution_success"]
    assert record["normalized_exact_match"]
    assert record["total_tokens"] == 100
    assert record["status"] == "completed"


def test_reference_not_given_to_agent(monkeypatch):

    received = []

    def method(name, question):

        received.append(question)

        return fake_method(name, question)

    monkeypatch.setattr(
        runner,
        "run_method",
        method,
    )

    runner.run_case(
        sample_question(),
        "basic_llm",
    )

    assert received == ["Count customers"]


def test_incorrect_result_counts_as_failure(
    monkeypatch,
):

    def method(name, question):

        result = fake_method(name, question)

        result["query_result"]["rows"] = [[4]]

        return result

    monkeypatch.setattr(
        runner,
        "run_method",
        method,
    )

    record = runner.run_case(
        sample_question(),
        "basic_llm",
    )

    assert record["execution_success"]
    assert not record["execution_accuracy"]

    assert record["error_type"] == (
        "RESULT_MISMATCH"
    )


def test_checkpoint_roundtrip(tmp_path):

    path = tmp_path / "checkpoint.jsonl"

    record = {
        "question_id": "q1",
        "method": "basic_llm",
        "status": "completed",
    }

    runner.append_record(path, record)

    assert runner.load_records(path) == [
        record
    ]


def test_deferred_case_not_marked_complete():

    records = [{
        "question_id": "q1",
        "method": "basic_llm",
        "status": "deferred",
    }]

    assert runner.completed_records(
        records
    ) == {}


def test_resume_skips_completed_case(
    tmp_path,
    monkeypatch,
):

    dataset = tmp_path / "questions.json"

    dataset.write_text(
        json.dumps([sample_question()])
    )

    output = tmp_path / "results"

    calls = []

    def method(name, question):

        calls.append(name)

        return fake_method(name, question)

    monkeypatch.setattr(
        runner,
        "run_method",
        method,
    )

    for _ in range(2):

        runner.run_experiment(
            dataset=dataset,
            output=output,
            methods=["basic_llm"],
            pause_seconds=0,
        )

    assert calls == ["basic_llm"]

    assert (output / "results.csv").exists()
    assert (output / "results.json").exists()
    assert (output / "summary.csv").exists()
    assert (output / "summary.json").exists()


def test_token_budget_stops_next_case(
    tmp_path,
    monkeypatch,
):

    dataset = tmp_path / "questions.json"

    dataset.write_text(
        json.dumps([sample_question()])
    )

    monkeypatch.setattr(
        runner,
        "run_method",
        fake_method,
    )

    records = runner.run_experiment(
        dataset=dataset,
        output=tmp_path / "results",
        methods=[
            "basic_llm",
            "rag_llm",
        ],
        token_budget=100,
        pause_seconds=0,
    )

    assert len(records) == 1


def test_summary_preserves_failed_cases(
    monkeypatch,
):

    monkeypatch.setattr(
        runner,
        "run_method",
        fake_method,
    )

    first = runner.run_case(
        sample_question(),
        "basic_llm",
    )

    second = {
        **first,
        "question_id": "test_002",
        "execution_accuracy": False,
        "execution_success": False,
    }

    summary = runner.summarize([
        first,
        second,
    ])[0]

    assert summary["questions"] == 2

    assert summary[
        "execution_accuracy_pct"
    ] == 50.0

    assert summary[
        "execution_success_pct"
    ] == 50.0


def test_changed_manifest_is_rejected(
    tmp_path,
):

    runner.validate_manifest(
        tmp_path,
        {"model": "model-a"},
    )

    with pytest.raises(ValueError):

        runner.validate_manifest(
            tmp_path,
            {"model": "model-b"},
        )


def test_duplicate_question_ids(tmp_path):

    dataset = tmp_path / "questions.json"

    dataset.write_text(
        json.dumps([
            sample_question(),
            sample_question(),
        ])
    )

    with pytest.raises(ValueError):

        runner.load_questions(dataset)


def test_retryable_api_error_is_deferred(
    monkeypatch,
):

    from backend.llm_errors import (
        LLMRateLimitError,
    )

    def method(name, question):

        raise LLMRateLimitError()

    monkeypatch.setattr(
        runner,
        "run_method",
        method,
    )

    record = runner.run_case(
        sample_question(),
        "multi_agent",
    )

    assert record["status"] == "deferred"
    assert record["retryable"] is True
    assert not record["execution_accuracy"]


def test_invalid_reference_is_detected():

    question = sample_question()

    question["reference_sql"] = (
        "SELECT missing_column FROM customers"
    )

    record = runner.run_case(
        question,
        "basic_llm",
    )

    assert record["status"] == "reference_error"

    assert not record["execution_accuracy"]
