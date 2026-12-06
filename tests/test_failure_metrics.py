from types import SimpleNamespace

import pytest

import backend.workflow as wf

from backend.llm_errors import (
    LLMRateLimitError,
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMConnectionError,
)

from backend.usage_metrics import (
    usage_scope,
    agent_scope,
    record_llm_call,
    get_current_usage,
)


def record_successful_usage():

    record_llm_call(
        success=True,
        duration_seconds=0.1,
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=25,
            total_tokens=125,
        ),
    )


ERROR_TYPES = [
    LLMRateLimitError,
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMConnectionError,
]


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_llm_error_preserves_metrics(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    def fail(question, **kwargs):

        with agent_scope("orchestrator"):

            record_successful_usage()

        with agent_scope("generate"):

            record_llm_call(
                success=False,
                duration_seconds=0.2,
            )

            raise original_error

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(error_type) as captured:

        wf.run_question("List customers")

    assert captured.value is original_error

    metrics = captured.value.workflow_metrics

    assert metrics["prompt_tokens"] == 100
    assert metrics["completion_tokens"] == 25
    assert metrics["total_tokens"] == 125

    assert metrics["llm_calls"] == 2
    assert metrics["successful_calls"] == 1
    assert metrics["failed_calls"] == 1

    assert metrics["usage_available_calls"] == 1
    assert metrics["usage_missing_calls"] == 1

    assert metrics["llm_duration_seconds"] == (
        pytest.approx(0.3)
    )


def test_failed_agent_metrics_are_preserved(
    monkeypatch,
):

    def fail(question, **kwargs):

        with agent_scope("generate"):

            record_llm_call(
                success=False,
                duration_seconds=0.2,
            )

            raise LLMTimeoutError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(LLMTimeoutError) as captured:

        wf.run_question("List customers")

    agent = (
        captured.value
        .workflow_metrics["agents"]["generate"]
    )

    assert agent["executions"] == 1
    assert agent["failed_executions"] == 1
    assert agent["successful_executions"] == 0
    assert agent["failed_calls"] == 1

    assert agent["duration_seconds"] >= 0


def test_previous_agent_metrics_are_preserved(
    monkeypatch,
):

    def fail(question, **kwargs):

        with agent_scope("orchestrator"):

            record_successful_usage()

        with agent_scope("planner"):

            record_successful_usage()

        with agent_scope("generate"):

            raise LLMRateLimitError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(LLMRateLimitError) as captured:

        wf.run_question("List customers")

    metrics = captured.value.workflow_metrics

    assert metrics["total_tokens"] == 250

    assert metrics["agents"]["orchestrator"]["total_tokens"] == 125

    assert metrics["agents"]["planner"]["total_tokens"] == 125

    assert metrics["agents"]["generate"]["failed_executions"] == 1


def test_unexpected_exception_preserves_metrics(
    monkeypatch,
):

    original_error = RuntimeError(
        "Synthetic unexpected error"
    )

    def fail(question, **kwargs):

        record_successful_usage()

        raise original_error

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(RuntimeError) as captured:

        wf.run_question("List customers")

    assert captured.value is original_error

    assert (
        captured.value.workflow_metrics["total_tokens"]
        == 125
    )


def test_failure_duration_is_preserved(
    monkeypatch,
):

    def fail(question, **kwargs):

        raise LLMTimeoutError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(LLMTimeoutError) as captured:

        wf.run_question("List customers")

    metrics = captured.value.workflow_metrics

    assert metrics["total_duration_seconds"] >= 0
    assert metrics["llm_calls"] == 0
    assert metrics["total_tokens"] == 0


def test_failed_workflow_resets_usage_scope(
    monkeypatch,
):

    def fail(question, **kwargs):

        record_successful_usage()

        raise LLMTimeoutError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(LLMTimeoutError):

        wf.run_question("List customers")

    assert get_current_usage() is None


def test_failed_query_does_not_contaminate_next_query(
    monkeypatch,
):

    def fail(question, **kwargs):

        record_successful_usage()

        raise LLMTimeoutError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with pytest.raises(LLMTimeoutError):

        wf.run_question("First question")

    def succeed(question, **kwargs):

        record_successful_usage()

        return {"success": True}

    monkeypatch.setattr(
        wf,
        "_run_question",
        succeed,
    )

    result = wf.run_question("Second question")

    assert result["metrics"]["total_tokens"] == 125
    assert result["metrics"]["llm_calls"] == 1


def test_nested_failure_preserves_outer_scope(
    monkeypatch,
):

    def fail(question, **kwargs):

        with agent_scope("inner_agent"):

            record_successful_usage()

            raise LLMTimeoutError()

    monkeypatch.setattr(
        wf,
        "_run_question",
        fail,
    )

    with usage_scope() as outer:

        with agent_scope("outer_agent"):

            record_successful_usage()

            with pytest.raises(LLMTimeoutError) as captured:

                wf.run_question("Nested question")

            assert get_current_usage() is outer

            assert outer.total_tokens == 125

            assert (
                captured.value.workflow_metrics["total_tokens"]
                == 125
            )

            assert set(outer.agents) == {"outer_agent"}

            record_successful_usage()

        assert outer.total_tokens == 250


def test_real_graph_failure_preserves_metrics(
    monkeypatch,
):

    def fail(**kwargs):

        record_llm_call(
            success=False,
            duration_seconds=0.1,
        )

        raise LLMTimeoutError()

    monkeypatch.setattr(
        wf.orchestrator_agent,
        "plan",
        fail,
    )

    with pytest.raises(LLMTimeoutError) as captured:

        wf.run_question("List customers")

    metrics = captured.value.workflow_metrics

    assert metrics["llm_calls"] == 1
    assert metrics["failed_calls"] == 1

    assert metrics["agents"]["orchestrator"]["failed_executions"] == 1

    assert "schema" not in metrics["agents"]
    assert "answer" not in metrics["agents"]

    assert get_current_usage() is None
