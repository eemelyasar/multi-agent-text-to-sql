from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from backend.usage_metrics import (
    usage_scope,
    agent_scope,
    record_llm_call,
    get_current_usage,
)


def record(
    prompt=100,
    completion=25,
    success=True,
):

    record_llm_call(
        success=success,
        duration_seconds=0.2,
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


def test_initial_agent_metrics_are_empty():

    with usage_scope() as metrics:

        assert metrics.agents == {}


def test_agent_execution_is_recorded():

    with usage_scope() as metrics:

        with agent_scope("planner"):
            record()

        agent = metrics.agents["planner"]

        assert agent.executions == 1
        assert agent.successful_executions == 1
        assert agent.failed_executions == 0
        assert agent.duration_seconds >= 0


def test_agent_token_usage():

    with usage_scope() as metrics:

        with agent_scope("planner"):
            record(100, 25)

        agent = metrics.agents["planner"]

        assert agent.prompt_tokens == 100
        assert agent.completion_tokens == 25
        assert agent.total_tokens == 125
        assert agent.llm_calls == 1


def test_agent_and_global_totals_match():

    with usage_scope() as metrics:

        with agent_scope("planner"):
            record(100, 25)

        with agent_scope("generate"):
            record(200, 50)

        assert metrics.total_tokens == 375

        assert sum(
            agent.total_tokens
            for agent in metrics.agents.values()
        ) == metrics.total_tokens

        assert sum(
            agent.llm_calls
            for agent in metrics.agents.values()
        ) == metrics.llm_calls


def test_multiple_agents_are_isolated():

    with usage_scope() as metrics:

        with agent_scope("orchestrator"):
            record(100, 25)

        with agent_scope("planner"):
            record(200, 50)

        assert (
            metrics.agents["orchestrator"].total_tokens
            == 125
        )

        assert (
            metrics.agents["planner"].total_tokens
            == 250
        )


def test_repeated_agent_executions_accumulate():

    with usage_scope() as metrics:

        for _ in range(3):

            with agent_scope("generate"):
                record()

        agent = metrics.agents["generate"]

        assert agent.executions == 3
        assert agent.successful_executions == 3
        assert agent.llm_calls == 3
        assert agent.total_tokens == 375

        assert agent.llm_duration_seconds == (
            pytest.approx(0.6)
        )


def test_agent_without_llm_calls():

    with usage_scope() as metrics:

        with agent_scope("schema"):
            pass

        agent = metrics.agents["schema"]

        assert agent.executions == 1
        assert agent.llm_calls == 0
        assert agent.total_tokens == 0
        assert agent.duration_seconds >= 0


def test_failed_agent_execution():

    with usage_scope() as metrics:

        with pytest.raises(RuntimeError):

            with agent_scope("planner"):

                raise RuntimeError(
                    "Synthetic agent failure"
                )

        agent = metrics.agents["planner"]

        assert agent.executions == 1
        assert agent.failed_executions == 1
        assert agent.successful_executions == 0


def test_failed_llm_call_is_recorded():

    with usage_scope() as metrics:

        with agent_scope("validate"):
            record(success=False)

        agent = metrics.agents["validate"]

        assert agent.llm_calls == 1
        assert agent.failed_calls == 1
        assert agent.successful_calls == 0
        assert agent.total_tokens == 125


def test_missing_agent_token_usage():

    with usage_scope() as metrics:

        with agent_scope("generate"):

            record_llm_call(
                success=False,
                duration_seconds=0.1,
            )

        agent = metrics.agents["generate"]

        assert agent.usage_missing_calls == 1
        assert agent.usage_available_calls == 0
        assert agent.total_tokens == 0


def test_agent_scope_resets_after_completion():

    with usage_scope() as metrics:

        with agent_scope("planner"):
            record()

        record()

        assert metrics.llm_calls == 2
        assert metrics.total_tokens == 250

        assert metrics.agents["planner"].llm_calls == 1

        assert (
            metrics.agents["planner"].total_tokens
            == 125
        )


def test_agent_scope_resets_after_error():

    with usage_scope() as metrics:

        with pytest.raises(RuntimeError):

            with agent_scope("planner"):

                raise RuntimeError(
                    "Synthetic failure"
                )

        with agent_scope("generate"):
            record()

        assert metrics.agents["planner"].llm_calls == 0

        assert metrics.agents["generate"].llm_calls == 1


def test_nested_agent_scopes():

    with usage_scope() as metrics:

        with agent_scope("outer"):

            record(100, 25)

            with agent_scope("inner"):
                record(200, 50)

            record(100, 25)

        assert metrics.agents["outer"].total_tokens == 250
        assert metrics.agents["inner"].total_tokens == 250

        assert metrics.total_tokens == 500


def test_agent_scope_without_usage_scope():

    with agent_scope("planner"):
        record()

    assert get_current_usage() is None


def test_agent_metrics_serialization():

    with usage_scope() as metrics:

        with agent_scope("planner"):
            record()

        result = metrics.to_dict()

        agent = result["agents"]["planner"]

        assert isinstance(agent, dict)

        assert agent["total_tokens"] == 125
        assert agent["llm_calls"] == 1
        assert agent["executions"] == 1


def test_sequential_query_agent_isolation():

    with usage_scope() as first:

        with agent_scope("planner"):
            record()

    with usage_scope() as second:

        assert second.agents == {}

        with agent_scope("generate"):
            record(200, 50)

    assert set(first.agents) == {"planner"}
    assert set(second.agents) == {"generate"}


def test_parallel_agent_metrics_are_isolated():

    barrier = Barrier(2)

    def run_query(agent_name, tokens):

        with usage_scope() as metrics:

            with agent_scope(agent_name):

                record(tokens, 25)

                barrier.wait(timeout=5)

            return metrics.to_dict()

    with ThreadPoolExecutor(max_workers=2) as executor:

        first = executor.submit(
            run_query,
            "planner",
            100,
        )

        second = executor.submit(
            run_query,
            "generate",
            300,
        )

        first_result = first.result()
        second_result = second.result()

    assert first_result["total_tokens"] == 125
    assert second_result["total_tokens"] == 325

    assert set(first_result["agents"]) == {"planner"}

    assert set(second_result["agents"]) == {"generate"}
