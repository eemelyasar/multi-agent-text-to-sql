from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, asdict, field
from time import perf_counter


@dataclass
class AgentMetrics:

    executions: int = 0
    successful_executions: int = 0
    failed_executions: int = 0

    duration_seconds: float = 0.0

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    llm_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0

    usage_available_calls: int = 0
    usage_missing_calls: int = 0

    llm_duration_seconds: float = 0.0


@dataclass
class UsageMetrics:

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    llm_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0

    usage_available_calls: int = 0
    usage_missing_calls: int = 0

    llm_duration_seconds: float = 0.0

    agents: dict[str, AgentMetrics] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict:

        result = asdict(self)

        result["llm_duration_seconds"] = round(
            self.llm_duration_seconds,
            6,
        )

        for agent in result["agents"].values():

            agent["duration_seconds"] = round(
                agent["duration_seconds"],
                6,
            )

            agent["llm_duration_seconds"] = round(
                agent["llm_duration_seconds"],
                6,
            )

        return result


_current_usage: ContextVar[UsageMetrics | None] = (
    ContextVar(
        "current_usage",
        default=None,
    )
)


@contextmanager
def usage_scope():

    metrics = UsageMetrics()

    token = _current_usage.set(metrics)
    agent_token = _current_agent.set(None)

    try:

        yield metrics

    finally:

        _current_agent.reset(agent_token)
        _current_usage.reset(token)


def get_current_usage() -> UsageMetrics | None:

    return _current_usage.get()


_current_agent: ContextVar[str | None] = ContextVar(
    "current_agent",
    default=None,
)


@contextmanager
def agent_scope(agent_name: str):

    metrics = get_current_usage()

    if metrics is None:

        yield

        return

    agent = metrics.agents.setdefault(
        agent_name,
        AgentMetrics(),
    )

    token = _current_agent.set(agent_name)

    started_at = perf_counter()

    agent.executions += 1

    try:

        yield

    except BaseException:

        agent.failed_executions += 1

        raise

    else:

        agent.successful_executions += 1

    finally:

        agent.duration_seconds += max(
            0.0,
            perf_counter() - started_at,
        )

        _current_agent.reset(token)


def valid_token_count(value) -> bool:

    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


def record_llm_call(
    *,
    success: bool,
    duration_seconds: float,
    usage=None,
) -> None:

    metrics = get_current_usage()

    if metrics is None:

        return

    targets = [metrics]

    agent_name = _current_agent.get()

    if agent_name is not None:

        agent = metrics.agents.setdefault(
            agent_name,
            AgentMetrics(),
        )

        targets.append(agent)

    prompt_tokens = getattr(
        usage,
        "prompt_tokens",
        None,
    )

    completion_tokens = getattr(
        usage,
        "completion_tokens",
        None,
    )

    total_tokens = getattr(
        usage,
        "total_tokens",
        None,
    )

    usage_is_valid = all(
        valid_token_count(value)
        for value in [
            prompt_tokens,
            completion_tokens,
            total_tokens,
        ]
    )

    for target in targets:

        target.llm_calls += 1

        target.llm_duration_seconds += max(
            0.0,
            duration_seconds,
        )

        if success:

            target.successful_calls += 1

        else:

            target.failed_calls += 1

        if usage_is_valid:

            target.prompt_tokens += prompt_tokens
            target.completion_tokens += completion_tokens
            target.total_tokens += total_tokens

            target.usage_available_calls += 1

        else:

            target.usage_missing_calls += 1
