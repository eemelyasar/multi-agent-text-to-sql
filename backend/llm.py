import logging
import os
from time import perf_counter, sleep

from groq import (
    Groq,
    APIError,
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from backend.config import settings
from backend.usage_metrics import record_llm_call

from backend.llm_errors import (
    LLMError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMProviderError,
    LLMServiceUnavailableError,
    LLMInvalidResponseError,
)


logger = logging.getLogger(__name__)


def map_provider_error(error: Exception) -> LLMError:

    if isinstance(error, APITimeoutError):
        return LLMTimeoutError()

    if isinstance(
        error,
        (AuthenticationError, PermissionDeniedError),
    ):
        return LLMAuthenticationError()

    if isinstance(error, RateLimitError):
        return LLMRateLimitError()

    if isinstance(error, APIConnectionError):
        return LLMConnectionError()

    if isinstance(error, APIStatusError):

        status_code = error.status_code

        if status_code in (401, 403):
            return LLMAuthenticationError()

        if status_code == 429:
            return LLMRateLimitError()

        if status_code in (408, 504):
            return LLMTimeoutError()

        if status_code >= 500:
            return LLMServiceUnavailableError()

    return LLMProviderError()


class LLMClient:

    def __init__(self):

        self.client = None

        if settings.groq_api_key:

            self.client = Groq(
                api_key=settings.groq_api_key,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )

    @property
    def is_available(self) -> bool:

        return self.client is not None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:

        recovery_enabled = (
            os.getenv(
                "LLM_INVALID_RESPONSE_RECOVERY",
                "0",
            ) == "1"
        )

        try:
            return self._generate_with_rate_limit_retry(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )

        except LLMInvalidResponseError:

            if not recovery_enabled:
                raise

            logger.warning(
                "Invalid model response. "
                "Attempting one bounded recovery."
            )

            return self._generate_with_rate_limit_retry(
                system_prompt=(
                    system_prompt
                    + "\nReturn a non-empty final response "
                    "in the requested output format. "
                    "Do not invoke provider-native tools."
                ),
                user_prompt=user_prompt,
                temperature=temperature,
            )

    def _generate_with_rate_limit_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:

        max_retries = max(
            0,
            settings.llm_rate_limit_retries,
        )

        for attempt in range(max_retries + 1):

            try:

                return self._generate_once(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )

            except LLMRateLimitError:

                if attempt >= max_retries:

                    raise

                wait_seconds = max(
                    0,
                    min(
                        settings.llm_rate_limit_wait_seconds
                        * (2 ** attempt),
                        settings.llm_rate_limit_max_wait_seconds,
                    ),
                )

                logger.warning(
                    "Rate limit retry %s/%s in %s seconds.",
                    attempt + 1,
                    max_retries,
                    wait_seconds,
                )

                sleep(wait_seconds)


    def _generate_once(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:

        if self.client is None:

            raise LLMConfigurationError()

        started_at = perf_counter()

        success = False
        usage = None

        try:

            try:

                response = self.client.chat.completions.create(
                    model=settings.groq_model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    temperature=temperature,
                )

            except APIError as error:

                mapped_error = map_provider_error(error)

                logger.warning(
                    "LLM request failed: %s",
                    mapped_error.code,
                )

                raise mapped_error from None

            usage = getattr(
                response,
                "usage",
                None,
            )

            try:

                choice = response.choices[0]
                message = choice.message
                content = message.content

                if not isinstance(content, str) or not content.strip():

                    reason = getattr(
                        choice,
                        "finish_reason",
                        None,
                    )

                    known_reasons = (
                        "stop",
                        "length",
                        "tool_calls",
                        "function_call",
                        "content_filter",
                    )

                    if reason not in known_reasons:
                        reason = "unknown"

                    logger.warning(
                        "Invalid LLM content: "
                        "finish_reason=%s, "
                        "native_tool_calls=%s",
                        reason,
                        bool(
                            getattr(
                                message,
                                "tool_calls",
                                None,
                            )
                        ),
                    )

            except (
                AttributeError,
                IndexError,
                TypeError,
            ):

                raise LLMInvalidResponseError() from None

            if not isinstance(content, str):

                raise LLMInvalidResponseError()

            content = content.strip()

            if not content:

                raise LLMInvalidResponseError()

            success = True

            return content

        finally:

            record_llm_call(
                success=success,
                duration_seconds=(
                    perf_counter() - started_at
                ),
                usage=usage,
            )


llm = LLMClient()
