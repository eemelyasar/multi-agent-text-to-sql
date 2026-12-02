class LLMError(RuntimeError):

    code = "LLM_ERROR"
    http_status = 502
    retryable = False
    public_message = "Dil modeli islemi tamamlanamadi."

    def __init__(self):
        super().__init__(self.public_message)


class LLMConfigurationError(LLMError):

    code = "LLM_CONFIGURATION_ERROR"
    http_status = 503
    retryable = False
    public_message = "Dil modeli yapilandirmasi eksik veya gecersiz."


class LLMAuthenticationError(LLMError):

    code = "LLM_AUTHENTICATION_ERROR"
    http_status = 503
    retryable = False
    public_message = "Dil modeli kimlik dogrulamasi basarisiz."


class LLMRateLimitError(LLMError):

    code = "LLM_RATE_LIMIT"
    http_status = 429
    retryable = True
    public_message = "Dil modeli kullanim sinirina ulasildi."


class LLMTimeoutError(LLMError):

    code = "LLM_TIMEOUT"
    http_status = 504
    retryable = True
    public_message = "Dil modeli yanit suresini asti."


class LLMConnectionError(LLMError):

    code = "LLM_CONNECTION_ERROR"
    http_status = 503
    retryable = True
    public_message = "Dil modeli servisine baglanilamadi."


class LLMProviderError(LLMError):

    code = "LLM_PROVIDER_ERROR"
    http_status = 502
    retryable = False
    public_message = "Dil modeli servisinde hata olustu."


class LLMServiceUnavailableError(LLMError):

    code = "LLM_SERVICE_UNAVAILABLE"
    http_status = 503
    retryable = True
    public_message = "Dil modeli servisi gecici olarak kullanilamiyor."


class LLMInvalidResponseError(LLMError):

    code = "LLM_INVALID_RESPONSE"
    http_status = 502
    retryable = False
    public_message = "Dil modeli gecersiz veya bos yanit dondurdu."
