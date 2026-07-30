from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

DEFAULT_TIMEOUT = 8  # seconds, per external HTTP call


def retry_api_call(
    attempts: int = 3,
    min_wait: float = 0.5,
    max_wait: float = 4.0,
    exceptions: tuple = (Exception,),
):
    """Shared retry/backoff policy for external API calls.

    Retries transient failures with exponential backoff, then re-raises the
    final exception so callers can translate it into a domain error.
    """

    return retry(
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=min_wait, min=min_wait, max=max_wait),
        retry=retry_if_exception_type(exceptions),
        reraise=True,
    )
