# Handles API requests, network errors and automatic retries

import time
from importlib import import_module
from google.genai import errors
from config import MAX_RETRIES, RETRY_DELAY


# Group network exceptions that may occur during API communication
def _network_errors():
    classes = [TimeoutError, ConnectionError]

    # Check which HTTP libraries are available
    for name in ("httpx", "httpx2"):
        try:
            client = import_module(name)

        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            continue

        # Collect supported timeout and connection exceptions
        for kind in (
            "TimeoutException",
            "ReadTimeout",
            "ConnectTimeout",
            "ConnectError",
            "ReadError",
            "RemoteProtocolError"
        ):
            cls = getattr(client, kind, None)

            if isinstance(cls, type) and issubclass(cls, Exception):
                classes.append(cls)

    return tuple(classes)


NETWORK_ERRORS = _network_errors()


# Extract the recommended waiting time from the API error response
def get_retry_delay(error):
    delays = [0]

    # Check the Retry-After header in the HTTP response
    response = getattr(error, "response", None)

    if response is not None:
        retry_after = response.headers.get("Retry-After")

        if retry_after:
            try:
                delays.append(float(retry_after))
            except ValueError:
                pass

    # Check for retry instructions provided by the Gemini API
    details = getattr(error, "details", None)

    if isinstance(details, dict):
        details = details.get("error", details)

        for item in details.get("details", []):
            if item.get("@type", "").endswith("RetryInfo"):
                delay = item.get("retryDelay", "")

                try:
                    delays.append(float(delay.rstrip("s")))
                except (ValueError, AttributeError):
                    pass

    return max(delays)


# Send the request and retry temporary failures with increasing delays
def api_request(request, *args, **kwargs):
    retry_codes = [408, 429, 500, 502, 503, 504, 529]

    for attempt in range(MAX_RETRIES + 1):
        try:
            return request(*args, **kwargs)

        # Only retry temporary API errors
        except errors.APIError as error:
            if error.code not in retry_codes:
                raise RuntimeError(
                    f"API request failed. Error code: {error.code}. "
                    f"Message: {error.message}"
                ) from None
            reason = str(error.code)
            server_delay = get_retry_delay(error)

        # Handle network failures and timeouts
        except NETWORK_ERRORS as error:
            reason = type(error).__name__
            server_delay = 0

        if attempt == MAX_RETRIES:
            raise RuntimeError(
                f"API request failed after {MAX_RETRIES} retries. "
                f"Last error: {reason}"
            )

        # Apply exponential backoff with respect to the server's retry delay
        delay = min(RETRY_DELAY * 2 ** attempt, 60)
        delay = max(delay, server_delay)

        print(f"Temporary API error: {reason}")
        print(f"Retry {attempt + 1}/{MAX_RETRIES}")
        print(f"Waiting {delay} seconds...")

        time.sleep(delay)