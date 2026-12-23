import time
from google.genai import errors
from config import MAX_RETRIES, RETRY_DELAY


def get_retry_delay(error):

    delays = [0]

    response = getattr(error, "response", None)

    if response is not None:

        retry_after = response.headers.get("Retry-After")

        if retry_after:
            try:
                delays.append(float(retry_after))
            except ValueError:
                pass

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


def api_request(request, *args, **kwargs):

    retry_codes = [408, 429, 500, 502, 503, 504, 529]

    for attempt in range(MAX_RETRIES + 1):

        try:
            return request(*args, **kwargs)

        except errors.APIError as error:

            code = error.code

            if code not in retry_codes:
                raise RuntimeError(
                    f"API request failed. Error code: {code}."
                    f"Message: {error.message}"
                ) from None

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"API request failed after {MAX_RETRIES} retries."
                ) from None

            delay = min(RETRY_DELAY * 2 ** attempt, 60)

            delay = max(delay, get_retry_delay(error))

            print(f"Temporary API error: {code}")
            print(f"Retry {attempt + 1}/{MAX_RETRIES}")
            print(f"Waiting {delay} seconds...")

            time.sleep(delay)