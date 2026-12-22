from unittest.mock import Mock, patch
from google.genai import errors
from utils.api_client import api_request


def create_error(code):
    return errors.APIError(
        code,
        {"error": {"code": code, "message": "Test error"}}
    )


request = Mock(return_value="Success")

assert api_request(request) == "Success"
assert request.call_count == 1

print("Successful request: PASSED")


request = Mock(side_effect=[
    create_error(503),
    "Success"
])

with patch("utils.api_client.time.sleep"):

    assert api_request(request) == "Success"
    assert request.call_count == 2

print("Temporary error: PASSED")


request = Mock(side_effect=[
    create_error(429),
    "Success"
])

with patch("utils.api_client.time.sleep"):

    assert api_request(request) == "Success"
    assert request.call_count == 2

print("Rate limit: PASSED")


request = Mock(side_effect=create_error(400))

try:
    api_request(request)

except RuntimeError:
    assert request.call_count == 1
    print("Permanent error: PASSED")

else:
    raise AssertionError("Expected an error.")


request = Mock(side_effect=create_error(503))

with patch("utils.api_client.time.sleep") as sleep:

    try:
        api_request(request)

    except RuntimeError:
        assert request.call_count == 4
        assert sleep.call_count == 3
        assert sleep.call_args_list == [
            ((5,), {}),
            ((10,), {}),
            ((20,), {})
        ]

        print("Maximum retries: PASSED")

    else:
        raise AssertionError("Expected an error.")

error = create_error(429)

error.details = {
    "error": {
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "30s"
            }
        ]
    }
}

request = Mock(side_effect=[error, "Success"])

with patch("utils.api_client.time.sleep") as sleep:

    assert api_request(request) == "Success"
    sleep.assert_called_once_with(30)

print("API retry delay: PASSED")


error = create_error(429)

error.response = Mock()
error.response.headers = {"Retry-After": "45"}

request = Mock(side_effect=[error, "Success"])

with patch("utils.api_client.time.sleep") as sleep:

    assert api_request(request) == "Success"
    sleep.assert_called_once_with(45)

print("Retry-After header: PASSED")