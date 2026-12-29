# Test API requests, error handling and retry behaviour without contacting Gemini.

import unittest
from unittest.mock import Mock, call, patch
from google.genai import errors
from utils.api_client import api_request, NETWORK_ERRORS


# Create a simulated Gemini API error
def create_error(code):
    return errors.APIError(
        code,
        {"error": {"code": code, "message": "Test error"}}
    )


# Replace actual waiting times during testing
@patch("utils.api_client.time.sleep")
class APIClientTests(unittest.TestCase):

    def test_successful_request(self, sleep):
        request = Mock(return_value="Success")

        self.assertEqual(api_request(request), "Success")
        self.assertEqual(request.call_count, 1)
        sleep.assert_not_called()

    def test_temporary_error(self, sleep):
        request = Mock(side_effect=[
            create_error(503),
            "Success"
        ])

        self.assertEqual(api_request(request), "Success")
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(5)

    def test_rate_limit(self, sleep):
        request = Mock(side_effect=[
            create_error(429),
            "Success"
        ])

        self.assertEqual(api_request(request), "Success")
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(5)

    def test_permanent_error(self, sleep):
        request = Mock(side_effect=create_error(400))

        with self.assertRaisesRegex(RuntimeError, "400"):
            api_request(request)

        self.assertEqual(request.call_count, 1)
        sleep.assert_not_called()

    # Check the retry limit and exponential waiting times
    def test_maximum_retries(self, sleep):
        request = Mock(side_effect=create_error(503))

        with self.assertRaisesRegex(RuntimeError, "3 retries"):
            api_request(request)

        self.assertEqual(request.call_count, 4)

        self.assertEqual(
            sleep.call_args_list,
            [call(5), call(10), call(20)]
        )

    # Check that retry delays provided by Gemini are respected
    def test_api_retry_delay(self, sleep):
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

        self.assertEqual(api_request(request), "Success")
        sleep.assert_called_once_with(30)

    def test_retry_after_header(self, sleep):
        error = create_error(429)

        error.response = Mock()
        error.response.headers = {"Retry-After": "45"}

        request = Mock(side_effect=[error, "Success"])

        self.assertEqual(api_request(request), "Success")
        sleep.assert_called_once_with(45)

    # Test read timeouts for the supported HTTP clients
    def test_read_timeout(self, sleep):
        timeout_types = {
            error for error in NETWORK_ERRORS
            if error.__name__ == "ReadTimeout"
        }

        self.assertTrue(
            timeout_types,
            "No supported HTTP ReadTimeout class found"
        )

        for timeout_type in timeout_types:
            with self.subTest(client=timeout_type.__module__):
                sleep.reset_mock()

                request = Mock(side_effect=[
                    timeout_type("timeout"),
                    "Success"
                ])

                self.assertEqual(
                    api_request(request, contents="same"),
                    "Success"
                )

                self.assertEqual(
                    request.call_args_list,
                    [call(contents="same")] * 2
                )

                sleep.assert_called_once_with(5)

    def test_connection_failure(self, sleep):
        request = Mock(side_effect=[
            ConnectionResetError(),
            "Success"
        ])

        self.assertEqual(api_request(request), "Success")
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(5)

    # Ensure API errors and network failures share the same retry limit
    def test_shared_retry_limit(self, sleep):
        request = Mock(side_effect=[
            create_error(503),
            TimeoutError(),
            TimeoutError(),
            TimeoutError()
        ])

        with self.assertRaisesRegex(RuntimeError, "3 retries"):
            api_request(request)

        self.assertEqual(request.call_count, 4)

        self.assertEqual(
            sleep.call_args_list,
            [call(5), call(10), call(20)]
        )


if __name__ == "__main__":
    unittest.main()