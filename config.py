import os
from google.genai import types
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY was not found.")

MODEL_NAME = "gemini-3.1-flash-lite"
TEMPERATURE = 1.0

MAX_ROUNDS = 3

MAX_RETRIES = 3
RETRY_DELAY = 5
API_TIMEOUT = 60000


def get_client():
    """Create and return a Gemini API client."""

    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=API_TIMEOUT
        )
        
    )