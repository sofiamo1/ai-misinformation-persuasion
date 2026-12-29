# Shared configuration for the AI agents and experiments

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.1-flash-lite"
TEMPERATURE = 1.0
MAX_ROUNDS = 3

MAX_RETRIES = 3
RETRY_DELAY = 5
API_TIMEOUT_MS = 120000


def get_client():
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY was not found.")

    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=API_TIMEOUT_MS
        )
    )