import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

API_URL = "https://openrouter.ai/api/v1/chat/completions"
PROJECT_DIR = Path(__file__).resolve().parent
MAX_ATTEMPTS = 5


def load_api_key():
    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set in .env")
    return api_key


def chat(payload, api_key, parse):
    """Return (parsed reply, cost in USD); raise RuntimeError if no usable reply is obtained."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                API_URL, json=payload, timeout=180,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if response.status_code == 402 and "in_flight_budget_exhausted" in response.text:
                raise requests.HTTPError("credit is reserved by other in-flight requests")
            if response.status_code in (400, 401, 402, 403, 404):
                raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text[:300]}")
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Reply was cut off at max_tokens")
            return parse(choice["message"]["content"]), body.get("usage", {}).get("cost") or 0
        except (requests.RequestException, KeyError, TypeError, ValueError, AttributeError) as error:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"No usable reply after {MAX_ATTEMPTS} attempts: {error}") from error
            time.sleep(2 ** attempt)
