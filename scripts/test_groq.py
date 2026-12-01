"""Smoke test for Groq streaming chat completions using src/config.py."""

import sys
from pathlib import Path

# Allow running directly (`python scripts/test_groq.py`) or as a module (`python -m scripts.test_groq`).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    """Run a streaming Groq chat completion smoke test."""
    try:
        from src.config import GROQ_API_KEY, GROQ_MODEL
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 1

    from groq import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        Groq,
        NotFoundError,
        RateLimitError,
    )

    try:
        client = Groq(api_key=GROQ_API_KEY)
        stream = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with one short sentence confirming you are working.",
                }
            ],
            stream=True,
        )

        for chunk in stream:
            if not chunk.choices:
                continue
            delta_content = chunk.choices[0].delta.content
            if delta_content is not None:
                print(delta_content, end="", flush=True)

        print("\nOK")
        return 0

    except AuthenticationError:
        print("Error (401): Invalid Groq API key. Check GROQ_API_KEY in your .env file.")
    except NotFoundError:
        print(f"Error (404): Model '{GROQ_MODEL}' was not found or is not accessible.")
    except RateLimitError:
        print("Error (429): Groq API rate limit exceeded. Wait a moment and try again.")
    except (APIConnectionError, APITimeoutError) as exc:
        print(f"Network error: Could not reach the Groq API ({exc}).")
    except APIStatusError as exc:
        print(f"Groq API error ({exc.status_code}): Request failed.")
    except Exception as exc:
        print(f"Unexpected error while calling Groq: {type(exc).__name__}: {exc}")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
