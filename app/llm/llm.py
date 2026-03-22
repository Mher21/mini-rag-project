from openai import OpenAI
import os
from pathlib import Path
import logging
from dotenv import load_dotenv

# Try to load .env from project root (two levels above this file)
dotenv_path = Path(__file__).resolve().parents[2] / ".env"
print(f"Looking for .env at: {dotenv_path}")
if dotenv_path.exists():
    load_dotenv(dotenv_path)
else:
    load_dotenv()

# Read API key from .env: first try DEEPSEEK_API_KEY, fallback to OPENROUTER_API_KEY
API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    logging.warning("DeepSeek API key not found in environment (DEEPSEEK_API_KEY)")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)


def generate_answer(prompt: str) -> str:
    """
    Sends prompt to DeepSeek V3 via OpenAI SDK and returns the answer
    """
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b:free",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"reasoning": {"enabled": True}},
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=API_KEY,
    )
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b:free",
        messages=[{"role": "user", "content": "whats the meaning of life?"}],
        extra_body={"reasoning": {"enabled": True}},
    )
    print(completion.choices[0].message.content)
