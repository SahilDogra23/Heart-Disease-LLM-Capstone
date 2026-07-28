"""One-off check that the Groq connection works. Not part of the app."""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads .env into the environment

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found. Check your .env file.")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
)

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Reply with exactly: connection works"}],
)

print(response.choices[0].message.content)