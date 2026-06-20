"""Quick local check that the proxy speaks the OpenAI protocol end to end.

Run the server first (`python server.py`), then:  python smoke_test.py
"""
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("MOA_TEST_BASE_URL", "http://localhost:8000/v1"),
    api_key=os.getenv("PROXY_API_KEY", "local-key"),
)

print("→ non-streaming")
resp = client.chat.completions.create(
    model=os.getenv("MOA_MODEL_NAME", "moa-best"),
    messages=[{"role": "user", "content": "In one sentence, what is a Mixture of Agents?"}],
)
print(resp.choices[0].message.content)

print("\n→ streaming")
stream = client.chat.completions.create(
    model=os.getenv("MOA_MODEL_NAME", "moa-best"),
    messages=[{"role": "user", "content": "Name three benefits of MOA, briefly."}],
    stream=True,
)
for chunk in stream:
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
print()
